import pandas as pd
import pytest

from mdps.config import DISEASES
from mdps.data import load_dataset
from mdps.inference import (
    batch_predict,
    explain,
    format_value,
    load_metrics,
    load_model,
    predict,
    range_warnings,
    template,
    validate,
)


@pytest.fixture(scope="module")
def metrics():
    m = load_metrics()
    assert set(m) == set(DISEASES), "run `python -m mdps.training` first"
    return m


@pytest.fixture(scope="module")
def models():
    return {k: load_model(k, retrain_if_needed=False) for k in DISEASES}


@pytest.mark.parametrize("key", list(DISEASES))
def test_saved_models_beat_chance_clearly(key, metrics):
    e = metrics[key]["evaluation"]
    assert e["roc_auc"] > 0.75
    assert e["accuracy"] > e["majority_baseline_accuracy"]


@pytest.mark.parametrize("key", list(DISEASES))
def test_examples_score_in_the_expected_direction(key, models, metrics):
    ex = metrics[key]["examples"]
    low = predict(models[key], key, ex["low"])
    high = predict(models[key], key, ex["high"])
    assert 0 <= low.probability < 0.5 <= high.probability <= 1
    assert not low.positive and high.positive


def test_heart_model_predicts_disease_for_classic_high_risk_profile(models):
    """Regression test for the inverted label in the original project."""
    sick = dict(age=65, sex=1, cp=0, trestbps=160, chol=300, fbs=1, restecg=0,
                thalach=110, exang=1, oldpeak=3.0, slope=1, ca=3, thal=3)
    healthy = dict(age=35, sex=0, cp=2, trestbps=115, chol=190, fbs=0, restecg=1,
                   thalach=180, exang=0, oldpeak=0.0, slope=2, ca=0, thal=2)
    assert predict(models["heart"], "heart", sick).probability > 0.7
    assert predict(models["heart"], "heart", healthy).probability < 0.3


def test_validate_reports_bad_values():
    values = {f.name: f.default for f in DISEASES["heart"].features}
    assert validate("heart", values) == []
    errors = validate("heart", {**values, "age": "abc", "cp": 7, "chol": 5000})
    assert len(errors) == 3
    assert any("Age" in e for e in errors)
    assert any("Chest pain" in e for e in errors)
    assert any("Cholesterol" in e for e in errors)
    assert validate("heart", {k: v for k, v in values.items() if k != "sex"})


def test_validate_allows_zero_as_not_measured_for_diabetes():
    values = {f.name: f.default for f in DISEASES["diabetes"].features}
    assert validate("diabetes", {**values, "Insulin": 0, "Glucose": 0}) == []
    assert validate("diabetes", {**values, "Glucose": 10})  # 1-39 is impossible, not "missing"


def test_range_warnings(metrics):
    stats = metrics["diabetes"]["feature_stats"]
    values = {f.name: f.default for f in DISEASES["diabetes"].features}
    assert range_warnings("diabetes", values, stats) == []
    assert len(range_warnings("diabetes", {**values, "Age": 99}, stats)) == 1
    assert range_warnings("diabetes", {**values, "Insulin": 0}, stats) == []


@pytest.mark.parametrize("key", list(DISEASES))
def test_explain_covers_every_feature_and_is_sorted(key, models, metrics):
    values = metrics[key]["examples"]["high"]
    exp = explain(models[key], key, values, metrics[key]["feature_stats"])
    assert sorted(exp["feature"]) == sorted(DISEASES[key].feature_names)
    mags = exp["contribution"].abs().tolist()
    assert mags == sorted(mags, reverse=True)
    assert mags[0] > 0


def test_explain_is_zero_for_a_typical_patient(models, metrics):
    from mdps.inference import reference_values

    stats = metrics["heart"]["feature_stats"]
    ref = reference_values("heart", stats)
    exp = explain(models["heart"], "heart", ref, stats)
    assert exp["contribution"].abs().max() == pytest.approx(0, abs=1e-12)


def test_batch_predict_scores_valid_rows_and_flags_bad_ones(models):
    X, _, _ = load_dataset("diabetes")
    df = X.head(5).astype(object)
    df.insert(0, "patient_id", ["a", "b", "c", "d", "e"])
    df.loc[2, "Age"] = "unknown"
    out = batch_predict(models["diabetes"], "diabetes", df)
    assert list(out["patient_id"]) == ["a", "b", "c", "d", "e"]
    assert out["risk_score"].notna().sum() == 4
    assert "Age" in out.loc[2, "problems"]
    assert out.loc[0, "problems"] == ""


def test_batch_predict_rejects_missing_columns(models):
    with pytest.raises(ValueError, match="Missing column"):
        batch_predict(models["heart"], "heart", pd.DataFrame({"age": [50]}))


@pytest.mark.parametrize("key", list(DISEASES))
def test_template_round_trips_through_batch(key, models, metrics):
    t = template(key, examples=metrics[key]["examples"])
    out = batch_predict(models[key], key, t)
    assert out["risk_score"].notna().all()


def test_format_value():
    assert format_value("heart", "cp", 0) == "Asymptomatic"
    assert format_value("diabetes", "Insulin", 0) == "not measured"
    assert format_value("diabetes", "BMI", 27.0) == "27 kg/m²"
    assert format_value("diabetes", "Age", 40) == "40 years"
