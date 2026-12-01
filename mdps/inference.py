"""Loading models, validating inputs, predicting and explaining predictions."""

from __future__ import annotations

import json
import math
import warnings
from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.pipeline import Pipeline

from .config import DECISION_THRESHOLD, DISEASES, METRICS_PATH, Disease, risk_band


def _get(disease: Disease | str) -> Disease:
    return DISEASES[disease] if isinstance(disease, str) else disease


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_metrics() -> dict:
    if not METRICS_PATH.exists():
        return {}
    return json.loads(METRICS_PATH.read_text())


def load_model(disease: Disease | str, retrain_if_needed: bool = True) -> Pipeline:
    """Load the saved pipeline.

    Pickled scikit-learn models only load reliably with the version that saved
    them. If the file is missing, unreadable or was saved by a different
    scikit-learn version, the model is retrained from the bundled CSV (about
    half a minute) and saved again.
    """
    disease = _get(disease)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", InconsistentVersionWarning)
            bundle = joblib.load(disease.model_path)
        if bundle.get("sklearn_version") != sklearn.__version__:
            raise InconsistentVersionWarning(
                estimator_name="Pipeline",
                current_sklearn_version=sklearn.__version__,
                original_sklearn_version=bundle.get("sklearn_version"),
            )
        if bundle.get("features") != disease.feature_names:
            raise ValueError("saved model was trained on different features")
        return bundle["pipeline"]
    except Exception:
        if not retrain_if_needed:
            raise
        from .training import save, train_disease  # local import: training is heavy

        model, metrics = train_disease(disease, verbose=False)
        save(disease, model, metrics)
        return model


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
def validate(disease: Disease | str, values: dict) -> list[str]:
    """Return a list of human-readable problems with ``values`` (empty = OK)."""
    disease = _get(disease)
    errors = []
    for f in disease.features:
        v = values.get(f.name)
        try:
            v = float(v)
        except (TypeError, ValueError):
            errors.append(f"{f.label}: a number is required.")
            continue
        if math.isnan(v) or math.isinf(v):
            errors.append(f"{f.label}: a number is required.")
        elif f.zero_is_missing and v == 0:
            continue  # 0 = "not measured"; the model imputes it
        elif f.is_choice:
            if v not in f.options:
                allowed = ", ".join(f"{k} = {lbl}" for k, lbl in f.options.items())
                errors.append(f"{f.label}: must be one of {allowed}.")
        elif not (f.min <= v <= f.max):
            errors.append(f"{f.label}: must be between {f.min:g} and {f.max:g}.")
    return errors


def range_warnings(disease: Disease | str, values: dict, stats: dict) -> list[str]:
    """Inputs outside what the model saw during training (predictions there are less reliable)."""
    disease = _get(disease)
    out = []
    for f in disease.features:
        s = stats.get(f.name)
        v = values.get(f.name)
        if s is None or v is None or f.is_choice:
            continue
        if f.zero_is_missing and v == 0:
            continue  # "not measured" - imputed, not extrapolated
        if v < s["min"] or v > s["max"]:
            out.append(
                f"{f.label} = {v:g} is outside the range in the training data "
                f"({s['min']:g}–{s['max']:g}{' ' + f.unit if f.unit else ''})."
            )
    return out


def to_frame(disease: Disease | str, values: dict | list[dict]) -> pd.DataFrame:
    disease = _get(disease)
    rows = [values] if isinstance(values, dict) else values
    return pd.DataFrame([{n: float(r[n]) for n in disease.feature_names} for r in rows])


# ---------------------------------------------------------------------------
# Prediction & explanation
# ---------------------------------------------------------------------------
@dataclass
class Prediction:
    probability: float
    positive: bool
    band: str
    colour: str


def predict(model: Pipeline, disease: Disease | str, values: dict) -> Prediction:
    p = float(model.predict_proba(to_frame(disease, values))[0, 1])
    band, colour = risk_band(p)
    return Prediction(probability=p, positive=p >= DECISION_THRESHOLD, band=band, colour=colour)


def reference_values(disease: Disease | str, stats: dict) -> dict:
    """A 'typical patient': training median for numbers, most common category for choices."""
    disease = _get(disease)
    ref = {}
    for f in disease.features:
        s = stats.get(f.name)
        if s is None:
            ref[f.name] = f.default
        else:
            ref[f.name] = s["mode"] if f.is_choice else s["median"]
    return ref


def explain(model: Pipeline, disease: Disease | str, values: dict, stats: dict) -> pd.DataFrame:
    """How much each input moves the risk score.

    For each feature we swap the patient's value for the typical value (see
    :func:`reference_values`), keep everything else the same, and measure how
    the predicted probability changes. A positive ``contribution`` means this
    patient's value *raises* their risk compared with a typical value. This is
    model-agnostic, so it works for every model type the trainer may pick.
    """
    disease = _get(disease)
    ref = reference_values(disease, stats)
    base = to_frame(disease, values)
    variants = pd.concat([base] * len(disease.features), ignore_index=True)
    for i, f in enumerate(disease.features):
        variants.loc[i, f.name] = ref[f.name]
    p_actual = float(model.predict_proba(base)[0, 1])
    p_swapped = model.predict_proba(variants)[:, 1]
    df = pd.DataFrame(
        {
            "feature": disease.feature_names,
            "label": [f.label for f in disease.features],
            "value": [values[f.name] for f in disease.features],
            "reference": [ref[f.name] for f in disease.features],
            "contribution": p_actual - p_swapped,
        }
    )
    return df.reindex(df["contribution"].abs().sort_values(ascending=False).index).reset_index(drop=True)


def format_value(disease: Disease | str, feature: str, value) -> str:
    f = _get(disease).feature(feature)
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "—"
    if f.is_choice:
        return f.options.get(int(value), str(value))
    if f.zero_is_missing and value == 0:
        return "not measured"
    text = f.fmt % value
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return f"{text} {f.unit}".strip()


# ---------------------------------------------------------------------------
# Batch
# ---------------------------------------------------------------------------
def batch_predict(model: Pipeline, disease: Disease | str, df: pd.DataFrame) -> pd.DataFrame:
    """Predict for every row of an uploaded table.

    Raises ``ValueError`` if required columns are missing. Rows with invalid
    values are kept and explained in the ``problems`` column instead of being
    predicted.
    """
    disease = _get(disease)
    missing = [c for c in disease.feature_names if c not in df.columns]
    if missing:
        raise ValueError("Missing column(s): " + ", ".join(missing))

    values = df[disease.feature_names].apply(pd.to_numeric, errors="coerce")
    problems = [
        "; ".join(validate(disease, row)) for row in values.to_dict("records")
    ]
    ok = np.array([p == "" for p in problems])

    out = df.copy()
    proba = np.full(len(df), np.nan)
    if ok.any():
        proba[ok] = model.predict_proba(values[ok].astype(float))[:, 1]
    out["risk_score"] = np.round(proba, 4)
    out["risk_level"] = [risk_band(p)[0] if not np.isnan(p) else "" for p in proba]
    out["prediction"] = [
        "" if np.isnan(p) else (disease.positive_label if p >= DECISION_THRESHOLD else disease.negative_label)
        for p in proba
    ]
    out["problems"] = problems
    return out


def template(disease: Disease | str, stats: dict | None = None, examples: dict | None = None) -> pd.DataFrame:
    """A CSV template: the required columns plus example rows."""
    disease = _get(disease)
    rows = []
    for ex in (examples or {}).values():
        rows.append({n: ex.get(n) for n in disease.feature_names})
    if not rows:
        rows = [{f.name: f.default for f in disease.features}]
    return pd.DataFrame(rows, columns=disease.feature_names)
