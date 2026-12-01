import numpy as np
import pandas as pd

from mdps.config import DISEASES
from mdps.data import clean_features, load_dataset


def test_every_dataset_loads_with_binary_labels():
    for key, disease in DISEASES.items():
        X, y, _ = load_dataset(key)
        assert list(X.columns) == disease.feature_names
        assert set(y.unique()) == {0, 1}
        assert len(X) == len(y) > 100


def test_diabetes_impossible_zeros_become_missing():
    X, _, _ = load_dataset("diabetes")
    clean = clean_features(X, "diabetes")
    for col in ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]:
        assert (clean[col] == 0).sum() == 0
        assert clean[col].isna().sum() == (X[col] == 0).sum()
    # Zero pregnancies is a real value and must be kept.
    assert (clean["Pregnancies"] == 0).sum() > 0


def test_heart_label_is_flipped_so_1_means_disease():
    X, y, _ = load_dataset("heart")
    # Exercise-induced angina and blocked vessels are strong signs of disease.
    assert y[X["exang"] == 1].mean() > y[X["exang"] == 0].mean()
    assert y[X["ca"] >= 2].mean() > y[X["ca"] == 0].mean()
    assert y[X["thalach"] < 140].mean() > y[X["thalach"] >= 160].mean()


def test_heart_missing_codes_and_duplicates_handled():
    X, _, _ = load_dataset("heart")
    assert not X.duplicated().any()
    clean = clean_features(X, "heart")
    assert clean["ca"].max() <= 3
    assert (clean["thal"] == 0).sum() == 0


def test_parkinsons_groups_identify_32_people():
    X, y, groups = load_dataset("parkinsons")
    assert groups.nunique() == 32
    # Every recording of a person has the same diagnosis.
    assert (pd.Series(y.values).groupby(groups.values).nunique() == 1).all()


def test_clean_features_accepts_strings_and_does_not_modify_input():
    raw = pd.DataFrame([{f.name: str(f.default) for f in DISEASES["diabetes"].features}])
    out = clean_features(raw, "diabetes")
    assert out.dtypes.map(lambda d: np.issubdtype(d, np.floating)).all()
    assert isinstance(raw.iloc[0, 0], str)
