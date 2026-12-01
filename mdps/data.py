"""Loading and cleaning the three datasets."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import DISEASES, Disease


def _get(disease: Disease | str) -> Disease:
    return DISEASES[disease] if isinstance(disease, str) else disease


def clean_features(X: pd.DataFrame, disease: Disease | str) -> pd.DataFrame:
    """Dataset-specific cleaning. Runs as the first step of every model
    pipeline, so it is applied identically during training and prediction.

    * Diabetes: a 0 for glucose, blood pressure, skin thickness, insulin or BMI
      is physiologically impossible - it means "not measured". Those become NaN
      and are imputed inside the model pipeline.
    * Heart: ``ca == 4`` and ``thal == 0`` are placeholders for missing values
      in the Kaggle version of the data.
    """
    disease = _get(disease)
    X = X[disease.feature_names].apply(pd.to_numeric, errors="coerce").astype(float)
    for f in disease.features:
        if f.zero_is_missing:
            X.loc[X[f.name] == 0, f.name] = np.nan
    if disease.key == "heart":
        X.loc[X["ca"] > 3, "ca"] = np.nan
        X.loc[X["thal"] == 0, "thal"] = np.nan
    return X


def load_raw(disease: Disease | str) -> pd.DataFrame:
    disease = _get(disease)
    # heart.csv starts with a UTF-8 byte-order mark; utf-8-sig strips it.
    return pd.read_csv(disease.csv_path, encoding="utf-8-sig")


def load_dataset(disease: Disease | str) -> tuple[pd.DataFrame, pd.Series, pd.Series | None]:
    """Return ``(X, y, groups)`` ready for training.

    ``X`` holds the raw feature values; cleaning happens inside the model.

    ``y`` is always 1 = has the disease. ``groups`` identifies the patient for
    datasets with several rows per person (Parkinson's), otherwise ``None``.
    """
    disease = _get(disease)
    df = load_raw(disease)

    if disease.key == "heart":
        # Exact duplicate rows would leak between train and test splits.
        df = df.drop_duplicates().reset_index(drop=True)

    X = df[disease.feature_names].apply(pd.to_numeric, errors="coerce").astype(float)
    y = df[disease.target].astype(int)

    if disease.key == "heart":
        # In the Kaggle heart.csv, target == 1 means NO heart disease (it is
        # inverted relative to the UCI source). Flip it so 1 = disease.
        y = 1 - y

    groups = None
    if disease.key == "parkinsons":
        # Names look like "phon_R01_S01_1": subject S01, recording 1. Each of
        # the 32 subjects has ~6 recordings, so splits must be by subject.
        groups = df["name"].str.extract(r"_(S\d+)_", expand=False)
        if groups.isna().any():  # pragma: no cover - defensive
            raise ValueError("Could not parse subject id from Parkinson's 'name' column")

    y.name = "label"
    return X, y, groups
