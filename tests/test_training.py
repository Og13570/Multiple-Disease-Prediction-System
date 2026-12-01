import numpy as np

from mdps.config import DISEASES
from mdps.data import load_dataset
from mdps.training import make_cv, train_disease


def test_parkinsons_folds_never_share_a_person():
    X, y, groups = load_dataset("parkinsons")
    for train, test in make_cv(grouped=True).split(X, y, groups):
        assert not set(groups.iloc[train]) & set(groups.iloc[test])


def test_fast_training_produces_a_working_model_and_complete_metrics():
    disease = DISEASES["heart"]
    model, metrics = train_disease(disease, fast=True, verbose=False)
    X, y, _ = load_dataset(disease)
    proba = model.predict_proba(X)[:, 1]
    assert np.all((proba >= 0) & (proba <= 1))
    e = metrics["evaluation"]
    for k in ["roc_auc", "accuracy", "sensitivity", "specificity", "confusion_matrix", "roc_curve"]:
        assert k in e
    assert sum(map(sum, e["confusion_matrix"])) == len(y)
    assert set(metrics["feature_stats"]) == set(disease.feature_names)
    assert {"low", "high"} <= set(metrics["examples"])
    assert e["roc_auc"] > 0.8
