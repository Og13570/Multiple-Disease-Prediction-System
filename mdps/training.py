"""Train, compare, evaluate and save the three disease models.

Run from the project root::

    python -m mdps.training            # all diseases
    python -m mdps.training heart      # just one

How the numbers stay honest
---------------------------
The datasets are small (195-768 rows), so a single 80/20 split gives very
noisy scores - for Parkinson's the test set would hold only ~6 people. Instead
we use **nested cross-validation**:

* outer loop (5 folds): each fold is held out once as unseen data;
* inner loop: on the remaining 80%, every candidate model and hyper-parameter
  setting is compared with 5-fold CV and the best one is refitted;
* that model predicts the held-out fold.

Every patient therefore gets exactly one out-of-sample prediction, made by a
model that never saw them and whose settings were chosen without them. All
reported metrics come from those predictions. Finally, the same selection
procedure is run on the full dataset to produce the model the app uses.

For Parkinson's, each person contributes ~6 recordings, so all folds are split
by person - otherwise the model is graded on voices it has already heard.
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from collections import Counter
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from .config import DECISION_THRESHOLD, DISEASES, METRICS_PATH, MODELS_DIR, RANDOM_STATE, Disease
from .data import clean_features, load_dataset

CV_FOLDS = 5


def candidate_models(fast: bool = False) -> dict[str, tuple[object, dict]]:
    """Models to compare, each with a small hyper-parameter grid.

    No class re-weighting is applied, so predicted probabilities stay close
    to the real rates in each dataset (re-weighting raised sensitivity a
    little but inflated every risk score shown to the user).
    """
    if fast:  # used by the test-suite to keep it quick
        return {
            "Logistic Regression": (
                LogisticRegression(max_iter=5000),
                {"clf__C": [1.0]},
            ),
            "Random Forest": (
                RandomForestClassifier(n_estimators=50, random_state=RANDOM_STATE),
                {"clf__max_depth": [5]},
            ),
        }
    return {
        "Logistic Regression": (
            LogisticRegression(max_iter=5000),
            {"clf__C": [0.01, 0.1, 1.0, 10.0]},
        ),
        "Random Forest": (
            RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE),
            {"clf__max_depth": [None, 4, 8], "clf__min_samples_leaf": [1, 5]},
        ),
        "Gradient Boosting": (
            HistGradientBoostingClassifier(class_weight="balanced", random_state=RANDOM_STATE),
            {"clf__learning_rate": [0.03, 0.1], "clf__max_depth": [2, 3], "clf__max_iter": [100, 200]},
        ),
    }


def build_pipeline(disease: Disease, estimator) -> Pipeline:
    categorical = [f.name for f in disease.features if f.one_hot]
    numeric = [f.name for f in disease.features if not f.one_hot]
    transformers = [
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numeric)
    ]
    if categorical:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical,
            )
        )
    return Pipeline(
        [
            ("clean", FunctionTransformer(clean_features, kw_args={"disease": disease.key})),
            ("prep", ColumnTransformer(transformers)),
            ("clf", estimator),
        ]
    )


def make_cv(grouped: bool, seed: int = RANDOM_STATE):
    if grouped:
        return StratifiedGroupKFold(n_splits=CV_FOLDS, shuffle=True, random_state=seed)
    return StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=seed)


def select_model(disease: Disease, X, y, groups, fast: bool = False, seed: int = RANDOM_STATE):
    """Tune every candidate with CV; return (best fitted pipeline, comparison rows)."""
    cv = make_cv(groups is not None, seed)
    rows, best = [], None
    for name, (estimator, grid) in candidate_models(fast).items():
        search = GridSearchCV(build_pipeline(disease, estimator), grid, scoring="roc_auc", cv=cv, n_jobs=-1)
        search.fit(X, y, groups=groups)
        i = search.best_index_
        row = {
            "model": name,
            "cv_roc_auc": float(search.cv_results_["mean_test_score"][i]),
            "cv_roc_auc_std": float(search.cv_results_["std_test_score"][i]),
            "params": {k.removeprefix("clf__"): v for k, v in search.best_params_.items()},
        }
        rows.append(row)
        if best is None or row["cv_roc_auc"] > best[0]["cv_roc_auc"]:
            best = (row, search.best_estimator_)
    rows.sort(key=lambda r: r["cv_roc_auc"], reverse=True)
    return best[1], best[0], rows


def _example(disease: Disease, X: pd.DataFrame, y: pd.Series, proba: np.ndarray, label: int, target: float) -> dict:
    """A real patient with the given label whose out-of-sample score is closest to
    ``target`` (skipping rows with missing-value placeholders the form can't show)."""
    from .inference import validate

    valid = np.array([not validate(disease, r) for r in X.to_dict("records")])
    idx = np.flatnonzero((y.to_numpy() == label) & valid)
    i = idx[np.argmin(np.abs(proba[idx] - target))]
    return {k: float(v) for k, v in X.iloc[i].items()}


def evaluate(disease: Disease, X, y, groups, fast: bool = False, verbose: bool = True) -> dict:
    """Nested cross-validation: out-of-sample predictions for every row."""
    outer = make_cv(groups is not None, RANDOM_STATE + 1)
    proba = np.zeros(len(y))
    fold_auc, chosen, importances = [], Counter(), []
    for k, (tr, te) in enumerate(outer.split(X, y, groups), 1):
        g_tr = None if groups is None else groups.iloc[tr]
        model, best, _ = select_model(disease, X.iloc[tr], y.iloc[tr], g_tr, fast=fast)
        proba[te] = model.predict_proba(X.iloc[te])[:, 1]
        fold_auc.append(roc_auc_score(y.iloc[te], proba[te]))
        chosen[best["model"]] += 1
        perm = permutation_importance(
            model, X.iloc[te], y.iloc[te], scoring="roc_auc", n_repeats=10, random_state=RANDOM_STATE, n_jobs=-1
        )
        importances.append(perm.importances_mean)
        if verbose:
            print(f"  outer fold {k}: {best['model']:<20} ROC-AUC {fold_auc[-1]:.3f}")

    pred = (proba >= DECISION_THRESHOLD).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    fpr, tpr, _ = roc_curve(y, proba)
    imp = np.array(importances)
    majority = max(y.mean(), 1 - y.mean())
    return {
        "proba": proba,
        "metrics": {
            "roc_auc": float(roc_auc_score(y, proba)),
            "roc_auc_fold_mean": float(np.mean(fold_auc)),
            "roc_auc_fold_std": float(np.std(fold_auc)),
            "accuracy": float(accuracy_score(y, pred)),
            "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
            "precision": float(precision_score(y, pred, zero_division=0)),
            "sensitivity": float(recall_score(y, pred)),
            "specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
            "f1": float(f1_score(y, pred)),
            "brier": float(brier_score_loss(y, proba)),
            "majority_baseline_accuracy": float(majority),
            "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
            "roc_curve": {"fpr": [round(float(v), 4) for v in fpr], "tpr": [round(float(v), 4) for v in tpr]},
            "models_chosen_per_fold": dict(chosen),
        },
        "permutation_importance": sorted(
            (
                {"feature": f, "mean": float(m), "std": float(s)}
                for f, m, s in zip(X.columns, imp.mean(axis=0), imp.std(axis=0))
            ),
            key=lambda r: r["mean"],
            reverse=True,
        ),
    }


def train_disease(disease: Disease, fast: bool = False, verbose: bool = True) -> tuple[Pipeline, dict]:
    t0 = time.perf_counter()
    X, y, groups = load_dataset(disease)

    if verbose:
        print("  nested cross-validation (performance estimate)")
    ev = evaluate(disease, X, y, groups, fast=fast, verbose=verbose)

    if verbose:
        print("  model selection on the full dataset")
    model, best, candidates = select_model(disease, X, y, groups, fast=fast)
    if verbose:
        for row in candidates:
            print(f"    {row['model']:<20} CV ROC-AUC {row['cv_roc_auc']:.3f} ± {row['cv_roc_auc_std']:.3f}")

    clean = clean_features(X, disease)
    metrics = {
        "disease": disease.key,
        "model": best["model"],
        "params": best["params"],
        "candidates": candidates,
        "evaluation": ev["metrics"],
        "permutation_importance": ev["permutation_importance"],
        "data": {
            "rows": int(len(X)),
            "positives": int(y.sum()),
            "negatives": int(len(y) - y.sum()),
            "subjects": None if groups is None else int(groups.nunique()),
            "cv": (
                f"nested {CV_FOLDS}-fold cross-validation, split by person"
                if groups is not None
                else f"nested {CV_FOLDS}-fold stratified cross-validation"
            ),
            "missing_values": {c: int(n) for c, n in clean.isna().sum().items() if n},
        },
        # Used to warn about out-of-range inputs and as the reference
        # ("typical patient") point for explanations.
        "feature_stats": {
            c: {
                "min": float(col.min()),
                "max": float(col.max()),
                "median": float(col.median()),
                "mode": float(col.mode().iloc[0]),
            }
            for c, col in clean.items()
        },
        "examples": {
            "low": _example(disease, X, y, ev["proba"], 0, 0.05),
            "high": _example(disease, X, y, ev["proba"], 1, 0.95),
        },
        "threshold": DECISION_THRESHOLD,
        "sklearn_version": sklearn.__version__,
        "trained_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "training_seconds": round(time.perf_counter() - t0, 1),
    }
    return model, metrics


def save(disease: Disease, model: Pipeline, metrics: dict) -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"pipeline": model, "features": disease.feature_names, "sklearn_version": sklearn.__version__},
        disease.model_path,
        compress=3,
    )
    all_metrics = json.loads(METRICS_PATH.read_text()) if METRICS_PATH.exists() else {}
    all_metrics[disease.key] = metrics
    ordered = {k: all_metrics[k] for k in DISEASES if k in all_metrics}
    METRICS_PATH.write_text(json.dumps(ordered, indent=2) + "\n")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("diseases", nargs="*", metavar="disease", help=f"one of {', '.join(DISEASES)} (default: all)")
    parser.add_argument("--fast", action="store_true", help="tiny model grid (for quick checks)")
    args = parser.parse_args(argv)
    unknown = set(args.diseases) - set(DISEASES)
    if unknown:
        parser.error(f"unknown disease(s): {', '.join(sorted(unknown))}")

    warnings.filterwarnings("ignore", category=UserWarning)  # small-fold stratification notices
    for key in args.diseases or DISEASES:
        disease = DISEASES[key]
        print(f"\n{disease.name}")
        model, metrics = train_disease(disease, fast=args.fast)
        save(disease, model, metrics)
        e = metrics["evaluation"]
        print(
            f"  -> app model: {metrics['model']} | out-of-sample ROC-AUC {e['roc_auc']:.3f}, "
            f"accuracy {e['accuracy']:.3f}, sensitivity {e['sensitivity']:.3f}, "
            f"specificity {e['specificity']:.3f} ({metrics['training_seconds']}s)"
        )


if __name__ == "__main__":
    main()
