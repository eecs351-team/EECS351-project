"""Block-aware RBF fusion and out-of-fold stacking utilities."""

from dataclasses import dataclass
import json
import time

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.model_selection import (RepeatedStratifiedKFold, StratifiedKFold,
                                     cross_val_predict, cross_validate)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from ..evaluation.metrics import classification_metrics, scores


class BlockWeight(BaseEstimator, TransformerMixin):
    """Multiply a feature block by one scalar without changing its columns."""

    def __init__(self, weight: float = 1.0):
        self.weight = weight

    def fit(self, X, y=None):
        X = np.asarray(X)
        if X.ndim != 2:
            raise ValueError("BlockWeight expects a 2D matrix.")
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        return np.asarray(X, dtype=np.float64) * float(self.weight)

    def __sklearn_is_fitted__(self):
        return hasattr(self, "n_features_in_")


def make_block_pipeline(n_wide: int, n_residual: int, n_components: int,
                        whiten: bool, residual_weight: float, seed: int,
                        C: float = 10.0, gamma: float | str = "scale") -> Pipeline:
    """Build standardized spectral-PCA and residual-passthrough branches."""
    if n_wide < 1 or n_residual < 1:
        raise ValueError("Both fusion blocks must contain at least one column.")
    components = min(int(n_components), n_wide)
    wide = Pipeline([
        ("scale", StandardScaler()),
        ("pca", PCA(n_components=components, whiten=whiten, random_state=seed)),
        ("weight", BlockWeight(1.0)),
    ])
    residual = Pipeline([
        ("scale", StandardScaler()),
        ("weight", BlockWeight(residual_weight)),
    ])
    return Pipeline([
        ("features", ColumnTransformer([
            ("wide", wide, list(range(n_wide))),
            ("residual", residual, list(range(n_wide, n_wide + n_residual))),
        ])),
        ("clf", SVC(C=C, gamma=gamma)),
    ])


def repeated_cv(seed: int, repeats: int = 2):
    return RepeatedStratifiedKFold(n_splits=5, n_repeats=repeats, random_state=seed)


@dataclass
class SearchResult:
    estimator: Pipeline
    cv_accuracy: float
    cv_std: float
    best_params: dict
    seconds: float


def search_rbf_fusion(X: np.ndarray, y: np.ndarray, n_wide: int, n_residual: int,
                      seed: int = 42, components: int = 100, whiten: bool = False,
                      repeats: int = 2, C_values=(10.0, 30.0, 100.0, 300.0),
                      gamma_scales=(0.03, 0.05, 0.1, 0.2, 0.5), n_jobs: int = -1) -> SearchResult:
    """Tune C and gamma for the block-aware RBF fusion model."""
    from sklearn.model_selection import GridSearchCV

    counts = np.bincount(np.asarray(y, dtype=int))
    min_class = int(np.min(counts[counts > 0]))
    components = min(int(components), max(1, int(min_class * 0.8) - 1))
    n_inputs = min(components, n_wide) + n_residual
    base = make_block_pipeline(n_wide, n_residual, components, whiten, 1.0, seed)
    grid = {
        "clf__C": list(C_values),
        "clf__gamma": [float(scale) / n_inputs for scale in gamma_scales],
        "features__residual__weight__weight": [0.75, 1.0, 1.5],
    }
    search = GridSearchCV(base, grid, scoring="accuracy", n_jobs=n_jobs, refit=True,
                          cv=repeated_cv(seed, repeats), error_score="raise")
    start = time.perf_counter()
    search.fit(X, y)
    row = search.cv_results_
    best_index = int(search.best_index_)
    params = {
        key.removeprefix("clf__").removeprefix("features__residual__weight__"): (
            value.item() if hasattr(value, "item") else value)
        for key, value in search.best_params_.items()
    }
    return SearchResult(search.best_estimator_, float(search.best_score_),
                        float(row["std_test_score"][best_index]),
                        params, time.perf_counter() - start)


def evaluate_pipeline(estimator, X_train: np.ndarray, y_train: np.ndarray,
                      X_test: np.ndarray, y_test: np.ndarray) -> tuple[dict, np.ndarray]:
    """Fit one final pipeline and return FAKE-positive test metrics."""
    estimator.fit(X_train, y_train)
    predicted = estimator.predict(X_test)
    metric_fields, confusion = classification_metrics(
        y_test, predicted, scores(estimator, X_test))
    return metric_fields, confusion


def cross_validated_scores(estimator, X: np.ndarray, y: np.ndarray,
                           seed: int = 42) -> np.ndarray:
    """Out-of-fold continuous FAKE scores using shared stratified folds."""
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    return cross_val_predict(estimator, X, y, cv=folds, method="decision_function")


def cross_validated_metrics(estimator, X: np.ndarray, y: np.ndarray,
                            seed: int = 42, repeats: int = 2) -> dict:
    """Return mean and spread for accuracy, F1, and ROC AUC."""
    result = cross_validate(estimator, X, y, cv=repeated_cv(seed, repeats),
                            scoring=("accuracy", "f1", "roc_auc"), n_jobs=-1,
                            error_score="raise")
    return {
        "cv_accuracy": float(np.mean(result["test_accuracy"])),
        "cv_accuracy_std": float(np.std(result["test_accuracy"])),
        "cv_f1": float(np.mean(result["test_f1"])),
        "cv_roc_auc": float(np.mean(result["test_roc_auc"])),
        "cv_seconds": float(np.sum(result["fit_time"]) + np.sum(result["score_time"])),
    }


def params_json(params: dict) -> str:
    return json.dumps(params, sort_keys=True)
