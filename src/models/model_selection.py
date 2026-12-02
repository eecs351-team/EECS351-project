"""Classifier comparison: fold-fitted preprocessing and the unchanged grid search."""

import json
import time
import warnings

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .classifiers import CLASSIFIER_NAMES, classifier_and_grid
from ..evaluation.metrics import classification_metrics, scores
from ..features.registry import GROUP_NAMES, feature_matrix

PCA_THRESHOLD = 200
PCA_COMPONENTS = 100


def make_search(name: str, n_features: int, seed: int) -> GridSearchCV:
    """Scaler (+ PCA for wide sets) + classifier, tuned by stratified 5-fold CV.

    Width > 200 always requests 100 components. Small training folds may fail;
    the original implementation does not clamp components to the sample count.
    """
    steps = [("scale", StandardScaler())]
    n_inputs = n_features
    if n_features > PCA_THRESHOLD:
        steps.append(("pca", PCA(n_components=PCA_COMPONENTS, random_state=seed)))
        n_inputs = PCA_COMPONENTS
    classifier, grid = classifier_and_grid(name, n_inputs, seed)
    steps.append(("clf", classifier))
    return GridSearchCV(Pipeline(steps), {f"clf__{k}": v for k, v in grid.items()},
                        scoring="accuracy", n_jobs=-1, refit=True,
                        cv=StratifiedKFold(5, shuffle=True, random_state=seed))


def make_joint_search(name: str, n_reduced: int, n_passthrough: int,
                      seed: int) -> GridSearchCV:
    """Two-block variant of make_search for [wide block | small block] matrices.

    The first ``n_reduced`` columns are standardized and reduced to 100 PCA
    components; the remaining ``n_passthrough`` columns are only standardized, so
    a small feature group is not drowned out by a wide one. Everything is fitted
    inside the training folds, with the same classifiers, grids, and CV as
    make_search (RBF gamma scales with the 100 + n_passthrough model inputs).
    """
    reduced = Pipeline([("scale", StandardScaler()),
                        ("pca", PCA(n_components=PCA_COMPONENTS, random_state=seed))])
    features = ColumnTransformer([
        ("reduced", reduced, list(range(n_reduced))),
        ("passthrough", StandardScaler(), list(range(n_reduced, n_reduced + n_passthrough)))])
    classifier, grid = classifier_and_grid(name, PCA_COMPONENTS + n_passthrough, seed)
    return GridSearchCV(Pipeline([("features", features), ("clf", classifier)]),
                        {f"clf__{k}": v for k, v in grid.items()},
                        scoring="accuracy", n_jobs=-1, refit=True,
                        cv=StratifiedKFold(5, shuffle=True, random_state=seed))


def evaluate(train: dict, test: dict, feature_set: str, name: str, seed: int) -> tuple[dict, np.ndarray]:
    """Select on training folds; return ordered metrics and held-out confusion counts."""
    x_train, x_test = feature_matrix(train, feature_set), feature_matrix(test, feature_set)
    y_train, y_test = train["labels"], test["labels"]
    search = make_search(name, x_train.shape[1], seed)
    start = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        search.fit(x_train, y_train)
    search_seconds = time.perf_counter() - start
    model = search.best_estimator_
    predicted = model.predict(x_test)
    metric_fields, confusion = classification_metrics(y_test, predicted, scores(model, x_test))
    params = {key.removeprefix("clf__"): (value.item() if hasattr(value, "item") else value)
              for key, value in search.best_params_.items()}
    row = {
        "feature_set": GROUP_NAMES[feature_set], "set_key": feature_set,
        "classifier": CLASSIFIER_NAMES[name], "clf_key": name,
        "n_features": x_train.shape[1], "n_inputs": model[-1].n_features_in_,
        "best_params": json.dumps(params),
        "cv_accuracy": float(search.best_score_),
        "train_accuracy": float(accuracy_score(y_train, model.predict(x_train))),
        **metric_fields,
        "search_seconds": round(search_seconds, 2),
        "refit_seconds": round(float(search.refit_time_), 3),
    }
    return row, confusion
