"""Feature comparison's original scaler + LogisticRegressionCV procedure.

Scaling is fitted before LogisticRegressionCV's internal folds, exactly as in the
original experiment. This intentionally differs from the classifier search.
"""

import warnings

import numpy as np
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from ..evaluation.metrics import classification_metrics
from ..features.registry import GROUP_NAMES, GROUP_STAGES, feature_matrix

C_GRID = np.logspace(-4, 2, 7)


def build_logistic_pipeline(seed: int) -> Pipeline:
    """Construct the unchanged five-fold regularization search and preprocessing."""
    return make_pipeline(StandardScaler(), LogisticRegressionCV(
        Cs=C_GRID, cv=5, scoring="accuracy", max_iter=5000, random_state=seed))


def evaluate(train: dict, test: dict, group: str, seed: int) -> tuple[dict, np.ndarray, Pipeline]:
    """Fit one group's model on training data; return (metrics row, confusion, model)."""
    x_train, x_test = feature_matrix(train, group), feature_matrix(test, group)
    model = build_logistic_pipeline(seed)
    with warnings.catch_warnings():
        # Newer scikit-learn versions announce default/attribute changes here.
        warnings.simplefilter("ignore", FutureWarning)
        model.fit(x_train, train["labels"])
    classifier = model[-1]
    folds = classifier.scores_
    folds = np.asarray(folds[1] if isinstance(folds, dict) else folds).reshape(5, -1)
    predicted = model.predict(x_test)
    score = model.predict_proba(x_test)[:, 1]
    y = test["labels"]
    metric_fields, confusion = classification_metrics(y, predicted, score)
    row = {
        "feature_group": GROUP_NAMES[group], "key": group, "stage": GROUP_STAGES[group],
        "n_features": x_train.shape[1],
        "C": float(classifier.C_[0]),
        "cv_accuracy": float(folds.mean(axis=0).max()),
        "train_accuracy": float(accuracy_score(train["labels"], model.predict(x_train))),
        **metric_fields,
    }
    return row, confusion, model
