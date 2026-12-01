"""Binary FAKE-positive metrics, with fixed REAL/FAKE confusion ordering."""

import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)


def classification_metrics(y: np.ndarray, predicted: np.ndarray,
                           score: np.ndarray) -> tuple[dict, np.ndarray]:
    """Return ordered historical test fields and a 2 x 2 integer confusion matrix.

    Inputs are one-dimensional labels/predictions (REAL=0, FAKE=1) and continuous
    FAKE probabilities or margins. Undefined precision/recall/F1 become zero;
    ROC AUC keeps scikit-learn's original behavior for degenerate labels.
    """
    confusion = confusion_matrix(y, predicted, labels=[0, 1])
    (tn, fp), (fn, tp) = confusion
    return {
        "test_accuracy": float(accuracy_score(y, predicted)),
        "precision": float(precision_score(y, predicted, zero_division=0)),
        "recall": float(recall_score(y, predicted, zero_division=0)),
        "f1": float(f1_score(y, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, score)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }, confusion


def scores(model, x: np.ndarray) -> np.ndarray:
    """Continuous FAKE score for ROC AUC (probability or signed margin)."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(x)[:, 1]
    return model.decision_function(x)
