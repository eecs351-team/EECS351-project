"""Six original classifier definitions and their fixed hyperparameter grids."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC, LinearSVC
from sklearn.tree import DecisionTreeClassifier

CLASSIFIER_NAMES = {
    "lr": "Logistic Regression",
    "svm_linear": "Linear SVM",
    "svm_rbf": "RBF SVM",
    "knn": "K-Nearest Neighbors",
    "nb": "Gaussian Naive Bayes",
    "tree": "Decision Tree",
}


def classifier_and_grid(name: str, n_inputs: int, seed: int):
    """Return an unfitted classifier and its hyperparameter grid."""
    if name == "lr":
        return (LogisticRegression(max_iter=5000),
                {"C": np.logspace(-4, 3, 8)})
    if name == "svm_linear":
        return (LinearSVC(max_iter=20000, random_state=seed),
                {"C": np.logspace(-4, 0, 5)})
    if name == "svm_rbf":
        # gamma relative to 1/n_inputs, the "scale" default for standardized data.
        return (SVC(kernel="rbf"),
                {"C": [0.1, 1.0, 10.0, 100.0],
                 "gamma": [g / n_inputs for g in (0.01, 0.1, 1.0, 10.0)]})
    if name == "knn":
        return (KNeighborsClassifier(),
                {"n_neighbors": [5, 15, 45, 135]})
    if name == "nb":
        return GaussianNB(), {"var_smoothing": [1e-9]}
    if name == "tree":
        return (DecisionTreeClassifier(random_state=seed),
                {"max_depth": [3, 5, 8, 12, None], "min_samples_leaf": [1, 20, 50, 100, 200]})
    raise ValueError(f"Unknown classifier {name!r}")
