"""Frozen estimator configurations and shared evaluation behavior."""

import json
from pathlib import Path
import unittest

import numpy as np

from src.evaluation.metrics import classification_metrics, scores
from src.models.classifiers import CLASSIFIER_NAMES
from src.models.logistic import C_GRID, build_logistic_pipeline
from src.models.model_selection import make_search

CONTRACT = json.loads((Path(__file__).parent / "regression/fixtures/contracts.json").read_text(encoding="utf-8"))


def plain(value):
    if isinstance(value, dict):
        return {k: plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [plain(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


class ModelContractTests(unittest.TestCase):
    def test_six_estimators_grids_cv_and_pca_boundaries_match_baseline(self):
        self.assertEqual(list(CLASSIFIER_NAMES), list(CONTRACT["searches"]))
        for name in CLASSIFIER_NAMES:
            for width in (11, 200, 201, 1194):
                with self.subTest(classifier=name, width=width):
                    search = make_search(name, width, 42)
                    actual = {
                        "steps": [[key, type(est).__name__, {k: repr(v) for k, v in est.get_params(deep=False).items()}]
                                  for key, est in search.estimator.steps],
                        "grid": plain(search.param_grid), "n_jobs": search.n_jobs,
                        "scoring": search.scoring, "refit": search.refit,
                        "cv": {"n_splits": search.cv.n_splits, "shuffle": search.cv.shuffle,
                               "random_state": search.cv.random_state}}
                    self.assertEqual(actual, CONTRACT["searches"][name][str(width)])

    def test_logistic_cv_keeps_original_fit_scope_and_configuration(self):
        model = build_logistic_pipeline(42)
        self.assertEqual(list(model.named_steps), ["standardscaler", "logisticregressioncv"])
        classifier = model[-1]
        self.assertEqual(classifier.cv, 5)
        self.assertEqual(classifier.scoring, "accuracy")
        self.assertEqual(classifier.max_iter, 5000)
        self.assertEqual(classifier.random_state, 42)
        np.testing.assert_array_equal(classifier.Cs, C_GRID)

    def test_small_sample_pca_retains_original_error_instead_of_clamping(self):
        model = make_search("nb", 201, 42).estimator
        with self.assertRaisesRegex(ValueError, "n_components"):
            model.fit(np.random.default_rng(0).random((20, 201)), np.tile([0, 1], 10))

    def test_metrics_positive_class_confusion_counts_and_field_order(self):
        fields, confusion = classification_metrics(np.array([0, 1, 0, 1]),
                                                   np.array([0, 0, 1, 1]),
                                                   np.array([.1, .35, .4, .8]))
        self.assertEqual(fields, {"test_accuracy": .5, "precision": .5, "recall": .5,
                                  "f1": .5, "roc_auc": .75, "tn": 1, "fp": 1, "fn": 1, "tp": 1})
        self.assertEqual(list(fields), ["test_accuracy", "precision", "recall", "f1", "roc_auc", "tn", "fp", "fn", "tp"])
        np.testing.assert_array_equal(confusion, [[1, 1], [1, 1]])
        fields, _ = classification_metrics(np.array([0, 1]), np.array([0, 0]), np.array([.2, .8]))
        self.assertEqual((fields["precision"], fields["recall"], fields["f1"]), (0, 0, 0))

    def test_probability_and_margin_score_selection(self):
        class ProbabilityModel:
            def predict_proba(self, x):
                return np.array([[.8, .2], [.3, .7]])
            def decision_function(self, x):
                raise AssertionError("Probability must take precedence")
        class MarginModel:
            def decision_function(self, x):
                return np.array([-2., 3.])
        np.testing.assert_array_equal(scores(ProbabilityModel(), np.zeros((2, 1))), [.2, .7])
        np.testing.assert_array_equal(scores(MarginModel(), np.zeros((2, 1))), [-2., 3.])


if __name__ == "__main__":
    unittest.main()
