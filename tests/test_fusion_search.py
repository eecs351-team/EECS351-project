"""Block-aware fusion and out-of-fold score contracts."""

import unittest

import numpy as np

from src.models.fusion_search import (BlockWeight, cross_validated_scores,
                                      make_block_pipeline, search_rbf_fusion)


class FusionSearchTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(19)
        labels = np.repeat([0, 1], 40)
        wide = rng.normal(size=(80, 18))
        residual = rng.normal(size=(80, 6))
        wide[:, 0] += labels * 1.4
        residual[:, 0] += labels * 1.0
        self.x = np.hstack([wide, residual])
        self.y = labels

    def test_block_weight_scales_only_requested_values(self):
        values = np.array([[1.0, -2.0], [3.0, 4.0]])
        transformed = BlockWeight(1.5).fit_transform(values)
        np.testing.assert_allclose(transformed, values * 1.5)

    def test_block_pipeline_accepts_two_feature_blocks(self):
        model = make_block_pipeline(18, 6, n_components=8, whiten=False,
                                    residual_weight=1.0, seed=42, C=10.0,
                                    gamma=1 / 14)
        model.fit(self.x, self.y)
        self.assertEqual(model.predict(self.x).shape, (80,))

    def test_search_returns_refitted_pipeline_and_parameters(self):
        result = search_rbf_fusion(
            self.x, self.y, 18, 6, seed=42, components=8, repeats=1,
            C_values=(1.0, 10.0), gamma_scales=(0.1,), n_jobs=1)
        self.assertEqual(result.estimator.predict(self.x).shape, (80,))
        self.assertIn("C", result.best_params)
        self.assertIn("gamma", result.best_params)
        self.assertIn("weight", result.best_params)
        self.assertGreater(result.cv_accuracy, 0.5)

    def test_cross_validated_scores_are_deterministic(self):
        model = make_block_pipeline(18, 6, 8, False, 1.0, 42, C=10.0,
                                    gamma=1 / 14)
        first = cross_validated_scores(model, self.x, self.y, seed=42)
        second = cross_validated_scores(model, self.x, self.y, seed=42)
        np.testing.assert_array_equal(first, second)


if __name__ == "__main__":
    unittest.main()
