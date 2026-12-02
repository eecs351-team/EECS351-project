"""Noise-residual feature checks on synthetic signals, plus a small end-to-end run."""

import csv
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.ndimage import uniform_filter1d

from src.data.face_parquet import decode_face
from src.features.noise import (ACF_LAGS, NOISE_COLUMNS, NOISE_GROUPS, acf_map, color_noise,
                       extract_noise, finest_diagonal, gray_from_rgb, mad_sigma,
                       noise_level_function, residual_acf)
from src.evaluation.statistics import mcnemar_exact, wilson_interval
from src.experiments.noise_residual import attach_spectral, run
from src.models.model_selection import PCA_COMPONENTS, make_joint_search


def noisy(level: float, seed: int = 0, base: float = 0.5) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.clip(base + level * rng.standard_normal((256, 256)), 0, 1)


def write_color_shard(path: Path, per_class: int, seed: int) -> None:
    """REAL: smooth color gradient plus independent pixel noise. FAKE: noise-free."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[:256, :256]
    rows = []
    for index in range(2 * per_class):
        label = index % 2
        base = np.stack([60 + 0.5 * x, 80 + 0.4 * y, 100 + 0.2 * (x + y)], axis=-1)
        if not label:
            base = base + 6 * rng.standard_normal(base.shape)
        buffer = BytesIO()
        Image.fromarray(np.clip(base, 0, 255).astype(np.uint8)).save(buffer, "JPEG", quality=95)
        rows.append({"image": {"bytes": buffer.getvalue(), "path": None}, "label": label})
    pq.write_table(pa.Table.from_pylist(rows), path)


class NoiseFeatureTests(unittest.TestCase):
    def test_gray_matches_pillow(self):
        rgb = np.random.default_rng(1).integers(0, 256, (64, 64, 3), dtype=np.uint8)
        expected = np.asarray(Image.fromarray(rgb).convert("L"), dtype=np.float64) / 255
        np.testing.assert_array_equal(gray_from_rgb(rgb / 255.0), expected)

    def test_decode_color_matches_grayscale_path(self):
        buffer = BytesIO()
        rgb = np.random.default_rng(2).integers(0, 256, (256, 256, 3), dtype=np.uint8)
        Image.fromarray(rgb).save(buffer, "JPEG", quality=90)
        gray, _ = decode_face(buffer.getvalue())
        color, _ = decode_face(buffer.getvalue(), color=True)
        self.assertEqual(color.shape, (256, 256, 3))
        np.testing.assert_array_equal(gray_from_rgb(color), gray)

    def test_wavelet_mad_recovers_white_noise_sigma(self):
        for sigma in (0.01, 0.03):
            estimate = mad_sigma(finest_diagonal(noisy(sigma)))
            self.assertAlmostEqual(estimate / sigma, 1.0, delta=0.05)

    def test_autocorrelation_white_vs_correlated(self):
        white = residual_acf(noisy(0.03))
        far = [ACF_LAGS.index(lag) for lag in ((0, 2), (2, 0), (2, 2))]
        self.assertTrue(np.all(np.abs(white[far]) < 0.05))
        # Horizontally smoothed noise is correlated along rows, not columns.
        noise = uniform_filter1d(np.random.default_rng(3).standard_normal((256, 256)), 3, axis=1)
        acf = residual_acf(np.clip(0.5 + 0.03 * noise, 0, 1))
        self.assertGreater(acf[ACF_LAGS.index((0, 1))], acf[ACF_LAGS.index((1, 0))] + 0.2)
        full = acf_map(acf)
        self.assertEqual(full[2, 2], 1.0)
        np.testing.assert_allclose(full, full[::-1, ::-1])

    def test_noise_level_function_tracks_signal_dependent_noise(self):
        rng = np.random.default_rng(4)
        ramp = np.tile(np.linspace(0.05, 0.95, 256), (256, 1))
        shot = np.clip(ramp + 0.04 * np.sqrt(ramp) * rng.standard_normal(ramp.shape), 0, 1)
        curve = noise_level_function(shot)
        self.assertTrue(np.all(np.diff(curve) > 0))
        flat = noise_level_function(np.clip(ramp + 0.02 * rng.standard_normal(ramp.shape), 0, 1))
        self.assertLess(np.ptp(flat), 0.1)

    def test_color_noise_identical_channels(self):
        gray = noisy(0.02)
        values = color_noise(np.stack([gray] * 3, axis=-1), gray)
        np.testing.assert_allclose(values[:3], 1.0)

    def test_shapes_and_constant_image(self):
        rng = np.random.default_rng(5)
        for rgb in (rng.integers(0, 256, (256, 256, 3)) / 255.0, np.full((256, 256, 3), 0.5)):
            features = extract_noise(rgb)
            self.assertEqual(tuple(features), NOISE_GROUPS)
            for group, values in features.items():
                self.assertEqual(values.shape, (len(NOISE_COLUMNS[group]),))
                self.assertTrue(np.all(np.isfinite(values)), group)


class PairedStatisticsTests(unittest.TestCase):
    def test_wilson_interval_known_value(self):
        low, high = wilson_interval(50, 100)
        self.assertAlmostEqual(low, 0.4038, places=4)
        self.assertAlmostEqual(high, 0.5962, places=4)
        low, high = wilson_interval(0, 20)
        self.assertEqual(low, 0.0)
        self.assertGreater(high, 0.0)

    def test_mcnemar_counts_only_discordant_images(self):
        first = np.array([True] * 10 + [True] * 50 + [False] * 40)
        second = np.array([False] * 10 + [True] * 50 + [False] * 40)
        result = mcnemar_exact(first, second)
        self.assertEqual((result["first_only_correct"], result["second_only_correct"]), (10, 0))
        self.assertAlmostEqual(result["p_value"], 2 * 0.5 ** 10)
        self.assertEqual(mcnemar_exact(first, first)["p_value"], 1.0)

    def test_joint_search_reduces_only_the_wide_block(self):
        rng = np.random.default_rng(6)
        labels = np.repeat([0, 1], 80)
        x = rng.standard_normal((labels.size, 215))
        x[:, -2:] += 4.0 * labels[:, None]  # the signal lives in the small block
        search = make_joint_search("lr", 210, 5, seed=0)
        search.fit(x, labels)
        self.assertEqual(search.best_estimator_[-1].n_features_in_, PCA_COMPONENTS + 5)
        self.assertGreater(search.best_score_, 0.9)


class NoiseResidualRunTests(unittest.TestCase):
    def test_end_to_end_separates_noisy_from_clean(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_color_shard(root / "train.parquet", 15, 0)
            write_color_shard(root / "test.parquet", 6, 1)
            result = run(root / "train.parquet", root / "test.parquet", root / "out",
                         train_per_class=15, test_per_class=6, seed=0, spectral_dir=None,
                         classifiers=("lr",))
            with (root / "out" / "metrics.csv").open() as stream:
                rows = {row["set_key"]: row for row in csv.DictReader(stream)}
            self.assertNotIn("spectral", rows)
            self.assertEqual(float(rows["noise_level"]["test_accuracy"]), 1.0)
            for name in ("noise_examples", "noise_level", "noise_acf", "noise_effects",
                         "noise_classification"):
                self.assertTrue((root / "out" / "figures" / f"{name}.png").is_file())
            self.assertEqual(result["metadata"]["counts"]["train"]["REAL"]["processed"], 15)

            # Task 2 features for different images must be rejected, not silently joined.
            path = root / "spectral.npz"
            np.savez(path, records=np.array(["other"] * 30))
            with np.load(root / "out" / "features" / "train_noise_features.npz") as stored:
                data = {"records": stored["records"]}
            with self.assertRaises(ValueError):
                attach_spectral(data, path)


if __name__ == "__main__":
    unittest.main()
