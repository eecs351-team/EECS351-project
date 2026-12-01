"""Frozen outputs from commit 37c0d02, never recomputed to create expectations."""

import json
from pathlib import Path
import unittest

import numpy as np

from src.features.band_features import extract_features
from src.features.registry import (COMBINED, EVAL_GROUPS, FEATURE_COLUMNS, GROUPS,
                                   extract_all, feature_matrix)
from src.features.spectral import grid_columns
from src.features.transforms import dct_transform, dwt_transform, fft_transform
from src.utils.io import load_features

FIXTURES = Path(__file__).parent / "fixtures"
CONTRACTS = json.loads((FIXTURES / "contracts.json").read_text(encoding="utf-8"))


class NumericalRegressionTests(unittest.TestCase):
    def setUp(self):
        self.stored = np.load(FIXTURES / "numerical.npz")
        self.addCleanup(self.stored.close)

    def assert_numerical_equal(self, actual, expected):
        self.assertEqual(actual.shape, expected.shape)
        self.assertEqual(actual.dtype, expected.dtype)
        # Tight float64 tolerance allows only FFT/library roundoff across platforms.
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)

    def test_transforms_match_original_arrays(self):
        image = self.stored["image32"]
        self.assert_numerical_equal(fft_transform(image), self.stored["fft32"])
        self.assert_numerical_equal(dct_transform(image), self.stored["dct32"])
        coefficients = dwt_transform(image)
        self.assert_numerical_equal(coefficients[0], self.stored["dwt32_approx"])
        for level, bands in enumerate(coefficients[1:]):
            for direction, band in enumerate(bands):
                self.assert_numerical_equal(band, self.stored[f"dwt32_{level}_{direction}"])

    def test_band_values_names_and_order_at_both_resolutions(self):
        images = (self.stored["image32"], np.random.default_rng(352).random((256, 256)))
        for image, name in zip(images, ("band32", "band256")):
            with self.subTest(name=name):
                features = extract_features(image)
                self.assertEqual(list(features), CONTRACTS["feature_columns"])
                self.assert_numerical_equal(np.array(list(features.values())), self.stored[name])

    def test_all_stored_features_match_original_values_shapes_and_dtypes(self):
        image = np.random.default_rng(352).random((256, 256))
        data = [extract_all(image), extract_all(image[::-1])]
        self.assertEqual(tuple(data[0]), GROUPS)
        for group in GROUPS:
            self.assert_numerical_equal(np.stack([row[group] for row in data]),
                                        self.stored[f"stored_{group}"])
        self.assertEqual(grid_columns(), CONTRACTS["grid_columns"])

    def test_every_matrix_matches_original_column_and_concatenation_order(self):
        data = {key: self.stored[f"stored_{key}"] for key in (*GROUPS, "table_sums")}
        self.assertEqual([list(row) for row in EVAL_GROUPS], CONTRACTS["eval_groups"])
        self.assertEqual(list(FEATURE_COLUMNS), CONTRACTS["feature_columns"])
        for key, *_ in EVAL_GROUPS:
            with self.subTest(group=key):
                actual = feature_matrix(data, key)
                expected = self.stored[f"matrix_{key}"]
                self.assertEqual(actual.dtype, expected.dtype)
                np.testing.assert_array_equal(actual, expected)
        self.assertEqual(COMBINED, ("band", "radial", "dct_blocks", "grid"))
        self.assertEqual(feature_matrix(data, "combined").shape, (2, 1194))
        np.testing.assert_array_equal(feature_matrix(data, "combined")[:, 11:138], data["radial"])

    def test_pre_refactor_npz_files_remain_readable(self):
        # These six-row extracts preserve the keys, dtypes and values of local
        # pre-refactoring exports, rather than synthesizing a new-format archive.
        from tempfile import TemporaryDirectory
        import shutil
        contract = json.loads((FIXTURES / "legacy_contract.json").read_text(encoding="utf-8"))
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            for split in ("train", "test"):
                shutil.copy2(FIXTURES / f"legacy_{split}_features.npz", root / f"{split}_features.npz")
            for split, data in zip(("train", "test"), load_features(root)):
                self.assertEqual(list(data), list(contract[split]))
                for key, values in data.items():
                    self.assertEqual(list(values.shape), contract[split][key]["shape"])
                    self.assertEqual(str(values.dtype), contract[split][key]["dtype"])
                self.assertEqual(feature_matrix(data, "combined").shape, (6, 1194))


if __name__ == "__main__":
    unittest.main()
