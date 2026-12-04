"""Directional spectral and multiscale residual feature contracts."""

import unittest

import numpy as np

from src.features.advanced_spectral import (ADVANCED_SPECTRAL_COLUMNS, directional_spectrum,
                                             extract_advanced_spectral)
from src.features.noise import MULTISCALE_NOISE_COLUMNS, multiscale_noise


class AdvancedSpectralTests(unittest.TestCase):
    def test_directional_spectrum_localizes_horizontal_grating(self):
        size = 64
        x = np.arange(size)[None, :]
        image = 0.5 + 0.25 * np.cos(2 * np.pi * 0.15 * x) * np.ones((size, 1))
        values = directional_spectrum(image, angular_bins=12)
        self.assertEqual(int(np.argmax(values[12:24])), 0)

    def test_advanced_spectral_contract_is_finite_and_ordered(self):
        rng = np.random.default_rng(7)
        image = rng.random((64, 64))
        values = extract_advanced_spectral(image)
        self.assertEqual(values.shape, (len(ADVANCED_SPECTRAL_COLUMNS),))
        self.assertTrue(np.isfinite(values).all())
        self.assertEqual(len(set(ADVANCED_SPECTRAL_COLUMNS)), len(ADVANCED_SPECTRAL_COLUMNS))


class MultiscaleNoiseTests(unittest.TestCase):
    def test_multiscale_noise_is_finite_for_constant_image(self):
        image = np.full((64, 64, 3), 0.5)
        values = multiscale_noise(image)
        self.assertEqual(values.shape, (len(MULTISCALE_NOISE_COLUMNS),))
        self.assertTrue(np.isfinite(values).all())

    def test_multiscale_noise_reacts_to_added_noise(self):
        rng = np.random.default_rng(11)
        clean = np.full((64, 64, 3), 0.5)
        noisy = np.clip(clean + rng.normal(0, 0.03, clean.shape), 0, 1)
        clean_values = multiscale_noise(clean)
        noisy_values = multiscale_noise(noisy)
        column = MULTISCALE_NOISE_COLUMNS.index("gaussian_sigma_1.0_log_std")
        self.assertGreater(noisy_values[column], clean_values[column])


if __name__ == "__main__":
    unittest.main()
