"""The original ordered eleven non-DC energy, concentration, and wavelet ratios."""

import numpy as np

from .transforms import validate_image, fft_transform, dct_transform, dwt_transform

ENERGY_EPS = 1e-24
FEATURE_COLUMNS = (
    "fft_low_energy_ratio", "fft_mid_energy_ratio", "fft_high_energy_ratio",
    "dct_low_energy_ratio", "dct_high_energy_ratio", "dct_ac_concentration",
    "dwt_horizontal_energy_ratio", "dwt_vertical_energy_ratio",
    "dwt_diagonal_energy_ratio", "dwt_level1_energy_ratio", "dwt_level2_energy_ratio",
)


def _ratios(energies: np.ndarray) -> np.ndarray:
    total = float(np.sum(energies))
    return energies / total if total > ENERGY_EPS else np.zeros_like(energies)

def extract_features(image: np.ndarray) -> dict[str, float]:
    """Map an H x W grayscale signal in [0, 1] to eleven ordered Python floats.

    Computation uses float64. FFT/DCT DC and the DWT approximation are excluded
    from energy denominators. Total energy <= 1e-24 yields zero ratios and
    concentration. FEATURE_COLUMNS fixes the dictionary/CSV column order.
    """
    image = validate_image(image)
    height, width = image.shape

    # FFT radius in cycles/pixel. DC is removed before normalization.
    power = np.abs(fft_transform(image)) ** 2
    power[height // 2, width // 2] = 0
    fy = np.fft.fftshift(np.fft.fftfreq(height))[:, None]
    fx = np.fft.fftshift(np.fft.fftfreq(width))[None, :]
    radius = np.hypot(fy, fx)
    fft_ratios = _ratios(np.array([
        power[radius < 0.15].sum(),
        power[(radius >= 0.15) & (radius < 0.35)].sum(),
        power[radius >= 0.35].sum(),
    ]))

    # DCT-II basis frequency: k/(2*N) cycles/pixel on each axis.
    power = dct_transform(image) ** 2
    power[0, 0] = 0
    radius = np.hypot(np.arange(height)[:, None] / (2 * height),
                      np.arange(width)[None, :] / (2 * width))
    dct_ratios = _ratios(np.array([
        power[radius < 0.15].sum(), power[radius >= 0.15].sum(),
    ]))
    total = power.sum()
    # Inverse participation ratio of the AC energy distribution.
    concentration = float(np.sum((power / total) ** 2)) if total > ENERGY_EPS else 0.0

    # wavedec2 gives [cA2, details2, details1]; rows here run fine -> coarse.
    details = np.array([
        [np.sum(band ** 2) for band in level]
        for level in reversed(dwt_transform(image)[1:])
    ])
    orientation_ratios = _ratios(details.sum(axis=0))
    level_ratios = _ratios(details.sum(axis=1))
    values = np.concatenate((fft_ratios, dct_ratios, [concentration],
                             orientation_ratios, level_ratios))
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite DSP feature encountered.")
    return dict(zip(FEATURE_COLUMNS, map(float, values), strict=True))
