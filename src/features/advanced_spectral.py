"""Directional and shape descriptors that complement the radial FFT spectrum."""

import numpy as np

from .spectral import power_spectrum, radial_spectrum
from .transforms import validate_image

ANGULAR_BINS = 12
RADIAL_EDGES = (0.0, 0.1, 0.2, 0.35, 0.5)


def _share(values: np.ndarray) -> np.ndarray:
    total = float(np.sum(values))
    return values / total if total > 1e-24 else np.zeros_like(values)


def directional_spectrum(image: np.ndarray, angular_bins: int = ANGULAR_BINS,
                         radial_edges: tuple[float, ...] = RADIAL_EDGES) -> np.ndarray:
    """Return within-band angular energy shares on half-plane angle bins.

    Fourier power is aggregated into ``len(radial_edges) - 1`` radial bands and
    ``angular_bins`` angle bins on ``[0, pi)``. Each radial band is normalized
    separately, so the values describe directional anisotropy rather than the
    overall radial energy level already represented by the existing features.
    """
    image = validate_image(image)
    if image.shape[0] != image.shape[1]:
        raise ValueError("directional_spectrum expects a square image.")
    if angular_bins < 1 or len(radial_edges) < 2:
        raise ValueError("Need positive angular bins and at least one radial band.")
    if any(right <= left for left, right in zip(radial_edges, radial_edges[1:])):
        raise ValueError("Radial edges must be strictly increasing.")

    height, width = image.shape
    power = power_spectrum(image, window=False)
    fy = np.fft.fftshift(np.fft.fftfreq(height))[:, None]
    fx = np.fft.fftshift(np.fft.fftfreq(width))[None, :]
    radius = np.hypot(fy, fx)
    angle = np.mod(np.arctan2(fy, fx), np.pi)
    angular_edges = np.linspace(0.0, np.pi, angular_bins + 1)

    values = []
    for low, high in zip(radial_edges, radial_edges[1:]):
        radial_mask = (radius >= low) & (radius < high)
        if low == 0.0:
            radial_mask &= radius > 1e-12
        energies = np.array([
            power[radial_mask & (angle >= start) & (angle < end)].sum()
            for start, end in zip(angular_edges, angular_edges[1:])
        ])
        values.extend(_share(energies))
    return np.asarray(values, dtype=np.float64)


def quadrant_spectrum(image: np.ndarray) -> np.ndarray:
    """Return quadrant shares and axis/diagonal asymmetries of FFT power."""
    image = validate_image(image)
    if image.shape[0] != image.shape[1]:
        raise ValueError("quadrant_spectrum expects a square image.")
    power = power_spectrum(image, window=False)
    center = image.shape[0] // 2
    quadrant_energy = np.array([
        power[:center, :center].sum(),
        power[:center, center:].sum(),
        power[center:, :center].sum(),
        power[center:, center:].sum(),
    ])
    shares = _share(quadrant_energy)
    top, bottom = shares[0] + shares[1], shares[2] + shares[3]
    left, right = shares[0] + shares[2], shares[1] + shares[3]
    diagonal_main, diagonal_anti = shares[0] + shares[3], shares[1] + shares[2]
    return np.array([*shares, top - bottom, left - right,
                     diagonal_main - diagonal_anti], dtype=np.float64)


def spectral_shape_features(image: np.ndarray) -> np.ndarray:
    """Summarize slope, curvature, entropy, and peaks of the radial spectrum."""
    radial = radial_spectrum(image, window=False)
    rings = np.arange(1, radial.size + 1, dtype=np.float64)
    log_rings = np.log10(rings)
    split = radial.size // 2

    def slope(values: np.ndarray, x: np.ndarray) -> float:
        return float(np.polyfit(x, values, 1)[0]) if values.size > 1 else 0.0

    full_slope = slope(radial, log_rings)
    low_slope = slope(radial[:split], log_rings[:split])
    high_slope = slope(radial[split:], log_rings[split:])
    curvature = float(np.polyfit(log_rings, radial, 2)[0])

    scaled = np.power(10.0, radial - radial.max())
    probabilities = _share(scaled)
    positive = probabilities > 0
    entropy = float(-np.sum(probabilities[positive] * np.log(probabilities[positive]))
                    / np.log(probabilities.size))
    peak = int(np.argmax(radial))
    peak_prominence = float(radial[peak] - np.median(radial))
    return np.array([radial.mean(), full_slope, low_slope, high_slope, curvature,
                     entropy, peak / (radial.size - 1), peak_prominence], dtype=np.float64)


def _band_name(index: int, edges: tuple[float, ...]) -> str:
    return f"radial_{edges[index]:.2f}_{edges[index + 1]:.2f}"


ADVANCED_SPECTRAL_COLUMNS = tuple(
    f"angular_{_band_name(band, RADIAL_EDGES)}_bin_{angle:02d}"
    for band in range(len(RADIAL_EDGES) - 1)
    for angle in range(ANGULAR_BINS)
) + (
    "quadrant_top_left_share", "quadrant_top_right_share",
    "quadrant_bottom_left_share", "quadrant_bottom_right_share",
    "quadrant_top_minus_bottom", "quadrant_left_minus_right",
    "quadrant_main_minus_anti_diagonal",
    "radial_log_level", "radial_log_slope_full", "radial_log_slope_low",
    "radial_log_slope_high", "radial_log_curvature", "radial_entropy",
    "radial_peak_position", "radial_peak_prominence",
)


def extract_advanced_spectral(image: np.ndarray) -> np.ndarray:
    """Return the fixed-order advanced spectral vector (63 values)."""
    values = np.concatenate((directional_spectrum(image), quadrant_spectrum(image),
                             spectral_shape_features(image)))
    if values.shape != (len(ADVANCED_SPECTRAL_COLUMNS),):
        raise ValueError("Advanced spectral feature contract changed unexpectedly.")
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite advanced spectral feature encountered.")
    return values
