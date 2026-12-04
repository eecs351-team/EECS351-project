"""Noise-residual features: what is left after removing an image's smooth content.

A camera photograph carries sensor noise: photon shot noise, whose variance grows
with brightness, on top of a read-noise floor. Demosaicing, in-camera processing,
resizing, and JPEG then shape it. A generator has no sensor; it synthesizes fine
texture instead. Every feature here describes the residual

    r = I - lowpass(I),

the high-pass part of the image that a smoothing filter removes. Classic, simple
tools describe it from six angles:

- level:      how strong is the noise (wavelet MAD estimate, residual spread)
- nlf:        noise level function, residual variance vs. brightness in flat areas
- stats:      shape of the residual distribution (skewness, kurtosis, zeros)
- acf:        autocorrelation, i.e. is the noise white or spatially correlated
- grid:       noise level in each region of the aligned face
- color:      how correlated the residuals of the R, G, and B channels are
"""

import numpy as np
import pywt
from scipy.ndimage import gaussian_filter, median_filter
from scipy.stats import kurtosis, skew

from .transforms import validate_image

SIGMA = 1.0              # Gaussian low-pass standard deviation, pixels
MEDIAN_SIZE = 3          # median filter window
BLOCK = 8                # block size for local statistics
NLF_BINS = 8             # brightness bins for the noise level function
GRID = 4                 # face regions per side
WAVELET = "db4"
MAD_SCALE = 0.6745       # median(|N(0, 1)|), so median(|x|) / 0.6745 estimates sigma
ZERO_TOL = 0.5 / 255     # less than half an 8-bit step
TINY = 1e-12
# One of each (lag, -lag) pair inside a 5x5 window; ACF(-lag) = ACF(lag).
ACF_LAGS = ((0, 1), (0, 2), (1, -2), (1, -1), (1, 0), (1, 1), (1, 2),
            (2, -2), (2, -1), (2, 0), (2, 1), (2, 2))

NOISE_GROUPS = ("noise_level", "noise_nlf", "noise_stats", "noise_acf", "noise_grid",
                "noise_color")
NOISE_COLUMNS = {
    "noise_level": ("log wavelet MAD sigma", "log Gaussian residual std",
                    "log median residual std", "log block std p10", "log block std p25",
                    "log block std p50"),
    "noise_nlf": tuple(f"log flat variance, brightness {b / NLF_BINS:.3f}-{(b + 1) / NLF_BINS:.3f}"
                       for b in range(NLF_BINS)),
    "noise_stats": ("Gaussian residual skewness", "Gaussian residual log kurtosis",
                    "Gaussian residual near-zero fraction", "median residual skewness",
                    "median residual log kurtosis", "median residual zero fraction"),
    "noise_acf": tuple(f"ACF lag ({dy},{dx})" for dy, dx in ACF_LAGS),
    "noise_grid": tuple(f"tile r{r} c{c} log MAD sigma" for r in range(GRID) for c in range(GRID)),
    "noise_color": ("corr R-G residual", "corr R-B residual", "corr G-B residual",
                    "log std(R-G) / std(Y)", "log std(B-(R+G)/2) / std(Y)"),
}


def gray_from_rgb(rgb: np.ndarray) -> np.ndarray:
    """Pillow's exact 8-bit ITU-R 601 ``L`` conversion, so results match Task 2."""
    rgb = np.asarray(rgb, dtype=np.float64)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected an H x W x 3 RGB image.")
    r, g, b = (np.rint(rgb[..., c] * 255).astype(np.int64) for c in range(3))
    return ((r * 19595 + g * 38470 + b * 7471 + 0x8000) >> 16) / 255.0


def gaussian_residual(image: np.ndarray, sigma: float = SIGMA) -> np.ndarray:
    """High-pass residual I - G_sigma * I (a linear filter)."""
    image = validate_image(image)
    return image - gaussian_filter(image, sigma, mode="reflect")


def median_residual(image: np.ndarray, size: int = MEDIAN_SIZE) -> np.ndarray:
    """I - median(I): a nonlinear, edge-preserving denoiser leaves mostly noise."""
    image = validate_image(image)
    return image - median_filter(image, size=size, mode="reflect")


def finest_diagonal(image: np.ndarray) -> np.ndarray:
    """Level-1 diagonal (HH) detail of an orthonormal db4 DWT, N/2 x N/2."""
    _, (_, _, diagonal) = pywt.dwt2(validate_image(image), WAVELET, mode="periodization")
    return diagonal


def mad_sigma(coefficients: np.ndarray) -> float:
    """Donoho's robust noise estimate: median(|HH1|) / 0.6745.

    The finest diagonal band of a natural image is mostly noise; the median
    ignores the few large coefficients at edges.
    """
    return float(np.median(np.abs(coefficients)) / MAD_SCALE)


def blocks(array: np.ndarray, size: int) -> np.ndarray:
    """Non-overlapping size x size blocks as rows of a (blocks, size * size) array."""
    height, width = array.shape
    if height % size or width % size:
        raise ValueError(f"Shape {array.shape} must be divisible by {size}.")
    return (array.reshape(height // size, size, width // size, size)
            .swapaxes(1, 2).reshape(-1, size * size))


def _log10(values) -> np.ndarray:
    return np.log10(np.asarray(values, dtype=np.float64) + TINY)


def noise_level(image: np.ndarray) -> np.ndarray:
    """Overall noise strength, 6 log10 values (see NOISE_COLUMNS)."""
    residual = gaussian_residual(image)
    block_std = blocks(residual, BLOCK).std(axis=1)
    return _log10([mad_sigma(finest_diagonal(image)), residual.std(),
                   median_residual(image).std(), *np.percentile(block_std, (10, 25, 50))])


def noise_level_function(image: np.ndarray) -> np.ndarray:
    """log10 residual variance vs. brightness, in the flatter half of 8x8 blocks.

    Shot noise makes a camera's noise variance grow with brightness. Only blocks
    whose smoothed content varies little are used, so edges do not count as noise.
    A brightness bin with no flat block gets the image's mean flat-block variance.
    """
    image = validate_image(image)
    smooth = gaussian_filter(image, SIGMA, mode="reflect")
    smooth_blocks = blocks(smooth, BLOCK)
    variance = blocks(image - smooth, BLOCK).var(axis=1)
    texture = smooth_blocks.std(axis=1)
    flat = texture <= np.median(texture)
    bins = np.minimum((smooth_blocks.mean(axis=1) * NLF_BINS).astype(int), NLF_BINS - 1)
    fallback = variance[flat].mean()
    curve = [variance[flat & (bins == b)].mean() if np.any(flat & (bins == b)) else fallback
             for b in range(NLF_BINS)]
    return _log10(curve)


def _distribution(residual: np.ndarray) -> list[float]:
    values = residual.ravel()
    if values.std() < TINY:
        return [0.0, float(np.log10(3.0)), 1.0]  # Gaussian-like defaults for a flat image
    return [float(skew(values)), float(np.log10(kurtosis(values, fisher=False))),
            float(np.mean(np.abs(values) < ZERO_TOL))]


def residual_stats(image: np.ndarray) -> np.ndarray:
    """Skewness, log kurtosis, and near-zero fraction of both residuals (6 values).

    Gaussian noise has kurtosis 3; edges and sparse texture make it larger. For
    8-bit input the median residual is a multiple of 1/255, so its near-zero
    fraction counts pixels that equal their 3x3 median exactly.
    """
    return np.array(_distribution(gaussian_residual(image))
                    + _distribution(median_residual(image)))


def autocorrelation(residual: np.ndarray, dy: int, dx: int) -> float:
    """Normalized autocorrelation E[r(y, x) r(y + dy, x + dx)] / E[r^2], no wrap-around."""
    residual = residual - residual.mean()
    power = np.mean(residual ** 2)
    if power < TINY:
        return 0.0
    height, width = residual.shape
    a = residual[max(0, -dy):height - max(0, dy), max(0, -dx):width - max(0, dx)]
    b = residual[max(0, dy):height + min(0, dy), max(0, dx):width + min(0, dx)]
    return float(np.mean(a * b) / power)


def residual_acf(image: np.ndarray) -> np.ndarray:
    """Autocorrelation of the Gaussian residual at 12 lags within +/-2 pixels.

    White sensor noise would be uncorrelated; the high-pass filter itself makes
    neighboring residuals slightly negative, identically for both classes. By the
    Wiener-Khinchin theorem this is the inverse FFT of the residual's power spectrum.
    """
    residual = gaussian_residual(image)
    return np.array([autocorrelation(residual, dy, dx) for dy, dx in ACF_LAGS])


def acf_map(values: np.ndarray) -> np.ndarray:
    """Expand the 12 stored lags into the full symmetric 5x5 map (center = 1)."""
    grid = np.ones((5, 5))
    for value, (dy, dx) in zip(values, ACF_LAGS):
        grid[2 + dy, 2 + dx] = grid[2 - dy, 2 - dx] = value
    return grid


def grid_noise(image: np.ndarray) -> np.ndarray:
    """log10 wavelet MAD sigma on each tile of a 4x4 grid (faces are aligned)."""
    diagonal = finest_diagonal(image)
    size = diagonal.shape[0] // GRID
    if diagonal.shape != (GRID * size, GRID * size):
        raise ValueError(f"Image shape {np.shape(image)} does not split into a {GRID}x{GRID} grid.")
    return _log10([mad_sigma(tile) for tile in blocks(diagonal, size)])


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.ravel() - a.mean(), b.ravel() - b.mean()
    scale = np.sqrt(np.sum(a * a) * np.sum(b * b))
    return float(np.sum(a * b) / scale) if scale > TINY else 0.0


def color_noise(rgb: np.ndarray, gray: np.ndarray) -> np.ndarray:
    """Cross-channel residual correlation and chroma-to-luma noise ratios (5 values).

    Demosaicing spreads each sensor pixel's noise into several channels, while JPEG
    chroma subsampling removes fine color detail from both classes alike.
    """
    red, green, blue = (gaussian_residual(rgb[..., c]) for c in range(3))
    luma = max(gaussian_residual(gray).std(), TINY)
    return np.array([_corr(red, green), _corr(red, blue), _corr(green, blue),
                     *_log10([(red - green).std() / luma,
                              (blue - (red + green) / 2).std() / luma])])


def extract_noise(rgb: np.ndarray) -> dict[str, np.ndarray]:
    """All noise groups for one RGB image in [0, 1] (53 values in total)."""
    gray = gray_from_rgb(rgb)
    return {
        "noise_level": noise_level(gray),
        "noise_nlf": noise_level_function(gray),
        "noise_stats": residual_stats(gray),
        "noise_acf": residual_acf(gray),
        "noise_grid": grid_noise(gray),
        "noise_color": color_noise(rgb, gray),
    }


EXTRA_GAUSSIAN_SIGMAS = (0.5, 1.0, 1.5, 2.0)
EXTRA_MEDIAN_SIZES = (3, 5)
_RESIDUAL_DESCRIPTOR_NAMES = (
    "log_std", "log_mad_sigma", "skewness", "log_kurtosis",
    "acf_x1", "acf_y1", "near_zero_fraction",
)
MULTISCALE_NOISE_COLUMNS = (
    tuple(f"gaussian_sigma_{sigma:.1f}_{name}"
          for sigma in EXTRA_GAUSSIAN_SIGMAS for name in _RESIDUAL_DESCRIPTOR_NAMES)
    + tuple(f"median_size_{size}_{name}"
            for size in EXTRA_MEDIAN_SIZES for name in _RESIDUAL_DESCRIPTOR_NAMES)
    + tuple(f"wavelet_level_{level}_{orientation}_log_std"
            for level in (1, 2) for orientation in ("H", "V", "D"))
    + (
        "gaussian_sigma_0.5_over_2.0_std",
        "gaussian_sigma_1.0_over_2.0_std",
        "gaussian_sigma_1.5_over_2.0_std",
        "median_size_3_over_5_std",
        "wavelet_level1_over_2_HH_std",
        "wavelet_level1_H_over_V",
        "wavelet_level1_H_over_D",
        "wavelet_level1_V_over_D",
    )
)


def _residual_descriptor(residual: np.ndarray) -> np.ndarray:
    """Seven scale-independent shape descriptors for one residual image."""
    values = residual.ravel()
    if values.std() < TINY:
        return np.array([np.log10(TINY), np.log10(TINY), 0.0, np.log10(3.0),
                         0.0, 0.0, 1.0])
    return np.array([
        np.log10(values.std() + TINY),
        np.log10(np.median(np.abs(values)) / MAD_SCALE + TINY),
        float(skew(values)),
        np.log10(kurtosis(values, fisher=False) + TINY),
        autocorrelation(residual, 0, 1),
        autocorrelation(residual, 1, 0),
        float(np.mean(np.abs(values) < ZERO_TOL)),
    ])


def multiscale_noise(rgb: np.ndarray) -> np.ndarray:
    """Return multi-filter and multi-level residual descriptors (56 values).

    The original 53-feature set keeps one scale for each residual family. This
    extension adds scale diversity and second-order differences, which let a
    classifier distinguish broad processing blur from fine residual texture.
    """
    rgb = np.asarray(rgb, dtype=np.float64)
    gray = gray_from_rgb(rgb)
    gaussian = []
    for sigma in EXTRA_GAUSSIAN_SIGMAS:
        residual = gray - gaussian_filter(gray, sigma, mode="reflect")
        gaussian.append(_residual_descriptor(residual))
    median = []
    for size in EXTRA_MEDIAN_SIZES:
        residual = gray - median_filter(gray, size=size, mode="reflect")
        median.append(_residual_descriptor(residual))

    details = pywt.wavedec2(gray, WAVELET, mode="periodization", level=2)[1:]
    wavelet = []
    for level in (1, 2):
        level_index = 0 if level == 2 else 1
        for orientation in details[level_index]:
            wavelet.append(np.log10(orientation.std() + TINY))

    gaussian_scales = np.vstack(gaussian)
    median_scales = np.vstack(median)
    wavelet_values = np.asarray(wavelet)
    level2_hh = wavelet_values[3]
    level1_h = wavelet_values[0]
    level1_v = wavelet_values[1]
    level1_d = wavelet_values[2]
    ratios = np.array([
        gaussian_scales[0, 0] - gaussian_scales[3, 0],
        gaussian_scales[1, 0] - gaussian_scales[3, 0],
        gaussian_scales[2, 0] - gaussian_scales[3, 0],
        median_scales[0, 0] - median_scales[1, 0],
        level1_d - level2_hh,
        level1_h - level1_v,
        level1_h - level1_d,
        level1_v - level1_d,
    ])
    values = np.concatenate((gaussian_scales.ravel(), median_scales.ravel(),
                             wavelet_values, ratios))
    if values.shape != (len(MULTISCALE_NOISE_COLUMNS),):
        raise ValueError("Multiscale noise feature contract changed unexpectedly.")
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite multiscale noise feature encountered.")
    return values
