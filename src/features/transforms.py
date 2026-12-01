"""Validated mathematical transforms of native-resolution grayscale float64 signals."""

import numpy as np
import pywt
from scipy.fft import dctn

WAVELET = "db4"
DWT_LEVEL = 2
DWT_MODE = "symmetric"


def validate_image(image: np.ndarray) -> np.ndarray:
    """Require a finite 2D grayscale signal in [0, 1]; never resize it."""
    image = np.asarray(image, dtype=np.float64)
    if image.ndim != 2 or min(image.shape) < 2:
        raise ValueError("Expected a 2D grayscale image with both dimensions >= 2.")
    if not np.isfinite(image).all() or image.min() < 0 or image.max() > 1:
        raise ValueError("Image must contain finite values in [0, 1].")
    return image

def fft_transform(image: np.ndarray) -> np.ndarray:
    """Return H x W complex128 centered FFT; forward FFT is unnormalized.

    Input is a finite 2D signal in [0, 1], converted to float64. DC is retained
    here; the band extractor removes DC before computing energy ratios.
    """
    return np.fft.fftshift(np.fft.fft2(validate_image(image)))

def dct_transform(image: np.ndarray) -> np.ndarray:
    """Return H x W float64 orthonormal DCT-II coefficients, including DC."""
    return dctn(validate_image(image), type=2, norm="ortho")

def dwt_transform(image: np.ndarray) -> list:
    """Return [cA2, (cH2,cV2,cD2), (cH1,cV1,cD1)] float64 coefficient arrays.

    Uses db4, two levels, and symmetric boundary extension. Reject inputs whose
    maximum supported level is below two; never pad or resize the signal.
    """
    image = validate_image(image)
    maximum = pywt.dwtn_max_level(image.shape, WAVELET)
    if DWT_LEVEL > maximum:
        raise ValueError(
            f"{WAVELET} level {DWT_LEVEL} requires larger input; "
            f"shape {image.shape} supports at most level {maximum}."
        )
    return pywt.wavedec2(image, WAVELET, mode=DWT_MODE, level=DWT_LEVEL)
