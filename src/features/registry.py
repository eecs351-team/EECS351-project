"""Authoritative stored groups, evaluation order, and feature-matrix assembly.

FEATURE_COLUMNS is defined once by the band extractor and exposed here alongside
the extended groups. Stored arrays and report groups deliberately differ.
"""

import numpy as np

from .band_features import FEATURE_COLUMNS, extract_features
from .spectral import dct_log_blocks, grid_features, radial_spectrum

# Stored per image
GROUPS = ("band", "radial", "radial_hann", "dct_blocks", "grid")
# Band-ratio columns per transform
TRANSFORM_COLUMNS = {
    prefix: [i for i, name in enumerate(FEATURE_COLUMNS) if name.startswith(f"{prefix}_")]
    for prefix in ("fft", "dct", "dwt")
}
# (key, display name, stage)
EVAL_GROUPS = (
    ("fft", "FFT band ratios (3)", "basic"),
    ("dct", "DCT band ratios (3)", "basic"),
    ("dwt", "DWT band ratios (5)", "basic"),
    ("band", "All 11 band ratios", "basic"),
    ("radial", "Radial FFT spectrum (127)", "extended"),
    ("dct_blocks", "log-DCT blocks (1024)", "extended"),
    ("grid", "Tile high-freq (32)", "extended"),
    ("combined", "Combined spectral (1194)", "extended"),
    # Diagnostics: window, shape vs. level
    ("radial_hann", "Radial FFT, Hann window (127)", "diagnostic"),
    ("radial_shape", "Radial shape only, Hann (127)", "diagnostic"),
    ("radial_level", "Radial level only, Hann (1)", "diagnostic"),
    ("jpeg", "JPEG table only (control)", "control"),
)
# Groups concatenated into "combined" (fixed so results stay comparable).
COMBINED = ("band", "radial", "dct_blocks", "grid")
GROUP_NAMES = {key: name for key, name, _ in EVAL_GROUPS}
GROUP_STAGES = {key: stage for key, _, stage in EVAL_GROUPS}


def extract_all(image: np.ndarray) -> dict[str, np.ndarray]:
    """Return the five stored float64 groups in GROUPS order for a 2D image.

    At native 256 x 256 resolution the widths are 11, 127, 127, 1024, and 32.
    Diagnostic and combined matrices are assembled separately by feature_matrix.
    """
    return {
        "band": np.fromiter(extract_features(image).values(), dtype=np.float64),
        "radial": radial_spectrum(image),
        "radial_hann": radial_spectrum(image, window=True),
        "dct_blocks": dct_log_blocks(image),
        "grid": grid_features(image),
    }

def feature_matrix(data, group: str) -> np.ndarray:
    """Build an N x features matrix without fitting or changing stored arrays.

    Combined order is band, original radial, DCT blocks, grid (1194 columns at
    256 x 256). Shape/level diagnostics use radial_hann; JPEG casts table sums
    to float64 and retains the original -1 sentinel for non-JPEG records.
    """
    if group in TRANSFORM_COLUMNS:
        return data["band"][:, TRANSFORM_COLUMNS[group]]
    if group == "combined":
        return np.hstack([data[name] for name in COMBINED])
    # level = mean over rings, shape = spectrum - level
    if group == "radial_level":
        return data["radial_hann"].mean(axis=1, keepdims=True)
    if group == "radial_shape":
        return data["radial_hann"] - data["radial_hann"].mean(axis=1, keepdims=True)
    if group == "jpeg":
        return data["table_sums"][:, None].astype(np.float64)
    return data[group]
