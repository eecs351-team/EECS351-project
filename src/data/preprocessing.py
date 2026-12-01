"""Pillow native-resolution grayscale conversion shared by the three loaders."""

import numpy as np
from PIL import Image


def to_grayscale(image: Image.Image) -> np.ndarray:
    """Convert a PIL image to H x W float64 in [0, 1] using 8-bit ITU-R 601 L."""
    return np.asarray(image.convert("L"), dtype=np.float64) / 255.0


def preprocess_image(image: Image.Image, expected_shape: tuple[int, int]) -> np.ndarray:
    """Shared native-resolution preprocessing for file and streamed PIL images."""
    if (image.height, image.width) != expected_shape:
        raise ValueError(f"Expected {expected_shape}, got {(image.height, image.width)}")
    return to_grayscale(image.convert("RGB"))
