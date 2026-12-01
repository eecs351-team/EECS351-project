"""The original synthetic FIR, downsampling, and aliasing demonstration."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ..config import LABELS
from scipy.signal import firwin, freqz
from scipy.ndimage import convolve1d


def plot_sampling_experiment(destination: Path) -> None:
    """Synthetic gratings make aliasing visible without inventing dataset results."""
    y, x = np.mgrid[:96, :96]
    image = 0.5 + 0.25 * np.cos(2 * np.pi * 0.4 * x) + 0.2 * np.cos(2 * np.pi * 0.08 * y)
    kernel = firwin(25, 0.20, fs=1.0, window="hamming")
    low = convolve1d(convolve1d(image, kernel, axis=0, mode="reflect"),
                     kernel, axis=1, mode="reflect")
    residual = image - low
    panels = [image, low, residual, image[::2, ::2], low[::2, ::2]]
    titles = ["Synthetic: 0.08 and 0.40 cycles/pixel", "Separable FIR low-pass (cutoff 0.20)",
              "High-pass residual: original - low-pass", "2x downsample, no prefilter (aliasing)",
              "2x downsample after low-pass"]
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), layout="constrained")
    for ax, panel, title in zip(axes.flat, panels, titles):
        is_residual = panel is residual
        ax.imshow(panel, cmap="RdBu_r" if is_residual else "gray", interpolation="nearest",
                  vmin=-0.5 if is_residual else 0, vmax=0.5 if is_residual else 1)
        ax.set_title(title, fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
    frequency, response = freqz(kernel, worN=1024, fs=1.0)
    axes[1, 2].plot(frequency, 20 * np.log10(np.maximum(np.abs(response), 1e-6)))
    axes[1, 2].axvline(0.25, color="#c45932", linestyle="--", label="New Nyquist")
    axes[1, 2].set(xlabel="Cycles/original pixel", ylabel="Magnitude (dB)",
                   title="25-tap FIR frequency response (one axis)", ylim=(-100, 5))
    axes[1, 2].legend()
    fig.suptitle("Filtering and sampling demonstration (synthetic signal)")
    fig.savefig(destination, dpi=200)
    plt.close(fig)
