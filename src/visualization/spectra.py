"""Class-average frequency maps, radial curves, and spatial tile effects."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ..config import LABELS

from ..features.spectral import GRID, GRID_FEATURES
from ..evaluation.statistics import cohens_d

COLORS = ("#2667a0", "#c45932")


def plot_mean_spectra(mean_spectra: dict[int, np.ndarray], counts: dict[int, int],
                      destination: Path,
                      title: str = "Class-average FFT spectra, training subset") -> None:
    """Class-average log spectra and their difference; fingerprints show as peaks/grids."""
    real, fake = mean_spectra[0], mean_spectra[1]
    size = real.shape[0]
    extent = (-0.5, 0.5 - 1 / size, 0.5 - 1 / size, -0.5)
    difference = fake - real
    center = size // 2
    difference[center, center] = 0  # DC is removed in both classes
    limit = np.percentile(np.abs(difference), 99.5)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), layout="constrained")
    vmin, vmax = np.percentile(real, 1), max(real.max(), fake.max())
    for ax, data, panel in ((axes[0], real, f"REAL mean (n={counts[0]})"),
                            (axes[1], fake, f"FAKE mean (n={counts[1]})")):
        artist = ax.imshow(data, cmap="magma", vmin=vmin, vmax=vmax, extent=extent)
        ax.set_title(f"{panel}: log10 power")
    fig.colorbar(artist, ax=axes[:2], shrink=0.8)
    artist = axes[2].imshow(difference, cmap="RdBu_r", vmin=-limit, vmax=limit, extent=extent)
    axes[2].set_title("FAKE - REAL (log10 power ratio)")
    fig.colorbar(artist, ax=axes[2], shrink=0.8)
    for ax in axes:
        ax.set(xlabel="Horizontal frequency (cycles/pixel)",
               ylabel="Vertical frequency (cycles/pixel)")
    fig.suptitle(title)
    fig.savefig(destination, dpi=200)
    plt.close(fig)

def plot_radial(radial: dict[int, np.ndarray], destination: Path) -> None:
    size = 2 * (radial[0].shape[1] + 1)
    frequency = np.arange(1, size // 2) / size
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    for (name, label), color in zip(LABELS.items(), COLORS):
        values = radial[label]
        mean, std = values.mean(axis=0), values.std(axis=0, ddof=1)
        axes[0].plot(frequency, mean, color=color, label=f"{name} (n={len(values)})")
        axes[0].fill_between(frequency, mean - std, mean + std, color=color, alpha=0.2)
    axes[0].set(xlabel="Radial frequency (cycles/pixel)", ylabel="log10 mean ring power",
                title="Azimuthally averaged spectrum (mean +/- std)")
    axes[0].legend()
    axes[1].plot(frequency, cohens_d(radial[0], radial[1]), color="#444444")
    axes[1].axhline(0, color="#999999", linewidth=0.8)
    axes[1].set(xlabel="Radial frequency (cycles/pixel)", ylabel="Cohen's d (FAKE - REAL)",
                title="Per-frequency class separation")
    fig.savefig(destination, dpi=200)
    plt.close(fig)

def plot_grid_effects(grid: dict[int, np.ndarray], mean_face: np.ndarray,
                      destination: Path) -> None:
    """Which aligned face regions carry the largest high-frequency differences."""
    effect = cohens_d(grid[0], grid[1]).reshape(GRID, GRID, len(GRID_FEATURES))
    limit = max(np.abs(effect).max(), 0.1)
    fig, axes = plt.subplots(1, 1 + len(GRID_FEATURES), figsize=(13, 4.4), layout="constrained")
    axes[0].imshow(mean_face, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title("Mean REAL training face")
    step = mean_face.shape[0] / GRID
    for line in np.arange(1, GRID) * step:
        axes[0].axhline(line - 0.5, color="#ffcc00", linewidth=0.8)
        axes[0].axvline(line - 0.5, color="#ffcc00", linewidth=0.8)
    for index, name in enumerate(GRID_FEATURES):
        ax = axes[index + 1]
        artist = ax.imshow(effect[:, :, index], cmap="RdBu_r", vmin=-limit, vmax=limit)
        for r in range(GRID):
            for c in range(GRID):
                ax.text(c, r, f"{effect[r, c, index]:+.2f}", ha="center", va="center", fontsize=9)
        ax.set_title(f"Cohen's d per tile: {name.replace('_', ' ')}", fontsize=10)
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.colorbar(artist, ax=axes[1:], shrink=0.8, label="FAKE - REAL (pooled std units)")
    fig.savefig(destination, dpi=200)
    plt.close(fig)
