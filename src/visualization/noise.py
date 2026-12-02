"""Noise-residual figures: example residuals, noise level, autocorrelation, effects."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ..config import LABELS
from ..evaluation.statistics import cohens_d
from ..features.noise import GRID as NOISE_GRID, NLF_BINS, acf_map, gaussian_residual
from .spectra import COLORS
NOISE_GROUP_COLORS = {"noise_level": "#2a78d6", "noise_stats": "#eb6834",
                      "noise_acf": "#1baf7a", "noise_color": "#9b59b6"}


def plot_noise_examples(examples: dict, destination: Path, crop: int = 64) -> None:
    """Grayscale face, Gaussian residual, and a zoomed center crop of the residual."""

    fig, axes = plt.subplots(2, 3, figsize=(11, 7.4), layout="constrained")
    residuals = {label: gaussian_residual(image) for label, (_, image) in examples.items()}
    limit = max(np.percentile(np.abs(r), 99) for r in residuals.values())
    start = (next(iter(residuals.values())).shape[0] - crop) // 2
    window = (slice(start, start + crop), slice(start, start + crop))
    for row, (name, label) in enumerate(LABELS.items()):
        record, image = examples[label]
        axes[row, 0].imshow(image, cmap="gray", vmin=0, vmax=1)
        axes[row, 0].add_patch(plt.Rectangle((start - 0.5, start - 0.5), crop, crop,
                                             fill=False, edgecolor="#ffcc00", linewidth=1))
        axes[row, 0].set_ylabel(name)
        axes[row, 0].set_xlabel(record, fontsize=8)
        axes[row, 1].imshow(residuals[label], cmap="RdBu_r", vmin=-limit, vmax=limit)
        artist = axes[row, 2].imshow(residuals[label][window], cmap="RdBu_r",
                                     vmin=-limit, vmax=limit, interpolation="nearest")
        for ax in axes[row]:
            ax.set_xticks([])
            ax.set_yticks([])
    axes[0, 0].set_title("Grayscale 256x256")
    axes[0, 1].set_title("Residual I - Gaussian(I), sigma = 1")
    axes[0, 2].set_title(f"Residual, center {crop}x{crop} (yellow box)")
    fig.colorbar(artist, ax=axes[:, 2], shrink=0.6, label="Residual (fraction of full scale)")
    fig.savefig(destination, dpi=200)
    plt.close(fig)


def plot_noise_level(nlf: dict[int, np.ndarray], mad: dict[int, np.ndarray],
                     destination: Path) -> None:
    """Noise level function by class (mean and 95% interval) and wavelet MAD histograms."""

    centers = (np.arange(NLF_BINS) + 0.5) / NLF_BINS
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), layout="constrained")
    for (name, label), color in zip(LABELS.items(), COLORS):
        values = nlf[label]
        mean = values.mean(axis=0)
        half = 1.96 * values.std(axis=0, ddof=1) / np.sqrt(len(values))
        axes[0].plot(centers, mean, "o-", color=color, label=f"{name} (n={len(values)})")
        axes[0].fill_between(centers, mean - half, mean + half, color=color, alpha=0.25)
    axes[0].set(xlabel="Block brightness (smoothed, 0 = black, 1 = white)",
                ylabel="log10 residual variance (flat blocks)",
                title="Noise level function (class mean, 95% interval)")
    axes[0].legend()
    edges = np.histogram_bin_edges(np.concatenate(list(mad.values())), bins=50)
    for (name, label), color in zip(LABELS.items(), COLORS):
        axes[1].hist(mad[label], bins=edges, density=True, alpha=0.5, color=color, label=name)
    d = cohens_d(mad[0][:, None], mad[1][:, None])[0]
    axes[1].set(xlabel="log10 wavelet MAD noise sigma (finest diagonal band)",
                ylabel="Density", title=f"Global noise estimate (Cohen's d = {d:+.2f})")
    axes[1].legend()
    fig.savefig(destination, dpi=200)
    plt.close(fig)


def plot_noise_acf(acf: dict[int, np.ndarray], destination: Path) -> None:
    """Class-average 5x5 residual autocorrelation and the FAKE - REAL difference."""

    maps = {label: acf_map(values.mean(axis=0)) for label, values in acf.items()}
    for grid in maps.values():
        grid[2, 2] = np.nan  # lag 0 is 1 by definition
    difference = maps[1] - maps[0]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), layout="constrained")
    limit = np.nanmax(np.abs([maps[0], maps[1]]))
    ticks = dict(xticks=range(5), yticks=range(5), xticklabels=range(-2, 3),
                 yticklabels=range(-2, 3), xlabel="Horizontal lag dx", ylabel="Vertical lag dy")
    for ax, label, name in ((axes[0], 0, "REAL"), (axes[1], 1, "FAKE")):
        artist = ax.imshow(maps[label], cmap="RdBu_r", vmin=-limit, vmax=limit)
        ax.set(title=f"{name}: mean residual autocorrelation", **ticks)
        for (r, c), value in np.ndenumerate(maps[label]):
            if not np.isnan(value):
                ax.text(c, r, f"{value:+.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(artist, ax=axes[:2], shrink=0.8)
    dlimit = np.nanmax(np.abs(difference))
    artist = axes[2].imshow(difference, cmap="RdBu_r", vmin=-dlimit, vmax=dlimit)
    for (r, c), value in np.ndenumerate(difference):
        if not np.isnan(value):
            axes[2].text(c, r, f"{value:+.3f}", ha="center", va="center", fontsize=8)
    axes[2].set(title="FAKE - REAL", **ticks)
    fig.colorbar(artist, ax=axes[2], shrink=0.8)
    fig.savefig(destination, dpi=200)
    plt.close(fig)


def plot_noise_effects(groups: dict[str, dict[int, np.ndarray]], columns: dict[str, tuple],
                       grid: dict[int, np.ndarray], mean_face: np.ndarray,
                       destination: Path) -> None:
    """Cohen's d of every scalar noise feature, and of the noise level per face region."""

    names, values, colors = [], [], []
    for group, color in NOISE_GROUP_COLORS.items():
        names += list(columns[group])
        values += list(cohens_d(groups[group][0], groups[group][1]))
        colors += [color] * len(columns[group])
    fig, axes = plt.subplots(1, 3, figsize=(16, 8), layout="constrained",
                             gridspec_kw={"width_ratios": [1.6, 1, 1]})
    axes[0].barh(names, values, height=0.65, color=colors)
    axes[0].axvline(0, color="#999999", linewidth=0.8)
    axes[0].set(xlabel="Cohen's d (FAKE - REAL)", title="Class separation per noise feature")
    axes[0].tick_params(axis="y", labelsize=8)
    axes[0].invert_yaxis()
    axes[0].grid(axis="x", color="#e5e5e5", linewidth=0.6)
    axes[0].set_axisbelow(True)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in NOISE_GROUP_COLORS.values()]
    axes[0].legend(handles, [g.removeprefix("noise_") for g in NOISE_GROUP_COLORS],
                   loc="lower right", frameon=False)
    axes[1].imshow(mean_face, cmap="gray", vmin=0, vmax=1)
    step = mean_face.shape[0] / NOISE_GRID
    for line in np.arange(1, NOISE_GRID) * step:
        axes[1].axhline(line - 0.5, color="#ffcc00", linewidth=0.8)
        axes[1].axvline(line - 0.5, color="#ffcc00", linewidth=0.8)
    axes[1].set_title("Mean REAL training face")
    effect = cohens_d(grid[0], grid[1]).reshape(NOISE_GRID, NOISE_GRID)
    limit = max(np.abs(effect).max(), 0.1)
    artist = axes[2].imshow(effect, cmap="RdBu_r", vmin=-limit, vmax=limit)
    for (r, c), value in np.ndenumerate(effect):
        axes[2].text(c, r, f"{value:+.2f}", ha="center", va="center", fontsize=9)
    axes[2].set_title("Cohen's d per region: log wavelet MAD sigma", fontsize=10)
    for ax in axes[1:]:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.colorbar(artist, ax=axes[2], shrink=0.5, label="FAKE - REAL (pooled std units)")
    fig.savefig(destination, dpi=200)
    plt.close(fig)
