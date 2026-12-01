"""Feature distributions, class effects, and standardized band weights."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ..config import LABELS

from ..features.registry import FEATURE_COLUMNS
from ..evaluation.statistics import cohens_d

TRANSFORM_COLORS = {"fft": "#2a78d6", "dct": "#eb6834", "dwt": "#1baf7a"}


def plot_distributions(groups: dict[int, np.ndarray], destination: Path, *,
                       title: str = "Training subset only; common bins and per-class normalization") -> None:
    chosen = ["fft_high_energy_ratio", "dct_high_energy_ratio", "dwt_level1_energy_ratio"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    for ax, feature in zip(axes, chosen):
        index = FEATURE_COLUMNS.index(feature)
        pooled = np.concatenate([values[:, index] for values in groups.values()])
        upper = min(1.0, max(0.05, float(pooled.max()) * 1.05))
        bins = np.linspace(0, upper, 26)
        for (name, label), color in zip(LABELS.items(), ("#2667a0", "#c45932")):
            values = groups[label][:, index]
            ax.hist(values, bins=bins, weights=np.ones(len(values)) / len(values),
                    alpha=0.5, color=color, label=f"{name} (n={len(values)})")
        ax.set(xlabel=feature.replace("_", " "), ylabel="Fraction of class", xlim=(0, upper))
        ax.legend(fontsize=8)
    fig.suptitle(title)
    fig.savefig(destination, dpi=200)
    plt.close(fig)


def plot_band_features(columns, band: dict[int, np.ndarray], coefficients: np.ndarray,
                       destination: Path) -> None:
    """Per-feature class separation (left) and standardized LR weights (right).

    Cohen's d reads one feature at a time. The weights are joint: several band ratios
    sum to one within a transform (FFT low+mid+high, DCT low+high, DWT H+V+D, DWT
    level 1+2), so a weight acts as a contrast between bands, not on its own.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), layout="constrained", sharey=True)
    names = [name.replace("_energy_ratio", "").replace("_", " ") for name in columns]
    colors = [TRANSFORM_COLORS[name.split("_")[0]] for name in columns]
    panels = ((cohens_d(band[0], band[1]), "Cohen's d (FAKE - REAL)",
               "Class separation per feature (training)"),
              (coefficients, "Standardized weight (positive pushes toward FAKE)",
               "Logistic Regression weights (all 11 jointly)"))
    for ax, (values, xlabel, title) in zip(axes, panels):
        ax.barh(names, values, height=0.6, color=colors)
        ax.axvline(0, color="#999999", linewidth=0.8)
        ax.set(xlabel=xlabel, title=title)
        ax.grid(axis="x", color="#e5e5e5", linewidth=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].invert_yaxis()
    handles = [plt.Rectangle((0, 0), 1, 1, color=color) for color in TRANSFORM_COLORS.values()]
    axes[1].legend(handles, [t.upper() for t in TRANSFORM_COLORS], loc="lower right",
                   frameon=False)
    fig.savefig(destination, dpi=200)
    plt.close(fig)
