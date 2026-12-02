"""Original feature and classifier comparisons with confusion matrices."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ..config import LABELS


def plot_classification(metrics: list[dict], confusion: np.ndarray, best: str,
                        destination: Path,
                        title: str = "Logistic Regression by feature group") -> None:
    """Test accuracy per feature group, plus the confusion matrix of one group."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), layout="constrained",
                             gridspec_kw={"width_ratios": [2, 1]})
    names = [row["feature_group"] for row in metrics]
    accuracy = [row["test_accuracy"] for row in metrics]
    bars = axes[0].barh(names, accuracy, color="#2667a0")
    axes[0].bar_label(bars, labels=[f"{value:.3f}" for value in accuracy], padding=3)
    axes[0].axvline(0.5, color="#999999", linestyle="--", label="Chance")
    axes[0].set(xlim=(0, 1.08), xlabel="Held-out test accuracy", title=title)
    axes[0].invert_yaxis()
    axes[0].legend(loc="lower right")
    # Fix the color scale at [0, row total] so shading and text color agree.
    axes[1].imshow(confusion, cmap="Blues", vmin=0, vmax=confusion.sum(axis=1).max())
    for (r, c), value in np.ndenumerate(confusion):
        axes[1].text(c, r, str(value), ha="center", va="center",
                     color="white" if value > 0.6 * confusion.sum(axis=1).max() else "black")
    axes[1].set(xticks=[0, 1], yticks=[0, 1], xticklabels=list(LABELS),
                yticklabels=list(LABELS), xlabel="Predicted", ylabel="True",
                title=f"Confusion matrix: {best}")
    fig.savefig(destination, dpi=200)
    plt.close(fig)

def plot_classifier_comparison(metrics: list[dict], confusion: np.ndarray, best: str,
                               destination: Path) -> None:
    """Test accuracy for every classifier x feature set, plus the best confusion matrix."""
    sets = list(dict.fromkeys(row["feature_set"] for row in metrics))
    classifiers = list(dict.fromkeys(row["classifier"] for row in metrics))
    accuracy = np.full((len(classifiers), len(sets)), np.nan)
    for row in metrics:
        accuracy[classifiers.index(row["classifier"]), sets.index(row["feature_set"])] = \
            row["test_accuracy"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), layout="constrained",
                             gridspec_kw={"width_ratios": [1.6, 1]})
    top = max(0.75, float(np.nanmax(accuracy)))
    axes[0].imshow(accuracy, cmap="Blues", vmin=0.5, vmax=top, aspect="auto")
    for (r, c), value in np.ndenumerate(accuracy):
        if np.isnan(value):  # combination not evaluated
            continue
        axes[0].text(c, r, f"{value:.3f}", ha="center", va="center",
                     color="white" if value > 0.5 + 0.6 * (top - 0.5) else "black")
    axes[0].set(xticks=range(len(sets)), yticks=range(len(classifiers)),
                title="Held-out test accuracy (0.5 = chance)")
    if len(sets) > 4:  # long set names would overlap
        axes[0].set_xticklabels(sets, fontsize=8, rotation=35, ha="right")
    else:
        axes[0].set_xticklabels(sets, fontsize=9)
    axes[0].set_yticklabels(classifiers)
    total = confusion.sum(axis=1).max()
    axes[1].imshow(confusion, cmap="Blues", vmin=0, vmax=total)
    for (r, c), value in np.ndenumerate(confusion):
        axes[1].text(c, r, str(value), ha="center", va="center",
                     color="white" if value > 0.6 * total else "black")
    axes[1].set(xticks=[0, 1], yticks=[0, 1], xticklabels=list(LABELS),
                yticklabels=list(LABELS), xlabel="Predicted", ylabel="True",
                title=f"Confusion matrix: {best}")
    axes[1].title.set_fontsize(10)
    fig.savefig(destination, dpi=200)
    plt.close(fig)
