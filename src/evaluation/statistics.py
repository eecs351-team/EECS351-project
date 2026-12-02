"""Original sample summaries, JPEG-table counts, and per-column effect sizes."""

import csv
from pathlib import Path

import numpy as np

from ..config import LABELS
from ..features.registry import FEATURE_COLUMNS


def summarize_training(groups: dict[int, np.ndarray], destination: Path) -> None:
    with destination.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["class", "label", "feature", "count", "mean", "std"])
        for name, label in LABELS.items():
            data = groups[label]
            for index, feature in enumerate(FEATURE_COLUMNS):
                # Sample standard deviation; a single observation gets 0 by convention.
                std = data[:, index].std(ddof=1) if len(data) > 1 else 0.0
                writer.writerow([name, label, feature, len(data), data[:, index].mean(), std])


def cohens_d(real: np.ndarray, fake: np.ndarray) -> np.ndarray:
    """(mean FAKE - mean REAL) / pooled sample standard deviation, per column."""
    pooled = np.sqrt((real.var(axis=0, ddof=1) + fake.var(axis=0, ddof=1)) / 2)
    return (fake.mean(axis=0) - real.mean(axis=0)) / np.maximum(pooled, 1e-12)


def table_summary(data: dict) -> dict:
    """Describe JPEG luminance quantization-table sums per class (-1 = not JPEG)."""
    summary = {}
    for name, label in LABELS.items():
        sums = data["table_sums"][data["labels"] == label]
        values, counts = np.unique(sums, return_counts=True)
        top = np.argsort(counts)[::-1][:5]
        summary[name] = {"distinct_tables": int(len(values)),
                         "min": int(sums.min()), "median": float(np.median(sums)),
                         "max": int(sums.max()),
                         "most_common": {str(int(values[i])): int(counts[i]) for i in top}}
    return summary


def wilson_interval(correct: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score interval for an accuracy of ``correct / total`` (95% by default)."""
    if total < 1:
        raise ValueError("total must be positive")
    p = correct / total
    center = (p + z * z / (2 * total)) / (1 + z * z / total)
    half = z * np.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / (1 + z * z / total)
    return float(center - half), float(center + half)


def mcnemar_exact(first_correct: np.ndarray, second_correct: np.ndarray) -> dict:
    """Exact (binomial) McNemar test for two classifiers on the same test images.

    Only discordant images count: those that exactly one of the two models gets
    right. Under the null hypothesis of equal accuracy each discordant image is a
    fair coin flip, so the two-sided p-value is a Binomial(n, 0.5) tail.
    """
    from scipy.stats import binomtest

    first, second = np.asarray(first_correct, bool), np.asarray(second_correct, bool)
    if first.shape != second.shape:
        raise ValueError("Both models must be scored on the same test images.")
    first_only, second_only = int(np.sum(first & ~second)), int(np.sum(~first & second))
    discordant = first_only + second_only
    p_value = 1.0 if discordant == 0 else float(binomtest(second_only, discordant).pvalue)
    return {"first_only_correct": first_only, "second_only_correct": second_only,
            "p_value": p_value}
