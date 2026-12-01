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
