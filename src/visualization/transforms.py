"""Shared-scale transform panels and native face examples."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pywt

from ..config import LABELS
from ..data.face_parquet import load_rgb_examples
from ..features.transforms import fft_transform, dct_transform, dwt_transform
from ..features.spectral import log_power_spectrum


def plot_transforms(representatives: dict, destination: Path, *, originals: dict | None = None,
                    title: str = "Training examples (first valid sample per class; no numerical resizing)") -> None:
    """Use the same color scale for REAL and FAKE in each transform column."""
    panels = []
    for label in LABELS.values():
        _, image = representatives[label]
        wavelets, _ = pywt.coeffs_to_array(dwt_transform(image))
        panels.append([image, np.log1p(np.abs(fft_transform(image))),
                       np.log1p(np.abs(dct_transform(image))),
                       np.log1p(np.abs(wavelets))])
    titles = ["Grayscale [0, 1]", "FFT: log(1 + |F|)",
              "DCT: log(1 + |C|)", "DWT db4, L2: log(1 + |c|)"]
    if originals is not None:
        panels = [[np.asarray(originals[label]), *row]
                  for label, row in zip(LABELS.values(), panels)]
        titles.insert(0, "Original RGB")
    fig, axes = plt.subplots(2, len(titles), figsize=(3.25 * len(titles), 6), layout="constrained")
    for col, column_title in enumerate(titles):
        is_image = col < (2 if originals is not None else 1)
        vmax = 1 if is_image else max(row[col].max() for row in panels)
        for row, (name, label) in enumerate(LABELS.items()):
            ax = axes[row, col]
            artist = ax.imshow(panels[row][col], cmap="gray" if is_image else "magma",
                               vmin=0, vmax=max(vmax, 1e-12), interpolation="nearest")
            ax.set_title(column_title if row == 0 else "")
            ax.set_xticks([])
            ax.set_yticks([])
            if col == 0:
                ax.set_ylabel(name)
                ax.set_xlabel(Path(representatives[label][0]).name, fontsize=8)
        if originals is None or col != 0:
            fig.colorbar(artist, ax=axes[:, col], shrink=0.65)
    fig.suptitle(title)
    fig.savefig(destination, dpi=200)
    plt.close(fig)


def plot_face_examples(representatives: dict, destination: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(7.5, 7), layout="constrained")
    spectra = {label: log_power_spectrum(image) for label, (_, image) in representatives.items()}
    vmin = min(np.percentile(s, 1) for s in spectra.values())
    vmax = max(s.max() for s in spectra.values())
    for row, (name, label) in enumerate(LABELS.items()):
        record, image = representatives[label]
        axes[row, 0].imshow(image, cmap="gray", vmin=0, vmax=1)
        axes[row, 0].set_ylabel(name)
        axes[row, 0].set_xlabel(record, fontsize=8)
        artist = axes[row, 1].imshow(spectra[label], cmap="magma", vmin=vmin, vmax=vmax)
        for ax in axes[row]:
            ax.set_xticks([])
            ax.set_yticks([])
    axes[0, 0].set_title("Grayscale 256x256")
    axes[0, 1].set_title("FFT: log10 power (mean removed)")
    fig.colorbar(artist, ax=axes[:, 1], shrink=0.6)
    fig.savefig(destination, dpi=200)
    plt.close(fig)


def plot_real_vs_fake(shard: Path, destination: Path, per_class: int = 4, seed: int = 42,
                      split: str = "train") -> None:
    """Color examples of each class, chosen with the same seeded order as iter_faces."""
    examples = load_rgb_examples(shard, split, per_class, seed)
    captions = {"REAL": "REAL: FFHQ photographs", "FAKE": "FAKE: StyleGAN faces"}
    fig, axes = plt.subplots(2, per_class, figsize=(2.4 * per_class, 5.2), layout="constrained")
    for row, (name, label) in enumerate(LABELS.items()):
        for col, image in enumerate(examples[label]):
            axes[row, col].imshow(image)
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
        axes[row, 0].set_ylabel(captions[name], fontsize=11)
    fig.savefig(destination, dpi=150)
    plt.close(fig)
