"""Compare DSP features + Logistic Regression on 140k Real and Fake Faces.

Training images come from one parquet shard and held-out test images from a
different shard. Every preprocessing and model choice (feature scaling and the
regularization strength chosen by 5-fold cross-validation) uses training data only.

Feature groups come in two stages. The basic stage follows the project proposal:
the 11 basic band ratios, split by transform (FFT, DCT, DWT) and all together.
The extended stage adds finer spectral features that keep the spectrum's shape.
"""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ..config import LABELS
from ..data.face_parquet import iter_faces
from ..features.registry import (FEATURE_COLUMNS, GROUPS, TRANSFORM_COLUMNS, EVAL_GROUPS,
                                 COMBINED, GROUP_NAMES, GROUP_STAGES, extract_all, feature_matrix)
from ..features.spectral import DCT_BLOCK, GRID, grid_columns, log_power_spectrum
from ..models.logistic import C_GRID, evaluate
from ..evaluation.statistics import table_summary
from ..visualization.transforms import plot_face_examples, plot_real_vs_fake
from ..visualization.spectra import plot_grid_effects, plot_mean_spectra, plot_radial
from ..visualization.distributions import plot_band_features
from ..visualization.classification import plot_classification
from ..utils.cli import positive_int
from ..utils.io import dependency_versions, save_metadata, write_metrics, publish_staged_files


def load_split(shard: Path, split: str, per_class: int, seed: int, report: dict,
               recompress_quality: int | None, keep_spectra: bool) -> dict:
    """Coordinate balanced loading, stored features, and optional training plot summaries."""
    data = {group: [] for group in GROUPS}
    data.update(records=[], labels=[], table_sums=[])
    # Running sums of log spectra per class: without and with a Hann window.
    spectra = {window: {label: 0.0 for label in LABELS.values()} for window in (False, True)}
    images = {label: None for label in LABELS.values()}
    examples = {}
    for record, label, image, table_sum in iter_faces(shard, split, per_class, seed, report,
                                                      recompress_quality):
        for group, values in extract_all(image).items():
            data[group].append(values)
        data["records"].append(record)
        data["labels"].append(label)
        data["table_sums"].append(-1 if table_sum is None else table_sum)
        if keep_spectra:
            for window in (False, True):
                spectra[window][label] = spectra[window][label] + log_power_spectrum(image, window)
            images[label] = image.copy() if images[label] is None else images[label] + image
            examples.setdefault(label, (record, image))
    data = {key: np.asarray(value) for key, value in data.items()}
    counts = {label: int(np.sum(data["labels"] == label)) for label in LABELS.values()}
    if keep_spectra:
        for window, key in ((False, "mean_spectra"), (True, "mean_spectra_hann")):
            data[key] = {label: spectra[window][label] / counts[label] for label in counts}
        data["mean_images"] = {label: images[label] / counts[label] for label in images}
        data["examples"] = examples
    print(f"{split}: processed {sum(counts.values())} balanced images from {Path(shard).name}")
    return data


def run(train_file: Path, test_file: Path, output_dir: Path, train_per_class: int = 2500,
        test_per_class: int = 1000, seed: int = 42, recompress_quality: int | None = None) -> dict:
    train_file, test_file = Path(train_file).resolve(), Path(test_file).resolve()
    if train_file == test_file:
        raise ValueError("Training and test shards must be different files.")
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    report = {"train": {}, "test": {}}
    with TemporaryDirectory(prefix="task2-", dir=output_dir) as temporary:
        stage = Path(temporary)
        (stage / "features").mkdir()
        (stage / "figures").mkdir()
        train = load_split(train_file, "train", train_per_class, seed, report["train"],
                           recompress_quality, keep_spectra=True)
        test = load_split(test_file, "test", test_per_class, seed, report["test"],
                          recompress_quality, keep_spectra=False)
        for split, data in (("train", train), ("test", test)):
            np.savez_compressed(stage / "features" / f"{split}_features.npz",
                                records=data["records"], labels=data["labels"],
                                table_sums=data["table_sums"],
                                **{group: data[group] for group in GROUPS})

        # The JPEG control is meaningless after re-encoding (one table for every image).
        groups = [key for key, *_ in EVAL_GROUPS
                  if not (key == "jpeg" and recompress_quality is not None)]
        metrics, confusions, models = [], {}, {}
        for group in groups:
            row, confusion, model = evaluate(train, test, group, seed)
            metrics.append(row)
            confusions[group] = confusion
            models[group] = model
            print(f"{row['feature_group']:<28} test accuracy {row['test_accuracy']:.4f} "
                  f"(AUC {row['roc_auc']:.4f}, C={row['C']:g})")
        write_metrics(stage / "metrics.csv", metrics)

        by_label = lambda key: {label: train[key][train["labels"] == label]
                                for label in LABELS.values()}
        counts = {label: int(np.sum(train["labels"] == label)) for label in LABELS.values()}
        basic = [row for row in metrics if row["stage"] == "basic"]
        spectral = [row for row in metrics if row["stage"] != "control"]
        best = max(spectral, key=lambda row: row["test_accuracy"])
        figures = stage / "figures"
        plot_real_vs_fake(train_file, figures / "real_vs_fake.png", seed=seed)
        plot_face_examples(train["examples"], figures / "face_examples.png")
        # Keep the class-average spectra so figures can be redrawn without re-extraction.
        np.savez_compressed(stage / "features" / "mean_spectra.npz",
                            **{f"{key}_{name}": train[key][label]
                               for key in ("mean_spectra", "mean_spectra_hann")
                               for name, label in LABELS.items()})
        plot_mean_spectra(train["mean_spectra"], counts, figures / "mean_spectra.png")
        plot_mean_spectra(train["mean_spectra_hann"], counts, figures / "mean_spectra_hann.png",
                          "Class-average FFT spectra with a 2D Hann window, training subset")
        plot_radial(by_label("radial"), figures / "radial_spectrum.png")
        plot_grid_effects(by_label("grid"), train["mean_images"][0], figures / "grid_effects.png")
        plot_classification(basic, confusions["band"], GROUP_NAMES["band"],
                            figures / "classification_basic.png",
                            "Logistic Regression: Task 1 features by transform")
        plot_classification(spectral, confusions[best["key"]], best["feature_group"],
                            figures / "classification.png",
                            "Logistic Regression: all feature groups")
        plot_band_features(FEATURE_COLUMNS, by_label("band"), models["band"][-1].coef_[0],
                           figures / "band_features.png")

        metadata = {
            "dataset": "140k Real and Fake Faces (FFHQ vs StyleGAN), Hugging Face parquet",
            "train_file": train_file.name, "test_file": test_file.name, "seed": seed,
            "labels": LABELS, "counts": report,
            "preprocessing": ("JPEG -> RGB" + (f" -> re-encode JPEG q={recompress_quality}"
                                               if recompress_quality else "")
                              + " -> Pillow L (ITU-R 601) -> float64 / 255; native 256x256"),
            "features": {
                "band": list(FEATURE_COLUMNS),
                "fft": [FEATURE_COLUMNS[i] for i in TRANSFORM_COLUMNS["fft"]],
                "dct": [FEATURE_COLUMNS[i] for i in TRANSFORM_COLUMNS["dct"]],
                "dwt": [FEATURE_COLUMNS[i] for i in TRANSFORM_COLUMNS["dwt"]],
                "radial": "log10 mean FFT power in 1-cycle/image rings, k = 1..127",
                "dct_blocks": (f"log10 |orthonormal DCT-II| averaged in "
                               f"{DCT_BLOCK}x{DCT_BLOCK} blocks"),
                "grid": grid_columns(),
                "combined": " + ".join(COMBINED),
                "radial_hann": "radial, after a unit-power 2D Hann window",
                "radial_shape": "radial_hann minus its own mean over rings",
                "radial_level": "mean of radial_hann over rings (1 value)",
                "jpeg": "luminance quantization-table sum only (compression control)",
            },
            "classifier": ("StandardScaler + LogisticRegressionCV (L2, lbfgs), 5-fold CV "
                           f"accuracy over C in {[float(c) for c in C_GRID]}; training only"),
            "jpeg_tables": {"train": table_summary(train), "test": table_summary(test)},
            "grid": GRID,
            "versions": dependency_versions(('numpy', 'scipy', 'PyWavelets', 'matplotlib', 'Pillow', 'pyarrow', 'scikit-learn')),
        }
        save_metadata(stage / "metadata.json", metadata)
        publish_staged_files(stage, output_dir)
    print(f"Saved features, metrics, nine figures, and metadata to {output_dir}")
    return {"metrics": metrics, "metadata": metadata}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-file", type=Path,
                        default=Path("datasets/140k/validation-00000-of-00002.parquet"))
    parser.add_argument("--test-file", type=Path,
                        default=Path("datasets/140k/test-00000-of-00002.parquet"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/faces"))
    parser.add_argument("--train-per-class", type=positive_int, default=2500)
    parser.add_argument("--test-per-class", type=positive_int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--recompress-quality", type=positive_int, default=None,
                        help="Re-encode every image as JPEG at this quality (compression control)")
    args = parser.parse_args(argv)
    try:
        run(args.train_file, args.test_file, args.output_dir, args.train_per_class,
            args.test_per_class, args.seed, args.recompress_quality)
    except (ValueError, OSError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
