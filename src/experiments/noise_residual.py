"""Noise-residual features on 140k Real and Fake Faces.

Camera photographs contain sensor noise; generated faces do not have a sensor.
This experiment removes each image's smooth content with a low-pass filter and
describes what is left (see ``src.features.noise``). It asks two questions:

1. How well do noise features alone separate REAL from FAKE?
2. Do they add information to the combined spectral features?

The same seeded images as the feature comparison are used (5,000 per class from
the validation shard for training, 1,000 per class from the test shard), so the
two feature sets can be joined row by row. Every preprocessing step and
hyperparameter is fitted inside 5-fold cross-validation on the training shard
only; the test shard is used once.
"""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import warnings

import numpy as np
from sklearn.metrics import accuracy_score

from ..config import LABELS
from ..data.face_parquet import iter_faces
from ..evaluation.metrics import classification_metrics, scores
from ..evaluation.statistics import mcnemar_exact, wilson_interval
from ..features.noise import NOISE_COLUMNS, NOISE_GROUPS, extract_noise, gray_from_rgb
from ..features.registry import feature_matrix as spectral_matrix
from ..models.classifiers import CLASSIFIER_NAMES
from ..models.model_selection import PCA_COMPONENTS, make_joint_search, make_search
from ..utils.cli import positive_int
from ..utils.io import (dependency_versions, publish_staged_files, save_metadata,
                        write_metrics)
from ..visualization.classification import plot_classifier_comparison
from ..visualization.noise import (plot_noise_acf, plot_noise_effects, plot_noise_examples,
                                   plot_noise_level)

# Evaluation sets in report order: (key, display name).
SETS = (
    ("noise_level", "Noise level (6)"),
    ("noise_nlf", "Noise vs. brightness (8)"),
    ("noise_stats", "Residual statistics (6)"),
    ("noise_acf", "Residual autocorrelation (12)"),
    ("noise_grid", "Noise level per region (16)"),
    ("noise_color", "Color noise (5)"),
    ("noise_all", "All noise features (53)"),
    ("spectral", "Spectral, Task 2 combined (1194)"),
    ("spectral_noise", "Spectral + noise (1247)"),
)
SET_NAMES = dict(SETS)
# Logistic Regression on every set; the RBF SVM (best in the classifier
# comparison) on the three sets that answer the two questions above.
PLAN = {key: ("lr",) for key, _ in SETS}
PLAN.update({key: ("lr", "svm_rbf") for key in ("noise_all", "spectral", "spectral_noise")})
N_NOISE = sum(len(columns) for columns in NOISE_COLUMNS.values())
# Paired McNemar comparisons on the same test images: (baseline, candidate).
PAIRS = (
    (("spectral", "lr"), ("spectral_noise", "lr")),
    (("spectral", "svm_rbf"), ("spectral_noise", "svm_rbf")),
    (("spectral", "lr"), ("noise_all", "lr")),
    (("spectral", "svm_rbf"), ("noise_all", "svm_rbf")),
)


def load_split(shard: Path, split: str, per_class: int, seed: int, report: dict,
               keep_examples: bool) -> dict:
    """Extract the six noise groups for a balanced, seeded subset of one shard."""
    data = {group: [] for group in NOISE_GROUPS}
    data.update(records=[], labels=[])
    examples, face_sum = {}, {label: None for label in LABELS.values()}
    start = time.perf_counter()
    for index, (record, label, rgb, _) in enumerate(
            iter_faces(shard, split, per_class, seed, report, color=True)):
        for group, values in extract_noise(rgb).items():
            data[group].append(values)
        data["records"].append(record)
        data["labels"].append(label)
        if keep_examples:
            gray = gray_from_rgb(rgb)
            examples.setdefault(label, (record, gray))
            face_sum[label] = gray if face_sum[label] is None else face_sum[label] + gray
        if (index + 1) % 1000 == 0:
            print(f"  {split}: {index + 1} images ({time.perf_counter() - start:.0f} s)")
    data = {key: np.asarray(value) for key, value in data.items()}
    if keep_examples:
        data["examples"] = examples
        data["mean_face"] = face_sum[0] / np.sum(data["labels"] == 0)
    print(f"{split}: processed {len(data['labels'])} balanced images from {Path(shard).name}")
    return data


def attach_spectral(data: dict, path: Path) -> bool:
    """Add the combined spectral features if they cover the same images in order."""
    if not path.is_file():
        return False
    with np.load(path) as stored:
        if not np.array_equal(stored["records"], data["records"]):
            raise ValueError(f"{path} does not contain the same images in the same order; "
                             "rerun the feature comparison with the same shards, counts, "
                             "and seed.")
        data["spectral"] = spectral_matrix(stored, "combined")
    return True


def feature_matrix(data: dict, key: str) -> np.ndarray:
    if key in NOISE_GROUPS or key == "spectral":
        return data[key]
    noise = np.hstack([data[group] for group in NOISE_GROUPS])
    if key == "noise_all":
        return noise
    if key == "spectral_noise":
        return np.hstack([data["spectral"], noise])
    raise ValueError(f"Unknown feature set {key!r}")


def build_search(name: str, key: str, n_features: int, seed: int):
    """Noise sets and ``spectral`` use the classifier comparison's pipeline as is
    (``spectral`` therefore reproduces its combined-feature rows). For
    ``spectral_noise`` only the spectral columns go through PCA."""
    if key == "spectral_noise":
        return make_joint_search(name, n_features - N_NOISE, N_NOISE, seed)
    return make_search(name, n_features, seed)


def evaluate(train: dict, test: dict, key: str, name: str, seed: int):
    x_train, x_test = feature_matrix(train, key), feature_matrix(test, key)
    y_train, y_test = train["labels"], test["labels"]
    search = build_search(name, key, x_train.shape[1], seed)
    start = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        search.fit(x_train, y_train)
    seconds = time.perf_counter() - start
    model = search.best_estimator_
    predicted = model.predict(x_test)
    metric_fields, confusion = classification_metrics(y_test, predicted, scores(model, x_test))
    correct = predicted == y_test
    ci_low, ci_high = wilson_interval(int(correct.sum()), correct.size)
    params = {k.removeprefix("clf__"): (v.item() if hasattr(v, "item") else v)
              for k, v in search.best_params_.items()}
    row = {
        "feature_set": SET_NAMES[key], "set_key": key,
        "classifier": CLASSIFIER_NAMES[name], "clf_key": name,
        "n_features": x_train.shape[1], "n_inputs": model[-1].n_features_in_,
        "best_params": json.dumps(params),
        "cv_accuracy": float(search.best_score_),
        "train_accuracy": float(accuracy_score(y_train, model.predict(x_train))),
        **metric_fields,
        "accuracy_ci_low": ci_low, "accuracy_ci_high": ci_high,
        "search_seconds": round(seconds, 2),
    }
    return row, confusion, correct


def paired_tests(correct: dict) -> list[dict]:
    """Exact McNemar test for each available (baseline, candidate) pair in PAIRS."""
    rows = []
    for baseline, candidate in PAIRS:
        if baseline not in correct or candidate not in correct:
            continue
        result = mcnemar_exact(correct[baseline], correct[candidate])
        rows.append({
            "baseline": f"{SET_NAMES[baseline[0]]} + {CLASSIFIER_NAMES[baseline[1]]}",
            "candidate": f"{SET_NAMES[candidate[0]]} + {CLASSIFIER_NAMES[candidate[1]]}",
            "baseline_key": "/".join(baseline), "candidate_key": "/".join(candidate),
            "baseline_accuracy": float(correct[baseline].mean()),
            "candidate_accuracy": float(correct[candidate].mean()),
            "baseline_only_correct": result["first_only_correct"],
            "candidate_only_correct": result["second_only_correct"],
            "p_value": result["p_value"],
        })
    return rows


def run(train_file: Path, test_file: Path, output_dir: Path, train_per_class: int = 5000,
        test_per_class: int = 1000, seed: int = 42, spectral_dir: Path | None = None,
        classifiers=("lr", "svm_rbf")) -> dict:
    train_file, test_file = Path(train_file).resolve(), Path(test_file).resolve()
    if train_file == test_file:
        raise ValueError("Training and test shards must be different files.")
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    report = {"train": {}, "test": {}}
    with TemporaryDirectory(prefix="noise-", dir=output_dir) as temporary:
        stage = Path(temporary)
        (stage / "features").mkdir()
        (stage / "figures").mkdir()
        train = load_split(train_file, "train", train_per_class, seed, report["train"], True)
        test = load_split(test_file, "test", test_per_class, seed, report["test"], False)
        for split, data in (("train", train), ("test", test)):
            np.savez_compressed(stage / "features" / f"{split}_noise_features.npz",
                                records=data["records"], labels=data["labels"],
                                **{group: data[group] for group in NOISE_GROUPS})

        has_spectral = False
        if spectral_dir is not None:
            spectral_dir = Path(spectral_dir)
            has_spectral = (attach_spectral(train, spectral_dir / "train_features.npz")
                            and attach_spectral(test, spectral_dir / "test_features.npz"))
            if not has_spectral:
                print(f"No spectral features in {spectral_dir}; skipping spectral sets.")
        metrics, confusions, correct = [], {}, {}
        for key, _ in SETS:
            if key.startswith("spectral") and not has_spectral:
                continue
            for name in PLAN[key]:
                if name not in classifiers:
                    continue
                row, confusion, correct[(key, name)] = evaluate(train, test, key, name, seed)
                metrics.append(row)
                confusions[(key, name)] = confusion
                print(f"{row['feature_set']:<34} {row['classifier']:<20} "
                      f"test accuracy {row['test_accuracy']:.4f} (AUC {row['roc_auc']:.4f}, "
                      f"CV {row['cv_accuracy']:.4f}, {row['search_seconds']:.0f} s) "
                      f"{row['best_params']}")
        write_metrics(stage / "metrics.csv", metrics)
        pairs = paired_tests(correct)
        if pairs:
            write_metrics(stage / "paired_tests.csv", pairs)
            for pair in pairs:
                print(f"McNemar {pair['baseline']} -> {pair['candidate']}: "
                      f"{pair['baseline_only_correct']} vs {pair['candidate_only_correct']} "
                      f"discordant, p = {pair['p_value']:.2g}")
        np.savez_compressed(stage / "features" / "test_correct.npz",
                            records=test["records"], labels=test["labels"],
                            **{"__".join(key): value for key, value in correct.items()})

        figures = stage / "figures"
        by_label = lambda key: {label: train[key][train["labels"] == label]
                                for label in LABELS.values()}
        plot_noise_examples(train["examples"], figures / "noise_examples.png")
        level = by_label("noise_level")
        plot_noise_level(by_label("noise_nlf"),
                         {label: values[:, 0] for label, values in level.items()},
                         figures / "noise_level.png")
        plot_noise_acf(by_label("noise_acf"), figures / "noise_acf.png")
        plot_noise_effects({group: by_label(group) for group in NOISE_GROUPS}, NOISE_COLUMNS,
                           by_label("noise_grid"), train["mean_face"],
                           figures / "noise_effects.png")
        best = max(metrics, key=lambda row: row["test_accuracy"])
        plot_classifier_comparison(metrics, confusions[(best["set_key"], best["clf_key"])],
                                   f"{best['classifier']}, {best['feature_set']}",
                                   figures / "noise_classification.png")

        metadata = {
            "dataset": "140k Real and Fake Faces (FFHQ vs StyleGAN), Hugging Face parquet",
            "train_file": train_file.name, "test_file": test_file.name, "seed": seed,
            "labels": LABELS, "counts": report,
            "preprocessing": ("JPEG -> RGB in [0, 1]; grayscale = Pillow L (ITU-R 601), "
                              "identical to the feature comparison; native 256x256"),
            "residuals": {"gaussian": "I - gaussian_filter(I, sigma=1, mode='reflect')",
                          "median": "I - median_filter(I, size=3, mode='reflect')",
                          "wavelet": "level-1 diagonal band of db4 DWT (periodization); "
                                     "sigma = median(|HH1|) / 0.6745"},
            "features": {group: list(columns) for group, columns in NOISE_COLUMNS.items()},
            "spectral_features": (str(spectral_dir) if has_spectral else None),
            "classifiers": {key: list(PLAN[key]) for key, _ in SETS},
            "preprocessing_model": ("StandardScaler fitted in training folds; the 1,194 "
                                    f"spectral columns are reduced to {PCA_COMPONENTS} PCA "
                                    "components, noise columns are only standardized"),
            "model_selection": "GridSearchCV, accuracy, StratifiedKFold(5, shuffle), training only",
            "uncertainty": ("accuracy_ci_low/high: 95% Wilson score interval; paired_tests.csv: "
                            "exact two-sided McNemar test on the same test images"),
            "versions": dependency_versions(("numpy", "scipy", "PyWavelets", "Pillow",
                                             "scikit-learn")),
        }
        save_metadata(stage / "metadata.json", metadata)
        publish_staged_files(stage, output_dir)
    print(f"Saved features, metrics, figures, and metadata to {output_dir}")
    return {"metrics": metrics, "metadata": metadata}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-file", type=Path,
                        default=Path("datasets/140k/validation-00000-of-00002.parquet"))
    parser.add_argument("--test-file", type=Path,
                        default=Path("datasets/140k/test-00000-of-00002.parquet"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/noise_residual"))
    parser.add_argument("--train-per-class", type=positive_int, default=5000)
    parser.add_argument("--test-per-class", type=positive_int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--spectral-dir", type=Path, default=Path("outputs/faces/features"),
                        help="Feature-comparison features directory, for spectral + noise")
    parser.add_argument("--lr-only", action="store_true",
                        help="Skip the slower RBF SVM searches")
    args = parser.parse_args(argv)
    try:
        run(args.train_file, args.test_file, args.output_dir, args.train_per_class,
            args.test_per_class, args.seed, args.spectral_dir,
            ("lr",) if args.lr_only else ("lr", "svm_rbf"))
    except (ValueError, OSError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
