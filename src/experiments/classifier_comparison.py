"""Compare classifiers on exported DSP features (140k Real and Fake Faces).

Reads the feature arrays saved by ``src.experiments.feature_comparison`` (no image is decoded again) and fits
Logistic Regression, linear and RBF SVMs, K-Nearest Neighbors, Gaussian Naive Bayes,
and a Decision Tree on the same feature sets. Every hyperparameter is chosen by
5-fold cross-validation on the training shard only; the test shard is used once.
"""

import argparse
from pathlib import Path

import numpy as np

from ..features.registry import GROUP_NAMES, feature_matrix
from ..models.classifiers import CLASSIFIER_NAMES, classifier_and_grid
from ..models.model_selection import PCA_THRESHOLD, PCA_COMPONENTS, make_search, evaluate
from ..evaluation.metrics import scores
from ..visualization.classification import plot_classifier_comparison
from ..utils.io import dependency_versions, load_features, save_metadata, write_metrics

FEATURE_SETS = ("band", "radial_hann", "combined")


def run(features_dir: Path, output_dir: Path, seed: int = 42,
        feature_sets=FEATURE_SETS, classifiers=tuple(CLASSIFIER_NAMES)) -> dict:
    train, test = load_features(features_dir)
    output_dir = Path(output_dir)
    (output_dir / "figures").mkdir(parents=True, exist_ok=True)
    print(f"train: {len(train['labels'])} images, test: {len(test['labels'])} images")
    metrics, confusions = [], {}
    for feature_set in feature_sets:
        for name in classifiers:
            row, confusion = evaluate(train, test, feature_set, name, seed)
            metrics.append(row)
            confusions[(feature_set, name)] = confusion
            print(f"{row['feature_set']:<30} {row['classifier']:<22} "
                  f"test accuracy {row['test_accuracy']:.4f} (AUC {row['roc_auc']:.4f}, "
                  f"CV {row['cv_accuracy']:.4f}, {row['search_seconds']:.0f} s) "
                  f"{row['best_params']}")
    write_metrics(output_dir / "metrics.csv", metrics)
    best = max(metrics, key=lambda row: row["test_accuracy"])
    plot_classifier_comparison(metrics, confusions[(best["set_key"], best["clf_key"])],
                               f"{best['classifier']}, {best['feature_set']}",
                               output_dir / "figures" / "classifiers.png")
    metadata = {
        "features_dir": str(Path(features_dir)), "seed": seed,
        "counts": {"train": int(len(train["labels"])), "test": int(len(test["labels"]))},
        "feature_sets": {key: GROUP_NAMES[key] for key in feature_sets},
        "preprocessing": (f"StandardScaler; sets with more than {PCA_THRESHOLD} features "
                          f"then PCA to {PCA_COMPONENTS} components (fit on training folds)"),
        "model_selection": "GridSearchCV, accuracy, StratifiedKFold(5, shuffle) on training only",
        "grid_note": "svm_rbf gamma values are multiples of 1 / (number of model inputs)",
        "grids": {name: {k: [float(v) if isinstance(v, (int, float, np.floating)) else v
                             for v in values]
                         for k, values in classifier_and_grid(name, 1, seed)[1].items()}
                  for name in classifiers},
        "versions": dependency_versions(('numpy', 'scikit-learn')),
    }
    save_metadata(output_dir / "metadata.json", metadata)
    print(f"Saved metrics, figure, and metadata to {output_dir.resolve()}")
    return {"metrics": metrics, "metadata": metadata}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features-dir", type=Path, default=Path("outputs/faces/features"),
                        help="Directory with train_features.npz and test_features.npz")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/task3"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    try:
        run(args.features_dir, args.output_dir, args.seed)
    except (ValueError, OSError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
