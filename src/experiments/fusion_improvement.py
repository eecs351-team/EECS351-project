"""Search block-aware fusion improvements with a disjoint face holdout."""

import argparse
import json
from pathlib import Path
import random
import time

import numpy as np
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from ..config import LABELS
from ..data.face_parquet import iter_faces, iter_selected_faces
from ..evaluation.metrics import classification_metrics, scores
from ..evaluation.statistics import mcnemar_exact, wilson_interval
from ..features.advanced_spectral import ADVANCED_SPECTRAL_COLUMNS, extract_advanced_spectral
from ..features.noise import (MULTISCALE_NOISE_COLUMNS, NOISE_COLUMNS, NOISE_GROUPS,
                              extract_noise, gray_from_rgb, multiscale_noise)
from ..features.registry import COMBINED, extract_all
from ..models.fusion_search import (cross_validated_metrics, cross_validated_scores,
                                    make_block_pipeline, search_rbf_fusion)
from ..utils.cli import positive_int
from ..utils.io import dependency_versions, save_metadata, write_metrics



def _spectral_matrix(stored: dict) -> np.ndarray:
    return np.hstack([stored[name] for name in COMBINED])


def _noise_vector(groups: dict[str, np.ndarray]) -> np.ndarray:
    return np.hstack([groups[name] for name in NOISE_GROUPS])


def load_cached_spectral(features_dir: Path) -> tuple[dict, dict]:
    splits = []
    for split in ("train", "test"):
        path = features_dir / f"{split}_features.npz"
        if not path.is_file():
            raise FileNotFoundError(f"{path} not found; run the feature comparison first.")
        with np.load(path) as stored:
            data = {key: stored[key] for key in stored.files}
        data["spectral"] = _spectral_matrix(data)
        splits.append(data)
    return splits[0], splits[1]


def subset_cached(data: dict, per_class: int, seed: int, tag: str) -> dict:
    """Select a deterministic, balanced subset while preserving cached rows."""
    indices = []
    for label in LABELS.values():
        candidates = np.flatnonzero(data["labels"] == label).tolist()
        if len(candidates) < per_class:
            raise ValueError(f"{tag}: requested {per_class} per class, found {len(candidates)}")
        random.Random(f"{seed}:{tag}:{label}").shuffle(candidates)
        indices.extend(candidates[:per_class])
    indices = np.asarray(indices)
    return {key: value[indices] for key, value in data.items()}


def _save_split(path: Path, data: dict) -> None:
    np.savez_compressed(
        path, records=data["records"], labels=data["labels"], spectral=data["spectral"],
        noise=data["noise"], advanced_spectral=data["advanced_spectral"],
        multiscale_noise=data["multiscale_noise"],
    )


def _load_extra_split(path: Path) -> dict:
    with np.load(path) as stored:
        return {key: stored[key] for key in stored.files}


def _validate_cached_split(data: dict, records: np.ndarray, tag: str) -> None:
    if not np.array_equal(data["records"], records):
        raise ValueError(f"Cached {tag} features do not match the requested records; "
                         "rerun with --force-rebuild.")


def extract_selected_extras(shard: Path, records: np.ndarray, tag: str) -> dict:
    """Decode selected records and extract advanced spectral/noise descriptors."""
    report = {}
    arrays = {key: [] for key in ("records", "labels", "advanced_spectral", "noise",
                                  "multiscale_noise")}
    start = time.perf_counter()
    for index, (record, label, rgb, _) in enumerate(
            iter_selected_faces(shard, records, report, color=True)):
        gray = gray_from_rgb(rgb)
        noise_groups = extract_noise(rgb)
        arrays["records"].append(record)
        arrays["labels"].append(label)
        arrays["advanced_spectral"].append(extract_advanced_spectral(gray))
        arrays["noise"].append(_noise_vector(noise_groups))
        arrays["multiscale_noise"].append(multiscale_noise(rgb))
        if (index + 1) % 1000 == 0:
            print(f"  {tag}: {index + 1} images ({time.perf_counter() - start:.0f} s)",
                  flush=True)
    result = {key: np.asarray(value) for key, value in arrays.items()}
    result["report"] = report
    print(f"{tag}: extracted {len(result['labels'])} images", flush=True)
    return result


def extract_disjoint_holdout(shard: Path, excluded_records: set[str], per_class: int,
                             seed: int) -> dict:
    """Extract full spectral plus new descriptors from records unused by the old test."""
    report = {}
    arrays = {key: [] for key in ("records", "labels", "spectral", "advanced_spectral",
                                  "noise", "multiscale_noise")}
    start = time.perf_counter()
    for index, (record, label, rgb, _) in enumerate(
            iter_faces(shard, "holdout", per_class, seed, report, color=True,
                       excluded_records=excluded_records)):
        gray = gray_from_rgb(rgb)
        groups = extract_all(gray)
        arrays["records"].append(record)
        arrays["labels"].append(label)
        arrays["spectral"].append(np.hstack([groups[name] for name in COMBINED]))
        arrays["advanced_spectral"].append(extract_advanced_spectral(gray))
        arrays["noise"].append(_noise_vector(extract_noise(rgb)))
        arrays["multiscale_noise"].append(multiscale_noise(rgb))
        if (index + 1) % 500 == 0:
            print(f"  holdout: {index + 1} images ({time.perf_counter() - start:.0f} s)",
                  flush=True)
    result = {key: np.asarray(value) for key, value in arrays.items()}
    result["report"] = report
    print(f"holdout: extracted {len(result['labels'])} images", flush=True)
    return result


def merge_cached_and_extras(cached: dict, extras: dict) -> dict:
    if not np.array_equal(cached["records"], extras["records"]):
        raise ValueError("Cached spectral and extracted records are not aligned.")
    if not np.array_equal(cached["labels"], extras["labels"]):
        raise ValueError("Cached spectral and extracted labels are not aligned.")
    return {
        "records": cached["records"], "labels": cached["labels"],
        "spectral": cached["spectral"], "noise": extras["noise"],
        "advanced_spectral": extras["advanced_spectral"],
        "multiscale_noise": extras["multiscale_noise"],
    }


def combined_matrices(data: dict, rich: bool = False) -> tuple[np.ndarray, np.ndarray]:
    wide = data["spectral"]
    residual = data["noise"]
    if rich:
        wide = np.hstack([wide, data["advanced_spectral"]])
        residual = np.hstack([residual, data["multiscale_noise"]])
    return wide, residual


def _pipeline_with_params(n_wide: int, n_residual: int, components: int,
                          whiten: bool, weight: float, params: dict,
                          seed: int) -> object:
    model = make_block_pipeline(n_wide, n_residual, components, whiten, weight, seed,
                                C=float(params["C"]), gamma=float(params["gamma"]))
    model.set_params(features__residual__weight__weight=float(weight))
    return model


def _simple_pipeline_params(estimator) -> dict:
    features = estimator.named_steps["features"]
    blocks = {name: transformer for name, transformer, _ in features.transformers}
    wide_pca = blocks["wide"].named_steps["pca"]
    residual_weight = blocks["residual"].named_steps["weight"]
    classifier = estimator.named_steps["clf"]
    return {
        "C": float(classifier.C),
        "gamma": float(classifier.gamma),
        "components": int(wide_pca.n_components),
        "whiten": bool(wide_pca.whiten),
        "residual_weight": float(residual_weight.weight),
    }


def _assess_model(name: str, description: str, estimator, train: dict,
                  evaluations: dict[str, dict], seed: int, repeats: int,
                  rich: bool = False) -> tuple[list, dict]:
    train_wide, train_residual = combined_matrices(train, rich=rich)
    x_train = np.hstack([train_wide, train_residual])
    y_train = train["labels"]
    cv = cross_validated_metrics(estimator, x_train, y_train, seed=seed, repeats=repeats)
    fitted = clone(estimator).fit(x_train, y_train)
    rows, predictions = [], {}
    for split, data in evaluations.items():
        wide, residual = combined_matrices(data, rich=rich)
        x_test = np.hstack([wide, residual])
        predicted = fitted.predict(x_test)
        metric_fields, _ = classification_metrics(
            data["labels"], predicted, scores(fitted, x_test))
        ci_low, ci_high = wilson_interval(
            int(np.sum(predicted == data["labels"])), len(data["labels"]))
        rows.append({
            "model": name, "split": split, "description": description,
            **cv, **metric_fields,
            "accuracy_ci_low": ci_low, "accuracy_ci_high": ci_high,
        })
        predictions[split] = predicted
    return rows, predictions


def _stack_model(train: dict, evaluations: dict[str, dict], spectral_components: int,
                 rich_estimator, seed: int, repeats: int) -> tuple[list, dict, dict]:
    """Fit spectral/residual/rich base models and a logistic OOF meta-learner."""
    spectral, noise = combined_matrices(train, rich=False)
    rich_wide, rich_residual = combined_matrices(train, rich=True)
    rich = np.hstack([rich_wide, rich_residual])
    y = train["labels"]
    base_specs = [
        ("spectral", make_pipeline(
            StandardScaler(),
            PCA(n_components=spectral_components, random_state=seed),
            SVC(C=10.0, gamma=0.001)), spectral),
        ("noise", make_pipeline(StandardScaler(), SVC(C=10.0, gamma=1 / 53)), noise),
        ("rich", clone(rich_estimator), rich),
    ]
    oof = np.column_stack([
        cross_validated_scores(estimator, x, y, seed) for _, estimator, x in base_specs
    ])
    meta = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))
    cv = cross_validated_metrics(meta, oof, y, seed=seed, repeats=repeats)
    fitted_bases = [clone(estimator).fit(x, y) for _, estimator, x in base_specs]
    fitted_meta = clone(meta).fit(oof, y)
    rows, predictions = [], {}
    for split, data in evaluations.items():
        test_columns = []
        for (base_name, _, _), fitted in zip(base_specs, fitted_bases):
            if base_name == "spectral":
                x_test = data["spectral"]
            elif base_name == "noise":
                x_test = data["noise"]
            else:
                wide, residual = combined_matrices(data, rich=True)
                x_test = np.hstack([wide, residual])
            test_columns.append(scores(fitted, x_test))
        meta_x = np.column_stack(test_columns)
        predicted = fitted_meta.predict(meta_x)
        metric_fields, _ = classification_metrics(
            data["labels"], predicted, fitted_meta.predict_proba(meta_x)[:, 1])
        ci_low, ci_high = wilson_interval(
            int(np.sum(predicted == data["labels"])), len(data["labels"]))
        rows.append({"model": "oof_stack", "split": split,
                     "description": "OOF stack of spectral, noise, and rich RBF SVMs",
                     **cv, **metric_fields,
                     "accuracy_ci_low": ci_low, "accuracy_ci_high": ci_high})
        predictions[split] = predicted
    params = {
        "spectral": {"C": 10.0, "gamma": 0.001, "pca_components": spectral_components},
        "noise": {"C": 10.0, "gamma": 1 / 53},
        "meta": {"classifier": "LogisticRegression", "C": 1.0},
    }
    return rows, predictions, params


def _paired_rows(predictions: dict[str, dict[str, np.ndarray]], evaluations: dict,
                 candidates=("block_aware", "pca_weight_tuned", "rich_features", "oof_stack")):
    rows = []
    baseline = predictions["published_baseline"]
    for split in evaluations:
        y = evaluations[split]["labels"]
        base_correct = baseline[split] == y
        for name in candidates:
            if name not in predictions:
                continue
            candidate_correct = predictions[name][split] == y
            result = mcnemar_exact(base_correct, candidate_correct)
            rows.append({
                "split": split, "baseline": "published_baseline", "candidate": name,
                "baseline_accuracy": float(np.mean(base_correct)),
                "candidate_accuracy": float(np.mean(candidate_correct)),
                "baseline_only_correct": result["first_only_correct"],
                "candidate_only_correct": result["second_only_correct"],
                "p_value": result["p_value"],
            })
    return rows


def run(train_file: Path, test_file: Path, spectral_dir: Path, output_dir: Path,
        train_per_class: int = 5000, reference_per_class: int = 1000,
        holdout_per_class: int = 1000, seed: int = 42, cv_repeats: int = 1,
        force_rebuild: bool = False) -> dict:
    train_file, test_file = Path(train_file).resolve(), Path(test_file).resolve()
    output_dir = Path(output_dir).resolve()
    features_dir = output_dir / "features"
    features_dir.mkdir(parents=True, exist_ok=True)
    train_cached, reference_cached = load_cached_spectral(Path(spectral_dir))
    train_cached = subset_cached(train_cached, train_per_class, seed, "train")
    reference_cached = subset_cached(reference_cached, reference_per_class, seed, "reference")

    def prepare_cached(cached: dict, shard: Path, tag: str) -> dict:
        path = features_dir / f"{tag}_features.npz"
        extras = None
        if path.is_file() and not force_rebuild:
            candidate = _load_extra_split(path)
            try:
                _validate_cached_split(candidate, cached["records"], tag)
                extras = candidate
                print(f"{tag}: reusing {path}", flush=True)
            except ValueError as error:
                print(f"{tag}: rebuilding cache ({error})", flush=True)
        if extras is None:
            extras = extract_selected_extras(shard, cached["records"], tag)
            extras.pop("report", None)
            _save_split(path, {**cached, **extras, "records": cached["records"],
                               "labels": cached["labels"], "spectral": cached["spectral"]})
        return merge_cached_and_extras(cached, extras)

    train = prepare_cached(train_cached, train_file, "train")
    reference = prepare_cached(reference_cached, test_file, "reference")
    excluded = set(reference["records"].tolist())
    holdout_path = features_dir / "holdout_features.npz"
    holdout = None
    if holdout_path.is_file() and not force_rebuild:
        candidate = _load_extra_split(holdout_path)
        if (len(candidate["labels"]) == 2 * holdout_per_class
                and not set(candidate["records"].tolist()) & excluded):
            holdout = candidate
            print(f"holdout: reusing {holdout_path}", flush=True)
    if holdout is None:
        holdout = extract_disjoint_holdout(test_file, excluded, holdout_per_class, seed)
        holdout.pop("report", None)
        _save_split(holdout_path, holdout)
    evaluations = {"reference": reference, "holdout": holdout}

    train_wide, train_noise = combined_matrices(train, rich=False)
    x_train = np.hstack([train_wide, train_noise])
    y_train = train["labels"]
    published_gamma = 0.1 / (100 + train_noise.shape[1])
    baseline = make_block_pipeline(train_wide.shape[1], train_noise.shape[1], 100,
                                   False, 1.0, seed, C=100.0, gamma=published_gamma)

    print("Stage 1: tuning block-aware C/gamma/residual weight", flush=True)
    search = search_rbf_fusion(x_train, y_train, train_wide.shape[1], train_noise.shape[1],
                               seed=seed, components=100, repeats=cv_repeats,
                               C_values=(10.0, 30.0, 100.0, 300.0),
                               gamma_scales=(0.03, 0.05, 0.1, 0.2))
    print(f"  best CV {search.cv_accuracy:.4f}, params {search.best_params}", flush=True)

    print("Stage 2: comparing PCA dimensions and whitening", flush=True)
    pca_rows = []
    tuned = search.best_params
    best_pca = None
    for components in (64, 100, 160):
        if components >= min(np.bincount(y_train).min(), train_wide.shape[1]):
            continue
        for whiten in (False, True):
            model = _pipeline_with_params(
                train_wide.shape[1], train_noise.shape[1], components, whiten, 1.0,
                tuned, seed)
            result = cross_validated_metrics(model, x_train, y_train, seed, cv_repeats)
            row = {"components": components, "whiten": whiten, **result}
            pca_rows.append(row)
            if best_pca is None or row["cv_accuracy"] > best_pca["cv_accuracy"]:
                best_pca = row
    if best_pca is None:
        raise ValueError("No PCA configuration fit the training sample size.")

    print("Stage 3: comparing residual-block weights", flush=True)
    weight_rows = []
    best_weight = None
    for weight in (0.5, 0.75, 1.0, 1.25, 1.5, 2.0):
        model = _pipeline_with_params(
            train_wide.shape[1], train_noise.shape[1], best_pca["components"],
            best_pca["whiten"], weight, tuned, seed)
        result = cross_validated_metrics(model, x_train, y_train, seed, cv_repeats)
        row = {"residual_weight": weight, **result}
        weight_rows.append(row)
        if best_weight is None or row["cv_accuracy"] > best_weight["cv_accuracy"]:
            best_weight = row
    selected_model = _pipeline_with_params(
        train_wide.shape[1], train_noise.shape[1], best_pca["components"],
        best_pca["whiten"], best_weight["residual_weight"], tuned, seed)

    print("Stage 4: evaluating angular + multiscale residual features", flush=True)
    rich_wide, rich_residual = combined_matrices(train, rich=True)
    rich_x = np.hstack([rich_wide, rich_residual])
    rich_search = search_rbf_fusion(
        rich_x, y_train, rich_wide.shape[1], rich_residual.shape[1], seed=seed,
        components=min(160, rich_wide.shape[1]), whiten=best_pca["whiten"],
        repeats=cv_repeats, C_values=(10.0, 100.0, 300.0),
        gamma_scales=(0.03, 0.05, 0.1, 0.2))
    print(f"  rich best CV {rich_search.cv_accuracy:.4f}, "
          f"params {rich_search.best_params}", flush=True)

    print("Stage 5: fitting out-of-fold stack", flush=True)
    all_rows, predictions, params = [], {}, {}
    model_specs = (
        ("published_baseline", "published concatenation, PCA100, RBF SVM", baseline),
        ("block_aware", "searched concatenation with block-aware preprocessing",
         search.estimator),
        ("pca_weight_tuned", "selected PCA dimension, whitening, and residual weight",
         selected_model),
        ("rich_features", "angular spectral + multiscale residual features",
         rich_search.estimator),
    )
    for name, description, estimator in model_specs:
        rich = name == "rich_features"
        rows, model_predictions = _assess_model(
            name, description, estimator, train, evaluations, seed, cv_repeats, rich)
        all_rows.extend(rows)
        predictions[name] = model_predictions
        params[name] = {"params": _simple_pipeline_params(estimator)}
    stack_rows, stack_predictions, stack_params = _stack_model(
        train, evaluations, best_pca["components"], rich_search.estimator, seed, cv_repeats)
    all_rows.extend(stack_rows)
    predictions["oof_stack"] = stack_predictions
    params["oof_stack"] = stack_params

    paired = _paired_rows(predictions, evaluations)
    write_metrics(output_dir / "metrics.csv", all_rows)
    write_metrics(output_dir / "paired_tests.csv", paired)
    write_metrics(output_dir / "pca_sweep.csv", pca_rows)
    write_metrics(output_dir / "weight_sweep.csv", weight_rows)
    (output_dir / "holdout_records.json").write_text(
        json.dumps({"excluded_reference_records": sorted(excluded),
                    "holdout_records": holdout["records"].tolist()}, indent=2) + "\n",
        encoding="utf-8")
    metadata = {
        "train_file": train_file.name, "test_file": test_file.name,
        "spectral_dir": str(Path(spectral_dir).resolve()), "seed": seed,
        "counts": {"train": int(len(train["labels"])),
                   "reference": int(len(reference["labels"])),
                   "holdout": int(len(holdout["labels"]))},
        "stack_cv_note": ("Meta-CV uses out-of-fold base scores; it is an approximate "
                          "estimate, while reference and holdout predictions use bases "
                          "refitted on all training rows."),
        "protocol": ("All tuning uses repeated stratified CV on train only. Reference is the "
                     f"previously inspected {2 * reference_per_class:,}-image test set. Holdout contains disjoint "
                     "unused records from the same test shard and is never used for selection."),
        "feature_dimensions": {
            "spectral": int(train["spectral"].shape[1]),
            "noise": int(train["noise"].shape[1]),
            "advanced_spectral": int(train["advanced_spectral"].shape[1]),
            "multiscale_noise": int(train["multiscale_noise"].shape[1]),
        },
        "feature_columns": {
            "advanced_spectral": list(ADVANCED_SPECTRAL_COLUMNS),
            "noise": {key: list(value) for key, value in NOISE_COLUMNS.items()},
            "multiscale_noise": list(MULTISCALE_NOISE_COLUMNS),
        },
        "selected": {"block_search": tuned, "pca": best_pca, "weight": best_weight,
                     "rich_search": rich_search.best_params,
                     "stack": stack_params, "params": params},
        "versions": dependency_versions(("numpy", "scipy", "PyWavelets", "Pillow",
                                         "scikit-learn")),
    }
    save_metadata(output_dir / "metadata.json", metadata)
    print(f"Saved fusion improvement results to {output_dir}", flush=True)
    return {"metrics": all_rows, "paired": paired, "metadata": metadata}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-file", type=Path,
                        default=Path("datasets/140k/validation-00000-of-00002.parquet"))
    parser.add_argument("--test-file", type=Path,
                        default=Path("datasets/140k/test-00000-of-00002.parquet"))
    parser.add_argument("--spectral-dir", type=Path, default=Path("outputs/faces/features"))
    parser.add_argument("--output-dir", type=Path,
                        default=Path("outputs/fusion_improvement"))
    parser.add_argument("--train-per-class", type=positive_int, default=5000)
    parser.add_argument("--reference-per-class", type=positive_int, default=1000)
    parser.add_argument("--holdout-per-class", type=positive_int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cv-repeats", type=positive_int, default=1)
    parser.add_argument("--force-rebuild", action="store_true")
    args = parser.parse_args(argv)
    try:
        run(args.train_file, args.test_file, args.spectral_dir, args.output_dir,
            args.train_per_class, args.reference_per_class, args.holdout_per_class,
            args.seed, args.cv_repeats, args.force_rebuild)
    except (ValueError, OSError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
