"""Derive website data for the advanced fusion follow-up experiment."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    "fusion_improvement_metrics.csv",
    "fusion_improvement_paired_tests.csv",
    "fusion_improvement_metadata.json",
    "fusion_improvement_pca_sweep.csv",
    "fusion_improvement_weight_sweep.csv",
)
MODEL_LABELS = {
    "published_baseline": "Published-style baseline",
    "block_aware": "Block-aware tuning",
    "pca_weight_tuned": "PCA and weight tuning",
    "rich_features": "Angular + multiscale features",
    "oof_stack": "OOF spectral / noise / rich stack",
}
SPLIT_LABELS = {
    "reference": "Previously inspected reference",
    "holdout": "Disjoint holdout",
}
CHART_MODELS = ("published_baseline", "block_aware", "rich_features", "oof_stack")
TEXT_FIELDS = {"model", "split", "description", "baseline", "candidate"}
INTEGER_FIELDS = {"tn", "fp", "fn", "tp"}
PAIR_INTEGER_FIELDS = {"baseline_only_correct", "candidate_only_correct"}


def read_metrics(name):
    with (ROOT / "docs/results" / name).open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for key, value in tuple(row.items()):
            if key not in TEXT_FIELDS:
                row[key] = int(value) if key in INTEGER_FIELDS else float(value)
        row["model_label"] = MODEL_LABELS[row["model"]]
        row["split_label"] = SPLIT_LABELS[row["split"]]
        row["accuracy_display"] = f"{100 * row['test_accuracy']:.2f}%"
        row["cv_accuracy_display"] = f"{100 * row['cv_accuracy']:.2f}%"
        row["auc_display"] = f"{row['roc_auc']:.3f}"
        row["f1_display"] = f"{row['f1']:.3f}"
        row["ci_display"] = (
            f"{100 * row['accuracy_ci_low']:.1f}-{100 * row['accuracy_ci_high']:.1f}%"
        )
        if not 0 <= row["test_accuracy"] <= 1 or not 0 <= row["cv_accuracy"] <= 1:
            raise ValueError(f"Invalid accuracy in {name}")
        if row["tn"] + row["fp"] + row["fn"] + row["tp"] != 2000:
            raise ValueError(f"Unexpected confusion totals in {name}")
    return rows


def read_pairs(name):
    with (ROOT / "docs/results" / name).open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for key, value in tuple(row.items()):
            if key not in TEXT_FIELDS | {"split"}:
                row[key] = int(value) if key in PAIR_INTEGER_FIELDS else float(value)
        row["baseline_label"] = MODEL_LABELS[row["baseline"]]
        row["candidate_label"] = MODEL_LABELS[row["candidate"]]
        row["split_label"] = SPLIT_LABELS[row["split"]]
        row["gain_display"] = (
            f"{100 * (row['candidate_accuracy'] - row['baseline_accuracy']):+.2f} points"
        )
        row["p_display"] = "< 0.0001" if row["p_value"] < 1e-4 else f"{row['p_value']:.2g}"
        if not 0 <= row["p_value"] <= 1:
            raise ValueError(f"Invalid p-value in {name}")
    return rows


def read_sweep(name):
    with (ROOT / "docs/results" / name).open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for key, value in tuple(row.items()):
            if key not in {"whiten"}:
                row[key] = float(value)
            else:
                row[key] = value.lower() == "true"
        row["cv_accuracy_display"] = f"{100 * row['cv_accuracy']:.2f}%"
    return rows


def prepare():
    models = read_metrics(SOURCES[0])
    pairs = read_pairs(SOURCES[1])
    metadata = json.loads((ROOT / "docs/results" / SOURCES[2]).read_text(encoding="utf-8"))
    pca_sweep = read_sweep(SOURCES[3])
    weight_sweep = read_sweep(SOURCES[4])
    if len(models) != 10:
        raise ValueError("Expected five models on reference and holdout")
    if {row["split"] for row in models} != {"reference", "holdout"}:
        raise ValueError("Unexpected improvement split")
    if metadata["counts"] != {"train": 10000, "reference": 2000, "holdout": 2000}:
        raise ValueError("Unexpected improvement sample counts")
    expected_dimensions = {"spectral": 1194, "noise": 53,
                           "advanced_spectral": 63, "multiscale_noise": 56}
    if metadata["feature_dimensions"] != expected_dimensions:
        raise ValueError("Review advanced feature dimensions before updating the website")
    by_key = {(row["model"], row["split"]): row for row in models}
    best = dict(by_key[("oof_stack", "holdout")])
    best_reference = dict(by_key[("oof_stack", "reference")])
    baseline_holdout = dict(by_key[("published_baseline", "holdout")])
    baseline_reference = dict(by_key[("published_baseline", "reference")])
    chart_models = [dict(by_key[(model, split)])
                    for split in ("holdout", "reference") for model in CHART_MODELS]
    for pair in pairs:
        baseline = by_key[(pair["baseline"], pair["split"])]
        candidate = by_key[(pair["candidate"], pair["split"])]
        if pair["baseline_accuracy"] != baseline["test_accuracy"]:
            raise ValueError("Paired baseline accuracy does not match metrics")
        if pair["candidate_accuracy"] != candidate["test_accuracy"]:
            raise ValueError("Paired candidate accuracy does not match metrics")
        expected_gain = candidate["test_accuracy"] - baseline["test_accuracy"]
        observed = (pair["candidate_only_correct"] - pair["baseline_only_correct"]) / 2000
        if not math.isclose(expected_gain, observed, abs_tol=1e-12):
            raise ValueError("Paired gain does not match confusion counts")
    best["description"] = metadata["selected"]["stack"]
    best_reference["description"] = metadata["selected"]["stack"]
    return {
        "models": models,
        "chart_models": chart_models,
        "pairs": pairs,
        "pca_sweep": pca_sweep,
        "weight_sweep": weight_sweep,
        "best": best,
        "best_reference": best_reference,
        "baseline_holdout": baseline_holdout,
        "baseline_reference": baseline_reference,
        "counts": metadata["counts"],
        "counts_display": {key: f"{value:,}" for key, value in metadata["counts"].items()},
        "feature_dimensions": metadata["feature_dimensions"],
        "selected": metadata["selected"],
        "seed": metadata["seed"],
        "protocol": metadata["protocol"],
        "stack_cv_note": metadata["stack_cv_note"],
        "source_sha256": {
            name: hashlib.sha256((ROOT / "docs/results" / name).read_bytes()).hexdigest()
            for name in SOURCES
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true",
                        help="Fail if the derived improvement data needs updating")
    args = parser.parse_args()
    target = ROOT / "_data/fusion_improvement.json"
    rendered = json.dumps(prepare(), indent=2, ensure_ascii=True) + "\n"
    if args.check:
        if not target.exists() or target.read_text(encoding="utf-8") != rendered:
            parser.exit(1, "Improvement website data is stale. "
                           "Run: python scripts/sync_fusion_improvement_data.py\n")
        print(f"Improvement website data matches all {len(SOURCES)} source files.")
    else:
        target.parent.mkdir(exist_ok=True)
        target.write_text(rendered, encoding="utf-8")
        print("Updated _data/fusion_improvement.json from published experiment files.")


if __name__ == "__main__":
    main()