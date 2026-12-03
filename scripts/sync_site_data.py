"""Derive website presentation data from the unchanged published experiment files."""
import argparse
import csv
import hashlib
import json
import math
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ("faces_metrics.csv", "task3_metrics.csv", "faces_metadata.json", "task3_metadata.json",
           "noise_metrics.csv", "noise_paired_tests.csv", "noise_metadata.json")
LABELS = {
    "fft": "FFT band ratios", "dct": "DCT band ratios", "dwt": "DWT band ratios",
    "band": "All 11 band features", "radial": "Radial FFT spectrum",
    "radial_hann": "Hann radial spectrum", "dct_blocks": "Log-DCT blocks",
    "grid": "Spatial grid", "combined": "Combined spectral features",
    "radial_shape": "Hann radial: shape only", "radial_level": "Hann radial: level only",
    "jpeg": "JPEG table control",
    "noise_level": "Noise level", "noise_nlf": "Noise vs. brightness",
    "noise_stats": "Residual statistics", "noise_acf": "Residual autocorrelation",
    "noise_grid": "Noise level per region", "noise_color": "Color noise",
    "noise_all": "All noise features", "spectral": "Combined spectral features",
    "spectral_noise": "Spectral + noise residual",
}
DESCRIPTIONS = {
    "combined": "Combined spectral features · 1,194 original dimensions · StandardScaler + 100-component PCA",
    "spectral": "Combined spectral features · 1,194 original dimensions · StandardScaler + 100-component PCA",
    "noise_all": "53 noise-residual features · StandardScaler",
    "spectral_noise": ("Combined spectral + noise-residual features · 1,247 original dimensions · "
                       "100 spectral PCA components + 53 standardized noise features"),
}
INTEGER_FIELDS = {"n_features", "n_inputs", "tn", "fp", "fn", "tp"}
TEXT_FIELDS = {"key", "stage", "feature_group", "feature_set", "set_key", "classifier", "clf_key", "best_params",
               "baseline", "candidate", "baseline_key", "candidate_key"}
PAIR_INTEGER_FIELDS = {"baseline_only_correct", "candidate_only_correct"}


def read_rows(name):
    with (ROOT / "docs/results" / name).open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for key, value in tuple(row.items()):
            if key not in TEXT_FIELDS:
                row[key] = int(value) if key in INTEGER_FIELDS else float(value)
        row["label"] = LABELS[row.get("key", row.get("set_key"))]
        for key in ("test_accuracy", "cv_accuracy", "train_accuracy", "precision", "recall", "f1", "roc_auc"):
            if not 0 <= row[key] <= 1:
                raise ValueError(f"Invalid {key} in {name}")
        row["accuracy_display"] = f"{100 * row['test_accuracy']:.2f}%"
        row["auc_display"] = f"{row['roc_auc']:.3f}"
        row["f1_display"] = f"{row['f1']:.3f}"
    return rows


def read_pairs(name):
    with (ROOT / "docs/results" / name).open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for key, value in tuple(row.items()):
            if key not in TEXT_FIELDS:
                row[key] = int(value) if key in PAIR_INTEGER_FIELDS else float(value)
        if not 0 <= row["p_value"] <= 1:
            raise ValueError(f"Invalid p-value in {name}")
        row["p_display"] = "< 0.0001" if row["p_value"] < 1e-4 else f"{row['p_value']:.2g}"
        row["gain_display"] = f"{100 * (row['candidate_accuracy'] - row['baseline_accuracy']):+.2f} points"
    return rows


def prepare():
    features, classifiers = read_rows(SOURCES[0]), read_rows(SOURCES[1])
    face_meta = json.loads((ROOT / "docs/results" / SOURCES[2]).read_text())
    classifier_meta = json.loads((ROOT / "docs/results" / SOURCES[3]).read_text())
    noise, pairs = read_rows(SOURCES[4]), read_pairs(SOURCES[5])
    noise_meta = json.loads((ROOT / "docs/results" / SOURCES[6]).read_text())
    if not (face_meta['seed'] == classifier_meta['seed'] == noise_meta['seed']):
        raise ValueError("Experiment seeds differ; review comparison scope")
    if face_meta['labels'] != noise_meta['labels'] or noise_meta['labels'] != {'REAL': 0, 'FAKE': 1}:
        raise ValueError("Review positive-class and label definitions")
    expected_groups = {'noise_level': 6, 'noise_nlf': 8, 'noise_stats': 6,
                       'noise_acf': 12, 'noise_grid': 16, 'noise_color': 5}
    if {key: len(columns) for key, columns in noise_meta['features'].items()} != expected_groups:
        raise ValueError("Review noise-feature definitions against metadata and implementation")
    if len(features) != 12 or len(classifiers) != 18 or len(noise) != 12 or len(pairs) != 4:
        raise ValueError("Review website narrative when the published experiment set changes")
    if len({row["key"] for row in features}) != len(features):
        raise ValueError("Duplicate feature result")
    best = max(classifiers, key=lambda row: row["test_accuracy"])
    counts = {split: {label: count["processed"] for label, count in values.items()}
              for split, values in face_meta["counts"].items()}
    for split, values in counts.items():
        if values["REAL"] != values["FAKE"] or sum(values.values()) != classifier_meta["counts"][split]:
            raise ValueError("Review balanced baseline and dataset counts")
    for row in classifiers:
        if row["tn"] + row["fp"] != counts["test"]["REAL"] or row["fn"] + row["tp"] != counts["test"]["FAKE"]:
            raise ValueError("Confusion counts do not match test counts")
    noise_counts = {split: {label: count["processed"] for label, count in values.items()}
                    for split, values in noise_meta["counts"].items()}
    if noise_counts != counts:
        raise ValueError("Noise-residual experiment must use the same balanced image counts")
    for row in noise:
        if row["tn"] + row["fp"] != counts["test"]["REAL"] or row["fn"] + row["tp"] != counts["test"]["FAKE"]:
            raise ValueError("Noise confusion counts do not match test counts")
        row["ci_display"] = f"{100 * row['accuracy_ci_low']:.1f}–{100 * row['accuracy_ci_high']:.1f}%"
        total = row['tn'] + row['fp'] + row['fn'] + row['tp']
        if not math.isclose((row['tn'] + row['tp']) / total, row['test_accuracy'], abs_tol=1e-12):
            raise ValueError("Noise accuracy does not match confusion counts")
        if not 0 <= row['accuracy_ci_low'] <= row['test_accuracy'] <= row['accuracy_ci_high'] <= 1:
            raise ValueError("Invalid stored Wilson interval")
        if row['set_key'] == 'spectral_noise' and (row['n_features'], row['n_inputs']) != (1247, 153):
            raise ValueError("Review fusion architecture before updating the website")
    # The noise experiment's spectral rows rerun the classifier comparison's combined rows.
    for row in (r for r in noise if r["set_key"] == "spectral"):
        reference = next(r for r in classifiers if r["set_key"] == "combined" and r["clf_key"] == row["clf_key"])
        if any(row[key] != reference[key] for key in ('test_accuracy', 'roc_auc', 'f1', 'precision', 'recall', 'tn', 'fp', 'fn', 'tp', 'n_inputs')):
            raise ValueError("Noise experiment's spectral baseline does not reproduce the classifier comparison")
    noise_by_key = {f"{row['set_key']}/{row['clf_key']}": row for row in noise}
    for pair in pairs:
        baseline, candidate = (noise_by_key[pair[key]] for key in ('baseline_key', 'candidate_key'))
        net = pair['candidate_only_correct'] - pair['baseline_only_correct']
        total = sum(counts['test'].values())
        if (pair['baseline_accuracy'] != baseline['test_accuracy'] or
                pair['candidate_accuracy'] != candidate['test_accuracy'] or
                not math.isclose(net / total, candidate['test_accuracy'] - baseline['test_accuracy'], abs_tol=1e-12)):
            raise ValueError("Paired counts and model accuracies disagree")
        discordant = pair['candidate_only_correct'] + pair['baseline_only_correct']
        tail = min(pair['candidate_only_correct'], pair['baseline_only_correct'])
        exact_p = min(1.0, 2 * sum(math.comb(discordant, k) for k in range(tail + 1)) / 2 ** discordant)
        if not math.isclose(exact_p, pair['p_value'], rel_tol=1e-10):
            raise ValueError("Stored exact McNemar p-value does not match discordant counts")
    best_spectral = dict(best)
    best = dict(max(classifiers + noise, key=lambda row: row["test_accuracy"]))
    for row in (best, best_spectral):
        row["description"] = DESCRIPTIONS[row["set_key"]]
    noise_best = max((r for r in noise if r["set_key"] == "noise_all"), key=lambda row: row["test_accuracy"])
    by_key = {row["key"]: row for row in features}
    progression = [
        {"label": "Balanced chance baseline", "value": 0.5, "display": "50.00%", "kind": "baseline"},
        {"label": "Basic bands + Logistic Regression", "value": by_key["band"]["test_accuracy"], "display": by_key["band"]["accuracy_display"], "kind": "feature"},
        {"label": "Combined features + Logistic Regression", "value": by_key["combined"]["test_accuracy"], "display": by_key["combined"]["accuracy_display"], "kind": "feature"},
        {"label": f"Combined + PCA + {best_spectral['classifier']}", "value": best_spectral["test_accuracy"], "display": best_spectral["accuracy_display"], "kind": "feature"},
        {"label": f"{best['label']} + {best['classifier']}", "value": best["test_accuracy"], "display": best["accuracy_display"], "kind": "best"},
    ]
    figure_sizes = {}
    for path in sorted((ROOT / 'docs/figures').rglob('*.png')) + sorted(ROOT.glob('*.png')):
        with path.open('rb') as image:
            header = image.read(24)
        if header[:8] == b'\x89PNG\r\n\x1a\n':
            width, height = struct.unpack('>II', header[16:24])
            figure_sizes['/' + path.relative_to(ROOT).as_posix()] = {'width': width, 'height': height}
    return {"features": features, "classifiers": classifiers, "best": best,
            "best_spectral": best_spectral, "noise": noise, "noise_pairs": pairs,
            "noise_best": noise_best,
            "progression": progression, "counts": counts, "totals": classifier_meta["counts"],
            "totals_display": {key: f"{value:,}" for key, value in classifier_meta['counts'].items()},
            "figure_sizes": figure_sizes, "seed": face_meta["seed"], "source_sha256": {
                name: hashlib.sha256((ROOT / "docs/results" / name).read_bytes()).hexdigest()
                for name in SOURCES}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Fail if derived website data needs updating")
    args = parser.parse_args()
    target = ROOT / "_data/research.json"
    rendered = json.dumps(prepare(), indent=2, ensure_ascii=True) + "\n"
    if args.check:
        if not target.exists() or target.read_text(encoding="utf-8") != rendered:
            parser.exit(1, "Website data is stale. Run: python scripts/sync_site_data.py\n")
        print(f"Website data matches all {len(SOURCES)} published source files.")
    else:
        target.parent.mkdir(exist_ok=True)
        target.write_text(rendered, encoding="utf-8")
        print("Updated _data/research.json from published CSV/JSON files.")


if __name__ == "__main__":
    main()
