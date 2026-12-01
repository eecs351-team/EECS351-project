"""Derive website presentation data from the unchanged published experiment files."""
import argparse
import csv
import hashlib
import json
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ("faces_metrics.csv", "task3_metrics.csv", "faces_metadata.json", "task3_metadata.json")
LABELS = {
    "fft": "FFT band ratios", "dct": "DCT band ratios", "dwt": "DWT band ratios",
    "band": "All 11 band features", "radial": "Radial FFT spectrum",
    "radial_hann": "Hann radial spectrum", "dct_blocks": "Log-DCT blocks",
    "grid": "Spatial grid", "combined": "Combined spectral features",
    "radial_shape": "Hann radial: shape only", "radial_level": "Hann radial: level only",
    "jpeg": "JPEG table control",
}
INTEGER_FIELDS = {"n_features", "n_inputs", "tn", "fp", "fn", "tp"}
TEXT_FIELDS = {"key", "stage", "feature_group", "feature_set", "set_key", "classifier", "clf_key", "best_params"}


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


def prepare():
    features, classifiers = read_rows(SOURCES[0]), read_rows(SOURCES[1])
    face_meta = json.loads((ROOT / "docs/results" / SOURCES[2]).read_text())
    classifier_meta = json.loads((ROOT / "docs/results" / SOURCES[3]).read_text())
    if len(features) != 12 or len(classifiers) != 18:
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
    by_key = {row["key"]: row for row in features}
    progression = [
        {"label": "Balanced chance baseline", "value": 0.5, "display": "50.00%", "kind": "baseline"},
        {"label": "Basic bands + Logistic Regression", "value": by_key["band"]["test_accuracy"], "display": by_key["band"]["accuracy_display"], "kind": "feature"},
        {"label": "Combined features + Logistic Regression", "value": by_key["combined"]["test_accuracy"], "display": by_key["combined"]["accuracy_display"], "kind": "feature"},
        {"label": f"Combined + PCA + {best['classifier']}", "value": best["test_accuracy"], "display": best["accuracy_display"], "kind": "best"},
    ]
    figure_sizes = {}
    for path in list((ROOT / 'docs/figures').rglob('*.png')) + list(ROOT.glob('*.png')):
        with path.open('rb') as image:
            header = image.read(24)
        if header[:8] == b'\x89PNG\r\n\x1a\n':
            width, height = struct.unpack('>II', header[16:24])
            figure_sizes['/' + path.relative_to(ROOT).as_posix()] = {'width': width, 'height': height}
    return {"features": features, "classifiers": classifiers, "best": best,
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
        print("Website data matches all four published source files.")
    else:
        target.parent.mkdir(exist_ok=True)
        target.write_text(rendered, encoding="utf-8")
        print("Updated _data/research.json from published CSV/JSON files.")


if __name__ == "__main__":
    main()
