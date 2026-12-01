"""Experiment artifact I/O; serialization order and publication policies are explicit."""

import csv
from importlib.metadata import version
import json
from pathlib import Path
import shutil

import numpy as np


def save_metadata(destination: Path, metadata: dict) -> None:
    """Write the original indented JSON representation with one final newline."""
    destination.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def write_metrics(destination: Path, rows: list[dict]) -> None:
    """Preserve first-row field order and the original csv.DictWriter dialect."""
    with destination.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def publish_staged_files(stage: Path, output_dir: Path) -> None:
    """Copy a completed stage, preserving the CIFAKE/face overwrite policy."""
    for source in stage.rglob("*"):
        if source.is_file():
            target = output_dir / source.relative_to(stage)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)


def dependency_versions(names: tuple[str, ...]) -> dict[str, str]:
    """Resolve artifact provenance at run time, in the requested field order."""
    return {name: version(name) for name in names}


def load_features(features_dir: Path) -> tuple[dict, dict]:
    """Read historical train/test NPZ keys and dtypes unchanged, without pickle."""
    features_dir = Path(features_dir)
    splits = []
    for split in ("train", "test"):
        path = features_dir / f"{split}_features.npz"
        if not path.is_file():
            raise FileNotFoundError(f"{path} not found; run src.experiments.feature_comparison first.")
        with np.load(path) as stored:
            splits.append({key: stored[key] for key in stored.files})
    return splits[0], splits[1]
