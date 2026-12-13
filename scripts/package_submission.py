"""Package code, website, published evidence, and the small offline demo dataset.

Run from any directory: python scripts/package_submission.py
Only the explicit project directories below are considered; local datasets,
environments, secrets, build output, and earlier archives are never included.
"""

import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE_ROOT = "EECS351_Final_Submission"
FOLDERS = (
    "src", "tests", "demo", "docs", "pages", "scripts", "assets",
    "_data", "_includes", "_layouts", "_sass",
)
ROOT_FILES = (
    "README.md", "requirements.txt", "requirements-tested.txt", "demo.py",
    "Gemfile", "Gemfile.lock", "_config.yml", "index.md", "search.md", ".gitignore",
)
SKIP_DIRS = {"__pycache__", ".pytest_cache", "output", ".DS_Store"}


def source_files():
    candidates = [ROOT / name for name in ROOT_FILES if (ROOT / name).is_file()]
    candidates.extend(ROOT.glob("*.png"))
    for folder in FOLDERS:
        candidates.extend((ROOT / folder).rglob("*"))
    for path in sorted(set(candidates)):
        relative = path.relative_to(ROOT)
        if (not path.is_file() or path.is_symlink()
                or any(part in SKIP_DIRS for part in relative.parts)
                or path.suffix.lower() in {".pyc", ".pyo", ".zip"}):
            continue
        if not path.resolve().is_relative_to(ROOT):
            raise ValueError(f"File leaves project directory: {relative}")
        yield path, relative.as_posix()


def main():
    target = ROOT / "submission" / f"{ARCHIVE_ROOT}.zip"
    target.parent.mkdir(exist_ok=True)
    entries = list(source_files())
    names = {name for _, name in entries}
    required = {"README.md", "requirements.txt", "demo/run_demo.py",
                "demo/sample_faces/sources.csv", "src/features/noise.py",
                "docs/results/fusion_improvement_metrics.csv"}
    if required - names:
        raise ValueError(f"Required files missing: {sorted(required - names)}")
    samples = [name for name in names if name.startswith("demo/sample_faces/")
               and name.endswith(".jpg")]
    if len(samples) != 10:
        raise ValueError(f"Expected 10 demo JPEGs, found {len(samples)}")
    manifest = {
        "website": "https://eecs351-team.github.io/EECS351-project/",
        "demo_command": "python demo/run_demo.py",
        "data_note": "10 sample faces only; full public datasets are linked in README.md.",
        "files": [],
    }
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED,
                         compresslevel=9) as archive:
        for path, name in entries:
            payload = path.read_bytes()
            archive.writestr(f"{ARCHIVE_ROOT}/{name}", payload)
            manifest["files"].append({"path": name, "bytes": len(payload),
                                      "sha256": hashlib.sha256(payload).hexdigest()})
        archive.writestr(f"{ARCHIVE_ROOT}/SUBMISSION_MANIFEST.json",
                         json.dumps(manifest, indent=2) + "\n")
    with zipfile.ZipFile(target) as archive:
        bad = archive.testzip()
        if bad:
            raise ValueError(f"Corrupt ZIP member: {bad}")
        for entry in manifest["files"]:
            payload = archive.read(f"{ARCHIVE_ROOT}/{entry['path']}")
            if hashlib.sha256(payload).hexdigest() != entry["sha256"]:
                raise ValueError(f"ZIP hash mismatch: {entry['path']}")
    print(f"Created: {target}")
    print(f"Files: {len(entries)} + manifest; demo JPEGs: {len(samples)}")
    print(f"ZIP size: {target.stat().st_size / 1_000_000:.2f} MB")
    print(f"SHA-256: {hashlib.sha256(target.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
