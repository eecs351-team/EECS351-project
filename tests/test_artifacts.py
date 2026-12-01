"""Published evidence, serialization, and original assertion preservation."""

import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from src.utils.io import publish_staged_files, save_metadata, write_metrics

ROOT = Path(__file__).resolve().parents[1]
BASELINE = json.loads((ROOT / "tests/regression/fixtures/contracts.json").read_text(encoding="utf-8"))


class ArtifactTests(unittest.TestCase):
    def test_published_evidence_is_byte_identical_to_before_refactoring(self):
        for relative, expected in BASELINE["protected_sha256"].items():
            with self.subTest(path=relative):
                self.assertEqual(hashlib.sha256((ROOT / relative).read_bytes()).hexdigest(), expected)

    def test_serialization_preserves_field_order_newline_and_staged_overwrite(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            stage, output = root / "stage", root / "output"
            stage.mkdir()
            output.mkdir()
            metadata = {"labels": {"REAL": 0, "FAKE": 1}, "columns": ["b", "a"]}
            save_metadata(stage / "metadata.json", metadata)
            # write_text uses the platform's normal newline behavior, as before.
            self.assertEqual((stage / "metadata.json").read_text(encoding="utf-8"),
                             json.dumps(metadata, indent=2) + "\n")
            rows = [{"b": 2, "a": 1}, {"b": 4, "a": 3}]
            write_metrics(stage / "metrics.csv", rows)
            with (stage / "metrics.csv").open(newline="", encoding="utf-8") as stream:
                reader = csv.DictReader(stream)
                self.assertEqual(reader.fieldnames, ["b", "a"])
                self.assertEqual(list(reader), [{"b": "2", "a": "1"}, {"b": "4", "a": "3"}])
            (output / "metadata.json").write_text("old", encoding="utf-8")
            (output / "unrelated.txt").write_text("keep", encoding="utf-8")
            publish_staged_files(stage, output)
            self.assertEqual((output / "metadata.json").read_bytes(), (stage / "metadata.json").read_bytes())
            self.assertEqual((output / "unrelated.txt").read_text(encoding="utf-8"), "keep")


if __name__ == "__main__":
    unittest.main()
