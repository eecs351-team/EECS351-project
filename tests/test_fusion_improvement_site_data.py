"""Website data checks for the improved fusion presentation."""

import json
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]


class FusionImprovementSiteDataTests(unittest.TestCase):
    def test_generated_data_is_current_and_reports_holdout_best(self):
        result = subprocess.run(
            [sys.executable, "scripts/sync_fusion_improvement_data.py", "--check"],
            cwd=ROOT, capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        data = json.loads((ROOT / "_data/fusion_improvement.json").read_text(encoding="utf-8"))
        self.assertEqual(data["counts"], {"train": 10000, "reference": 2000, "holdout": 2000})
        self.assertEqual(data["best"]["model"], "oof_stack")
        self.assertEqual(data["best"]["split"], "holdout")
        self.assertAlmostEqual(data["best"]["test_accuracy"], 0.836)
        self.assertAlmostEqual(data["best_reference"]["test_accuracy"], 0.824)
        self.assertEqual(len(data["chart_models"]), 8)
        self.assertEqual({row["split"] for row in data["chart_models"]},
                         {"reference", "holdout"})
        self.assertEqual(len(data["pairs"]), 8)


if __name__ == "__main__":
    unittest.main()