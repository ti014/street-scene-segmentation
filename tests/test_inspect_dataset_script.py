"""Run the T05 CLI against valid and damaged pairs and inspect its artifacts."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image


class InspectDatasetScriptTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.data = self.root / "data"
        self.output = self.root / "output"
        self.project = Path(__file__).resolve().parents[1]

    def write_pair(self, split: str, label: int = 7, truncated: bool = False) -> None:
        """Create a real PNG pair, optionally keeping only its image header."""
        image = self.data / "leftImg8bit" / split / "city" / "city_000001_leftImg8bit.png"
        mask = self.data / "gtFine" / split / "city" / "city_000001_gtFine_labelIds.png"
        image.parent.mkdir(parents=True, exist_ok=True)
        mask.parent.mkdir(parents=True, exist_ok=True)
        pixels = np.random.default_rng(42).integers(0, 256, (16, 24, 3), dtype=np.uint8)
        Image.fromarray(pixels).save(image)
        Image.fromarray(np.full((16, 24), label, dtype=np.uint8)).save(mask)
        if truncated:
            image.write_bytes(image.read_bytes()[:60])

    def run_inspection(self, splits: list[str], num_worst: int = 1) -> dict:
        """Exercise the documented CLI and read the final JSON report."""
        result = subprocess.run(
            [sys.executable, "-B", str(self.project / "scripts/inspect_dataset.py"),
             "--root", str(self.data), "--output-dir", str(self.output),
             "--num-samples", "1", "--num-worst", str(num_worst), "--splits", *splits],
            cwd=self.project, capture_output=True, text=True, timeout=40,
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return json.loads((self.output / "summary.json").read_text(encoding="utf-8"))

    def test_valid_pair_generates_samples_with_zero_worst_samples(self) -> None:
        self.write_pair("train")

        report = self.run_inspection(["train"], num_worst=0)

        self.assertEqual(report["splits"][0]["pairs_with_errors"], 0)
        self.assertEqual(len(report["samples"]), 1)
        self.assertTrue((self.output / "samples_01_train.png").is_file())
        self.assertTrue((self.output / "class_distribution.png").is_file())
        self.assertFalse((self.output / "train_ignore_heavy.png").exists())

    def test_entirely_invalid_splits_still_save_error_report(self) -> None:
        self.write_pair("train", label=80)
        self.write_pair("val", truncated=True)

        report = self.run_inspection(["train", "val"])

        self.assertEqual(report["samples"], [])
        self.assertEqual([split["pairs_with_errors"] for split in report["splits"]], [1, 1])
        self.assertIn("outside -1..33", report["splits"][0]["errors"][0]["errors"][0])
        self.assertIn("unreadable file", report["splits"][1]["errors"][0]["errors"][0])
        self.assertFalse((self.output / "train_unlabelled.png").exists())
        self.assertFalse((self.output / "val_unlabelled.png").exists())

    def test_invalid_split_does_not_prevent_valid_split_visualization(self) -> None:
        self.write_pair("train", label=80)
        self.write_pair("val", label=24)

        report = self.run_inspection(["train", "val"])

        self.assertEqual([split["pairs_with_errors"] for split in report["splits"]], [1, 0])
        self.assertEqual(report["samples"], [["val", 0]])
        self.assertTrue((self.output / "samples_01_val.png").is_file())

    def test_fully_ignored_valid_split_keeps_unlabelled_visualization(self) -> None:
        self.write_pair("test", label=0)

        report = self.run_inspection(["test"])

        self.assertEqual(report["splits"][0]["pairs_with_errors"], 0)
        self.assertEqual(report["splits"][0]["fully_ignored_masks"], 1)
        self.assertEqual(report["samples"], [])
        self.assertTrue((self.output / "test_unlabelled.png").is_file())


if __name__ == "__main__":
    unittest.main()
