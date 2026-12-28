"""Proof that checkpoint evaluation reports exact per-class IoU on a labelled split."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch

from scripts.preprocess_cityscapes import preprocess
from src.data import ProcessedCityscapesDataset
from src.evaluation.checkpoint import evaluate_checkpoint, format_markdown
from src.inference.pipeline import CLASS_NAMES
from src.models import UNet

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class EvaluateCheckpointTest(unittest.TestCase):
    def setUp(self) -> None:
        previous_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, previous_threads)
        torch.set_num_threads(2)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        raw, self.data = root / "raw", root / "processed"
        rng = np.random.default_rng(42)
        for split in ("train", "val", "test"):
            for number in range(3):
                name = f"city_{number:06}_000019"
                image = raw / "leftImg8bit" / split / "city" / f"{name}_leftImg8bit.png"
                mask = raw / "gtFine" / split / "city" / f"{name}_gtFine_labelIds.png"
                image.parent.mkdir(parents=True, exist_ok=True)
                mask.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(rng.integers(0, 256, (32, 64, 3), dtype=np.uint8)).save(image)
                Image.fromarray(rng.integers(0, 34, (32, 64), dtype=np.uint8)).save(mask)
        preprocess(raw, self.data, (16, 32), workers=1)
        # Zero weights plus a pedestrian bias predict class 2 everywhere.
        model = UNet(num_classes=4, base_channels=2)
        with torch.no_grad():
            model.head.weight.zero_()
            model.head.bias.copy_(torch.tensor([0., 0., 2., 0.]))
        self.state = {"epoch": 1, "model_state_dict": model.state_dict(),
                      "config": {"classes": CLASS_NAMES, "num_classes": 4, "ignore_index": 255,
                                 "image_size": [16, 32], "base_channels": 2, "loss": "ce_dice"}}
        self.checkpoint = root / "model.pt"
        torch.save(self.state, self.checkpoint)
        masks = [ProcessedCityscapesDataset(self.data, "val", (16, 32))[i][1] for i in range(3)]
        labels = torch.stack(masks)
        self.valid = labels[labels != 255]
        self.support = [int((self.valid == c).sum()) for c in range(4)]

    def test_constant_prediction_gives_known_iou_table(self) -> None:
        report = evaluate_checkpoint(self.checkpoint, self.data, batch_size=2)
        total = len(self.valid)
        self.assertEqual(report["samples"], 3)
        self.assertEqual([row["name"] for row in report["classes"]],
                         ["road", "vehicle", "pedestrian", "background"])
        self.assertEqual([row["support_pixels"] for row in report["classes"]], self.support)
        for row in report["classes"]:
            expected = self.support[2] / total if row["class_id"] == 2 else 0.0
            self.assertAlmostEqual(row["iou"], expected)
        self.assertAlmostEqual(report["miou"], self.support[2] / total / 4)
        self.assertAlmostEqual(report["pixel_accuracy"], self.support[2] / total)
        self.assertEqual([row[2] for row in report["confusion_matrix"]], self.support)
        self.assertIsNone(report["training_record_comparison"])

    def test_training_record_comparison_quantifies_drift(self) -> None:
        first = evaluate_checkpoint(self.checkpoint, self.data)
        matrix = [row[:] for row in first["confusion_matrix"]]
        matrix[2][2] -= 1
        matrix[2][0] += 1
        self.state["history"] = {"val_loss": [first["loss"]], "val_miou": [0.5],
                                 "val_pixel_accuracy": [first["pixel_accuracy"]],
                                 "val_iou": [[0.0] * 4], "val_confusion_matrix": [matrix]}
        torch.save(self.state, self.checkpoint)
        comparison = evaluate_checkpoint(self.checkpoint, self.data)["training_record_comparison"]
        self.assertTrue(comparison["same_valid_pixel_count"])
        self.assertEqual(comparison["confusion_abs_diff_sum"], 2)
        self.assertAlmostEqual(comparison["miou_delta"], first["miou"] - 0.5)
        self.assertEqual(comparison["loss_delta"], 0.0)
        # A subset is not the recorded full split, so it is never compared.
        subset = evaluate_checkpoint(self.checkpoint, self.data, max_samples=1)
        self.assertEqual(subset["samples"], 1)
        self.assertIsNone(subset["training_record_comparison"])

    def test_unlabelled_test_split_and_bad_contract_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "ground truth"):
            evaluate_checkpoint(self.checkpoint, self.data, split="test")
        self.state["config"]["classes"] = {0: "pedestrian", 1: "vehicle", 2: "road", 3: "background"}
        torch.save(self.state, self.checkpoint)
        with self.assertRaisesRegex(ValueError, "class mapping"):
            evaluate_checkpoint(self.checkpoint, self.data)

    def test_markdown_table_lists_every_class_and_miou(self) -> None:
        table = format_markdown(evaluate_checkpoint(self.checkpoint, self.data))
        for name in CLASS_NAMES.values():
            self.assertIn(f"| {name} |", table)
        self.assertIn("| **mIoU** |", table)
        self.assertIn("Pixel Accuracy", table)

    def test_cli_writes_reports_and_refuses_existing_output(self) -> None:
        output = Path(self.tmp.name) / "eval"
        command = [sys.executable, str(PROJECT_ROOT / "scripts/evaluate_checkpoint.py"),
                   "--checkpoint", str(self.checkpoint), "--data-root", str(self.data),
                   "--output-dir", str(output)]
        subprocess.run(command, check=True, capture_output=True, cwd=PROJECT_ROOT)
        report = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
        self.assertEqual(report["split"], "val")
        self.assertIn("| pedestrian |", (output / "metrics.md").read_text(encoding="utf-8"))
        before = (output / "metrics.json").read_bytes()
        rerun = subprocess.run(command, capture_output=True, cwd=PROJECT_ROOT)
        self.assertNotEqual(rerun.returncode, 0)
        self.assertEqual(before, (output / "metrics.json").read_bytes())


if __name__ == "__main__":
    unittest.main()
