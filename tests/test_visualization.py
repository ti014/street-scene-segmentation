"""Proof that E02 figures show the stored ground truth and the evaluated prediction."""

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
from src.data import IGNORE_INDEX, ProcessedCityscapesDataset
from src.data.inspection import CLASS_COLORS, colorize_mask
from src.evaluation.checkpoint import evaluate_checkpoint
from src.evaluation.visualization import (
    ERROR_COLORS, PANEL_FILES, error_map, render_comparison, sample_scores,
    select_indices, visualize_checkpoint,
)
from src.inference.pipeline import CLASS_NAMES
from src.models import UNet

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class PanelTest(unittest.TestCase):
    def setUp(self) -> None:
        self.target = np.array([[0, 1, 2, 3, IGNORE_INDEX]], dtype=np.uint8)
        self.prediction = np.array([[0, 2, 2, 0, 1]], dtype=np.uint8)

    def test_error_map_marks_correct_wrong_and_ignored_pixels(self) -> None:
        colors = [tuple(pixel) for pixel in error_map(self.target, self.prediction)[0]]
        self.assertEqual(colors, [ERROR_COLORS["correct"], ERROR_COLORS["wrong"], ERROR_COLORS["correct"],
                                  ERROR_COLORS["wrong"], ERROR_COLORS["ignore"]])

    def test_sample_scores_exclude_ignore_and_match_hand_counts(self) -> None:
        scores = sample_scores(self.target, self.prediction)
        self.assertEqual((scores["valid_pixels"], scores["ignore_pixels"]), (4, 1))
        self.assertAlmostEqual(scores["pixel_accuracy"], 0.5)
        # road: TP1 / (GT1 + pred2 - 1); vehicle: never predicted; pedestrian: TP1 / (1 + 2 - 1).
        self.assertEqual(scores["iou"], {"road": 0.5, "vehicle": 0.0, "pedestrian": 0.5, "background": 0.0})
        self.assertAlmostEqual(scores["miou"], 0.25)

    def test_invalid_labels_and_shapes_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "prediction"):
            error_map(self.target, np.full_like(self.target, IGNORE_INDEX))
        with self.assertRaisesRegex(ValueError, "target"):
            sample_scores(np.full_like(self.target, 7), self.prediction)
        with self.assertRaisesRegex(ValueError, "same shape"):
            error_map(self.target, self.prediction[:, :2])

    def test_comparison_figure_has_six_panels_and_class_legend(self) -> None:
        image = np.zeros((*self.target.shape, 3), dtype=np.uint8)
        figure = render_comparison(image, self.target, self.prediction, "sample")
        titles = [axis.get_title(loc="left") for axis in figure.axes]
        self.assertEqual(titles[:3], ["Image", "Ground truth", "Prediction"])
        self.assertEqual(len(titles), 6)
        legend = [text.get_text() for text in figure.legends[0].get_texts()]
        self.assertEqual(legend, [*CLASS_NAMES.values(), "ignore"])


class VisualizeCheckpointTest(unittest.TestCase):
    def setUp(self) -> None:
        previous_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, previous_threads)
        torch.set_num_threads(2)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        raw, self.data = self.root / "raw", self.root / "processed"
        rng = np.random.default_rng(7)
        for split in ("train", "val", "test"):
            for number in range(5):
                name = f"city_{number:06}_000019"
                image = raw / "leftImg8bit" / split / "city" / f"{name}_leftImg8bit.png"
                mask = raw / "gtFine" / split / "city" / f"{name}_gtFine_labelIds.png"
                image.parent.mkdir(parents=True, exist_ok=True)
                mask.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(rng.integers(0, 256, (32, 64, 3), dtype=np.uint8)).save(image)
                Image.fromarray(rng.integers(0, 34, (32, 64), dtype=np.uint8)).save(mask)
        preprocess(raw, self.data, (16, 32), workers=1)
        # Seeded random weights give mixed per-pixel classes, unlike a constant model.
        torch.manual_seed(0)
        model = UNet(num_classes=4, base_channels=2)
        self.state = {"epoch": 3, "model_state_dict": model.state_dict(),
                      "config": {"classes": CLASS_NAMES, "num_classes": 4, "ignore_index": 255,
                                 "image_size": [16, 32], "base_channels": 2, "loss": "ce_dice"}}
        self.checkpoint = self.root / "model.pt"
        torch.save(self.state, self.checkpoint)
        self.dataset = ProcessedCityscapesDataset(self.data, "val", (16, 32))

    def test_selection_by_name_keeps_order_and_by_count_spreads_over_split(self) -> None:
        self.assertEqual(select_indices(self.dataset, ["city_000003_000019", "city_000000_000019"]), [3, 0])
        self.assertEqual(select_indices(self.dataset, count=3), [0, 2, 4])
        self.assertEqual(select_indices(self.dataset, count=5), [0, 1, 2, 3, 4])
        with self.assertRaisesRegex(ValueError, "repeat"):
            select_indices(self.dataset, ["city_000001_000019", "city_000001_000019"])
        with self.assertRaisesRegex(ValueError, "not found"):
            select_indices(self.dataset, ["missing_000000_000019"])
        with self.assertRaisesRegex(ValueError, "count"):
            select_indices(self.dataset, count=6)

    def test_panels_and_confusion_match_checkpoint_evaluation(self) -> None:
        output = self.root / "e02"
        summary = visualize_checkpoint(self.checkpoint, self.data, output, count=5)
        self.assertEqual(summary["selection"], "5 evenly spaced of 5")
        self.assertEqual(summary["class_colors"]["road"], list(CLASS_COLORS[0]))
        total = np.zeros((4, 4), dtype=np.int64)
        for sample in summary["samples"]:
            folder = output / sample["name"]
            for filename in summary["files_per_sample"]:
                self.assertTrue((folder / filename).is_file(), filename)
            image, mask = self.dataset.read_pair(sample["index"])
            np.testing.assert_array_equal(np.array(Image.open(folder / "image.png")), image)
            np.testing.assert_array_equal(np.array(Image.open(folder / "ground-truth.png")), colorize_mask(mask))
            self.assertEqual(sample["valid_pixels"] + sample["ignore_pixels"], mask.size)
            total += np.array(sample["confusion_matrix"])
        # Summed per-image counts equal E03's batched evaluation of the same checkpoint.
        report = evaluate_checkpoint(self.checkpoint, self.data, batch_size=2)
        self.assertEqual(total.tolist(), report["confusion_matrix"])
        self.assertGreater(np.count_nonzero(total.sum(0)), 1, "prediction should not be constant")
        written = json.loads((output / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(written["checkpoint_sha256"], summary["checkpoint_sha256"])

    def test_existing_output_test_split_and_wrong_sha_are_rejected(self) -> None:
        output = self.root / "exists"
        output.mkdir()
        with self.assertRaises(FileExistsError):
            visualize_checkpoint(self.checkpoint, self.data, output)
        with self.assertRaisesRegex(ValueError, "ground truth"):
            visualize_checkpoint(self.checkpoint, self.data, self.root / "test", split="test")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            visualize_checkpoint(self.checkpoint, self.data, self.root / "sha", expected_sha256="0" * 64)
        self.assertFalse((self.root / "sha").exists())

    def test_cli_writes_named_samples_and_refuses_existing_output(self) -> None:
        output = self.root / "cli"
        command = [sys.executable, str(PROJECT_ROOT / "scripts/visualize_predictions.py"),
                   "--checkpoint", str(self.checkpoint), "--data-root", str(self.data),
                   "--output-dir", str(output), "--names", "city_000004_000019", "city_000001_000019"]
        result = subprocess.run(command, check=True, capture_output=True, cwd=PROJECT_ROOT)
        self.assertIn("city_000004_000019: pixel accuracy", result.stdout.decode("utf-8"))
        summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual([s["name"] for s in summary["samples"]], ["city_000004_000019", "city_000001_000019"])
        self.assertEqual(sorted(p.name for p in (output / "city_000004_000019").iterdir()),
                         sorted([*PANEL_FILES, "comparison.png"]))
        rerun = subprocess.run(command, capture_output=True, cwd=PROJECT_ROOT)
        self.assertNotEqual(rerun.returncode, 0)


if __name__ == "__main__":
    unittest.main()
