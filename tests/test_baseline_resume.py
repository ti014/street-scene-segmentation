"""Exercise the real CLI and prove interrupted training matches a continuous run."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch

from scripts.preprocess_cityscapes import preprocess
from src.data import build_cityscapes_dataset
from src.models import UNet
from src.training import build_loss, validate_one_epoch
from torch.utils.data import DataLoader


class BaselineResumeTest(unittest.TestCase):
    def test_cli_resume_preserves_updates_metrics_and_artifacts(self) -> None:
        self._check_cli_resume(weighted=False)

    def test_weighted_cli_resume_preserves_updates_and_unweighted_validation(self) -> None:
        self._check_cli_resume(weighted=True)

    def test_ce_dice_cli_resume_preserves_updates_and_unweighted_validation(self) -> None:
        self._check_cli_resume(weighted=False, loss="ce_dice")

    def test_adamw_cli_resume_preserves_updates_and_refuses_optimizer_change(self) -> None:
        self._check_cli_resume(weighted=False, loss="ce_dice", adamw=True)

    def test_zoom_cli_resume_preserves_updates_with_worker_augmentation(self) -> None:
        self._check_cli_resume(weighted=False, loss="ce_dice", adamw=True, zoom=True)

    def _check_cli_resume(self, weighted: bool, loss: str = "cross_entropy", adamw: bool = False,
                          zoom: bool = False) -> None:
        project = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "data"
            rng = np.random.default_rng(123)
            for split, length in (("train", 4), ("val", 3), ("test", 1)):
                for index in range(length):
                    image_dir = data / "leftImg8bit" / split / "city"
                    mask_dir = data / "gtFine" / split / "city"
                    image_dir.mkdir(parents=True, exist_ok=True)
                    mask_dir.mkdir(parents=True, exist_ok=True)
                    pixels = rng.integers(0, 256, (32, 64, 3), dtype=np.uint8)
                    labels = rng.choice(np.array([7, 26, 24, 11, 0], dtype=np.uint8), (32, 64))
                    Image.fromarray(pixels).save(image_dir / f"city_{index}_leftImg8bit.png")
                    Image.fromarray(labels).save(mask_dir / f"city_{index}_gtFine_labelIds.png")
            processed = root / "processed"
            preprocess(data, processed, (32, 64), workers=1)
            config = root / "config.yaml"
            config_text = "seed: 42\nimage_size: [32, 64]\nbatch_size: 2\n"
            if weighted:
                config_text += "class_weights: [1, 1, 2, 1]\n"
            config_text += f"loss: {loss}\n"
            adamw_text = "optimizer: adamw\nweight_decay: 0.01\nlearning_rate: 0.00006\n"
            if adamw:
                config_text += adamw_text
            if zoom:
                config_text += "random_scale: [1.0, 2.0]\n"
            config.write_text(config_text, encoding="utf-8")
            continuous, resumed = root / "continuous", root / "resumed"
            continuous_checkpoints = root / "checkpoints" / "continuous"
            resumed_checkpoints = root / "checkpoints" / "resumed"

            def run(output: Path, epochs: int, *extra: str, success: bool = True) -> str:
                result = subprocess.run(
                    [sys.executable, str(project / "scripts/train_baseline.py"),
                     "--data-root", str(processed), "--config", str(config),
                     "--output-dir", str(output), "--device", os.environ.get("BASELINE_TEST_DEVICE", "cpu"),
                     "--num-workers", "2", "--base-channels", "2",
                     "--epochs", str(epochs), *extra], cwd=project, capture_output=True,
                    text=True, timeout=90, env={**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
                )
                if success:
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                else:
                    self.assertNotEqual(result.returncode, 0)
                return result.stdout + result.stderr

            run(continuous, 2)
            run(resumed, 1)
            self.assertFalse((resumed / "last.pt").exists())
            first = torch.load(resumed_checkpoints / "last.pt", weights_only=True, map_location="cpu")
            self.assertEqual(first["epoch"], 1)
            tracking = ["--track-miou"] if loss == "ce_dice" else []
            output = run(resumed, 2, "--resume", str(resumed_checkpoints / "last.pt"), *tracking)
            self.assertIn("resume_epoch=1 target_epochs=2", output)
            whole = torch.load(continuous_checkpoints / "last.pt", weights_only=True, map_location="cpu")
            restored = torch.load(resumed_checkpoints / "last.pt", weights_only=True, map_location="cpu")
            self.assertEqual(restored["epoch"], 2)
            self.assertEqual(restored["config"]["class_weights"], (1, 1, 2, 1) if weighted else None)
            self.assertEqual(restored["config"]["validation_loss"], "unweighted_cross_entropy")
            self.assertEqual(restored["config"]["loss"], loss)
            self.assertEqual((restored["config"]["optimizer"], restored["config"]["weight_decay"]),
                             ("adamw", 0.01) if adamw else ("adam", 0.0))
            self.assertEqual(len(restored["optimizer_state_dict"]["param_groups"]), 2 if adamw else 1)
            self.assertEqual(restored["config"]["random_scale"], (1.0, 2.0) if zoom else None)
            if loss == "ce_dice":
                self.assertEqual(restored["config"]["dice_definition"]["smooth"], 1e-5)
                self.assertEqual(restored["config"]["dice_definition"]["reduction"],
                                 "batch_spatial_then_class_mean")
            reference_model = UNet(base_channels=2)
            reference_model.load_state_dict(restored["model_state_dict"])
            val_data = build_cityscapes_dataset(processed, "val", (32, 64))
            reference_loss = validate_one_epoch(reference_model, DataLoader(val_data, batch_size=2),
                                                build_loss(), torch.device("cpu"))
            self.assertAlmostEqual(restored["val_loss"], reference_loss, places=5)
            for key, tensor in whole["model_state_dict"].items():
                torch.testing.assert_close(tensor, restored["model_state_dict"][key], rtol=0, atol=0)
            for key in ("train_loss", "val_loss", "val_miou", "val_iou", "val_pixel_accuracy"):
                self.assertEqual(whole["history"][key], restored["history"][key])
            self.assertEqual(whole["optimizer_state_dict"]["param_groups"],
                             restored["optimizer_state_dict"]["param_groups"])
            for parameter, state in whole["optimizer_state_dict"]["state"].items():
                for key, value in state.items():
                    torch.testing.assert_close(value, restored["optimizer_state_dict"]["state"][parameter][key],
                                               rtol=0, atol=0)
            self.assertEqual(json.loads((resumed / "history.json").read_text()), restored["history"])
            self.assertEqual(json.loads((resumed / "summary.json").read_text())["completed_epochs"], 2)
            self.assertEqual(json.loads((resumed / "summary.json").read_text())["checkpoint_dir"],
                             str(resumed_checkpoints.resolve()))
            self.assertEqual(json.loads((resumed / "config.json").read_text())["num_epochs"], 2)
            if tracking:
                selected = torch.load(resumed_checkpoints / "best_miou.pt", weights_only=True, map_location="cpu")
                expected = max(range(2), key=restored["history"]["val_miou"].__getitem__) + 1
                self.assertEqual(selected["epoch"], expected)
                self.assertEqual(json.loads((resumed / "miou-selection.json").read_text())["first_eligible_epoch"], 1)
                self.assertIn("resume with --track-miou", run(
                    resumed, 3, "--resume", str(resumed_checkpoints / "last.pt"), success=False))
            with Image.open(resumed / "loss_curve.png") as curve:
                curve.verify()
            before = (resumed_checkpoints / "last.pt").read_bytes()
            self.assertIn("output-dir is not empty", run(resumed, 3, success=False))
            config.write_text(config_text.replace("seed: 42", "seed: 43"), encoding="utf-8")
            self.assertIn("resume configuration differs: seed",
                          run(resumed, 3, "--resume", str(resumed_checkpoints / "last.pt"), success=False))
            self.assertEqual(before, (resumed_checkpoints / "last.pt").read_bytes())
            if weighted:
                config.write_text(config_text.replace("[1, 1, 2, 1]", "[1, 1, 3, 1]"), encoding="utf-8")
                self.assertIn("resume configuration differs: class_weights",
                              run(resumed, 3, "--resume", str(resumed_checkpoints / "last.pt"), success=False))
                self.assertEqual(before, (resumed_checkpoints / "last.pt").read_bytes())
            if loss == "ce_dice":
                config.write_text(config_text.replace("loss: ce_dice", "loss: cross_entropy"), encoding="utf-8")
                self.assertIn("resume configuration differs: loss",
                              run(resumed, 3, "--resume", str(resumed_checkpoints / "last.pt"), success=False))
                self.assertEqual(before, (resumed_checkpoints / "last.pt").read_bytes())
            if adamw:
                config.write_text(config_text.replace(adamw_text, ""), encoding="utf-8")
                self.assertRegex(run(resumed, 3, "--resume", str(resumed_checkpoints / "last.pt"), success=False),
                                 r"resume configuration differs: .*optimizer.*weight_decay")
                self.assertEqual(before, (resumed_checkpoints / "last.pt").read_bytes())
            config.write_text(config_text, encoding="utf-8")
            manifest = processed / "manifest.json"
            manifest.write_text(manifest.read_text() + "\n")
            self.assertIn("processed_manifest_sha256", run(
                resumed, 3, "--resume", str(resumed_checkpoints / "last.pt"), success=False))
            self.assertEqual(before, (resumed_checkpoints / "last.pt").read_bytes())


if __name__ == "__main__":
    unittest.main()
