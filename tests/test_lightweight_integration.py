"""Prove lightweight training recovery and compatibility at the real interfaces."""

import hashlib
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
from src.inference.pipeline import CLASS_NAMES, Segmenter, prepare_image
from src.models import UNet, build_model
from src.training.config import TrainingConfig


class LightweightIntegrationTest(unittest.TestCase):
    def setUp(self) -> None:
        previous_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, previous_threads)
        torch.set_num_threads(1)

    def test_training_config_defaults_to_unet_and_rejects_unknown_arch(self) -> None:
        self.assertEqual(TrainingConfig().arch, "unet")
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "config.yaml"
            config.write_text("arch: fast_scnn\nloss: ce_dice\n", encoding="utf-8")
            self.assertEqual(TrainingConfig.from_yaml(config).arch, "fast_scnn")
            config.write_text("arch: unsupported_model\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "arch"):
                TrainingConfig.from_yaml(config)

    def test_legacy_checkpoint_without_arch_preserves_unet_predictions(self) -> None:
        torch.manual_seed(42)
        reference = UNet(num_classes=4, base_channels=2).eval()
        image = Image.fromarray(
            np.random.default_rng(42).integers(0, 256, (35, 67, 3), dtype=np.uint8)
        )
        state = self._checkpoint(reference, arch=None, base_channels=2)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "legacy.pt"
            digest = self._save_checkpoint(checkpoint, state)
            restored = Segmenter(checkpoint, digest)
            self.assertEqual(restored.arch, "unet")
            self.assertIsInstance(restored.model, UNet)
            inputs = prepare_image(image, (32, 64))
            with torch.inference_mode():
                expected = reference(inputs)
                actual = restored.model(inputs)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            np.testing.assert_array_equal(
                restored.predict(image).model_mask,
                expected.argmax(1)[0].numpy().astype(np.uint8),
            )

    def test_fast_scnn_checkpoint_loads_for_single_image_inference(self) -> None:
        torch.manual_seed(42)
        reference = build_model("fast_scnn", num_classes=4).eval()
        state = self._checkpoint(reference, arch="fast_scnn")
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "fast.pt"
            restored = Segmenter(checkpoint, self._save_checkpoint(checkpoint, state))
            self.assertEqual(restored.arch, "fast_scnn")
            self.assertFalse(restored.model.training)
            image = Image.new("RGB", (67, 35), (10, 20, 30))
            inputs = prepare_image(image, (32, 64))
            with torch.inference_mode():
                expected = reference(inputs)
                actual = restored.model(inputs)
            self.assertEqual(tuple(actual.shape), (1, 4, 32, 64))
            self.assertTrue(torch.isfinite(actual).all())
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            result = restored.predict(image)
            self.assertEqual(result.mask.shape, (35, 67))
            np.testing.assert_array_equal(
                result.model_mask, expected.argmax(1)[0].numpy().astype(np.uint8)
            )

    def test_fast_scnn_cli_resume_matches_continuous_updates_and_metrics(self) -> None:
        project = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            processed = self._processed_fixture(root)
            config = root / "config.yaml"
            config.write_text(
                "arch: fast_scnn\nseed: 42\nimage_size: [32, 64]\n"
                "batch_size: 2\nlearning_rate: 0.0001\nloss: ce_dice\n",
                encoding="utf-8",
            )
            continuous, resumed = root / "continuous", root / "resumed"
            continuous_checkpoints = root / "checkpoints" / "continuous"
            resumed_checkpoints = root / "checkpoints" / "resumed"

            def run(output: Path, epochs: int, *extra: str) -> str:
                result = subprocess.run(
                    [
                        sys.executable, str(project / "scripts/train_baseline.py"),
                        "--data-root", str(processed), "--config", str(config),
                        "--output-dir", str(output), "--device", "cpu",
                        "--num-workers", "2", "--epochs", str(epochs),
                        "--track-miou", "--miou-first-epoch", "2", *extra,
                    ],
                    cwd=project, capture_output=True, text=True, timeout=120,
                    env={**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                return result.stdout + result.stderr

            run(continuous, 2)
            run(resumed, 1)
            self.assertFalse((resumed_checkpoints / "best_miou.pt").exists())
            output = run(resumed, 2, "--resume", str(resumed_checkpoints / "last.pt"))
            self.assertIn("resume_epoch=1 target_epochs=2", output)
            whole = torch.load(continuous_checkpoints / "last.pt", map_location="cpu", weights_only=True)
            restored = torch.load(resumed_checkpoints / "last.pt", map_location="cpu", weights_only=True)
            self.assertEqual(restored["epoch"], 2)
            self.assertEqual(restored["config"]["arch"], "fast_scnn")
            self.assertEqual(restored["config"]["loss"], "ce_dice")
            self.assertEqual(restored["config"]["validation_loss"], "unweighted_cross_entropy")
            for key, value in whole["model_state_dict"].items():
                torch.testing.assert_close(value, restored["model_state_dict"][key], rtol=0, atol=0)
            for key in (
                "train_loss", "val_loss", "val_miou", "val_iou",
                "val_pixel_accuracy", "val_confusion_matrix",
            ):
                self.assertEqual(whole["history"][key], restored["history"][key], key)
            self.assertEqual(
                whole["optimizer_state_dict"]["param_groups"],
                restored["optimizer_state_dict"]["param_groups"],
            )
            for parameter, state in whole["optimizer_state_dict"]["state"].items():
                for key, value in state.items():
                    torch.testing.assert_close(
                        value, restored["optimizer_state_dict"]["state"][parameter][key],
                        rtol=0, atol=0,
                    )
            self.assertEqual(json.loads((resumed / "history.json").read_text()), restored["history"])
            selected = torch.load(resumed_checkpoints / "best_miou.pt", map_location="cpu", weights_only=True)
            self.assertEqual(selected["epoch"], 2)
            self.assertEqual(
                json.loads((resumed / "miou-selection.json").read_text())["first_eligible_epoch"], 2,
            )
            summary = json.loads((resumed / "summary.json").read_text())
            self.assertEqual(summary["completed_epochs"], 2)
            self.assertEqual(summary["miou_selection"]["epoch"], 2)
            segmenter = Segmenter(
                resumed_checkpoints / "last.pt",
                hashlib.sha256((resumed_checkpoints / "last.pt").read_bytes()).hexdigest(),
            )
            self.assertEqual(segmenter.predict(Image.new("RGB", (64, 32))).model_mask.shape, (32, 64))

    @staticmethod
    def _checkpoint(model: torch.nn.Module, arch: str | None, base_channels: int = 16) -> dict:
        config = {
            "classes": CLASS_NAMES, "num_classes": 4, "ignore_index": 255,
            "image_size": [32, 64], "base_channels": base_channels, "loss": "ce_dice",
        }
        if arch is not None:
            config["arch"] = arch
        return {"epoch": 1, "config": config, "model_state_dict": model.state_dict()}

    @staticmethod
    def _save_checkpoint(path: Path, state: dict) -> str:
        torch.save(state, path)
        return hashlib.sha256(path.read_bytes()).hexdigest()

    @staticmethod
    def _processed_fixture(root: Path) -> Path:
        data = root / "data"
        rng = np.random.default_rng(123)
        for split, length in (("train", 4), ("val", 2), ("test", 1)):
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
        return processed


if __name__ == "__main__":
    unittest.main()
