"""Exercise early stopping and stopped-run recovery through the training CLI."""

import hashlib
import json
import os
from dataclasses import asdict
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch

from scripts.preprocess_cityscapes import preprocess
from src.inference.pipeline import Segmenter
from src.training.config import TrainingConfig


class EarlyStoppingCliTest(unittest.TestCase):
    def test_next_round_configs_use_the_same_recipe_and_stopping_rule(self) -> None:
        project = Path(__file__).resolve().parents[1]
        unet = TrainingConfig.from_yaml(project / "configs/unet-ce-dice-early-stop.yaml")
        fast = TrainingConfig.from_yaml(project / "configs/fast-scnn-ce-dice-early-stop.yaml")
        self.assertEqual((unet.arch, fast.arch), ("unet", "fast_scnn"))
        self.assertEqual(
            {key: value for key, value in asdict(unet).items() if key != "arch"},
            {key: value for key, value in asdict(fast).items() if key != "arch"},
        )
        self.assertEqual(fast.num_epochs, 100)
        self.assertEqual(asdict(fast.early_stopping), {
            "patience": 10, "min_delta": 0.001, "start_epoch": 30,
        })

    def test_cli_stops_saves_true_miou_best_and_rejects_stopped_resume(self) -> None:
        project = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            processed = self._processed_fixture(root)
            config = root / "config.yaml"
            config.write_text(
                "arch: fast_scnn\nseed: 42\nimage_size: [32, 64]\n"
                "batch_size: 2\nnum_epochs: 5\nlearning_rate: 0.0001\nloss: ce_dice\n"
                "early_stopping:\n  patience: 1\n  min_delta: 1.0\n  start_epoch: 1\n",
                encoding="utf-8",
            )
            output = root / "stopped"
            checkpoints = root / "checkpoints" / "stopped"

            def run(*extra: str, success: bool = True) -> str:
                result = subprocess.run(
                    [
                        sys.executable, str(project / "scripts/train_baseline.py"),
                        "--data-root", str(processed), "--config", str(config),
                        "--output-dir", str(output), "--device", "cpu",
                        "--num-workers", "2", "--track-miou", "--miou-first-epoch", "1",
                        *extra,
                    ],
                    cwd=project, capture_output=True, text=True, timeout=120,
                    env={**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
                )
                text = result.stdout + result.stderr
                if success:
                    self.assertEqual(result.returncode, 0, text)
                else:
                    self.assertNotEqual(result.returncode, 0, text)
                return text

            # A strict improvement larger than one cannot follow any valid mIoU.
            # Epoch 1 anchors the monitor, so patience=1 must stop at epoch 2.
            run()
            last_path = checkpoints / "last.pt"
            state = torch.load(last_path, weights_only=True, map_location="cpu")
            self.assertEqual(state["epoch"], 2)
            self.assertEqual(state["config"]["num_epochs"], 5)
            self.assertEqual(state["config"]["arch"], "fast_scnn")
            self.assertEqual(state["config"]["loss"], "ce_dice")
            for key, values in state["history"].items():
                self.assertEqual(len(values), 2, key)
            self.assertEqual(json.loads((output / "history.json").read_text()), state["history"])
            summary = json.loads((output / "summary.json").read_text())
            self.assertEqual(summary["target_epochs"], 5)
            self.assertEqual(summary["completed_epochs"], 2)
            self.assertEqual(summary["stop_reason"], "early_stopping")
            recorded = state["history"]["val_miou"]
            self.assertTrue(all(0 <= value <= 1 for value in recorded))
            expected_epoch = max(range(2), key=recorded.__getitem__) + 1
            best_path = checkpoints / "best_miou.pt"
            selected = torch.load(best_path, weights_only=True, map_location="cpu")
            self.assertEqual(selected["epoch"], expected_epoch)
            self.assertEqual(selected["history"]["val_miou"][-1], max(recorded))
            self.assertEqual(summary["miou_selection"]["epoch"], expected_epoch)
            # Check the selected weights remain usable without a training batch.
            previous_threads = torch.get_num_threads()
            self.addCleanup(torch.set_num_threads, previous_threads)
            torch.set_num_threads(1)
            segmenter = Segmenter(best_path, hashlib.sha256(best_path.read_bytes()).hexdigest())
            self.assertFalse(segmenter.model.training)
            result = segmenter.predict(Image.new("RGB", (64, 32), (10, 20, 30)))
            self.assertEqual(result.model_mask.shape, (32, 64))
            self.assertTrue(np.isin(result.model_mask, [0, 1, 2, 3]).all())
            checkpoint_before = last_path.read_bytes()
            history_before = (output / "history.json").read_bytes()
            refused = run("--resume", str(last_path), success=False)
            self.assertRegex(refused, r"(?i)already.*stopp|stopp.*early|early.stop")
            self.assertEqual(last_path.read_bytes(), checkpoint_before)
            self.assertEqual((output / "history.json").read_bytes(), history_before)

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
