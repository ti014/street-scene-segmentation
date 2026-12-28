"""Prove ENet scratch training, recovery, and checkpoint consumers on tiny data."""

from contextlib import contextmanager
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import uuid

import numpy as np
from PIL import Image
import torch

from scripts.preprocess_cityscapes import preprocess
from src.data.processed import ProcessedCityscapesDataset
from src.evaluation.checkpoint import evaluate_checkpoint
from src.inference.pipeline import Segmenter
from src.models import build_model
from src.training.config import TrainingConfig
from src.training.early_stopping import EarlyStoppingConfig, EarlyStoppingTracker


class ENetIntegrationTest(unittest.TestCase):
    def setUp(self) -> None:
        previous_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, previous_threads)
        torch.set_num_threads(2)

    def test_enet_config_uses_the_approved_fast_scnn_recipe(self) -> None:
        project = Path(__file__).resolve().parents[1]
        enet = TrainingConfig.from_yaml(project / "configs/enet-ce-dice-early-stop.yaml")
        fast = TrainingConfig.from_yaml(project / "configs/fast-scnn-ce-dice-early-stop.yaml")
        self.assertEqual((enet.arch, fast.arch), ("enet", "fast_scnn"))
        self.assertEqual(
            {key: value for key, value in asdict(enet).items() if key != "arch"},
            {key: value for key, value in asdict(fast).items() if key != "arch"},
        )
        self.assertEqual(enet.num_epochs, 100)
        self.assertEqual(enet.early_stopping, EarlyStoppingConfig(
            patience=10, min_delta=0.001, start_epoch=30,
        ))

    def test_enet_cli_resume_preserves_rng_sampler_updates_and_evaluation(self) -> None:
        project = Path(__file__).resolve().parents[1]
        with self._workspace() as root:
            processed = self._processed_fixture(root)
            config = root / "config.yaml"
            policy = {"patience": 10, "min_delta": 0.001, "start_epoch": 1}
            config.write_text(
                "arch: enet\nseed: 42\nimage_size: [32, 64]\nbatch_size: 2\n"
                "num_epochs: 2\nlearning_rate: 0.0001\nignore_index: 255\nloss: ce_dice\n"
                "early_stopping:\n  patience: 10\n  min_delta: 0.001\n  start_epoch: 1\n",
                encoding="utf-8",
            )
            continuous, resumed = root / "continuous", root / "resumed"
            continuous_checkpoints = root / "checkpoints/continuous"
            resumed_checkpoints = root / "checkpoints/resumed"

            def run(output: Path, epochs: int, *extra: str) -> str:
                command = [
                    sys.executable, str(project / "scripts/train_baseline.py"),
                    "--data-root", str(processed), "--config", str(config),
                    "--output-dir", str(output), "--device", "cpu",
                    "--num-workers", "2", "--epochs", str(epochs), *extra,
                ]
                result = subprocess.run(
                    command, cwd=project, capture_output=True, text=True, timeout=150,
                    env={**os.environ, "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"},
                )
                text = result.stdout + result.stderr
                suffix = "resume" if extra else f"{epochs}-epoch"
                (root / f"{output.name}-{suffix}.log").write_text(text, encoding="utf-8")
                self.assertEqual(result.returncode, 0, text)
                return text

            self.assertIn("resume_epoch=0 target_epochs=2", run(continuous, 2))
            run(resumed, 1)
            self.assertIn("resume_epoch=1 target_epochs=2", run(
                resumed, 2, "--resume", str(resumed_checkpoints / "last.pt"),
            ))
            whole = torch.load(continuous_checkpoints / "last.pt", weights_only=True, map_location="cpu")
            restored_path = resumed_checkpoints / "last.pt"
            restored = torch.load(restored_path, weights_only=True, map_location="cpu")
            self.assertEqual(restored["epoch"], 2)
            for key, expected in {"arch": "enet", "loss": "ce_dice", "seed": 42,
                                  "ignore_index": 255, "num_epochs": 2,
                                  "validation_loss": "unweighted_cross_entropy"}.items():
                self.assertEqual(restored["config"][key], expected, key)
            self.assertEqual(restored["config"]["early_stopping"], policy)
            for key in ("model_state_dict", "optimizer_state_dict", "rng_state", "sampler_state"):
                self._assert_exact(whole[key], restored[key], key)
            for key, value in restored["model_state_dict"].items():
                self.assertTrue(torch.isfinite(value).all(), key)
            for key in ("train_loss", "val_loss", "val_miou", "val_iou",
                        "val_pixel_accuracy", "val_confusion_matrix"):
                self.assertEqual(whole["history"][key], restored["history"][key], key)
            model_info = json.loads((resumed / "model.json").read_text())
            self.assertEqual(model_info["arch"], "enet")
            self.assertEqual(model_info["initialization"], "scratch")
            self.assertEqual(model_info["precision"], "float32")
            reference = build_model("enet", num_classes=4)
            self.assertEqual(model_info["parameters"], sum(p.numel() for p in reference.parameters()))
            self.assertTrue(any(isinstance(layer, torch.nn.Dropout2d) and layer.p > 0
                                for layer in reference.modules()))
            self.assertTrue(all(state is not None for state in restored["sampler_state"].values()))
            expected_stopping = EarlyStoppingTracker.from_history(
                EarlyStoppingConfig(**policy), restored["history"]["val_miou"],
            ).summary()
            for output in (continuous, resumed):
                summary = json.loads((output / "summary.json").read_text())
                self.assertEqual(summary["completed_epochs"], 2)
                self.assertEqual(summary["target_epochs"], 2)
                self.assertEqual(summary["stop_reason"], "max_epochs")
                self.assertEqual(summary["early_stopping"], expected_stopping)
            selected = torch.load(resumed_checkpoints / "best_miou.pt", weights_only=True, map_location="cpu")
            self.assertEqual(selected["epoch"], max(
                range(2), key=restored["history"]["val_miou"].__getitem__,
            ) + 1)
            segmenter = Segmenter(restored_path, hashlib.sha256(restored_path.read_bytes()).hexdigest())
            self.assertEqual(segmenter.arch, "enet")
            self.assertFalse(segmenter.model.training)
            prediction = segmenter.predict(Image.new("RGB", (71, 35), (10, 20, 30)))
            self.assertEqual(prediction.model_mask.shape, (32, 64))
            self.assertEqual(prediction.mask.shape, (35, 71))
            self.assertTrue(np.isin(prediction.model_mask, [0, 1, 2, 3]).all())
            evaluation = evaluate_checkpoint(restored_path, processed, device="cpu", batch_size=2)
            self.assertEqual(evaluation["arch"], "enet")
            self.assertEqual(evaluation["samples"], 2)
            self.assertEqual(evaluation["loss_recipe"], "ce_dice")
            self.assertEqual(evaluation["loss_name"], "unweighted_cross_entropy")
            self.assertTrue(evaluation["data_manifest_matches_checkpoint"])
            self.assertEqual(evaluation["confusion_matrix"], restored["history"]["val_confusion_matrix"][-1])
            self.assertEqual(evaluation["miou"], restored["history"]["val_miou"][-1])
            self.assertAlmostEqual(evaluation["loss"], restored["history"]["val_loss"][-1], places=6)
            val_data = ProcessedCityscapesDataset(processed, "val", (32, 64))
            valid_pixels = sum(int((val_data.read_pair(index)[1] != 255).sum())
                               for index in range(len(val_data)))
            self.assertLess(valid_pixels, 2 * 32 * 64)
            self.assertEqual(sum(map(sum, evaluation["confusion_matrix"])), valid_pixels)
            proof = {
                "owner": "Street Scene Segmentation", "student_id": "demo",
                "scope": "synthetic CPU integration proof, not a full quality experiment",
                "fixture": {"train": 4, "val": 2, "input_hw": [32, 64], "batch_size": 2,
                            "ignore_index": 255, "validation_valid_pixels": valid_pixels},
                "resume_exact": ["model", "Adam", "Python/NumPy/Torch RNG", "loader sampler",
                                 "losses", "mIoU", "per-class IoU", "confusion matrix"],
                "model": model_info, "early_stopping": expected_stopping,
                "pipeline_sha256": restored["config"]["pipeline_sha256"],
                "checkpoint": str(restored_path), "checkpoint_sha256": segmenter.sha256,
                "evaluation": evaluation,
            }
            (root / "proof.json").write_text(
                json.dumps(proof, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8",
            )
            print(f"ENet integration proof: {root}", flush=True)

    def _assert_exact(self, expected, actual, path: str) -> None:
        if isinstance(expected, torch.Tensor):
            torch.testing.assert_close(expected, actual, rtol=0, atol=0, msg=path)
        elif isinstance(expected, dict):
            self.assertEqual(set(expected), set(actual), path)
            for key, value in expected.items():
                self._assert_exact(value, actual[key], f"{path}.{key}")
        elif isinstance(expected, (tuple, list)):
            self.assertEqual(len(expected), len(actual), path)
            for index, value in enumerate(expected):
                self._assert_exact(value, actual[index], f"{path}[{index}]")
        else:
            self.assertEqual(expected, actual, path)

    @staticmethod
    @contextmanager
    def _workspace():
        proof_root = os.environ.get("ENET_INTEGRATION_PROOF_ROOT")
        if proof_root:
            root = Path(proof_root).resolve() / f"cpu-{uuid.uuid4().hex[:8]}"
            root.mkdir(parents=True, exist_ok=False)
            yield root
        else:
            with tempfile.TemporaryDirectory() as directory:
                yield Path(directory)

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
                labels[:2, :3] = 0  # Force a known ignore region, in addition to random ignore pixels.
                Image.fromarray(pixels).save(image_dir / f"city_{index}_leftImg8bit.png")
                Image.fromarray(labels).save(mask_dir / f"city_{index}_gtFine_labelIds.png")
        processed = root / "processed"
        preprocess(data, processed, (32, 64), workers=1)
        return processed


if __name__ == "__main__":
    unittest.main()
