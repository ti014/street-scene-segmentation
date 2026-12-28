"""Prove normalized CNN training, saved inference and exact two-worker resume."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import torch

from src.evaluation.checkpoint import evaluate_checkpoint
from src.inference.pipeline import Segmenter
from tests import test_segformer_integration as segmentation_proof


class NormalizationCliTest(unittest.TestCase):
    def test_normalized_unet_two_worker_resume_and_inference(self) -> None:
        project = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            processed = segmentation_proof.SegFormerIntegrationTest._processed_fixture(root)
            config = root / "normalized.yaml"
            config.write_text(
                "arch: unet\nnormalization: imagenet\nseed: 42\n"
                "image_size: [256, 512]\nbatch_size: 2\nnum_epochs: 2\n"
                "learning_rate: 0.0001\nloss: ce_dice\n",
                encoding="utf-8",
            )
            environment = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
            continuous, resumed = root / "continuous", root / "resumed"

            def invoke(output: Path, epochs: int, resume: Path | None = None,
                       expect_success: bool = True) -> subprocess.CompletedProcess:
                command = [sys.executable, str(project / "scripts/train_baseline.py"),
                           "--data-root", str(processed), "--config", str(config),
                           "--output-dir", str(output), "--epochs", str(epochs),
                           "--device", "cpu", "--num-workers", "2", "--base-channels", "2"]
                if resume is not None:
                    command += ["--resume", str(resume)]
                result = subprocess.run(command, cwd=project, env=environment,
                                        capture_output=True, text=True, timeout=120)
                if expect_success:
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                return result

            invoke(continuous, 2)
            invoke(resumed, 1)
            last = root / "checkpoints" / "resumed" / "last.pt"
            invoke(resumed, 2, last)
            whole = torch.load(root / "checkpoints" / "continuous" / "last.pt",
                               weights_only=True, map_location="cpu")
            restored = torch.load(last, weights_only=True, map_location="cpu")
            helper = segmentation_proof.SegFormerIntegrationTest()
            for key in ("model_state_dict", "optimizer_state_dict", "rng_state", "sampler_state"):
                helper._assert_exact(whole[key], restored[key], key)
            for key in ("train_loss", "val_loss", "val_miou", "val_iou",
                        "val_pixel_accuracy", "val_confusion_matrix"):
                self.assertEqual(whole["history"][key], restored["history"][key], key)
            self.assertEqual(restored["config"]["normalization"], "imagenet")
            self.assertEqual(restored["config"]["normalization_mean"], [0.485, 0.456, 0.406])
            model_record = json.loads((resumed / "model.json").read_text(encoding="utf-8"))
            self.assertEqual(model_record["resolved_normalization"], "imagenet")
            segmenter = Segmenter(last, hashlib.sha256(last.read_bytes()).hexdigest())
            self.assertEqual(segmenter.model.__class__.__name__, "ImageNetNormalizedModel")
            evaluation = evaluate_checkpoint(last, processed, device="cpu", batch_size=2,
                                             num_workers=2)
            self.assertEqual(evaluation["confusion_matrix"],
                             restored["history"]["val_confusion_matrix"][-1])
            original_sha = hashlib.sha256(last.read_bytes()).hexdigest()
            config.write_text(config.read_text(encoding="utf-8").replace(
                "normalization: imagenet\n", ""), encoding="utf-8")
            rejected = invoke(resumed, 3, last, expect_success=False)
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn("resume configuration differs", rejected.stderr)
            self.assertEqual(hashlib.sha256(last.read_bytes()).hexdigest(), original_sha)


if __name__ == "__main__":
    unittest.main()
