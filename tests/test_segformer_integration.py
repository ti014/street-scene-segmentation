"""Configuration and checkpoint consumer tests for SegFormer-B0."""

import hashlib
import json
import logging
import sys
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from scripts.preprocess_cityscapes import preprocess
from scripts.train_baseline import main as train_main
from src.data.processed import ProcessedCityscapesDataset
from src.evaluation.checkpoint import evaluate_checkpoint
from src.inference.pipeline import Segmenter
from src.models import build_model
from src.models.segformer import (
    PRETRAINED_MODEL_ID,
    PRETRAINED_REVISION,
    PRETRAINED_SHA256,
    SEGFORMER_METADATA,
    SegFormerB0,
    validate_segformer_metadata,
)
from src.training.config import TrainingConfig


class SegFormerIntegrationTest(unittest.TestCase):
    def setUp(self) -> None:
        previous_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, previous_threads)
        torch.set_num_threads(1)

    def test_both_project_configs_are_explicit_and_have_four_classes(self) -> None:
        root = Path(__file__).resolve().parents[1]
        scratch = TrainingConfig.from_yaml(root / "configs/segformer-b0-scratch.yaml")
        pretrained = TrainingConfig.from_yaml(root / "configs/segformer-b0-pretrained.yaml")
        self.assertEqual((scratch.arch, pretrained.arch), ("segformer_b0", "segformer_b0"))
        self.assertEqual((scratch.initialization, pretrained.initialization), ("scratch", "pretrained"))
        self.assertEqual(scratch.image_size, pretrained.image_size)
        self.assertEqual(scratch.classes, {0: "road", 1: "vehicle", 2: "pedestrian", 3: "background"})

    def test_segmenter_loads_strict_segformer_checkpoint(self) -> None:
        model = build_model("segformer_b0", num_classes=4).eval()
        config = {"arch": "segformer_b0", "initialization": "scratch", "num_classes": 4,
                  "classes": {0: "road", 1: "vehicle", 2: "pedestrian", 3: "background"},
                  "ignore_index": 255, "image_size": [64, 128], "loss": "ce_dice",
                  **SEGFORMER_METADATA, "pretrained_scope": "none",
                  "pretrained_model_id": None, "pretrained_revision": None, "pretrained_sha256": None,
                  "base_channels": 16}
        validate_segformer_metadata(config)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "segformer.pt"
            torch.save({"epoch": 1, "config": config, "model_state_dict": model.state_dict()}, checkpoint)
            sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            segmenter = Segmenter(checkpoint, sha)
            self.assertEqual(segmenter.arch, "segformer_b0")
            result = segmenter.predict(Image.new("RGB", (17, 9), (10, 20, 30)))
            self.assertEqual(result.model_mask.shape, (64, 128))
            self.assertEqual(result.mask.shape, (9, 17))

    def test_segmenter_rejects_missing_identity_version_and_class_mapping(self) -> None:
        model = build_model("segformer_b0", num_classes=4).eval()
        base_config = {
            "arch": "segformer_b0", "initialization": "pretrained", "num_classes": 4,
            "classes": {0: "road", 1: "vehicle", 2: "pedestrian", 3: "background"},
            "ignore_index": 255, "image_size": [256, 512], "loss": "ce_dice",
            **SEGFORMER_METADATA, "pretrained_scope": "encoder_only_imagenet_1k",
            "pretrained_model_id": PRETRAINED_MODEL_ID,
            "pretrained_revision": PRETRAINED_REVISION,
            "pretrained_sha256": PRETRAINED_SHA256,
            "base_channels": 16,
        }
        mutations = {
            "missing_pretrained_revision": (lambda value: value.pop("pretrained_revision")),
            "wrong_backend_version": (lambda value: value.update(backend_version="4.57.2")),
            "wrong_class_mapping": (lambda value: value["classes"].update({1: "road"})),
        }
        with tempfile.TemporaryDirectory() as directory:
            for name, mutate in mutations.items():
                config = json.loads(json.dumps(base_config))
                config["classes"] = {int(key): value for key, value in config["classes"].items()}
                mutate(config)
                checkpoint = Path(directory) / f"{name}.pt"
                torch.save({"epoch": 1, "config": config,
                            "model_state_dict": model.state_dict()}, checkpoint)
                sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
                with self.assertRaises(ValueError, msg=name):
                    Segmenter(checkpoint, sha)

    def test_pretrained_cli_resume_is_exact_and_does_not_reload_encoder(self) -> None:
        """Exercise fresh/resume through the CLI entrypoint on a tiny 256x512 fixture."""
        with self._workspace() as root:
            processed = self._processed_fixture(root)
            config_path = root / "config.yaml"
            config_path.write_text(
                "# Street Scene Segmentation\n"
                "arch: segformer_b0\ninitialization: pretrained\n"
                f"pretrained_model_id: {PRETRAINED_MODEL_ID}\n"
                f"pretrained_revision: {PRETRAINED_REVISION}\n"
                f"pretrained_sha256: {PRETRAINED_SHA256}\n"
                "seed: 42\nnum_classes: 4\nimage_size: [256, 512]\n"
                "batch_size: 2\nnum_epochs: 2\nlearning_rate: 0.0001\n"
                "ignore_index: 255\nloss: ce_dice\n"
                "normalization: imagenet\n"
                "classes:\n  0: road\n  1: vehicle\n  2: pedestrian\n  3: background\n",
                encoding="utf-8",
            )
            continuous = root / "continuous"
            resumed = root / "resumed"

            def invoke(output: Path, epochs: int, resume: Path | None = None) -> None:
                argv = [
                    "train_baseline.py", "--data-root", str(processed),
                    "--config", str(config_path), "--output-dir", str(output),
                    "--device", "cpu", "--num-workers", "0", "--epochs", str(epochs),
                    "--max-train-samples", "4", "--max-val-samples", "2",
                ]
                if resume is not None:
                    argv += ["--resume", str(resume)]
                try:
                    with patch.object(sys, "argv", argv):
                        train_main()
                finally:
                    # train_baseline installs a FileHandler per invocation;
                    # close it before TemporaryDirectory cleanup on Windows.
                    logger = logging.getLogger()
                    for handler in logger.handlers[:]:
                        if isinstance(handler, logging.FileHandler):
                            handler.close()
                            logger.removeHandler(handler)

            def fake_initialize(model: SegFormerB0) -> dict[str, str]:
                with torch.no_grad():
                    first = next(model.network.segformer.parameters())
                    first.fill_(0.03125)
                return {
                    "pretrained_model_id": PRETRAINED_MODEL_ID,
                    "pretrained_revision": PRETRAINED_REVISION,
                    "pretrained_sha256": PRETRAINED_SHA256,
                }

            with patch.object(SegFormerB0, "initialize_pretrained", autospec=True,
                              side_effect=fake_initialize) as initializer:
                invoke(continuous, 2)
                self.assertEqual(initializer.call_count, 1)

            continuous_last = continuous.parent / "checkpoints" / continuous.name / "last.pt"
            with patch.object(SegFormerB0, "initialize_pretrained", autospec=True,
                              side_effect=fake_initialize):
                invoke(resumed, 1)
            resumed_last = resumed.parent / "checkpoints" / resumed.name / "last.pt"
            with patch.object(SegFormerB0, "initialize_pretrained", autospec=True,
                              side_effect=AssertionError("pretrained weights reloaded on resume")) as initializer:
                invoke(resumed, 2, resumed_last)
                self.assertEqual(initializer.call_count, 0)

            whole = torch.load(continuous_last, weights_only=True, map_location="cpu")
            restored = torch.load(resumed_last, weights_only=True, map_location="cpu")
            self.assertEqual(restored["epoch"], 2)
            self.assertEqual(restored["config"]["normalization"], "imagenet")
            self.assertEqual(restored["config"]["resolved_normalization"], "imagenet")
            self.assertEqual(whole["best_val_loss"], restored["best_val_loss"])
            for key in ("model_state_dict", "optimizer_state_dict", "rng_state", "sampler_state"):
                self._assert_exact(whole[key], restored[key], key)
            for key in ("train_loss", "val_loss", "val_miou", "val_iou",
                        "val_pixel_accuracy", "val_confusion_matrix"):
                self.assertEqual(whole["history"][key], restored["history"][key], key)

            evaluation = evaluate_checkpoint(resumed_last, processed, device="cpu", batch_size=2)
            self.assertEqual(evaluation["confusion_matrix"], restored["history"]["val_confusion_matrix"][-1])
            self.assertEqual(evaluation["miou"], restored["history"]["val_miou"][-1])
            valid_pixels = sum(int((ProcessedCityscapesDataset(processed, "val", (256, 512))
                                    .read_pair(index)[1] != 255).sum())
                              for index in range(2))
            self.assertLess(valid_pixels, 2 * 256 * 512)
            self.assertEqual(sum(map(sum, evaluation["confusion_matrix"])), valid_pixels)

            (root / "proof.json").write_text(json.dumps({
                "owner": "Street Scene Segmentation", "student_id": "demo",
                "fixture": {"train": 4, "val": 2, "input_hw": [256, 512], "batch_size": 2,
                            "num_workers": 0, "ignore_index": 255},
                "resume_exact": ["model", "Adam", "Python/NumPy/Torch RNG", "loader sampler",
                                 "losses", "mIoU", "per-class IoU", "confusion matrix"],
                "pretrained_initialize_calls": {"fresh": 1, "resume": 0},
                "validation_valid_pixels": valid_pixels,
            }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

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
        with tempfile.TemporaryDirectory() as directory:
            yield Path(directory)

    @staticmethod
    def _processed_fixture(root: Path) -> Path:
        data = root / "raw"
        rng = np.random.default_rng(123)
        for split, length in (("train", 4), ("val", 2), ("test", 1)):
            image_dir = data / "leftImg8bit" / split / "city"
            mask_dir = data / "gtFine" / split / "city"
            image_dir.mkdir(parents=True, exist_ok=True)
            mask_dir.mkdir(parents=True, exist_ok=True)
            for index in range(length):
                pixels = rng.integers(0, 256, (256, 512, 3), dtype=np.uint8)
                labels = rng.choice(np.array([7, 26, 24, 11, 0], dtype=np.uint8), (256, 512))
                labels[:2, :3] = 0
                Image.fromarray(pixels).save(image_dir / f"city_{index}_leftImg8bit.png")
                Image.fromarray(labels).save(mask_dir / f"city_{index}_gtFine_labelIds.png")
        processed = root / "processed"
        preprocess(data, processed, (256, 512), workers=1)
        return processed


if __name__ == "__main__":
    unittest.main()
