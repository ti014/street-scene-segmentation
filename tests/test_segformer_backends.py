"""Backend identity must preserve historical logits and reject mixed contracts."""

import hashlib
from argparse import Namespace
from pathlib import Path
import tempfile
import unittest

import torch

from src.inference.pipeline import Segmenter
from src.models import build_model
from src.models.factory import checkpoint_backend
from src.models.segformer import SEGFORMER_METADATA
from src.models.segformer_pytorch import SegFormerB0 as PyTorchSegFormerB0
from src.training.config import TrainingConfig, NATIVE_RESOLUTION_SMOKE
from scripts.train_baseline import _resume_epoch


class SegFormerBackendTests(unittest.TestCase):
    def test_historical_x01_and_x06_weights_preserve_logits(self):
        image = torch.rand(1, 3, 32, 64)
        for norm in (None, "imagenet"):
            with self.subTest(input_norm=norm), tempfile.TemporaryDirectory() as directory:
                model = build_model("segformer_b0", backend="pytorch", input_norm=norm).eval()
                config = {"arch": "segformer_b0", "num_classes": 4, "ignore_index": 255,
                          "classes": {0: "road", 1: "vehicle", 2: "pedestrian", 3: "background"},
                          "image_size": [32, 64], "base_channels": None}
                if norm is not None:
                    config["input_norm"] = norm
                path = Path(directory) / "legacy.pt"
                torch.save({"epoch": 1, "config": config, "model_state_dict": model.state_dict()}, path)
                segmenter = Segmenter(path, hashlib.sha256(path.read_bytes()).hexdigest())
                self.assertEqual(segmenter.backend, "pytorch")
                self.assertIsInstance(segmenter.model, PyTorchSegFormerB0)
                with torch.no_grad():
                    self.assertTrue(torch.equal(model(image), segmenter.model(image)))

    def test_pytorch_identity_cannot_hide_missing_transformers_metadata(self):
        keys = {"stages.0.patch_embed.proj.weight": torch.empty(0), "linear_pred.weight": torch.empty(0)}
        for field, value in (("initialization", "scratch"), ("normalization", "imagenet"),
                             ("backend_version", "4.57.3"), ("pretrained_scope", "none")):
            with self.subTest(field=field), self.assertRaises(ValueError):
                checkpoint_backend({"arch": "segformer_b0", "backend": "pytorch", field: value}, keys)
        with self.assertRaises(ValueError):
            checkpoint_backend({"arch": "segformer_b0"}, {"network.classifier.weight": torch.empty(0)})
        config = {"arch": "segformer_b0", "initialization": "scratch", "pretrained_scope": "none",
                  **SEGFORMER_METADATA}
        self.assertEqual(checkpoint_backend(config, {}), "transformers")
        config.pop("backend")
        config.pop("backend_version")
        with self.assertRaises(ValueError):
            checkpoint_backend(config, keys)

    def test_backend_and_normalization_are_explicit_at_training_boundary(self):
        self.assertEqual(TrainingConfig(arch="segformer_b0", backend="pytorch").backend, "pytorch")
        with self.assertRaisesRegex(ValueError, "explicit initialization"):
            TrainingConfig(arch="segformer_b0")
        with self.assertRaises(ValueError):
            TrainingConfig(arch="segformer_b0", backend="pytorch", normalization="imagenet")
        with self.assertRaises(ValueError):
            TrainingConfig(normalization="imagenet", input_norm="imagenet")
        for overrides in ({"optimizer": "adamw"}, {"random_scale": (1, 2)},
                          {"arch": "segformer_b0", "backend": "pytorch"}):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                TrainingConfig(seed=42, image_size=(1024, 2048), num_epochs=1,
                               normalization="imagenet", loss="ce_dice",
                               protocol=NATIVE_RESOLUTION_SMOKE, **overrides)

    def test_explicit_wrong_backend_rejects_foreign_state_dict(self):
        model = build_model("segformer_b0", backend="pytorch")
        hf = build_model("segformer_b0")
        with self.assertRaises(RuntimeError):
            model.load_state_dict(hf.state_dict(), strict=True)
        with self.assertRaises(RuntimeError):
            hf.load_state_dict(model.state_dict(), strict=True)

    def test_resume_rejects_backend_change_before_checkpoint_writes(self):
        configs = [
            {"arch": "segformer_b0", "backend": "pytorch"},
            {"arch": "segformer_b0", "initialization": "scratch", "pretrained_scope": "none",
             **SEGFORMER_METADATA},
        ]
        for config in configs:
            with self.subTest(backend=config["backend"]), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                path = root / "last.pt"
                torch.save({"epoch": 1, "config": config, "model_state_dict": {}}, path)
                original = path.read_bytes()
                other_backend = "transformers" if config["backend"] == "pytorch" else "pytorch"
                with self.assertRaisesRegex(ValueError, "resume configuration differs: backend"):
                    _resume_epoch(Namespace(resume=path),
                                  {"arch": "segformer_b0", "backend": other_backend, "num_epochs": 2}, root)
                self.assertEqual(path.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
