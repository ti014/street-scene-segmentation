"""Common input normalization and checkpoint compatibility proof."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

from src.models import build_model
from src.models.normalization import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    ImageNetNormalizedModel,
    normalization_metadata,
    resolve_normalization,
    validate_normalization_metadata,
)
from src.models.segformer import SEGFORMER_METADATA
from src.models.unet import UNet
from src.training.config import TrainingConfig


class _PixelValuesCapture(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.inputs = None

    def forward(self, pixel_values):
        self.inputs = pixel_values.detach().clone()
        return SimpleNamespace(logits=torch.cat((pixel_values, pixel_values[:, :1]), dim=1))


class NormalizationTest(unittest.TestCase):
    def setUp(self) -> None:
        previous_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, previous_threads)
        torch.set_num_threads(1)

    def test_yaml_requires_valid_explicit_normalization_and_keeps_legacy_default(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.yaml"
            path.write_text("arch: unet\nnormalization: imagenet\n", encoding="utf-8")
            self.assertEqual(TrainingConfig.from_yaml(path).normalization, "imagenet")
            path.write_text("arch: unet\n", encoding="utf-8")
            self.assertIsNone(TrainingConfig.from_yaml(path).normalization)
            for invalid in ("none", "custom", True, 1, ["imagenet"], {"mean": [0, 0, 0]}):
                with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "normalization"):
                    TrainingConfig(normalization=invalid)

    def test_common_normalization_reaches_cnn_and_segformer_once(self) -> None:
        pixels = torch.tensor([0.0, 0.5, 1.0]).view(1, 3, 1, 1).expand(1, 3, 32, 64)
        expected = (pixels - torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)) / torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
        cnn = build_model("unet", base_channels=2, normalization="imagenet")
        cnn.network = nn.Identity()
        torch.testing.assert_close(cnn(pixels), expected, rtol=0, atol=0)
        segformer = build_model("segformer_b0", normalization="imagenet")
        capture = _PixelValuesCapture()
        segformer.network = capture
        segformer(pixels)
        torch.testing.assert_close(capture.inputs, expected, rtol=0, atol=0)
        self.assertNotIsInstance(segformer, ImageNetNormalizedModel)

    def test_cnn_output_matches_manual_normalization_and_legacy_keys_are_unchanged(self) -> None:
        torch.manual_seed(31)
        legacy = build_model("unet", base_channels=2).eval()
        torch.manual_seed(31)
        normalized = build_model("unet", base_channels=2, normalization="imagenet").eval()
        self.assertIsInstance(legacy, UNet)
        self.assertEqual(set(legacy.state_dict()), set(normalized.network.state_dict()))
        self.assertNotIn("image_mean", legacy.state_dict())
        pixels = torch.rand(1, 3, 32, 64)
        with torch.inference_mode():
            expected = legacy((pixels - normalized.image_mean) / normalized.image_std)
            actual = normalized(pixels)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_factory_checkpoint_roundtrip_preserves_normalization_and_logits(self) -> None:
        for normalization in (None, "imagenet"):
            with self.subTest(normalization=normalization), tempfile.TemporaryDirectory() as directory:
                model = build_model("unet", base_channels=2, normalization=normalization).eval()
                config = {"arch": "unet", "num_classes": 4, "base_channels": 2}
                if normalization is not None:
                    config.update(normalization=normalization, **normalization_metadata("unet", normalization))
                checkpoint = Path(directory) / "model.pt"
                torch.save({"config": config, "model_state_dict": model.state_dict()}, checkpoint)
                saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
                validate_normalization_metadata(saved["config"])
                restored = build_model("unet", base_channels=2,
                                       normalization=saved["config"].get("normalization")).eval()
                restored.load_state_dict(saved["model_state_dict"], strict=True)
                pixels = torch.rand(1, 3, 32, 64)
                with torch.inference_mode():
                    torch.testing.assert_close(restored(pixels), model(pixels), rtol=0, atol=0)

    def test_explicit_segformer_and_legacy_have_identical_state_keys_and_defaults(self) -> None:
        torch.manual_seed(11)
        legacy = build_model("segformer_b0")
        torch.manual_seed(11)
        explicit = build_model("segformer_b0", normalization="imagenet")
        self.assertEqual(set(legacy.state_dict()), set(explicit.state_dict()))
        for name, value in legacy.state_dict().items():
            torch.testing.assert_close(value, explicit.state_dict()[name], rtol=0, atol=0, msg=name)
        validate_normalization_metadata({"arch": "segformer_b0", **SEGFORMER_METADATA})
        validate_normalization_metadata({"arch": "unet"})
        self.assertEqual(resolve_normalization("unet"), "none")
        self.assertEqual(resolve_normalization("segformer_b0"), "imagenet")

    def test_loading_rejects_tampered_imagenet_buffers_with_valid_metadata(self) -> None:
        for arch in ("unet", "segformer_b0"):
            model = build_model(arch, base_channels=2, normalization="imagenet")
            config = {"arch": arch, "normalization": "imagenet",
                      **normalization_metadata(arch, "imagenet")}
            validate_normalization_metadata(config)
            valid_state = model.state_dict()
            for name in ("image_mean", "image_std"):
                valid_state[name] = valid_state[name].clone()
            model.load_state_dict(valid_state, strict=True)
            for name, value in (("image_mean", 0.0), ("image_std", 0.0), ("image_std", 1.0)):
                with self.subTest(arch=arch, buffer=name, value=value):
                    invalid_state = dict(valid_state)
                    invalid_state[name] = torch.full_like(valid_state[name], value)
                    with self.assertRaisesRegex(ValueError, f"{name}.*ImageNet normalization constants"):
                        model.load_state_dict(invalid_state, strict=True)
                    model.load_state_dict(valid_state, strict=True)
                    torch.testing.assert_close(getattr(model, name), valid_state[name], rtol=0, atol=0)

    def test_explicit_metadata_rejects_missing_fields_wrong_constants_and_unknown_modes(self) -> None:
        config = {"arch": "unet", "normalization": "imagenet",
                  **normalization_metadata("unet", "imagenet")}
        validate_normalization_metadata(config)
        for key in normalization_metadata("unet", "imagenet"):
            invalid = dict(config)
            invalid.pop(key)
            with self.subTest(missing=key), self.assertRaisesRegex(ValueError, key):
                validate_normalization_metadata(invalid)
        invalid = dict(config, normalization_std=[1.0, 1.0, 1.0])
        with self.assertRaisesRegex(ValueError, "normalization_std"):
            validate_normalization_metadata(invalid)
        with self.assertRaisesRegex(ValueError, "normalization"):
            build_model("unet", normalization="custom")
        with self.assertRaisesRegex(ValueError, "unsupported architecture"):
            build_model("unknown", normalization="imagenet")


if __name__ == "__main__":
    unittest.main()
