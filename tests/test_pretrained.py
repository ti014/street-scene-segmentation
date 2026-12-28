"""X06/X08: CNN U-Nets, SegFormer-B1, in-model ImageNet normalization and pinned encoder loading."""

import hashlib
import tempfile
import unittest
from pathlib import Path

import torch
from torchvision.models import mobilenet_v2, resnet18

from src.inference.pipeline import Segmenter
from src.models import (MobileNetV2UNet, ResNet18UNet, SegFormerB1, build_model,
                        load_imagenet_encoder)
from src.models.pretrained import IMAGENET_MEAN, IMAGENET_STD
from src.models.segformer_pytorch import SegFormerB0
from src.training import TrainingConfig, build_loss

CLASSES = {0: "road", 1: "vehicle", 2: "pedestrian", 3: "background"}


def _to_huggingface(model: SegFormerB0) -> dict[str, torch.Tensor]:
    """Write a SegFormerB0 encoder with Hugging Face ``nvidia/mit-b0`` key names."""
    out = {"classifier.weight": torch.randn(1000, 256), "classifier.bias": torch.randn(1000)}
    blocks = {"norm1": "layer_norm_1", "norm2": "layer_norm_2", "attn.q": "attention.self.query",
              "attn.sr": "attention.self.sr", "attn.norm": "attention.self.layer_norm",
              "attn.proj": "attention.output.dense", "mlp.fc1": "mlp.dense1",
              "mlp.dwconv": "mlp.dwconv.dwconv", "mlp.fc2": "mlp.dense2"}
    for key, value in model.state_dict().items():
        if not key.startswith("stages."):
            continue
        parts = key.split(".")
        stage, tensor = parts[1], parts[-1]
        if parts[2] == "patch_embed":
            name = {"proj": "proj", "norm": "layer_norm"}[parts[3]]
            out[f"segformer.encoder.patch_embeddings.{stage}.{name}.{tensor}"] = value.clone()
        elif parts[2] == "norm":
            out[f"segformer.encoder.layer_norm.{stage}.{tensor}"] = value.clone()
        else:
            prefix = f"segformer.encoder.block.{stage}.{parts[3]}."
            module = ".".join(parts[4:-1])
            if module == "attn.kv":
                key_half, value_half = value.chunk(2, dim=0)
                out[prefix + f"attention.self.key.{tensor}"] = key_half.clone()
                out[prefix + f"attention.self.value.{tensor}"] = value_half.clone()
            else:
                out[prefix + f"{blocks[module]}.{tensor}"] = value.clone()
    return out


def _save(directory: Path, name: str, state: dict) -> tuple[Path, str]:
    path = directory / name
    torch.save(state, path)
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


class MobileNetV2UNetTest(unittest.TestCase):
    def test_shapes_parameter_count_and_backward_with_ignore(self) -> None:
        model = MobileNetV2UNet(num_classes=4)
        self.assertEqual(sum(parameter.numel() for parameter in model.parameters()), 2_563_948)
        with torch.no_grad():
            self.assertEqual(tuple(model.eval()(torch.rand(1, 3, 65, 97)).shape), (1, 4, 65, 97))
        model.train()
        masks = torch.randint(0, 4, (2, 64, 128))
        masks[:, :8] = 255
        loss = build_loss(255, loss="ce_dice")(model(torch.rand(2, 3, 64, 128)), masks)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(model.encoder[0][0].weight.grad.abs().sum().item(), 0)


class InputNormalizationTest(unittest.TestCase):
    def test_imagenet_norm_equals_manual_normalization_and_keeps_state_keys(self) -> None:
        torch.manual_seed(0)
        plain = build_model("unet_mobilenetv2", 4).eval()
        normalized = build_model("unet_mobilenetv2", 4, input_norm="imagenet").eval()
        normalized.load_state_dict(plain.state_dict(), strict=True)
        self.assertEqual(list(plain.state_dict()), list(normalized.state_dict()))
        image = torch.rand(1, 3, 32, 64)
        mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
        with torch.no_grad():
            torch.testing.assert_close(normalized(image), plain((image - mean) / std))
        with self.assertRaisesRegex(ValueError, "input_norm must be one of"):
            build_model("segformer_b0", 4, backend="pytorch", input_norm="caffe")

    def test_segmenter_rebuilds_normalized_model_with_identical_logits(self) -> None:
        torch.manual_seed(1)
        model = build_model("unet_mobilenetv2", 4, input_norm="imagenet").eval()
        image = torch.rand(1, 3, 64, 128)
        with torch.no_grad():
            expected = model(image)
        with tempfile.TemporaryDirectory() as directory:
            path, digest = _save(Path(directory), "model.pt", {
                "epoch": 1, "model_state_dict": model.state_dict(),
                "config": {"num_classes": 4, "classes": CLASSES, "ignore_index": 255,
                           "image_size": [64, 128], "loss": "ce_dice", "arch": "unet_mobilenetv2",
                           "base_channels": None, "input_norm": "imagenet"}})
            segmenter = Segmenter(path, digest)
        self.assertEqual(segmenter.model.input_norm, "imagenet")
        with torch.no_grad():
            self.assertTrue(torch.equal(segmenter.model(image), expected))


class LoadImagenetEncoderTest(unittest.TestCase):
    def test_segformer_encoder_round_trip_from_huggingface_names(self) -> None:
        torch.manual_seed(2)
        source = SegFormerB0(num_classes=4)
        target = SegFormerB0(num_classes=4)
        decoder_before = {key: value.clone() for key, value in target.state_dict().items()
                          if not key.startswith("stages.")}
        with tempfile.TemporaryDirectory() as directory:
            path, digest = _save(Path(directory), "mit.bin", _to_huggingface(source))
            report = load_imagenet_encoder(target, "segformer_b0", path=path, expected_sha256=digest)
        self.assertEqual(report["encoder_tensors"], 176)
        for key, value in target.state_dict().items():
            expected = source.state_dict()[key] if key.startswith("stages.") else decoder_before[key]
            self.assertTrue(torch.equal(value, expected), key)

    def test_mobilenet_encoder_round_trip_from_torchvision_names(self) -> None:
        torch.manual_seed(3)
        source = mobilenet_v2(weights=None).state_dict()
        target = MobileNetV2UNet(num_classes=4)
        head_before = target.head.weight.clone()
        with tempfile.TemporaryDirectory() as directory:
            path, digest = _save(Path(directory), "mnv2.pth", source)
            report = load_imagenet_encoder(target, "unet_mobilenetv2", path=path, expected_sha256=digest)
        self.assertEqual(report["encoder_tensors"], 306)
        own = target.state_dict()
        for key, value in source.items():
            parts = key.split(".")
            if parts[0] == "features" and int(parts[1]) < 18:
                self.assertTrue(torch.equal(own["encoder." + ".".join(parts[1:])], value), key)
        self.assertTrue(torch.equal(target.head.weight, head_before))

    def test_wrong_hash_missing_tensor_and_unsupported_arch_are_rejected(self) -> None:
        source = _to_huggingface(SegFormerB0(num_classes=4))
        with tempfile.TemporaryDirectory() as directory:
            path, _ = _save(Path(directory), "mit.bin", source)
            with self.assertRaisesRegex(ValueError, "differs from pinned"):
                load_imagenet_encoder(SegFormerB0(), "segformer_b0", path=path, expected_sha256="0" * 64)
            del source["segformer.encoder.layer_norm.3.bias"]
            path, digest = _save(Path(directory), "broken.bin", source)
            with self.assertRaisesRegex(ValueError, "encoder mismatch"):
                load_imagenet_encoder(SegFormerB0(), "segformer_b0", path=path, expected_sha256=digest)
        with self.assertRaisesRegex(ValueError, "no ImageNet encoder"):
            load_imagenet_encoder(build_model("unet", 4, base_channels=2), "unet")


class PretrainedConfigTest(unittest.TestCase):
    def test_pretrained_requires_supported_arch_and_imagenet_normalization(self) -> None:
        self.assertEqual((TrainingConfig().input_norm, TrainingConfig().pretrained), (None, None))
        with self.assertRaisesRegex(ValueError, "requires input_norm: imagenet"):
            TrainingConfig(arch="segformer_b0", backend="pytorch", pretrained="imagenet")
        with self.assertRaisesRegex(ValueError, "requires a PyTorch encoder architecture"):
            TrainingConfig(arch="unet", input_norm="imagenet", pretrained="imagenet")
        with self.assertRaisesRegex(ValueError, "pretrained must be"):
            TrainingConfig(arch="segformer_b0", backend="pytorch", input_norm="imagenet", pretrained="coco")

    def test_x06_configs_change_only_the_intended_keys(self) -> None:
        load = lambda name: vars(TrainingConfig.from_yaml(f"configs/{name}.yaml"))
        recipe_c = load("segformer-b0-ce-dice-adamw-lr1e-4")
        segformer = load("segformer-b0-pretrained-ce-dice-adamw-lr1e-4")
        self.assertEqual({**segformer, "input_norm": None, "pretrained": None},
                         {**recipe_c, "input_norm": None, "pretrained": None})
        pretrained = load("unet-mobilenetv2-pretrained-ce-dice-adamw-lr1e-4")
        scratch = load("unet-mobilenetv2-ce-dice-adamw-lr1e-4")
        self.assertEqual({**pretrained, "pretrained": None}, scratch)
        self.assertEqual({**pretrained, "arch": None, "backend": None},
                         {**segformer, "arch": None, "backend": None})

    def test_x07_x09_seed_replicates_change_only_the_seed(self) -> None:
        load = lambda name: vars(TrainingConfig.from_yaml(f"configs/{name}.yaml"))
        for model in ("unet-mobilenetv2-pretrained", "segformer-b0-pretrained",
                      "unet-resnet18-pretrained", "segformer-b1-pretrained"):
            base = load(f"{model}-ce-dice-adamw-lr1e-4")
            for seed in (43, 44):
                replicate = load(f"{model}-ce-dice-adamw-lr1e-4-seed{seed}")
                self.assertEqual(replicate["seed"], seed)
                self.assertEqual({**replicate, "seed": 42}, base)


class X08ModelsTest(unittest.TestCase):
    def test_segformer_b1_and_resnet18_unet_sizes_and_shapes(self) -> None:
        for model, parameters in ((SegFormerB1(num_classes=4), 13_678_276), (ResNet18UNet(num_classes=4), 14_343_524)):
            self.assertEqual(sum(parameter.numel() for parameter in model.parameters()), parameters)
            with torch.no_grad():
                self.assertEqual(tuple(model.eval()(torch.rand(1, 3, 65, 97)).shape), (1, 4, 65, 97))
        self.assertEqual(sum(parameter.numel() for parameter in SegFormerB0(num_classes=4).parameters()), 3_715_172)

    def test_segformer_b1_encoder_round_trip_from_huggingface_names(self) -> None:
        torch.manual_seed(4)
        source, target = SegFormerB1(num_classes=4), SegFormerB1(num_classes=4)
        head_before = target.linear_pred.weight.clone()
        with tempfile.TemporaryDirectory() as directory:
            path, digest = _save(Path(directory), "mit-b1.bin", _to_huggingface(source))
            report = load_imagenet_encoder(target, "segformer_b1", path=path, expected_sha256=digest)
        self.assertEqual(report["encoder_tensors"], 176)
        for key, value in target.state_dict().items():
            if key.startswith("stages."):
                self.assertTrue(torch.equal(value, source.state_dict()[key]), key)
        self.assertTrue(torch.equal(target.linear_pred.weight, head_before))

    def test_resnet18_round_trip_tolerates_only_missing_batch_counters(self) -> None:
        torch.manual_seed(5)
        source = {key: value for key, value in resnet18(weights=None).state_dict().items()
                  if not key.endswith("num_batches_tracked")}
        target = ResNet18UNet(num_classes=4)
        with tempfile.TemporaryDirectory() as directory:
            path, digest = _save(Path(directory), "r18.pth", source)
            report = load_imagenet_encoder(target, "unet_resnet18", path=path, expected_sha256=digest)
            self.assertEqual(report["encoder_tensors"], 100)
            own = target.state_dict()
            for key, value in source.items():
                if not key.startswith("fc."):
                    self.assertTrue(torch.equal(own["encoder." + key], value), key)
            del source["layer4.1.bn2.running_var"]
            path, digest = _save(Path(directory), "broken.pth", source)
            with self.assertRaisesRegex(ValueError, "encoder mismatch"):
                load_imagenet_encoder(ResNet18UNet(), "unet_resnet18", path=path, expected_sha256=digest)

    def test_x08_configs_differ_only_by_arch(self) -> None:
        load = lambda name: vars(TrainingConfig.from_yaml(f"configs/{name}.yaml"))
        b1 = load("segformer-b1-pretrained-ce-dice-adamw-lr1e-4")
        r18 = load("unet-resnet18-pretrained-ce-dice-adamw-lr1e-4")
        b0 = load("segformer-b0-pretrained-ce-dice-adamw-lr1e-4")
        self.assertEqual((b1["arch"], r18["arch"]), ("segformer_b1", "unet_resnet18"))
        self.assertEqual({**b1, "arch": None}, {**r18, "arch": None})
        self.assertEqual({**b1, "arch": None, "backend": None}, {**b0, "arch": None, "backend": None})


if __name__ == "__main__":
    unittest.main()
