"""SegFormer-B0 architecture, model factory, checkpoint and resume contracts."""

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
from src.inference.pipeline import Segmenter
from src.models import UNet, build_model
from src.models.segformer_pytorch import SegFormerB0, SegFormerB0HR
from src.training import TrainingConfig, build_loss

CLASSES = {0: "road", 1: "vehicle", 2: "pedestrian", 3: "background"}


class SegFormerB0Test(unittest.TestCase):
    def test_output_matches_input_resolution_and_classes(self) -> None:
        model = SegFormerB0(num_classes=4).eval()
        with torch.no_grad():
            self.assertEqual(tuple(model(torch.rand(2, 3, 256, 512)).shape), (2, 4, 256, 512))
            self.assertEqual(tuple(model(torch.rand(1, 3, 65, 97)).shape), (1, 4, 65, 97))

    def test_parameter_count_matches_reference_mit_b0(self) -> None:
        model = SegFormerB0(num_classes=4)
        self.assertEqual(sum(parameter.numel() for parameter in model.parameters()), 3_715_172)

    def test_forward_backward_with_ignored_pixels(self) -> None:
        torch.manual_seed(0)
        model = SegFormerB0(num_classes=4).train()
        masks = torch.randint(0, 4, (2, 64, 128))
        masks[:, :16] = 255
        loss = build_loss(255, loss="ce_dice")(model(torch.rand(2, 3, 64, 128)), masks)
        loss.backward()

        self.assertTrue(torch.isfinite(loss))
        gradients = [parameter.grad for parameter in model.parameters()]
        self.assertTrue(all(grad is not None and torch.isfinite(grad).all() for grad in gradients))
        self.assertGreater(model.stages[0].patch_embed.proj.weight.grad.abs().sum().item(), 0)


class SegFormerB0HRTest(unittest.TestCase):
    def test_shapes_parameter_count_and_reference_layout(self) -> None:
        model = SegFormerB0HR(num_classes=4).eval()
        with torch.no_grad():
            self.assertEqual(tuple(model(torch.rand(2, 3, 256, 512)).shape), (2, 4, 256, 512))
            self.assertEqual(tuple(model(torch.rand(1, 3, 65, 97)).shape), (1, 4, 65, 97))
        self.assertEqual(sum(parameter.numel() for parameter in model.parameters()), 3_796_548)
        self.assertFalse(hasattr(model, "linear_pred"))
        reference = {key for key in SegFormerB0(num_classes=4).state_dict() if not key.startswith("linear_pred.")}
        self.assertTrue(reference.issubset(model.state_dict()))

    def test_backward_reaches_detail_branch_and_encoder_with_ignored_pixels(self) -> None:
        torch.manual_seed(0)
        model = SegFormerB0HR(num_classes=4).train()
        masks = torch.randint(0, 4, (2, 64, 128))
        masks[:, :16] = 255
        loss = build_loss(255, loss="ce_dice")(model(torch.rand(2, 3, 64, 128)), masks)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(parameter.grad is not None and torch.isfinite(parameter.grad).all()
                            for parameter in model.parameters()))
        self.assertGreater(model.detail[0][0].weight.grad.abs().sum().item(), 0)
        self.assertGreater(model.stages[0].patch_embed.proj.weight.grad.abs().sum().item(), 0)

    def test_hr_config_differs_from_recipe_c_only_by_arch(self) -> None:
        hr = TrainingConfig.from_yaml("configs/segformer-b0-hr-ce-dice-adamw-lr1e-4.yaml")
        self.assertEqual(hr.arch, "segformer_b0_hr")
        for other in ("segformer-b0-ce-dice-adamw-lr1e-4", "unet-ce-dice-adamw-lr1e-4"):
            reference = TrainingConfig.from_yaml(f"configs/{other}.yaml")
            self.assertEqual({**vars(hr), "arch": None, "backend": None},
                             {**vars(reference), "arch": None, "backend": None})


class BuildModelTest(unittest.TestCase):
    def test_builds_known_architectures(self) -> None:
        unet = build_model("unet", 4, base_channels=2)
        self.assertIsInstance(unet, UNet)
        self.assertEqual(unet.encoder1.layers[0].out_channels, 2)
        self.assertIsInstance(build_model("segformer_b0", 4, backend="pytorch"), SegFormerB0)
        self.assertIsInstance(build_model("segformer_b0", 4, backend="pytorch", base_channels=None), SegFormerB0)
        self.assertIs(type(build_model("segformer_b0", 4, backend="pytorch")), SegFormerB0)
        self.assertIs(type(build_model("segformer_b0_hr", 4, base_channels=None)), SegFormerB0HR)
        with self.assertRaisesRegex(ValueError, "segformer_b0_hr does not use base_channels"):
            build_model("segformer_b0_hr", 4, base_channels=16)

    def test_rejects_unknown_architecture_and_unused_width(self) -> None:
        with self.assertRaisesRegex(ValueError, "unknown model architecture"):
            build_model("resnet", 4)
        with self.assertRaisesRegex(ValueError, "base_channels"):
            build_model("segformer_b0", 4, backend="pytorch", base_channels=16)

    def test_config_arch_defaults_to_unet_and_is_validated(self) -> None:
        self.assertEqual(TrainingConfig().arch, "unet")
        self.assertEqual(TrainingConfig.from_yaml("configs/unet-ce-dice.yaml").arch, "unet")
        self.assertEqual(TrainingConfig.from_yaml("configs/segformer-b0-ce-dice.yaml").arch, "segformer_b0")
        with self.assertRaisesRegex(ValueError, "arch must be one of"):
            TrainingConfig(arch="vit")


class CheckpointArchTest(unittest.TestCase):
    def _save(self, path: Path, model: torch.nn.Module, **config: object) -> str:
        torch.save({"epoch": 1, "model_state_dict": model.state_dict(),
                    "config": {"num_classes": 4, "classes": CLASSES, "ignore_index": 255,
                               "image_size": [64, 128], "loss": "ce_dice", **config}}, path)
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def test_checkpoint_without_arch_loads_as_unet(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "legacy.pt"
            segmenter = Segmenter(path, self._save(path, UNet(base_channels=2), base_channels=2))
        self.assertEqual(segmenter.arch, "unet")
        self.assertIsInstance(segmenter.model, UNet)

    def test_segformer_checkpoint_round_trip_gives_identical_logits(self) -> None:
        torch.manual_seed(1)
        model = SegFormerB0(num_classes=4).eval()
        image = torch.rand(1, 3, 64, 128)
        with torch.no_grad():
            expected = model(image)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "segformer.pt"
            digest = self._save(path, model, arch="segformer_b0", base_channels=None)
            segmenter = Segmenter(path, digest)
        self.assertIsInstance(segmenter.model, SegFormerB0)
        self.assertFalse(segmenter.model.training)
        with torch.no_grad():
            self.assertTrue(torch.equal(segmenter.model(image), expected))

    def test_segformer_hr_checkpoint_round_trip_gives_identical_logits(self) -> None:
        torch.manual_seed(2)
        model = SegFormerB0HR(num_classes=4).eval()
        image = torch.rand(1, 3, 64, 128)
        with torch.no_grad():
            expected = model(image)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "segformer-hr.pt"
            segmenter = Segmenter(path, self._save(path, model, arch="segformer_b0_hr", base_channels=None))
        self.assertIs(type(segmenter.model), SegFormerB0HR)
        with torch.no_grad():
            self.assertTrue(torch.equal(segmenter.model(image), expected))


class ResumeArchTest(unittest.TestCase):
    def test_segformer_cli_trains_and_resume_refuses_arch_change(self) -> None:
        project = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "data"
            rng = np.random.default_rng(7)
            for split, length in (("train", 2), ("val", 2), ("test", 1)):
                image_dir = data / "leftImg8bit" / split / "city"
                mask_dir = data / "gtFine" / split / "city"
                image_dir.mkdir(parents=True)
                mask_dir.mkdir(parents=True)
                for index in range(length):
                    Image.fromarray(rng.integers(0, 256, (32, 64, 3), dtype=np.uint8)).save(
                        image_dir / f"city_{index}_leftImg8bit.png")
                    Image.fromarray(rng.choice(np.array([7, 26, 24, 11, 0], dtype=np.uint8), (32, 64))).save(
                        mask_dir / f"city_{index}_gtFine_labelIds.png")
            processed = root / "processed"
            preprocess(data, processed, (32, 64), workers=1)
            common = "seed: 42\nimage_size: [32, 64]\nbatch_size: 2\nloss: ce_dice\n"
            unet_config, segformer_config = root / "unet.yaml", root / "segformer.yaml"
            unet_config.write_text(common, encoding="utf-8")
            segformer_config.write_text(common + "arch: segformer_b0\nbackend: pytorch\n", encoding="utf-8")

            def run(config: Path, output: Path, epochs: int, *extra: str) -> subprocess.CompletedProcess:
                return subprocess.run(
                    [sys.executable, str(project / "scripts/train_baseline.py"),
                     "--data-root", str(processed), "--config", str(config),
                     "--output-dir", str(output), "--device", "cpu", "--num-workers", "0",
                     "--epochs", str(epochs), *extra], cwd=project, capture_output=True,
                    text=True, timeout=120, env={**os.environ, "OMP_NUM_THREADS": "1"},
                )

            segformer_run = run(segformer_config, root / "outputs" / "segformer", 1)
            self.assertEqual(segformer_run.returncode, 0, segformer_run.stdout + segformer_run.stderr)
            saved = json.loads((root / "outputs" / "segformer" / "config.json").read_text(encoding="utf-8"))
            self.assertEqual((saved["arch"], saved["base_channels"]), ("segformer_b0", None))
            checkpoint = torch.load(root / "checkpoints" / "segformer" / "last.pt",
                                    map_location="cpu", weights_only=True)
            self.assertEqual(checkpoint["config"]["arch"], "segformer_b0")
            SegFormerB0(num_classes=4).load_state_dict(checkpoint["model_state_dict"], strict=True)
            last_segformer = root / "checkpoints" / "segformer" / "last.pt"
            continued = run(segformer_config, root / "outputs" / "segformer", 2,
                            "--resume", str(last_segformer))
            self.assertEqual(continued.returncode, 0, continued.stdout + continued.stderr)
            self.assertEqual(torch.load(last_segformer, weights_only=True)["epoch"], 2)

            width = run(segformer_config, root / "outputs" / "width", 1, "--base-channels", "8")
            self.assertNotEqual(width.returncode, 0)
            self.assertIn("--base-channels only applies to arch unet", width.stderr)

            unet_run = run(unet_config, root / "outputs" / "unet", 1, "--base-channels", "2")
            self.assertEqual(unet_run.returncode, 0, unet_run.stdout + unet_run.stderr)
            last = root / "checkpoints" / "unet" / "last.pt"
            before = last.read_bytes()
            switched = run(segformer_config, root / "outputs" / "unet", 2, "--resume", str(last))
            self.assertNotEqual(switched.returncode, 0)
            self.assertRegex(switched.stderr, r"resume configuration differs: .*arch")
            self.assertEqual(last.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
