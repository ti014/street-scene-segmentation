"""CPU contracts for the explicit native one-epoch CLI and state restoration."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, TensorDataset

from scripts import train_baseline as train
from src.data import RandomHorizontalFlip
from src.models.segformer import PRETRAINED_MODEL_ID, PRETRAINED_REVISION, PRETRAINED_SHA256
from src.training import build_loss, build_optimizer, save_checkpoint, set_seed, train_one_epoch
from src.training.config import CANONICAL_CLASSES, NATIVE_RESOLUTION_SMOKE, TrainingConfig, _CONFIG_KEYS
from src.training.engine import _capture_loader_generator


def native_config(**overrides):
    return TrainingConfig(**{**{"seed": 42, "image_size": (1024, 2048), "num_epochs": 1,
                               "loss": "ce_dice", "normalization": "imagenet",
                               "protocol": NATIVE_RESOLUTION_SMOKE}, **overrides})


class NativeResolutionConfigTest(unittest.TestCase):
    def test_opt_in_supports_all_five_tracks(self):
        for arch in ("unet", "fast_scnn", "enet", "segformer_b0"):
            for initialization in (("scratch", "pretrained") if arch == "segformer_b0" else (None,)):
                metadata = {}
                if initialization == "pretrained":
                    metadata = {"pretrained_model_id": PRETRAINED_MODEL_ID,
                                "pretrained_revision": PRETRAINED_REVISION,
                                "pretrained_sha256": PRETRAINED_SHA256}
                with self.subTest(arch=arch, initialization=initialization):
                    config = native_config(arch=arch, initialization=initialization, **metadata)
                    self.assertEqual(config.image_size, (1024, 2048))
                    self.assertEqual(config.classes, CANONICAL_CLASSES)

    def test_default_segformer_gate_stays_256x512(self):
        config = TrainingConfig(arch="segformer_b0", initialization="scratch")
        self.assertEqual(config.image_size, (256, 512))
        with self.assertRaisesRegex(ValueError, r"comparison requires image_size \[256,512\]"):
            TrainingConfig(arch="segformer_b0", initialization="scratch", image_size=(1024, 2048))

    def test_native_protocol_cannot_extend_budget_or_change_recipe(self):
        for key, value in {"seed": 43, "image_size": (512, 1024), "num_epochs": 2,
                           "learning_rate": 0.001, "normalization": None,
                           "loss": "cross_entropy", "num_classes": 3}.items():
            with self.subTest(key=key), self.assertRaises(ValueError):
                native_config(**{key: value})

    def test_pretrained_hash_and_canonical_classes_stay_required(self):
        with self.assertRaisesRegex(ValueError, "verified mit-b0"):
            native_config(arch="segformer_b0", initialization="pretrained")
        with self.assertRaisesRegex(ValueError, "canonical"):
            native_config(classes={0: "vehicle", 1: "road", 2: "pedestrian", 3: "background"})

    def test_historical_asdict_schema_does_not_gain_protocol_field(self):
        self.assertEqual(set(asdict(TrainingConfig())), _CONFIG_KEYS)
        self.assertNotIn("protocol", asdict(native_config()))
        with self.assertRaisesRegex(ValueError, "unsupported training protocol"):
            native_config(protocol="full-native-training")

    def test_yaml_opt_in_is_explicit_and_not_a_new_legacy_key(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.yaml"
            path.write_text("arch: segformer_b0\ninitialization: scratch\nseed: 42\n"
                            "image_size: [1024, 2048]\nnum_epochs: 1\nloss: ce_dice\n"
                            "normalization: imagenet\nclasses:\n  0: road\n  1: vehicle\n"
                            "  2: pedestrian\n  3: background\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "comparison requires"):
                TrainingConfig.from_yaml(path)
            self.assertEqual(TrainingConfig.from_yaml(path, protocol=NATIVE_RESOLUTION_SMOKE).num_epochs, 1)
            path.write_text(path.read_text(encoding="utf-8") + "protocol: native-resolution-smoke\n",
                            encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unknown configuration keys: protocol"):
                TrainingConfig.from_yaml(path, protocol=NATIVE_RESOLUTION_SMOKE)


class NativeResolutionCLIContractTest(unittest.TestCase):
    def args(self, **overrides):
        defaults = dict(protocol=NATIVE_RESOLUTION_SMOKE, data_format="raw", num_workers=2,
                        base_channels=16, max_train_samples=None, max_val_samples=None,
                        verify_resume_only=False, resume_verification_output=None,
                        resume_probe_output=None, resume=None)
        return argparse.Namespace(**{**defaults, **overrides})

    def test_cli_bounds_data_workers_budget_and_verification_modes(self):
        train._validate_native_smoke_args(self.args(), 1)
        for key, value in {"data_format": "processed", "num_workers": 0, "base_channels": 8,
                           "max_train_samples": 8, "max_val_samples": 8}.items():
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                train._validate_native_smoke_args(self.args(**{key: value}), 1)
        with self.assertRaisesRegex(ValueError, "exactly one epoch"):
            train._validate_native_smoke_args(self.args(), 2)
        with self.assertRaisesRegex(ValueError, "requires --resume-verification-output"):
            train._validate_native_smoke_args(self.args(verify_resume_only=True), 1)
        with self.assertRaisesRegex(ValueError, "require --resume last.pt"):
            train._validate_native_smoke_args(self.args(resume_probe_output=Path("proof.json")), 1)
        with self.assertRaisesRegex(ValueError, "require --protocol"):
            train._validate_native_smoke_args(self.args(protocol=None, verify_resume_only=True), 1)

    def test_inventory_requires_full_raw_counts(self):
        train._validate_native_smoke_counts(self.args(), range(2975), range(500))
        with self.assertRaisesRegex(ValueError, "2975 train and 500"):
            train._validate_native_smoke_counts(self.args(), range(8), range(500))

    def test_default_dataset_builder_remains_unchanged(self):
        args = self.args(protocol=None, data_root=Path("raw"))
        config = TrainingConfig()
        with patch.object(train, "build_cityscapes_dataset", return_value="legacy") as builder:
            self.assertEqual(train._build_training_dataset(args, config, "train"), "legacy")
        builder.assert_called_once_with(Path("raw"), "train", (256, 512), "raw")

    def test_native_pixels_flip_mapping_and_bad_geometry(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image = np.zeros((1024, 2048, 3), dtype=np.uint8)
            image[0, :5, 0] = [10, 20, 30, 40, 50]
            labels = np.full((1024, 2048), 7, dtype=np.uint8)
            labels[0, :5] = [7, 26, 24, 11, 0]
            for split in ("train", "val"):
                images, masks = root / f"leftImg8bit/{split}/city", root / f"gtFine/{split}/city"
                images.mkdir(parents=True)
                masks.mkdir(parents=True)
                Image.fromarray(image).save(images / "city_0_leftImg8bit.png")
                Image.fromarray(labels).save(masks / "city_0_gtFine_labelIds.png")
            args = self.args(data_root=root)
            val = train._build_training_dataset(args, native_config(), "val")
            self.assertIsNone(val.transform)
            val_image, val_mask = val[0]
            torch.testing.assert_close(val_image[0, 0, :5], torch.tensor([10, 20, 30, 40, 50]) / 255)
            self.assertEqual(val_mask[0, :5].tolist(), [0, 1, 2, 3, 255])
            training = train._build_training_dataset(args, native_config(), "train")
            self.assertIsInstance(training.transform, RandomHorizontalFlip)
            training.transform = RandomHorizontalFlip(p=1)
            train_image, train_mask = training[0]
            torch.testing.assert_close(train_image, val_image.flip(-1), rtol=0, atol=0)
            self.assertTrue(torch.equal(train_mask, val_mask.flip(-1)))
            for paths in (training.pairs[0], val.pairs[0]):
                Image.fromarray(np.zeros((256, 512, 3), dtype=np.uint8)).save(paths[0])
                Image.fromarray(np.zeros((256, 512), dtype=np.uint8)).save(paths[1])
            for dataset in (training, val):
                with self.assertRaisesRegex(ValueError, "every raw pair at 1024x2048"):
                    dataset[0]


class NativeResumeProofTest(unittest.TestCase):
    def setUp(self):
        self.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, self.previous_threads)

    def fixture(self, root):
        set_seed(42)
        data = TensorDataset(torch.rand(4, 3, 4, 8), torch.randint(0, 4, (4, 4, 8)))
        loaders = [DataLoader(data, batch_size=2, shuffle=split == 0,
                              generator=torch.Generator().manual_seed(42 + split)) for split in (0, 1)]
        model = torch.nn.Conv2d(3, 4, 1)
        optimizer = build_optimizer(model)
        loss = train_one_epoch(model, loaders[0], optimizer, build_loss(loss="ce_dice"), torch.device("cpu"))
        output, checkpoints = root / "run", root / "checkpoints/run"
        output.mkdir()
        (output / "history.json").write_text("original", encoding="utf-8")
        config = {"protocol": NATIVE_RESOLUTION_SMOKE, "num_epochs": 1, "arch": "unet",
                  "device": "cuda", "pipeline_sha256": "pinned", "normalization": "imagenet",
                  "resolved_normalization": "imagenet", "input_normalization": "imagenet_mean_std",
                  "normalization_mean": [0.485, 0.456, 0.406],
                  "normalization_std": [0.229, 0.224, 0.225]}
        with patch.object(torch.cuda, "is_available", return_value=False):
            save_checkpoint(checkpoints / "last.pt", model, optimizer, 1, loss, 1.0,
                            {"train_loss": [loss], "val_loss": [1.0]}, config=config,
                            sampler_state={"train": _capture_loader_generator(loaders[0]),
                                           "validation": _capture_loader_generator(loaders[1])})
        shutil.copyfile(checkpoints / "last.pt", checkpoints / "best.pt")
        args = argparse.Namespace(resume=checkpoints / "last.pt", output_dir=output,
                                  verify_resume_only=True, resume_probe_output=None,
                                  resume_verification_output=root / "proof.json")
        return args, loaders, checkpoints, config

    def test_cpu_native_restore_preserves_all_original_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args, loaders, checkpoints, _ = self.fixture(root)
            before = {str(path): path.read_bytes() for path in root.rglob("*") if path.is_file()}
            for loader in loaders:
                loader.generator.manual_seed(100)
            fresh = torch.nn.Conv2d(3, 4, 1)
            with patch.object(torch.cuda, "is_available", return_value=False):
                train._verify_native_resume(args, fresh, build_optimizer(fresh), build_loss(loss="ce_dice"),
                                            *loaders, checkpoints, torch.device("cpu"))
            proof = json.loads(args.resume_verification_output.read_text())
            self.assertEqual(proof["status"], "validated")
            self.assertTrue(all(proof["checks"].values()))
            self.assertEqual(proof["optimizer_updates_after_restore"], 0)
            self.assertEqual(proof["checkpoint_hashes_before"], proof["checkpoint_hashes_after"])
            for path, content in before.items():
                self.assertEqual(Path(path).read_bytes(), content, path)

    def test_resume_verification_does_not_weaken_pipeline_or_epoch_gates(self):
        with tempfile.TemporaryDirectory() as directory:
            args, _, checkpoints, config = self.fixture(Path(directory))
            self.assertEqual(train._resume_epoch(args, {**config, "device": "cpu"}, checkpoints), 1)
            with self.assertRaisesRegex(ValueError, "pipeline_sha256"):
                train._resume_epoch(args, {**config, "pipeline_sha256": "changed"}, checkpoints)
            args.verify_resume_only = False
            with self.assertRaisesRegex(ValueError, "target epochs must exceed"):
                train._resume_epoch(args, config, checkpoints)
            args.verify_resume_only = True
            with self.assertRaisesRegex(ValueError, "protocol"):
                train._resume_epoch(args, {**config, "protocol": None}, checkpoints)

    def test_cpu_restore_retains_saved_cuda_rng_without_claiming_device_restore(self):
        with tempfile.TemporaryDirectory() as directory:
            args, loaders, checkpoints, _ = self.fixture(Path(directory))
            state = torch.load(args.resume, map_location="cpu", weights_only=True)
            state["rng_state"]["cuda"] = [torch.tensor([5, 8, 13], dtype=torch.uint8)]
            torch.save(state, args.resume)
            before = args.resume.read_bytes()
            model = torch.nn.Conv2d(3, 4, 1)
            with patch.object(torch.cuda, "is_available", return_value=False):
                train._verify_native_resume(args, model, build_optimizer(model), build_loss(loss="ce_dice"),
                                            *loaders, checkpoints, torch.device("cpu"))
            proof = json.loads(args.resume_verification_output.read_text())
            self.assertTrue(proof["checks"]["saved_cuda_rng_payload_integrity"])
            self.assertFalse(proof["cuda_rng_restoration_verified"])
            self.assertEqual(proof["rng_components_restored"], ["python", "numpy", "torch"])
            self.assertEqual(args.resume.read_bytes(), before)

    def test_resume_proof_cannot_overwrite_run_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            args, loaders, checkpoints, _ = self.fixture(Path(directory))
            args.resume_verification_output = args.output_dir / "new-proof.json"
            model = torch.nn.Conv2d(3, 4, 1)
            with self.assertRaisesRegex(ValueError, "outside the original"):
                train._verify_native_resume(args, model, build_optimizer(model), build_loss(),
                                            *loaders, checkpoints, torch.device("cpu"))

    def test_state_comparison_rejects_tensor_dtype_keys_and_rng_mismatch(self):
        train._assert_exact_state({"state": torch.tensor([1.0])}, {"state": torch.tensor([1.0])}, "proof")
        for bad in ({"state": torch.tensor([2.0])}, {"state": torch.tensor([1])}, {}):
            with self.assertRaisesRegex(ValueError, "differs|keys differ"):
                train._assert_exact_state({"state": torch.tensor([1.0])}, bad, "proof")


if __name__ == "__main__":
    unittest.main()
