"""Bound the approved native convergence recipe and ordinary checkpoint recovery."""

import argparse
import copy
from dataclasses import asdict
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import yaml

from scripts import train_baseline as train
from src.data import RandomHorizontalFlip
from src.models.normalization import normalization_metadata
from src.models.segformer import PRETRAINED_MODEL_ID, PRETRAINED_REVISION, PRETRAINED_SHA256
from src.training import build_loss, build_optimizer, fit, set_seed
from src.training.config import (
    NATIVE_RESOLUTION_CONVERGENCE, NATIVE_RESOLUTION_SMOKE, TrainingConfig, _CONFIG_KEYS,
)
from src.training.early_stopping import EarlyStoppingConfig


def convergence_config(arch="unet", initialization=None, **overrides):
    values = {"arch": arch, "initialization": initialization, "seed": 42,
              "image_size": (1024, 2048),
              "batch_size": {"unet": 2, "fast_scnn": 4, "enet": 4, "segformer_b0": 1}[arch],
              "num_epochs": 100, "learning_rate": 1e-4, "loss": "ce_dice",
              "normalization": "imagenet", "early_stopping": EarlyStoppingConfig(10, 0.001, 30),
              "protocol": NATIVE_RESOLUTION_CONVERGENCE}
    if initialization == "pretrained":
        values.update(pretrained_model_id=PRETRAINED_MODEL_ID, pretrained_revision=PRETRAINED_REVISION,
                      pretrained_sha256=PRETRAINED_SHA256)
    return TrainingConfig(**{**values, **overrides})


def convergence_args(**overrides):
    values = dict(protocol=NATIVE_RESOLUTION_CONVERGENCE, data_format="raw", num_workers=2,
                  base_channels=16, max_train_samples=None, max_val_samples=None,
                  track_miou=True, miou_first_epoch=30, verify_resume_only=False,
                  resume_verification_output=None, resume_probe_output=None, resume=None,
                  finalize_completed_run=False)
    return argparse.Namespace(**{**values, **overrides})


class NativeConvergenceConfigTest(unittest.TestCase):
    def test_explicit_native_100_epoch_recipe_supports_all_five_tracks(self):
        for arch, initialization in (("unet", None), ("fast_scnn", None), ("enet", None),
                                     ("segformer_b0", "scratch"), ("segformer_b0", "pretrained")):
            with self.subTest(arch=arch, initialization=initialization):
                config = convergence_config(arch, initialization)
                self.assertEqual(config.num_epochs, 100)
                self.assertEqual(config.image_size, (1024, 2048))
                self.assertEqual(config.early_stopping, EarlyStoppingConfig(10, 0.001, 30))
                self.assertNotIn("protocol", asdict(config))

    def test_new_protocol_rejects_budget_batch_and_recipe_changes(self):
        invalid = {"seed": 43, "image_size": (256, 512), "batch_size": 4,
                   "learning_rate": 0.001, "normalization": None, "loss": "cross_entropy",
                   "early_stopping": None}
        for key, value in invalid.items():
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                convergence_config(**{key: value})
        for budget in (1, 99, 101):
            with self.subTest(budget=budget), self.assertRaisesRegex(ValueError, "num_epochs=100"):
                convergence_config(num_epochs=budget)
        for policy in (EarlyStoppingConfig(11, 0.001, 30), EarlyStoppingConfig(10, 0.002, 30),
                       EarlyStoppingConfig(10, 0.001, 29)):
            with self.subTest(policy=policy), self.assertRaisesRegex(ValueError, "early_stopping"):
                convergence_config(early_stopping=policy)
        for arch, batch in (("fast_scnn", 2), ("enet", 2), ("segformer_b0", 2)):
            with self.subTest(arch=arch), self.assertRaisesRegex(ValueError, "batch_size"):
                convergence_config(arch, "scratch" if arch == "segformer_b0" else None,
                                   batch_size=batch)

    def test_yaml_opt_in_does_not_change_legacy_schema_smoke_or_default_gate(self):
        self.assertEqual(set(asdict(TrainingConfig())), _CONFIG_KEYS)
        self.assertIsNone(TrainingConfig().early_stopping)
        self.assertEqual(TrainingConfig(arch="segformer_b0", initialization="scratch").image_size,
                         (256, 512))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "native.yaml"
            path.write_text(yaml.safe_dump(asdict(convergence_config("segformer_b0", "scratch"))),
                            encoding="utf-8")
            self.assertEqual(TrainingConfig.from_yaml(path, protocol=NATIVE_RESOLUTION_CONVERGENCE),
                             convergence_config("segformer_b0", "scratch"))
            with self.assertRaisesRegex(ValueError, r"comparison requires image_size \[256,512\]"):
                TrainingConfig.from_yaml(path)
            with self.assertRaisesRegex(ValueError, "native-resolution-smoke requires num_epochs=1"):
                TrainingConfig.from_yaml(path, protocol=NATIVE_RESOLUTION_SMOKE)
            path.write_text(path.read_text(encoding="utf-8") + "protocol: native-resolution-convergence\n",
                            encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unknown configuration keys: protocol"):
                TrainingConfig.from_yaml(path, protocol=NATIVE_RESOLUTION_CONVERGENCE)


class NativeConvergenceCLIContractTest(unittest.TestCase):
    def test_target100_and_native_full_data_policy_pass_then_forbidden_overrides_fail(self):
        args = convergence_args()
        train._validate_native_smoke_args(args, 100)
        train._validate_native_convergence_args(args, 100)
        train._validate_native_smoke_counts(args, range(2975), range(500))
        for budget in (1, 99, 101):
            with self.subTest(budget=budget), self.assertRaisesRegex(ValueError, "target epochs=100"):
                train._validate_native_convergence_args(args, budget)
        for key, value in {"data_format": "processed", "num_workers": 0, "base_channels": 8,
                           "max_train_samples": 100, "max_val_samples": 100,
                           "track_miou": False, "miou_first_epoch": 1}.items():
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                train._validate_native_convergence_args(convergence_args(**{key: value}), 100)
        with self.assertRaisesRegex(ValueError, "2975 train and 500 validation"):
            train._validate_native_smoke_counts(args, range(2975), range(499))
        with self.assertRaisesRegex(ValueError, "exactly one epoch"):
            train._validate_native_smoke_args(convergence_args(protocol=NATIVE_RESOLUTION_SMOKE), 100)

    def test_convergence_uses_native_reader_and_paired_flip_without_resize(self):
        args = convergence_args(data_root=Path("raw"))
        with patch.object(train, "NativeResolutionDataset", return_value="native") as builder:
            self.assertEqual(train._build_training_dataset(args, convergence_config(), "train"), "native")
            self.assertIsInstance(builder.call_args.kwargs["transform"], RandomHorizontalFlip)
            builder.assert_called_once()
        with patch.object(train, "NativeResolutionDataset", return_value="native") as builder:
            train._build_training_dataset(args, convergence_config(), "val")
            builder.assert_called_once_with(Path("raw"), "val", transform=None)

    def test_cli_accepts_new_protocol_but_keeps_one_batch_proof_smoke_only(self):
        with patch("sys.argv", ["train_baseline.py", "--protocol", NATIVE_RESOLUTION_CONVERGENCE]):
            self.assertEqual(train.parse_args().protocol, NATIVE_RESOLUTION_CONVERGENCE)
        for mode in ({"verify_resume_only": True}, {"resume_probe_output": Path("proof.json")}):
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "require --protocol native-resolution-smoke"):
                train._validate_native_smoke_args(convergence_args(**mode), 100)


class NativeConvergenceRecoveryTest(unittest.TestCase):
    def recipe(self):
        return {**asdict(convergence_config()), "protocol": NATIVE_RESOLUTION_CONVERGENCE,
                "image_size": [1024, 2048], "device": "cpu", "pipeline_sha256": "pinned-new-source",
                **normalization_metadata("unet", "imagenet")}

    @staticmethod
    def history(epoch, plateau=False):
        scores = [0.1 + 0.002 * index for index in range(epoch)]
        if plateau and epoch >= 30:
            scores[29:] = [0.5 + 0.00005 * index for index in range(epoch - 29)]
        return {"train_loss": [1.0] * epoch, "val_loss": [1.0] * epoch,
                "val_miou": scores, "val_pixel_accuracy": [0.5] * epoch,
                "val_iou": [[0.5] * 4 for _ in range(epoch)],
                "val_confusion_matrix": [[[1 if row == column else 0 for column in range(4)]
                                          for row in range(4)] for _ in range(epoch)],
                "epoch_seconds": [0.01] * epoch, "peak_cuda_allocated_mib": [None] * epoch,
                "peak_cuda_reserved_mib": [None] * epoch}

    def test_resume_any_incomplete_own_epoch_rejects_smoke_changed_source_or_terminal_budget(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoints = Path(directory) / "checkpoints"
            checkpoints.mkdir()
            args = convergence_args(resume=checkpoints / "last.pt")
            recipe = self.recipe()
            for epoch in (1, 29, 30, 39, 99):
                saved = {"epoch": epoch, "config": recipe, "history": self.history(epoch)}
                torch.save(saved, checkpoints / "last.pt")
                torch.save(saved, checkpoints / "best.pt")
                self.assertEqual(train._resume_epoch(args, recipe, checkpoints), epoch)
            for key, value in (("protocol", NATIVE_RESOLUTION_SMOKE),
                               ("pipeline_sha256", "old-smoke-source")):
                torch.save({"epoch": 1, "config": {**recipe, key: value}}, checkpoints / "last.pt")
                original = (checkpoints / "last.pt").read_bytes()
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                    train._resume_epoch(args, recipe, checkpoints)
                self.assertEqual((checkpoints / "last.pt").read_bytes(), original)
            torch.save({"epoch": 100, "config": recipe, "history": self.history(100)},
                       checkpoints / "last.pt")
            with self.assertRaisesRegex(ValueError, "checkpoint is terminal"):
                train._resume_epoch(args, recipe, checkpoints)

    def test_finalize_only_requires_new_protocol_resume_and_terminal_complete_history(self):
        train._validate_native_smoke_args(
            convergence_args(resume=Path("last.pt"), finalize_completed_run=True), 100)
        for overrides in ({"resume": None}, {"protocol": NATIVE_RESOLUTION_SMOKE},
                          {"protocol": None}, {"verify_resume_only": True}):
            with self.subTest(overrides=overrides), self.assertRaisesRegex(ValueError, "requires|require"):
                train._validate_native_smoke_args(convergence_args(
                    **{**dict(resume=Path("last.pt"), finalize_completed_run=True), **overrides}), 100)
        with tempfile.TemporaryDirectory() as directory:
            checkpoints = Path(directory)
            args = convergence_args(resume=checkpoints / "last.pt", finalize_completed_run=True)
            recipe = self.recipe()
            for epoch, plateau in ((100, False), (40, True)):
                state = {"epoch": epoch, "config": recipe, "history": self.history(epoch, plateau)}
                torch.save(state, checkpoints / "last.pt")
                torch.save(state, checkpoints / "best.pt")
                self.assertEqual(train._resume_epoch(args, recipe, checkpoints), epoch)
            for epoch, plateau in ((1, False), (39, True)):
                torch.save({"epoch": epoch, "config": recipe, "history": self.history(epoch, plateau)},
                           checkpoints / "last.pt")
                with self.subTest(epoch=epoch), self.assertRaisesRegex(ValueError, "terminal convergence"):
                    train._resume_epoch(args, recipe, checkpoints)
            state = {"epoch": 40, "config": recipe, "history": self.history(40, True)}
            state["history"]["train_loss"].pop()
            torch.save(state, checkpoints / "last.pt")
            with self.assertRaisesRegex(ValueError, "complete per-epoch history"):
                train._resume_epoch(args, recipe, checkpoints)
            torch.save({"epoch": 41, "config": recipe, "history": self.history(41, True)},
                       checkpoints / "last.pt")
            with self.assertRaisesRegex(ValueError, "past its early-stopping epoch"):
                train._resume_epoch(args, recipe, checkpoints)

    def test_ordinary_fit_cpu_resume_restores_model_adam_rng_and_loader_generators(self):
        """Exercise recovery on tiny tensors; this is not a full native CLI run."""
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous_threads)
        generator = torch.Generator().manual_seed(19)
        data = TensorDataset(torch.rand(6, 3, 5, 7, generator=generator),
                             torch.randint(0, 4, (6, 5, 7), generator=generator))

        def execute(path, epochs, resume=None):
            set_seed(42)
            model = nn.Sequential(nn.Conv2d(3, 4, 1), nn.Dropout2d(0.2))
            optimizer = build_optimizer(model, 1e-4)
            loaders = [DataLoader(data, batch_size=2, shuffle=split == 0,
                                  generator=torch.Generator().manual_seed(42 + split)) for split in (0, 1)]
            fit(model, *loaders, optimizer, build_loss(loss="ce_dice"), epochs, torch.device("cpu"),
                checkpoint_dir=path, resume_from=resume, config=self.recipe(), num_classes=4,
                validation_criterion=build_loss(), early_stopping=EarlyStoppingConfig(10, 0.001, 30))
            return torch.load(path / "last.pt", map_location="cpu", weights_only=True)

        with tempfile.TemporaryDirectory() as directory, patch.object(torch.cuda, "is_available", return_value=False):
            root = Path(directory)
            whole = execute(root / "whole", 3)
            first = execute(root / "resumed", 1)
            self.assertEqual(first["epoch"], 1)
            args = convergence_args(resume=root / "resumed/last.pt")
            self.assertEqual(train._resume_epoch(args, self.recipe(), root / "resumed"), 1)
            resumed = execute(root / "resumed", 2, root / "resumed/last.pt")
            self.assertEqual(resumed["epoch"], 3)
            for key in ("model_state_dict", "optimizer_state_dict", "rng_state", "sampler_state", "config"):
                train._assert_exact_state(whole[key], resumed[key], key)
            for key in ("train_loss", "val_loss", "val_miou", "val_iou", "val_confusion_matrix"):
                self.assertEqual(whole["history"][key], resumed["history"][key], key)

    def test_terminal_restore_no_iterations_or_updates_and_heals_last_miou_callback(self):
        """Use real Adam state plus synthetic terminal histories to test recovery."""
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous_threads)
        with tempfile.TemporaryDirectory() as directory, patch.object(torch.cuda, "is_available", return_value=False):
            root = Path(directory)
            set_seed(42)
            data = TensorDataset(torch.rand(4, 3, 4, 8), torch.randint(0, 4, (4, 4, 8)))
            loaders = [DataLoader(data, batch_size=2, shuffle=split == 0,
                                  generator=torch.Generator().manual_seed(42 + split)) for split in (0, 1)]
            model = nn.Conv2d(3, 4, 1)
            recipe = self.recipe()
            fit(model, *loaders, build_optimizer(model), build_loss(loss="ce_dice"), 1,
                torch.device("cpu"), checkpoint_dir=root / "initial", config=recipe, num_classes=4,
                validation_criterion=build_loss(), early_stopping=EarlyStoppingConfig(10, 0.001, 30))
            initial = torch.load(root / "initial/last.pt", map_location="cpu", weights_only=True)
            for epoch, plateau in ((40, True), (100, False)):
                with self.subTest(epoch=epoch):
                    output, checkpoints = root / f"run-{epoch}", root / f"checkpoints-{epoch}"
                    output.mkdir()
                    checkpoints.mkdir()
                    state = {**initial, "epoch": epoch, "history": self.history(epoch, plateau)}
                    torch.save(state, checkpoints / "last.pt")
                    best = copy.deepcopy(state)
                    best["epoch"] = 1
                    best["history"] = {key: values[:1] for key, values in state["history"].items()}
                    torch.save(best, checkpoints / "best.pt")
                    before = {name: (checkpoints / name).read_bytes() for name in ("last.pt", "best.pt")}
                    args = convergence_args(output_dir=output, resume=checkpoints / "last.pt",
                                            finalize_completed_run=True)
                    self.assertEqual(train._resume_epoch(args, recipe, checkpoints), epoch)
                    fresh = nn.Conv2d(3, 4, 1)
                    optimizer = build_optimizer(fresh)
                    for loader in loaders:
                        loader.generator.manual_seed(123)
                    with patch.object(DataLoader, "__iter__", side_effect=AssertionError("must not iterate")), \
                            patch.object(torch.optim.Adam, "step", side_effect=AssertionError("must not update")), \
                            patch.object(train, "fit", side_effect=AssertionError("must not train")):
                        restored = train._restore_convergence_finalization(
                            fresh, optimizer, args, *loaders, torch.device("cpu"))
                        train.MiouCheckpointTracker(output, checkpoints, epoch, True, 30)
                        train._write_run_artifacts(restored["history"], recipe, output)
                        train._write_summary(output, checkpoints, restored["history"], 100, time.perf_counter())
                    self.assertEqual(torch.load(checkpoints / "best_miou.pt", weights_only=True)["epoch"], epoch)
                    self.assertEqual((checkpoints / "best_miou.pt").read_bytes(), before["last.pt"])
                    for name, content in before.items():
                        self.assertEqual((checkpoints / name).read_bytes(), content)
                    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
                    self.assertEqual(summary["completed_epochs"], epoch)
                    self.assertEqual(summary["stop_reason"], "early_stopping" if plateau else "max_epochs")


class NativeConvergenceEnvironmentTest(unittest.TestCase):
    @staticmethod
    def environment():
        return {"python": "retained-python", "torch": "2.6.0+cu124", "cuda": "12.4",
                "device": "cuda", "gpu": "NVIDIA GeForce RTX 4070 Ti SUPER",
                "torch_num_threads": 2, "cudnn_enabled": True, "cudnn_allow_tf32": True,
                "matmul_allow_tf32": False, "cudnn_deterministic": True, "cudnn_benchmark": False}

    def test_same_runtime_passes_normal_resume_and_terminal_finalization_without_writes(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            path = output / "environment.json"
            current = self.environment()
            path.write_text(json.dumps(current, indent=2), encoding="utf-8")
            original = path.read_bytes()
            for finalization in (False, True):
                args = convergence_args(output_dir=output, resume=output / "last.pt",
                                        finalize_completed_run=finalization)
                train._validate_convergence_resume_environment(args, current)
                self.assertEqual(path.read_bytes(), original)

    def test_changed_versions_hardware_flags_and_threads_reject_preserving_original_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            path = output / "environment.json"
            saved = self.environment()
            path.write_text(json.dumps(saved, indent=2), encoding="utf-8")
            original = path.read_bytes()
            args = convergence_args(output_dir=output, resume=output / "last.pt")
            divergent = {"torch": "2.6.1+cu124", "cuda": "12.6", "gpu": "another GPU",
                         "device": "cpu", "torch_num_threads": 1, "cudnn_enabled": False,
                         "cudnn_allow_tf32": False, "matmul_allow_tf32": True,
                         "cudnn_deterministic": False, "cudnn_benchmark": True}
            for key, value in divergent.items():
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, "environment differs: " + key):
                    train._validate_convergence_resume_environment(args, {**saved, key: value})
                self.assertEqual(path.read_bytes(), original)
            with self.assertRaisesRegex(ValueError, "torch_num_threads"):
                train._validate_convergence_resume_environment(args, {**saved, "torch_num_threads": 2.0})
            self.assertEqual(path.read_bytes(), original)

    def test_missing_runtime_evidence_rejects_only_convergence_recovery(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            args = convergence_args(output_dir=output, resume=output / "last.pt")
            with self.assertRaisesRegex(ValueError, "requires retained environment.json"):
                train._validate_convergence_resume_environment(args, self.environment())
            self.assertFalse((output / "environment.json").exists())
            for overrides in ({"protocol": None}, {"protocol": NATIVE_RESOLUTION_SMOKE}, {"resume": None}):
                train._validate_convergence_resume_environment(
                    convergence_args(**{**dict(output_dir=output, resume=output / "last.pt"), **overrides}),
                    self.environment())
            path = output / "environment.json"
            path.write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "environment differs: torch"):
                train._validate_convergence_resume_environment(args, self.environment())
            self.assertEqual(path.read_bytes(), b"{}")


if __name__ == "__main__":
    unittest.main()
