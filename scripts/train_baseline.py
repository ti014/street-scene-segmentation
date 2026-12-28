"""Train a segmentation architecture on the local Cityscapes tree.

The default limits are intentionally unset, so a normal run uses all available
train and validation pairs. Use ``--max-train-samples`` and
``--max-val-samples`` for a short smoke or development run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import shutil
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
from torch.utils.data import DataLoader, Dataset, Subset

from src.data import CityscapesDataset, RandomHorizontalFlip, build_cityscapes_dataset
from src.models import build_model, load_imagenet_encoder
from src.models.factory import EXPERIMENT_ARCHITECTURES, checkpoint_backend
from src.models.pretrained import PRETRAINED_ARCHS, PRETRAINED_SOURCES
from src.models.normalization import normalization_metadata, validate_normalization_metadata
from src.training import (
    TrainingConfig,
    build_loss,
    build_optimizer,
    fit,
    resolve_device,
    set_seed,
)
from src.training.early_stopping import EarlyStoppingConfig, EarlyStoppingTracker
from src.training.config import (
    NATIVE_RESOLUTION_CONVERGENCE, NATIVE_RESOLUTION_PROTOCOLS, NATIVE_RESOLUTION_SMOKE,
    LEGACY_CONFIG_DEFAULTS,
)
from src.training.engine import (
    _capture_loader_generator, _capture_rng_state, _restore_loader_generator,
    load_checkpoint, train_one_epoch,
)


def _limit_dataset(dataset: Dataset, limit: int | None) -> Subset | Dataset:
    """Return a deterministic prefix subset when a limit is provided."""
    if limit is None:
        return dataset
    if limit <= 0:
        raise ValueError("sample limits must be positive")
    return Subset(dataset, range(min(limit, len(dataset))))


class NativeResolutionDataset(CityscapesDataset):
    """Read native pixels and reject any pair outside the approved geometry."""

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image, mask = super().__getitem__(index)
        if tuple(image.shape) != (3, 1024, 2048) or tuple(mask.shape) != (1024, 2048):
            raise ValueError("native-resolution protocols require every raw pair at 1024x2048; "
                             f"pair {self.pairs[index]} has {tuple(image.shape)}, {tuple(mask.shape)}")
        return image, mask


def _build_training_dataset(args: argparse.Namespace, config: TrainingConfig, split: str) -> Dataset:
    """Keep the historical builder and use no resize for explicit native runs."""
    if args.protocol in NATIVE_RESOLUTION_PROTOCOLS:
        return NativeResolutionDataset(args.data_root, split,
                                       transform=RandomHorizontalFlip() if split == "train" else None)
    if config.random_scale is not None:
        return build_cityscapes_dataset(args.data_root, split, config.image_size,
                                       args.data_format, config.random_scale)
    return build_cityscapes_dataset(args.data_root, split, config.image_size, args.data_format)


def _validate_native_smoke_args(args: argparse.Namespace, epochs: int) -> None:
    """Bound the opt-in to one epoch of the full raw splits."""
    verification = args.verify_resume_only or args.resume_probe_output is not None
    if verification and args.protocol != NATIVE_RESOLUTION_SMOKE:
        raise ValueError("resume verification modes require --protocol native-resolution-smoke")
    if args.verify_resume_only:
        if args.resume_probe_output is not None or args.resume_verification_output is None:
            raise ValueError("--verify-resume-only requires --resume-verification-output and excludes a probe")
    elif args.resume_verification_output is not None:
        raise ValueError("--resume-verification-output requires --verify-resume-only")
    if verification and args.resume is None:
        raise ValueError("resume verification modes require --resume last.pt")
    if getattr(args, "finalize_completed_run", False):
        if args.protocol != NATIVE_RESOLUTION_CONVERGENCE or args.resume is None or verification:
            raise ValueError("--finalize-completed-run requires --protocol native-resolution-convergence "
                             "and --resume last.pt; remove smoke verification modes")
    if args.protocol != NATIVE_RESOLUTION_SMOKE:
        return
    expected = {"data_format": "raw", "num_workers": 2, "base_channels": 16,
                "max_train_samples": None, "max_val_samples": None}
    if epochs != 1:
        raise ValueError("native-resolution-smoke requires exactly one epoch; do not extend the budget")
    for key, value in expected.items():
        if getattr(args, key) != value:
            raise ValueError(f"native-resolution-smoke requires {key}={value!r}")


def _validate_native_smoke_counts(args: argparse.Namespace, train: Dataset, val: Dataset) -> None:
    if args.protocol in NATIVE_RESOLUTION_PROTOCOLS and (len(train), len(val)) != (2975, 500):
        raise ValueError(f"{args.protocol} requires exactly 2975 train and 500 validation pairs")


def _validate_native_convergence_args(args: argparse.Namespace, epochs: int) -> None:
    """Keep the new convergence run inside the separately approved recipe."""
    if args.protocol != NATIVE_RESOLUTION_CONVERGENCE:
        return
    if epochs != 100:
        raise ValueError("native-resolution-convergence requires target epochs=100 with early stopping")
    expected = {"data_format": "raw", "num_workers": 2, "base_channels": 16,
                "max_train_samples": None, "max_val_samples": None,
                "track_miou": True, "miou_first_epoch": 30}
    for key, value in expected.items():
        if getattr(args, key) != value:
            raise ValueError(f"native-resolution-convergence requires {key}={value!r}")


def parse_args() -> argparse.Namespace:
    """Parse baseline training arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data/processed/cityscapes-256x512"))
    parser.add_argument("--data-format", choices=("processed", "raw"), default="processed",
                        help="Processed PNGs by default; raw requires --data-root data/cityscapes")
    parser.add_argument("--config", type=Path, default=Path("configs/unet.yaml"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/baseline"))
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--protocol", choices=NATIVE_RESOLUTION_PROTOCOLS, default=None,
                        help="Explicit native 1024x2048 one-epoch smoke or separate convergence recipe")
    parser.add_argument("--resume", type=Path, default=None,
                        help="Resume checkpoints/<run>/last.pt (legacy outputs/<run>/last.pt also accepted)")
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default=None)
    parser.add_argument("--base-channels", type=int, default=None)
    parser.add_argument("--track-miou", action="store_true",
                        help="Also preserve best_miou.pt from the resume epoch onward; best.pt stays min CE")
    parser.add_argument("--miou-first-epoch", type=int, default=None,
                        help="First epoch eligible for mIoU selection, e.g. 30 for the controlled comparison")
    parser.add_argument("--verify-resume-only", action="store_true",
                        help="Restore native smoke state without training or modifying run artifacts")
    parser.add_argument("--resume-verification-output", type=Path,
                        help="New JSON outside the run/checkpoint directories for exact CPU restore proof")
    parser.add_argument("--resume-probe-output", type=Path,
                        help="New JSON for one restored optimizer batch; no second epoch/checkpoint writes")
    parser.add_argument("--finalize-completed-run", action="store_true",
                        help="Recover terminal convergence artifacts from last.pt without another update")
    return parser.parse_args()


class MiouCheckpointTracker:
    """Copy completed checkpoints without changing updates, RNG or CE selection.

    A resumed run only has weights for its starting epoch and future epochs.
    Record that boundary explicitly instead of claiming a historical mIoU best
    whose weights were never retained. Equal scores keep the earlier epoch.
    """

    def __init__(self, output_dir: Path, checkpoint_dir: Path, start_epoch: int,
                 enabled: bool, first_eligible_epoch: int | None = None) -> None:
        self.output_dir = output_dir
        self.checkpoint_dir = checkpoint_dir
        self.enabled = enabled
        self.best_score = -math.inf
        if first_eligible_epoch is not None and first_eligible_epoch < 1:
            raise ValueError("miou-first-epoch must be positive")
        if first_eligible_epoch is not None and not enabled:
            raise ValueError("miou-first-epoch requires --track-miou")
        policy_path = output_dir / "miou-selection.json"
        best_path = checkpoint_dir / "best_miou.pt"
        if not enabled:
            if policy_path.exists() or best_path.exists():
                raise ValueError("this run tracks mIoU; resume with --track-miou")
            return
        if policy_path.exists():
            policy = json.loads(policy_path.read_text(encoding="utf-8"))
            self.first_epoch = policy["first_eligible_epoch"]
            if (policy != self._policy() or self.first_epoch < 1
                    or (first_eligible_epoch is not None and first_eligible_epoch != self.first_epoch)):
                raise ValueError("invalid mIoU checkpoint selection policy")
        else:
            if best_path.exists():
                raise ValueError("best_miou.pt exists without its selection policy")
            self.first_epoch = first_eligible_epoch or max(1, start_epoch)
        if start_epoch >= self.first_epoch:
            last = torch.load(checkpoint_dir / "last.pt", map_location="cpu", weights_only=True)
            scores = last["history"]["val_miou"]
            if last["epoch"] != start_epoch or len(scores) != start_epoch:
                raise ValueError("mIoU resume history does not match checkpoint epoch")
            eligible = scores[self.first_epoch - 1:]
            if not all(math.isfinite(score) for score in eligible):
                raise ValueError("mIoU history contains non-finite values")
            expected = max(range(self.first_epoch - 1, start_epoch), key=scores.__getitem__) + 1
            if best_path.exists():
                best = torch.load(best_path, map_location="cpu", weights_only=True)
                epoch = best["epoch"]
                config_without_budget = lambda c: {k: v for k, v in c.items() if k != "num_epochs"}
                if (not self.first_epoch <= epoch <= start_epoch
                        or best["history"] != {k: v[:epoch] for k, v in last["history"].items()}
                        or config_without_budget(best["config"]) != config_without_budget(last["config"])):
                    raise ValueError("best_miou.pt does not belong to the resumed run")
                if epoch != expected and expected != start_epoch:
                    raise ValueError("best_miou.pt is not the maximum eligible mIoU checkpoint")
            elif expected != start_epoch:
                raise ValueError("best_miou.pt is missing; historical best weights cannot be recovered")
            # Recover an interruption after last.pt was saved but before its copy.
            if expected == start_epoch:
                self._copy_last()
            self.best_score = scores[expected - 1]
        elif best_path.exists():
            raise ValueError("best_miou.pt exists before the first eligible epoch")
        if not policy_path.exists():
            _write_json(policy_path, self._policy())

    def _policy(self) -> dict[str, Any]:
        return {"schema_version": 1, "metric": "val_miou_max",
                "checkpoint": "best_miou.pt", "first_eligible_epoch": self.first_epoch,
                "tie_break": "earliest_epoch", "primary_checkpoint": "best.pt",
                "primary_metric": "val_loss_min"}

    def _copy_last(self) -> None:
        descriptor, temporary = tempfile.mkstemp(dir=self.checkpoint_dir, prefix=".best_miou.", suffix=".tmp")
        os.close(descriptor)
        try:
            shutil.copyfile(self.checkpoint_dir / "last.pt", temporary)
            os.replace(temporary, self.checkpoint_dir / "best_miou.pt")
        finally:
            Path(temporary).unlink(missing_ok=True)

    def record_epoch(self, epoch: int, history: dict[str, list[Any]]) -> None:
        """Retain the just-saved last.pt on strict mIoU improvement."""
        if not self.enabled or epoch < self.first_epoch:
            return
        score = history["val_miou"][-1]
        if len(history["val_miou"]) != epoch or not math.isfinite(score):
            raise ValueError("invalid mIoU at completed epoch")
        if score > self.best_score:
            self._copy_last()
            self.best_score = score


def _manifest(dataset: Dataset | Subset, root: Path) -> list[dict[str, Any]]:
    """Record selected pairs in order, with metadata to detect input changes."""
    indices = dataset.indices if isinstance(dataset, Subset) else range(len(dataset))
    source = dataset.dataset if isinstance(dataset, Subset) else dataset
    rows = []
    for index in indices:
        pair = []
        for path in source.pairs[index]:
            stat = path.stat()
            pair.append({"path": path.relative_to(root).as_posix(),
                         "size": stat.st_size, "mtime_ns": stat.st_mtime_ns})
        rows.append({"image": pair[0], "mask": pair[1]})
    return rows


def _pipeline_hash() -> str:
    """Fingerprint code that determines model, labels, updates and metrics."""
    digest = hashlib.sha256()
    for package in ("data", "models", "training", "evaluation"):
        for path in sorted((PROJECT_ROOT / "src" / package).glob("*.py")):
            digest.update(path.relative_to(PROJECT_ROOT).as_posix().encode())
            digest.update(path.read_text(encoding="utf-8").replace("\r\n", "\n").encode())
    return digest.hexdigest()


def _checkpoint_dir_for_run(output_dir: Path, resume: Path | None) -> Path:
    """Find the checkpoint store paired with this run, including legacy runs."""
    checkpoint_root = (output_dir.parent.parent if output_dir.parent.name == "outputs"
                       else output_dir.parent)
    checkpoint_dir = checkpoint_root / "checkpoints" / output_dir.name
    if resume is None:
        return checkpoint_dir
    if resume.resolve() == (checkpoint_dir / "last.pt").resolve():
        return checkpoint_dir
    if resume.resolve() == (output_dir / "last.pt").resolve():
        return checkpoint_dir if (checkpoint_dir / "last.pt").exists() else output_dir
    raise ValueError("--resume must point to last.pt for this run in checkpoints/ or outputs/")


def _resume_epoch(args: argparse.Namespace, run_config: dict[str, Any],
                  checkpoint_dir: Path) -> int:
    """Fail before writes if a run would overwrite output or resume a different recipe."""
    if args.resume is None:
        if args.output_dir.exists() and any(args.output_dir.iterdir()):
            raise ValueError("output-dir is not empty; choose a new run or use --resume")
        if checkpoint_dir.exists() and any(checkpoint_dir.iterdir()):
            raise ValueError("checkpoint-dir is not empty; choose a new run or use --resume")
        return 0
    checkpoint = torch.load(checkpoint_dir / "last.pt", map_location="cpu", weights_only=True)
    saved = checkpoint.get("config", {})
    # An epoch budget can be extended. Dataset root can move if the manifest
    # (relative names, sizes, mtimes) stays identical. Everything else is fixed.
    flexible = {"data_root"}
    if run_config.get("protocol") != NATIVE_RESOLUTION_CONVERGENCE:
        flexible.add("num_epochs")
    # This mode restores CUDA checkpoints on CPU; it cannot perform training.
    if (getattr(args, "verify_resume_only", False)
            and run_config.get("protocol") == NATIVE_RESOLUTION_SMOKE):
        flexible.add("device")
    saved_backend = checkpoint_backend(saved, checkpoint.get("model_state_dict", {}))
    defaults = {"arch": "unet", **LEGACY_CONFIG_DEFAULTS, "backend": saved_backend}
    mismatched = [key for key, value in run_config.items()
                  if key not in flexible and saved.get(key, defaults.get(key)) != value]
    if saved.get("normalization") != run_config.get("normalization") and "normalization" not in mismatched:
        mismatched.append("normalization")
    if mismatched:
        raise ValueError("resume configuration differs: " + ", ".join(mismatched))
    epoch = int(checkpoint["epoch"])
    terminal = False
    if run_config.get("protocol") == NATIVE_RESOLUTION_CONVERGENCE:
        terminal = _convergence_is_terminal(checkpoint, run_config)
    if getattr(args, "finalize_completed_run", False) and not terminal:
        raise ValueError("--finalize-completed-run requires a terminal convergence checkpoint at "
                         "epoch 100 or the replayed early-stopping epoch; resume training normally")
    if terminal and not getattr(args, "finalize_completed_run", False):
        raise ValueError("convergence checkpoint is terminal; use --finalize-completed-run "
                         "to recover artifacts without another optimizer update")
    verification = (getattr(args, "verify_resume_only", False)
                    or getattr(args, "resume_probe_output", None) is not None)
    if epoch >= run_config["num_epochs"] and not (terminal or
            verification and run_config.get("protocol") == NATIVE_RESOLUTION_SMOKE
            and epoch == run_config["num_epochs"] == 1):
        raise ValueError("target epochs must exceed the completed checkpoint epoch")
    if not (checkpoint_dir / "best.pt").is_file():
        raise ValueError("best.pt is missing from this run; restore it before resuming")
    return epoch


def _convergence_is_terminal(checkpoint: dict[str, Any], run_config: dict[str, Any]) -> bool:
    """Validate completed history and replay stopping before any recovery writes."""
    epoch = checkpoint.get("epoch")
    if isinstance(epoch, bool) or not isinstance(epoch, int) or not 1 <= epoch <= 100:
        raise ValueError("native-resolution-convergence checkpoint epoch must be in 1..100")
    history = checkpoint.get("history", {})
    required = {"train_loss", "val_loss", "val_miou", "val_pixel_accuracy", "val_iou",
                "val_confusion_matrix", "epoch_seconds", "peak_cuda_allocated_mib",
                "peak_cuda_reserved_mib"}
    if (not isinstance(history, dict) or not required.issubset(history)
            or any(not isinstance(values, list) or len(values) != epoch for values in history.values())):
        raise ValueError("native-resolution-convergence checkpoint needs complete per-epoch history; "
                         "restore the intact last.pt before resuming")
    stopping = EarlyStoppingTracker.from_history(
        EarlyStoppingConfig.from_mapping(run_config["early_stopping"]), history["val_miou"])
    if stopping.stopped_epoch is not None and stopping.stopped_epoch != epoch:
        raise ValueError("native-resolution-convergence history extends past its early-stopping epoch; "
                         "restore the intact terminal last.pt")
    return epoch == 100 or stopping.stopped_epoch == epoch


def _restore_convergence_finalization(model: torch.nn.Module, optimizer: torch.optim.Optimizer,
                                     args: argparse.Namespace, train_loader: DataLoader,
                                     val_loader: DataLoader, device: torch.device) -> dict[str, Any]:
    """Restore terminal state without creating an iterator or advancing Adam."""
    checkpoint = load_checkpoint(args.resume, model, optimizer, device=device, restore_rng=True)
    sampler_state = checkpoint.get("sampler_state", {})
    for name, loader in (("train", train_loader), ("validation", val_loader)):
        saved = sampler_state.get(name)
        if not isinstance(saved, torch.Tensor):
            raise ValueError(f"terminal convergence checkpoint is missing {name} sampler state")
        _restore_loader_generator(loader, saved)
        _assert_exact_state(saved, _capture_loader_generator(loader), f"sampler_state.{name}")
    _assert_exact_state(checkpoint["model_state_dict"], model.state_dict(), "model_state_dict")
    _assert_exact_state(checkpoint["optimizer_state_dict"], optimizer.state_dict(), "optimizer_state_dict")
    restored_rng = _capture_rng_state()
    expected_rng = checkpoint["rng_state"]
    for name in ("python", "numpy", "torch"):
        _assert_exact_state(expected_rng[name], restored_rng[name], f"rng_state.{name}")
    if device.type == "cuda":
        _assert_exact_state(expected_rng["cuda"], restored_rng["cuda"], "rng_state.cuda")
    return checkpoint


def _runtime_environment(device: torch.device) -> dict[str, Any]:
    """Capture the actual runtime once before writing or recovering artifacts."""
    return {
        "python": sys.version, "torch": str(torch.__version__), "cuda": torch.version.cuda,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "torch_num_threads": torch.get_num_threads(),
        "cudnn_enabled": torch.backends.cudnn.enabled,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
    }


def _validate_convergence_resume_environment(args: argparse.Namespace,
                                            current: dict[str, Any]) -> None:
    """Reject convergence recovery on runtime drift before overwriting evidence."""
    if args.protocol != NATIVE_RESOLUTION_CONVERGENCE or args.resume is None:
        return
    path = args.output_dir / "environment.json"
    if not path.is_file():
        raise ValueError("native-resolution-convergence resume requires retained environment.json; "
                         "restore the original runtime evidence before resuming")
    saved = json.loads(path.read_text(encoding="utf-8"))
    keys = ("torch", "cuda", "gpu", "device", "torch_num_threads", "cudnn_enabled",
            "cudnn_allow_tf32", "matmul_allow_tf32", "cudnn_deterministic", "cudnn_benchmark")
    mismatched = [key for key in keys if not isinstance(saved, dict) or key not in saved
                  or key not in current or type(saved[key]) is not type(current[key])
                  or saved[key] != current[key]]
    if mismatched:
        raise ValueError("native-resolution-convergence resume environment differs: "
                         + ", ".join(mismatched)
                         + "; restore the original runtime before resuming")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _assert_exact_state(expected: Any, actual: Any, path: str) -> None:
    """Compare checkpoint state including tensor values, shapes, and dtypes."""
    if isinstance(expected, torch.Tensor):
        if (not isinstance(actual, torch.Tensor) or expected.dtype != actual.dtype
                or expected.shape != actual.shape or not torch.equal(expected.cpu(), actual.cpu())):
            raise ValueError(f"resume restoration differs at {path}")
    elif isinstance(expected, dict):
        if not isinstance(actual, dict) or set(expected) != set(actual):
            raise ValueError(f"resume restoration keys differ at {path}")
        for key, value in expected.items():
            _assert_exact_state(value, actual[key], f"{path}.{key}")
    elif isinstance(expected, (tuple, list)):
        if not isinstance(actual, type(expected)) or len(expected) != len(actual):
            raise ValueError(f"resume restoration sequence differs at {path}")
        for index, value in enumerate(expected):
            _assert_exact_state(value, actual[index], f"{path}[{index}]")
    elif expected != actual:
        raise ValueError(f"resume restoration differs at {path}")


def _assert_finite_state(value: Any, path: str) -> None:
    if isinstance(value, torch.Tensor):
        if (value.is_floating_point() or value.is_complex()) and not torch.isfinite(value).all():
            raise FloatingPointError(f"non-finite resume state at {path}")
    elif isinstance(value, dict):
        for key, item in value.items():
            _assert_finite_state(item, f"{path}.{key}")
    elif isinstance(value, (tuple, list)):
        for index, item in enumerate(value):
            _assert_finite_state(item, f"{path}[{index}]")


def _parameter_digest(model: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        value = parameter.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str(value.dtype).encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


class _RecordingSampler:
    """Delegate native sampling and retain its actual order for a single batch."""

    def __init__(self, sampler: Any) -> None:
        self.sampler = sampler
        self.seen: list[int] = []

    def __iter__(self):
        for index in self.sampler:
            self.seen.append(int(index))
            yield index

    def __len__(self) -> int:
        return len(self.sampler)


def _verify_native_resume(args: argparse.Namespace, model: torch.nn.Module,
                          optimizer: torch.optim.Optimizer, criterion: torch.nn.Module,
                          train_loader: DataLoader, val_loader: DataLoader,
                          checkpoint_dir: Path, device: torch.device) -> None:
    """Restore exact native state, optionally perform one batch, and write new proof.

    This is separate from fit: it never increments the epoch or writes checkpoint,
    history, config, selection, summary, or log files belonging to the training run.
    It establishes restoration and continuation interfaces, not CUDA bit equality.
    """
    proof_path = args.resume_verification_output if args.verify_resume_only else args.resume_probe_output
    if proof_path is None or proof_path.exists():
        raise ValueError("resume proof requires a new output JSON path")
    for protected in (args.output_dir.resolve(), checkpoint_dir.resolve()):
        if proof_path.resolve().is_relative_to(protected):
            raise ValueError("resume proof output must be outside the original run/checkpoint directories")
    if args.verify_resume_only and device.type != "cpu":
        raise ValueError("--verify-resume-only requires --device cpu")
    if not args.verify_resume_only and device.type != "cuda":
        raise ValueError("--resume-probe-output requires --device cuda")
    checkpoint_hashes = {path.name: _sha256_file(path) for path in checkpoint_dir.glob("*.pt")}
    expected = torch.load(args.resume, map_location="cpu", weights_only=True)
    required = {"model_state_dict", "optimizer_state_dict", "rng_state", "sampler_state",
                "history", "config", "epoch"}
    if not required.issubset(expected) or expected["epoch"] != 1:
        raise ValueError("native resume proof requires a complete epoch-1 checkpoint")
    if set(expected["sampler_state"]) != {"train", "validation"} or any(
            state is None for state in expected["sampler_state"].values()):
        raise ValueError("native resume proof requires both saved loader generator states")
    if not expected["optimizer_state_dict"]["state"]:
        raise ValueError("native resume proof requires populated Adam state")
    if any(len(values) != 1 for values in expected["history"].values()):
        raise ValueError("native resume history must contain one completed epoch")
    restored = load_checkpoint(args.resume, model, optimizer, device=device, restore_rng=True)
    for split, loader in (("train", train_loader), ("validation", val_loader)):
        _restore_loader_generator(loader, restored["sampler_state"][split])
        _assert_exact_state(expected["sampler_state"][split], _capture_loader_generator(loader),
                            f"sampler_state.{split}")
    _assert_exact_state(expected["model_state_dict"], model.state_dict(), "model_state_dict")
    _assert_exact_state(expected["optimizer_state_dict"], optimizer.state_dict(), "optimizer_state_dict")
    current_rng = _capture_rng_state()
    expected_rng = expected["rng_state"]
    # A strict CPU restore intentionally runs with CUDA hidden. Compare the
    # Python/NumPy/CPU-Torch streams and independently retain the saved CUDA
    # payload; only a CUDA continuation process can restore and compare that
    # device stream exactly.
    rng_components = ("python", "numpy", "torch")
    for component in rng_components:
        _assert_exact_state(expected_rng[component], current_rng[component],
                            f"rng_state.{component}")
    if "cuda" in expected_rng:
        saved_cuda = expected_rng["cuda"]
        if not isinstance(saved_cuda, list) or not saved_cuda or any(
                not isinstance(state, torch.Tensor) or state.dtype != torch.uint8
                or state.ndim != 1 or state.numel() == 0 for state in saved_cuda):
            raise ValueError("saved CUDA RNG payload must contain nonempty uint8 state tensors")
        _assert_exact_state(saved_cuda, restored["rng_state"]["cuda"], "saved_cuda_rng_payload")
    elif not args.verify_resume_only:
        raise ValueError("native CUDA resume probe requires a saved CUDA RNG state")
    if not args.verify_resume_only:
        _assert_exact_state(expected_rng, current_rng, "rng_state.cuda_probe")
    _assert_exact_state(expected["history"], restored["history"], "history")
    _assert_exact_state(expected["config"], restored["config"], "config")
    _assert_finite_state(model.state_dict(), "model_state_dict")
    _assert_finite_state(optimizer.state_dict(), "optimizer_state_dict")
    proof = {
        "schema_version": 1, "protocol": NATIVE_RESOLUTION_SMOKE,
        "mode": "exact_restoration_only" if args.verify_resume_only else "restoration_and_one_batch",
        "checkpoint": str(args.resume.resolve()), "checkpoint_epoch": 1, "device": str(device),
        "checks": {key: True for key in ("model_exact", "adam_exact", "rng_cpu_exact",
                                         "saved_cuda_rng_payload_integrity", "sampler_exact",
                                         "history_exact", "config_exact", "restored_states_finite")},
        "model_state_tensors": len(model.state_dict()), "adam_parameter_states": len(optimizer.state),
        "rng_components": sorted(expected["rng_state"]),
        "rng_components_restored": list(rng_components) if args.verify_resume_only else sorted(expected_rng),
        "cuda_rng_restoration_verified": not args.verify_resume_only,
        "history_lengths": {key: len(values) for key, values in expected["history"].items()},
        "completed_additional_epochs": 0, "optimizer_updates_after_restore": 0,
        "checkpoint_hashes_before": checkpoint_hashes,
        "cuda_trajectory_bit_equality_claimed": False,
    }
    # Avoid retaining a second full CPU/GPU checkpoint payload during the batch.
    del expected, restored
    if not args.verify_resume_only:
        proof["checks"]["rng_cuda_exact"] = True
        before = _parameter_digest(model)
        steps_before = [int(state["step"].item()) for state in optimizer.state.values()]
        sampler = _RecordingSampler(train_loader.batch_sampler.sampler)
        train_loader.batch_sampler.sampler = sampler
        iterator = iter(train_loader)
        batch = next(iterator)
        chosen_indices = sampler.seen[:len(batch[0])]
        if len(chosen_indices) != len(batch[0]):
            raise ValueError("resume batch sampling order could not be recorded")
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        started = time.perf_counter()
        loss = train_one_epoch(model, [batch], optimizer, criterion.to(device), device)
        torch.cuda.synchronize(device)
        seconds = time.perf_counter() - started
        gradients = [parameter.grad for parameter in model.parameters() if parameter.requires_grad]
        if not gradients or any(gradient is None or not torch.isfinite(gradient).all()
                                for gradient in gradients):
            raise FloatingPointError("resume batch has missing or non-finite gradients")
        _assert_finite_state(model.state_dict(), "updated_model_state")
        _assert_finite_state(optimizer.state_dict(), "updated_adam_state")
        after = _parameter_digest(model)
        steps_after = [int(state["step"].item()) for state in optimizer.state.values()]
        if before == after or steps_after != [step + 1 for step in steps_before]:
            raise ValueError("resume probe must change weights and advance every Adam counter once")
        proof.update({"optimizer_updates_after_restore": 1, "batch_loss": loss,
                      "batch_seconds": seconds, "batch_indices": chosen_indices,
                      "batch_pairs": [[str(path) for path in train_loader.dataset.pairs[index]]
                                      for index in chosen_indices],
                      "batch_image_shape": list(batch[0].shape), "batch_mask_shape": list(batch[1].shape),
                      "parameter_sha256_before": before, "parameter_sha256_after": after,
                      "adam_steps_before": steps_before, "adam_steps_after": steps_after,
                      "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device),
                      "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(device)})
        proof["checks"].update({"weights_changed": True, "gradients_finite": True,
                                "updated_states_finite": True, "adam_counters_advanced_once": True})
        # The process owns these workers and exits after this one-batch proof.
        del iterator
    after_hashes = {path.name: _sha256_file(path) for path in checkpoint_dir.glob("*.pt")}
    if after_hashes != checkpoint_hashes:
        raise ValueError("original checkpoints changed during resume verification")
    proof["checkpoint_hashes_after"] = after_hashes
    proof["checks"]["checkpoints_unchanged"] = True
    proof["status"] = "validated"
    proof_path.parent.mkdir(parents=True, exist_ok=True)
    with proof_path.open("x", encoding="utf-8") as stream:
        json.dump(proof, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"status": "validated", "resume_proof": str(proof_path), "mode": proof["mode"]}),
          flush=True)


def main() -> None:
    """Build datasets, train the configured model, and save reproducible artifacts."""
    args = parse_args()
    if args.num_workers < 0 or args.base_channels is not None and args.base_channels <= 0:
        raise ValueError("num-workers must be non-negative and base-channels must be positive")

    config = TrainingConfig.from_yaml(args.config, protocol=args.protocol)
    experiment_model = config.arch in EXPERIMENT_ARCHITECTURES or (
        config.arch == "segformer_b0" and config.backend == "pytorch")
    if experiment_model and args.base_channels is not None:
        raise ValueError("--base-channels only applies to arch unet for X01-X09 models")
    if not experiment_model and args.base_channels is None:
        args.base_channels = 16
    if config.early_stopping is not None:
        args.track_miou = True
        if args.miou_first_epoch is None:
            args.miou_first_epoch = config.early_stopping.start_epoch
    epochs = args.epochs if args.epochs is not None else config.num_epochs
    if epochs <= 0:
        raise ValueError("epochs must be positive")
    _validate_native_smoke_args(args, epochs)
    _validate_native_convergence_args(args, epochs)
    if args.miou_first_epoch is not None and args.miou_first_epoch < 1:
        raise ValueError("miou-first-epoch must be positive")
    if args.miou_first_epoch is not None and not args.track_miou:
        raise ValueError("miou-first-epoch requires --track-miou")
    set_seed(config.seed)
    device = resolve_device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    started_at = time.perf_counter()
    args.data_root = args.data_root.resolve()

    train_dataset = _limit_dataset(
        _build_training_dataset(args, config, "train"),
        args.max_train_samples,
    )
    val_dataset = _limit_dataset(
        _build_training_dataset(args, config, "val"),
        args.max_val_samples,
    )
    _validate_native_smoke_counts(args, train_dataset, val_dataset)
    if (config.arch == "fast_scnn" and
            (config.batch_size < 2 or len(train_dataset) < 2
             or len(train_dataset) % config.batch_size == 1)):
        raise ValueError("Fast-SCNN pooled BatchNorm requires each training batch to contain at least 2 samples")
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        generator=torch.Generator().manual_seed(config.seed),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        generator=torch.Generator().manual_seed(config.seed + 1),
    )

    manifest = {"train": _manifest(train_dataset, args.data_root),
                "val": _manifest(val_dataset, args.data_root)}
    run_config = {
        **asdict(config),
        "image_size": list(config.image_size),
        "data_root": str(args.data_root),
        "data_format": args.data_format,
        "processed_manifest_sha256": (hashlib.sha256((args.data_root / "manifest.json").read_bytes()).hexdigest()
                                      if args.data_format == "processed" else None),
        "train_samples": len(train_dataset),
        "val_samples": len(val_dataset),
        "base_channels": args.base_channels,
        "device": str(device),
        "num_epochs": epochs,
        "max_train_samples": args.max_train_samples,
        "max_val_samples": args.max_val_samples,
        "num_workers": args.num_workers,
        "schema_version": 1,
        "pipeline_sha256": _pipeline_hash(),
        "data_manifest_sha256": hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest(),
        "torch_version": str(torch.__version__),
        "best_checkpoint_metric": "val_loss_min",
        "validation_loss": "unweighted_cross_entropy",
    }
    if args.protocol is not None:
        run_config["protocol"] = args.protocol
        run_config["native_data_geometry"] = "raw_no_resize_1024x2048"
        run_config["train_augmentation"] = "paired_horizontal_flip_p0.5"
    for key in ("backend", "input_norm", "pretrained"):
        if run_config[key] is None:
            run_config.pop(key)
    if config.normalization is not None:
        run_config.update(normalization_metadata(config.arch, config.normalization))
    else:
        run_config.pop("normalization")
    if config.arch == "segformer_b0" and not experiment_model:
        from src.models.segformer import SEGFORMER_METADATA, validate_segformer_metadata
        run_config.update(SEGFORMER_METADATA)
        run_config["pretrained_scope"] = ("encoder_only_imagenet_1k"
                                          if config.initialization == "pretrained" else "none")
        validate_segformer_metadata(run_config)
    else:
        # Preserve the historical CNN config schema, including legacy resume.
        for key in ("initialization", "pretrained_model_id", "pretrained_revision", "pretrained_sha256"):
            run_config.pop(key)
    if not experiment_model:
        validate_normalization_metadata(run_config, arch=config.arch)
    if config.pretrained == "imagenet":
        source = PRETRAINED_SOURCES[PRETRAINED_ARCHS[config.arch]]
        run_config["pretrained_weights"] = {key: source[key] for key in ("url", "sha256", "license", "description")}
    if config.loss == "ce_dice":
        run_config["dice_definition"] = {
            "activation": "softmax", "reduction": "batch_spatial_then_class_mean",
            "include_all_classes": True, "smooth": 1e-5, "ce_coefficient": 1.0,
            "dice_coefficient": 1.0, "ignore_index": config.ignore_index,
            "epoch_aggregation": "valid_pixel_weighted_batch_objective",
        }
    checkpoint_dir = _checkpoint_dir_for_run(args.output_dir, args.resume)
    start_epoch = _resume_epoch(args, run_config, checkpoint_dir)
    if args.resume is not None:
        args.resume = checkpoint_dir / "last.pt"
    model = build_model(config.arch, num_classes=config.num_classes,
                        base_channels=args.base_channels, normalization=config.normalization,
                        backend=config.backend, input_norm=config.input_norm)
    if config.pretrained == "imagenet" and args.resume is None:
        load_imagenet_encoder(model, config.arch, PROJECT_ROOT)
    if config.arch == "segformer_b0" and not experiment_model and config.initialization == "pretrained" and args.resume is None:
        identity = model.initialize_pretrained()
        if any(run_config[key] != value for key, value in identity.items()):
            raise ValueError("initialized pretrained encoder differs from the run identity")
    # Move parameters before constructing the optimizer so it owns CUDA tensors.
    model.to(device)
    environment = _runtime_environment(device)
    _validate_convergence_resume_environment(args, environment)
    if args.verify_resume_only or args.resume_probe_output is not None:
        _verify_native_resume(args, model, build_optimizer(model, config.learning_rate),
                              build_loss(config.ignore_index, config.class_weights, loss=config.loss),
                              train_loader, val_loader, checkpoint_dir, device)
        return
    if args.finalize_completed_run:
        checkpoint = _restore_convergence_finalization(
            model, build_optimizer(model, config.learning_rate), args, train_loader, val_loader, device)
        # The supervisor preserves artifact snapshots before this callback recovery.
        # MiouCheckpointTracker repairs only a just-saved eligible last.pt copy.
        args.output_dir.mkdir(parents=True, exist_ok=True)
        MiouCheckpointTracker(args.output_dir, checkpoint_dir, start_epoch,
                              args.track_miou, args.miou_first_epoch)
        _write_run_artifacts(checkpoint["history"], run_config, args.output_dir)
        _write_summary(args.output_dir, checkpoint_dir, checkpoint["history"], epochs, started_at)
        print(json.dumps({"status": "validated", "mode": "finalize_completed_run",
                          "completed_epoch": start_epoch, "optimizer_updates": 0}), flush=True)
        return
    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    miou_tracker = MiouCheckpointTracker(args.output_dir, checkpoint_dir, start_epoch,
                                         args.track_miou, args.miou_first_epoch)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True,
                        handlers=[logging.StreamHandler(sys.stdout),
                                  logging.FileHandler(args.output_dir / "training.log", encoding="utf-8")])
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    logging.info("checkpoints=%s output=%s", checkpoint_dir.resolve(), args.output_dir.resolve())
    _write_json(args.output_dir / "manifest.json", manifest)
    _write_json(args.output_dir / "config.json", run_config)
    _write_json(args.output_dir / "environment.json", environment)
    _write_json(args.output_dir / "model.json", {
        "arch": config.arch, "initialization": config.initialization or "scratch",
        "parameters": sum(p.numel() for p in model.parameters()), "precision": "float32",
        **({key: run_config[key] for key in (
            "normalization", "resolved_normalization", "input_normalization",
            "normalization_mean", "normalization_std",
        )} if config.normalization is not None else {}),
        **({key: run_config[key] for key in (
            "backend", "backend_version", "input_normalization", "logit_resize", "pretrained_scope",
            "decoder_initialization", "pretrained_model_id", "pretrained_revision", "pretrained_sha256",
        )} if config.arch == "segformer_b0" and not experiment_model else {}),
        **({"backend": "pytorch", "input_norm": config.input_norm or "none"} if experiment_model else {}),
    })
    criterion = build_loss(config.ignore_index, config.class_weights, loss=config.loss)
    validation_criterion = build_loss(config.ignore_index)
    optimizer = build_optimizer(model, config.learning_rate, config.optimizer, config.weight_decay)

    def record_epoch(epoch: int, history: dict[str, list[Any]]) -> None:
        miou_tracker.record_epoch(epoch, history)
        _write_run_artifacts(history, run_config, args.output_dir)
        _write_summary(args.output_dir, checkpoint_dir, history, epochs, started_at)
        scores = {config.classes[index]: value for index, value in enumerate(history["val_iou"][-1])}
        logging.info("epoch %d/%d: mIoU=%.6f pixel_accuracy=%.6f IoU=%s seconds=%.1f",
                     epoch, epochs, history["val_miou"][-1], history["val_pixel_accuracy"][-1],
                     scores, history["epoch_seconds"][-1])

    logging.info("run device=%s train=%d val=%d resume_epoch=%d target_epochs=%d",
                 device, len(train_dataset), len(val_dataset), start_epoch, epochs)
    logging.info("train loss=%s class_weights=%s; validation uses unweighted Cross-Entropy",
                 config.loss, config.class_weights)
    history = fit(
        model,
        train_loader,
        val_loader,
        optimizer,
        criterion,
        epochs=epochs - start_epoch,
        device=device,
        checkpoint_dir=checkpoint_dir,
        config=run_config,
        resume_from=args.resume,
        num_classes=config.num_classes,
        on_epoch_end=record_epoch,
        validation_criterion=validation_criterion,
        early_stopping=config.early_stopping,
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    _write_run_artifacts(history, run_config, args.output_dir)
    best_epoch = _write_summary(args.output_dir, checkpoint_dir, history, epochs, started_at)
    logging.info("completed %d epochs; best.pt is epoch %d", len(history["train_loss"]), best_epoch)


def _write_summary(output_dir: Path, checkpoint_dir: Path,
                   history: dict[str, list[Any]], target_epochs: int,
                   started_at: float) -> int:
    """Keep best-checkpoint metrics inspectable after every completed epoch."""
    best = torch.load(checkpoint_dir / "best.pt", map_location="cpu", weights_only=True)
    summary = {
        "completed_epochs": len(history["train_loss"]), "best_epoch": best["epoch"],
        "target_epochs": target_epochs,
        "checkpoint_dir": str(checkpoint_dir),
        "best_val_loss": best["val_loss"],
        "best_val_miou": best["history"]["val_miou"][-1],
        "best_val_pixel_accuracy": best["history"]["val_pixel_accuracy"][-1],
        "best_val_iou": best["history"]["val_iou"][-1],
        "invocation_seconds": round(time.perf_counter() - started_at, 3),
    }
    policy = best["config"].get("early_stopping")
    if policy is not None:
        stopping = EarlyStoppingTracker.from_history(
            EarlyStoppingConfig.from_mapping(policy), history["val_miou"]).summary()
        summary["early_stopping"] = stopping
        summary["stop_reason"] = ("early_stopping" if stopping["stopped_epoch"] is not None
                                  else "max_epochs" if len(history["train_loss"]) >= target_epochs
                                  else "running")
    else:
        summary["early_stopping"] = None
        summary["stop_reason"] = ("max_epochs" if len(history["train_loss"]) >= target_epochs else "running")
    if ((output_dir / "miou-selection.json").exists()
            and (checkpoint_dir / "best_miou.pt").exists()):
        selected = torch.load(checkpoint_dir / "best_miou.pt", map_location="cpu", weights_only=True)
        summary["miou_selection"] = {
            **json.loads((output_dir / "miou-selection.json").read_text(encoding="utf-8")),
            "epoch": selected["epoch"], "val_loss": selected["val_loss"],
            **{key: selected["history"][key][-1]
               for key in ("val_miou", "val_iou", "val_pixel_accuracy")},
        }
    _write_json(output_dir / "summary.json", summary)
    return best["epoch"]


def _write_json(path: Path, value: object) -> None:
    """Replace a JSON artifact atomically, preserving the last complete version."""
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2, allow_nan=False)
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def _write_run_artifacts(
    history: dict[str, list[Any]], config: dict[str, object], output_dir: Path
) -> None:
    """Write the files needed to inspect and reproduce one training run."""
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_json(output_dir / "config.json", config)
    _write_json(output_dir / "history.json", history)
    _write_loss_curve(history, output_dir / "loss_curve.png", config.get("class_weights") is not None,
                      str(config.get("loss", "cross_entropy")), str(config.get("arch", "unet")))


def _write_loss_curve(history: dict[str, list[float]], path: Path, weighted_train: bool = False,
                      loss: str = "cross_entropy", arch: str = "unet") -> None:
    """Write a compact training/validation loss figure for the report."""
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    path.parent.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(history["train_loss"]) + 1)
    figure = Figure(figsize=(7, 4))
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    axis.plot(epochs, history["train_loss"], marker="o",
              label="train CE + Dice" if loss == "ce_dice" else
                    ("train weighted CE" if weighted_train else "train loss"))
    axis.plot(epochs, history["val_loss"], marker="o",
              label="validation unweighted CE" if weighted_train or loss == "ce_dice" else "validation loss")
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Loss" if loss == "ce_dice" else "Cross-Entropy loss")
    model_name = {"unet": "CNN U-Net", "fast_scnn": "Fast-SCNN", "enet": "ENet",
                  "segformer_b0": "SegFormer-B0", "segformer_b0_hr": "SegFormer-B0-HR",
                  "segformer_b1": "SegFormer-B1", "unet_mobilenetv2": "MobileNetV2 U-Net",
                  "unet_resnet18": "ResNet-18 U-Net"}[arch]
    axis.set_title(f"{model_name} {'CE + Dice' if loss == 'ce_dice' else 'baseline'} loss")
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=".loss_curve.", suffix=".png")
    os.close(descriptor)
    try:
        figure.savefig(temporary, dpi=160)
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


if __name__ == "__main__":
    main()
