"""Probe native Cityscapes optimizer steps without starting full training.

Each invocation owns one fresh process, track, batch size, and output directory.
It retains raw 1024x2048 geometry and calls repository models, label mapping,
losses, seeding, and Adam factory. The SegFormer TrainingConfig gate is reported
and remains unchanged; a successful kernel probe does not approve a full run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import platform
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from src.data.dataset import CityscapesDataset
from src.models.factory import build_model
from src.models.normalization import normalization_metadata
from src.training.config import CANONICAL_CLASSES, TrainingConfig
from src.training.engine import build_optimizer, set_seed
from src.training.losses import build_loss

TRACKS = {
    "unet-scratch": ("unet", "scratch"),
    "fast-scnn-scratch": ("fast_scnn", "scratch"),
    "enet-scratch": ("enet", "scratch"),
    "segformer-scratch": ("segformer_b0", "scratch"),
    "segformer-pretrained": ("segformer_b0", "pretrained"),
}
NATIVE_SIZE = (1024, 2048)
logger = logging.getLogger(__name__)


def sha256(path: Path) -> str:
    """Hash source/artifact bytes without reading an entire file into RAM."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: dict[str, Any]) -> None:
    """Replace one JSON result atomically within its owned output directory."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                         encoding="utf-8")
    os.replace(temporary, path)


def arguments(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse only bounded probe settings, rejecting unsupported workloads."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", choices=tuple(TRACKS), required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=3, help="Measured optimizer steps, bounded 1..3")
    parser.add_argument("--warmup-steps", type=int, default=1, help="Warmup optimizer steps, bounded 1..2")
    parser.add_argument("--pretrained-weights", type=Path,
                        help="Optional exact pinned local encoder; native loader still performs loading")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--save-checkpoint", action="store_true",
                        help="Save the owned micro-probe state and strict-load it on CPU after measurements")
    args = parser.parse_args(argv)
    if not 1 <= args.batch_size <= 4:
        parser.error("--batch-size must be in 1..4 for this bounded probe")
    if not 1 <= args.steps <= 3:
        parser.error("--steps must be in 1..3; this command does not run full training")
    if not 1 <= args.warmup_steps <= 2:
        parser.error("--warmup-steps must be in 1..2")
    if args.pretrained_weights is not None and args.track != "segformer-pretrained":
        parser.error("--pretrained-weights is only accepted for segformer-pretrained")
    return args


def config_gate(track: str, batch_size: int, train_count: int = 2975) -> dict[str, Any]:
    """Observe current full-run configuration/CLI gates without modifying them."""
    arch, initialization = TRACKS[track]
    kwargs: dict[str, Any] = {
        "arch": arch, "image_size": NATIVE_SIZE, "batch_size": batch_size,
        "normalization": "imagenet", "loss": "ce_dice",
    }
    if arch == "segformer_b0":
        kwargs["initialization"] = initialization
        if initialization == "pretrained":
            from src.models.segformer import PRETRAINED_MODEL_ID, PRETRAINED_REVISION, PRETRAINED_SHA256
            kwargs.update(pretrained_model_id=PRETRAINED_MODEL_ID,
                          pretrained_revision=PRETRAINED_REVISION, pretrained_sha256=PRETRAINED_SHA256)
    try:
        TrainingConfig(**kwargs)
        config_status, reason = "accepted", None
    except ValueError as error:
        config_status, reason = "blocked", str(error)
    tail_blocked = arch == "fast_scnn" and (batch_size < 2 or train_count % batch_size == 1)
    return {
        "training_config": config_status, "training_config_reason": reason,
        "train_cli_batch_gate": "blocked" if tail_blocked else "accepted",
        "train_cli_batch_gate_reason": (
            "Fast-SCNN train_baseline.py requires batch >=2 and no final train batch of one"
            if tail_blocked else None),
        "train_tail_batch_size": train_count % batch_size or batch_size,
        "probe_scope": "model/loss/optimizer kernel path, not train_baseline.py end-to-end",
        "full_run_authorized": False,
        "existing_gates_modified": False,
    }


def memory(device: torch.device) -> dict[str, int | None]:
    """Read allocator peaks and free/total device bytes for the current case."""
    if device.type != "cuda":
        return {key: None for key in ("allocated_bytes", "reserved_bytes", "peak_allocated_bytes",
                                      "peak_reserved_bytes", "free_device_bytes", "total_device_bytes")}
    free, total = torch.cuda.mem_get_info(device)
    return {
        "allocated_bytes": torch.cuda.memory_allocated(device),
        "reserved_bytes": torch.cuda.memory_reserved(device),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
        "free_device_bytes": free, "total_device_bytes": total,
    }


def timed(function: Callable[[], Any], device: torch.device) -> tuple[Any, float]:
    """Measure a synchronous stage, including device execution to completion."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    value = function()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return value, time.perf_counter() - started


def stage(context: dict[str, Any], name: str) -> None:
    """Publish phase/stage before operations so an owned timeout retains progress."""
    context["stage"] = name
    logger.info("phase=%s step=%s stage=%s", context["phase"], context["step"], name)
    if "progress_path" in context:
        write_json(Path(context["progress_path"]), {**context, "updated_utc": datetime.now(timezone.utc).isoformat()})


def load_batch(dataset: CityscapesDataset, indices: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
    """Read/stack original pairs with native mapping and no transforms."""
    pairs = [dataset[index] for index in indices]
    images, targets = zip(*pairs)
    return torch.stack(images), torch.stack(targets)


def audit_batch(images: torch.Tensor, targets: torch.Tensor, batch_size: int) -> None:
    """Check data contracts outside the load/transfer timers."""
    if tuple(images.shape) != (batch_size, 3, *NATIVE_SIZE) or tuple(targets.shape) != (batch_size, *NATIVE_SIZE):
        raise ValueError("native probe requires original Cityscapes image/mask geometry 1024x2048")
    if images.dtype != torch.float32 or targets.dtype != torch.int64:
        raise TypeError("native dataset must yield float32 image and int64 target")
    if not bool(torch.isfinite(images).all()) or images.min() < 0 or images.max() > 1:
        raise ValueError("native RGB input must be finite float32 in [0,1]")
    values = torch.unique(targets).tolist()
    if not set(values).issubset({0, 1, 2, 3, 255}) or not bool((targets != 255).any()):
        raise ValueError("native mapped target must contain canonical valid pixels and optional 255")


def pair_proof(dataset: CityscapesDataset, index: int) -> dict[str, Any]:
    """Record bytes, source paths, and mapped pixel counts outside timed stages."""
    image_path, mask_path = dataset.pairs[index]
    image, target = dataset[index]
    if tuple(image.shape) != (3, *NATIVE_SIZE) or tuple(target.shape) != NATIVE_SIZE:
        raise ValueError("source pair does not have native1024x2048 geometry")
    values, counts = torch.unique(target, return_counts=True)
    return {
        "split": dataset.split, "index": index,
        "image": str(image_path.resolve()), "image_sha256": sha256(image_path),
        "mask": str(mask_path.resolve()), "mask_sha256": sha256(mask_path),
        "image_shape_chw": list(image.shape), "mask_shape_hw": list(target.shape),
        "mapped_pixel_counts": {str(int(value)): int(count) for value, count in zip(values, counts)},
    }


def parameter_digest(model: torch.nn.Module) -> str:
    """Hash actual trainable parameters one tensor at a time, without concatenation."""
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            digest.update(name.encode("utf-8"))
            digest.update(parameter.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def finite_parameters(model: torch.nn.Module) -> None:
    """Reject nonfinite model parameters after an actual optimizer step."""
    for name, parameter in model.named_parameters():
        if not bool(torch.isfinite(parameter).all()):
            raise FloatingPointError(f"nonfinite parameter: {name}")


def gradient_proof(model: torch.nn.Module) -> dict[str, Any]:
    """Check every present gradient and accumulate its norm without huge concatenation."""
    norms, present, absent = [], 0, []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if parameter.grad is None:
            absent.append(name)
            continue
        if not bool(torch.isfinite(parameter.grad).all()):
            raise FloatingPointError(f"nonfinite gradient: {name}")
        norms.append(float(torch.linalg.vector_norm(parameter.grad.detach(), dtype=torch.float64).item()))
        present += 1
    norm = math.sqrt(sum(value * value for value in norms))
    if not present or not math.isfinite(norm) or norm <= 0:
        raise FloatingPointError("actual optimizer step requires finite, nonzero gradients")
    return {"finite": True, "l2_norm": norm, "parameters_with_grad": present,
            "parameters_without_grad": absent}


def optimizer_proof(optimizer: torch.optim.Optimizer, expected_step: int) -> dict[str, Any]:
    """Verify actual allocated Adam state and exact update counters."""
    counters = []
    for state in optimizer.state.values():
        for key, value in state.items():
            if isinstance(value, torch.Tensor) and not bool(torch.isfinite(value).all()):
                raise FloatingPointError(f"nonfinite Adam state: {key}")
        if not {"step", "exp_avg", "exp_avg_sq"}.issubset(state):
            raise ValueError("actual Adam state missing step/exp_avg/exp_avg_sq")
        counters.append(int(state["step"].item()))
    if not counters or set(counters) != {expected_step}:
        raise ValueError("Adam update counters do not match completed optimizer steps")
    return {"finite": True, "state_parameter_count": len(counters), "step": expected_step,
            "defaults": optimizer.defaults}


def initialize_pretrained(model: torch.nn.Module, path: Path | None) -> dict[str, Any]:
    """Call the repository loader offline, optionally routed to one verified local file."""
    from src.models.segformer import PRETRAINED_MODEL_ID, PRETRAINED_REVISION, PRETRAINED_SHA256
    if os.environ.get("HF_HUB_OFFLINE") != "1":
        raise ValueError("set HF_HUB_OFFLINE=1 before launching a pretrained probe")
    if path is None:
        from huggingface_hub import hf_hub_download
        path = Path(hf_hub_download(PRETRAINED_MODEL_ID, "pytorch_model.bin",
                                    revision=PRETRAINED_REVISION, local_files_only=True))
        route = "native_helper_offline_cached_artifact"
        if sha256(path) != PRETRAINED_SHA256:
            raise ValueError("cached pretrained encoder SHA-256 mismatch")
        identity = model.initialize_pretrained()
    else:
        path = path.resolve(strict=True)
        if sha256(path) != PRETRAINED_SHA256:
            raise ValueError("local pretrained encoder SHA-256 mismatch")

        def local_download(repo_id: str, filename: str, *, revision: str) -> str:
            if (repo_id, filename, revision) != (PRETRAINED_MODEL_ID, "pytorch_model.bin", PRETRAINED_REVISION):
                raise ValueError("native helper requested an unexpected pretrained artifact")
            return str(path)

        with patch("huggingface_hub.hf_hub_download", side_effect=local_download):
            identity = model.initialize_pretrained()
        route = "native_helper_verified_explicit_local_artifact"
    return {**identity, "actual_path": str(path.resolve()), "actual_sha256": sha256(path),
            "loader_route": route, "decoder_initialization": "random"}


def training_step(model: torch.nn.Module, optimizer: torch.optim.Optimizer,
                  criterion: torch.nn.Module, dataset: CityscapesDataset,
                  indices: list[int], device: torch.device, context: dict[str, Any],
                  row: dict[str, Any]) -> None:
    """Execute one real FP32 optimizer step; audit overhead is excluded from timings."""
    stage(context, "zero_grad")
    optimizer.zero_grad(set_to_none=True)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    row["memory_before"] = memory(device)
    stage(context, "data_load")
    (cpu_images, cpu_targets), row["data_load_seconds"] = timed(lambda: load_batch(dataset, indices), device)
    stage(context, "data_audit")
    audit_batch(cpu_images, cpu_targets, len(indices))
    stage(context, "transfer")
    (images, targets), row["transfer_seconds"] = timed(
        lambda: (cpu_images.to(device), cpu_targets.to(device)), device)
    stage(context, "forward_and_loss")

    def forward_and_loss() -> tuple[torch.Tensor, torch.Tensor]:
        logits = model(images)
        return logits, criterion(logits, targets)

    (logits, loss), row["forward_loss_seconds"] = timed(forward_and_loss, device)
    stage(context, "forward_audit")
    if tuple(logits.shape) != (len(indices), 4, *NATIVE_SIZE) or logits.dtype != torch.float32:
        raise ValueError("model must emit FP32 logits[B,4,1024,2048]")
    if not bool(torch.isfinite(logits).all()) or not bool(torch.isfinite(loss)):
        raise FloatingPointError("nonfinite logits or CE+Dice loss")
    row["loss"] = float(loss.detach().item())
    row["output_shape"] = list(logits.shape)
    stage(context, "backward")
    _, row["backward_seconds"] = timed(loss.backward, device)
    stage(context, "gradient_audit")
    row["gradient"] = gradient_proof(model)
    stage(context, "optimizer_step")
    _, row["optimizer_step_seconds"] = timed(optimizer.step, device)
    row["memory_after"] = memory(device)
    # Discard graph/outputs before parameter/state checks and the next forward.
    del logits, loss, images, targets, cpu_images, cpu_targets
    stage(context, "optimizer_and_parameter_audit")
    finite_parameters(model)
    row["optimizer"] = optimizer_proof(optimizer, context["step"])
    row["parameter_sha256_after_step"] = parameter_digest(model)
    row["synchronized_compute_seconds"] = sum(row[key] for key in (
        "transfer_seconds", "forward_loss_seconds", "backward_seconds", "optimizer_step_seconds"))
    row["synchronized_core_plus_data_seconds"] = row["data_load_seconds"] + row["synchronized_compute_seconds"]
    row["status"] = "passed"
    stage(context, "train_step_complete")


def evaluation_probe(model: torch.nn.Module, criterion: torch.nn.Module,
                     dataset: CityscapesDataset, indices: list[int], device: torch.device,
                     context: dict[str, Any], row: dict[str, Any], *, inference: bool) -> None:
    """Check raw validation/inference geometry using actual distinct validation data."""
    model.eval()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    row["memory_before"] = memory(device)
    stage(context, "data_load")
    (cpu_images, cpu_targets), row["data_load_seconds"] = timed(lambda: load_batch(dataset, indices), device)
    stage(context, "data_audit")
    audit_batch(cpu_images, cpu_targets, len(indices))
    stage(context, "transfer")
    if inference:
        images, row["transfer_seconds"] = timed(lambda: cpu_images.to(device), device)
        targets = None
        row["transfer_scope"] = "RGB image only; mask remains on CPU"
    else:
        (images, targets), row["transfer_seconds"] = timed(
            lambda: (cpu_images.to(device), cpu_targets.to(device)), device)
        row["transfer_scope"] = "RGB images and canonical target masks"
    stage(context, "forward" if inference else "forward_and_validation_ce")
    with torch.inference_mode():
        logits, row["forward_seconds"] = timed(lambda: model(images), device)
        if tuple(logits.shape) != (len(indices), 4, *NATIVE_SIZE) or logits.dtype != torch.float32:
            raise ValueError("model must emit FP32 logits[B,4,1024,2048]")
        if not bool(torch.isfinite(logits).all()):
            raise FloatingPointError("nonfinite validation/inference logits")
        if not inference:
            loss, row["validation_ce_seconds"] = timed(lambda: criterion(logits, targets), device)
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("nonfinite validation CE loss")
            row["validation_ce_loss"] = float(loss.item())
            del loss
    row["output_shape"] = list(logits.shape)
    row["memory_after"] = memory(device)
    row["synchronized_compute_seconds"] = sum(row.get(key, 0.0) for key in (
        "transfer_seconds", "forward_seconds", "validation_ce_seconds"))
    row["status"] = "passed"
    del logits, images, targets, cpu_images, cpu_targets
    stage(context, "inference_complete" if inference else "validation_complete")


def recheck_hashes(result: dict[str, Any]) -> dict[str, Any]:
    """Reject a passed case if its script, native source, selected data, or encoder changed."""
    mismatches = []
    for relative, expected in result["source_sha256"].items():
        if sha256(ROOT / relative) != expected:
            mismatches.append(f"source:{relative}")
    if sha256(Path(__file__).resolve()) != result["script_sha256"]:
        mismatches.append("probe_script")
    for collection in ("train_pairs", "validation_pairs", "inference_pairs"):
        for pair in result["data"][collection]:
            for kind in ("image", "mask"):
                if sha256(Path(pair[kind])) != pair[f"{kind}_sha256"]:
                    mismatches.append(pair[kind])
    if "pretrained" in result:
        if sha256(Path(result["pretrained"]["actual_path"])) != result["pretrained"]["actual_sha256"]:
            mismatches.append("pretrained_encoder")
    if mismatches:
        raise ValueError("probe inputs/source changed during case: " + ", ".join(mismatches))
    return {"status": "passed", "native_source_files": len(result["source_sha256"]),
            "selected_pairs": sum(len(result["data"][key]) for key in (
                "train_pairs", "validation_pairs", "inference_pairs")),
            "script_rechecked": True, "encoder_rechecked": "pretrained" in result}


def checkpoint_roundtrip(model: torch.nn.Module, optimizer: torch.optim.Optimizer,
                         arch: str, output: Path, completed_steps: int) -> dict[str, Any]:
    """Strict-load owned probe weights and Adam on CPU; this is not full-run resume proof."""
    payload = {"scope": "native_resolution_micro_probe_only", "completed_optimizer_steps": completed_steps,
               "model_state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
               "optimizer_state_dict": optimizer.state_dict()}
    path = output / "probe-checkpoint.pt"
    torch.save(payload, path)
    loaded = torch.load(path, map_location="cpu", weights_only=True)
    restored = build_model(arch, num_classes=4, base_channels=16, normalization="imagenet")
    restored.load_state_dict(loaded["model_state_dict"], strict=True)
    for key, value in restored.state_dict().items():
        if not torch.equal(value, payload["model_state_dict"][key]):
            raise ValueError("CPU strict roundtrip changed model tensors")
    restored_optimizer = build_optimizer(restored, 1e-4)
    restored_optimizer.load_state_dict(loaded["optimizer_state_dict"])
    optimizer_proof(restored_optimizer, completed_steps)
    for state_id, state in loaded["optimizer_state_dict"]["state"].items():
        actual = restored_optimizer.state_dict()["state"][state_id]
        for key, value in state.items():
            if isinstance(value, torch.Tensor) and not torch.equal(actual[key], value):
                raise ValueError("CPU strict roundtrip changed Adam tensors")
            if not isinstance(value, torch.Tensor) and actual[key] != value:
                raise ValueError("CPU strict roundtrip changed Adam scalar state")
    return {"path": str(path.resolve()), "sha256": sha256(path), "size_bytes": path.stat().st_size,
            "strict_cpu_model_load": "passed", "exact_model_and_adam_roundtrip": "passed",
            "full_training_resume_proven": False}


def main(argv: list[str] | None = None) -> int:
    """Run one isolated native-resolution case and always record its actual outcome."""
    args = arguments(argv)
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    previous_level, previous_propagate = logger.level, logger.propagate
    logger.setLevel(logging.INFO)
    logger.propagate = False
    owned_handlers = [logging.FileHandler(output / "probe.log", encoding="utf-8"),
                      logging.StreamHandler(sys.stdout)]
    for handler in owned_handlers:
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        logger.addHandler(handler)
    started = time.perf_counter()
    device = torch.device(args.device)
    arch, initialization = TRACKS[args.track]
    context = {"phase": "setup", "step": 0, "stage": "source_inventory",
               "progress_path": str(output / "progress.json")}
    result: dict[str, Any] = {
        "schema": "native-resolution-probe-v1", "status": "running",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "pid": os.getpid(), "python_executable": sys.executable,
        "cli": [sys.executable, str(Path(__file__).resolve()), *(sys.argv[1:] if argv is None else argv)],
        "track": args.track, "arch": arch, "initialization": initialization,
        "batch_size": args.batch_size, "steps_requested": args.steps, "warmup_steps_requested": args.warmup_steps,
        "recipe": {"seed": 42, "image_size_hw": list(NATIVE_SIZE), "num_classes": 4,
                   "classes": CANONICAL_CLASSES, "normalization": "imagenet",
                   **normalization_metadata(arch, "imagenet"),
                   "train_loss": "ce_dice", "validation_loss": "cross_entropy", "ignore_index": 255,
                   "optimizer": "native build_optimizer Adam", "learning_rate": 1e-4,
                   "base_channels": 16, "precision": "float32", "amp": False,
                   "gradient_accumulation": 1, "data_transform": None, "data_loader_workers": 0,
                   "augmentation": None, "shuffle": False},
        "measurement_scope": "Synchronized micro-probe stage compute; audits/hashing/logging excluded. "
                             "Not full epoch throughput, sustained training, quality, or video FPS.",
        "allocator_peak_scope": "Peaks include core compute and CUDA correctness audits. "
                                "Warmup includes the first Adam state allocation. Per-stage allocator peaks "
                                "retain resident model/optimizer state; no external/device-wide memory isolation.",
        "inference_scope": "One validation image after optimizer/validation probes, no inference warmup. "
                           "Resident Adam state remains allocated; no steady-state FPS claim.",
        "source_sha256": {str(path.relative_to(ROOT)).replace("\\", "/"): sha256(path)
                          for path in sorted((ROOT / "src").rglob("*.py"))},
        "script_sha256": sha256(Path(__file__).resolve()), "train_steps": [],
        "config_gate": config_gate(args.track, args.batch_size),
    }
    write_json(output / "result.json", result)
    stage(context, "source_inventory_complete")
    try:
        stage(context, "dataset_inventory")
        data_root = args.data_root.resolve(strict=True)
        train = CityscapesDataset(data_root, "train", transform=None)
        validation = CityscapesDataset(data_root, "val", transform=None)
        if (len(train), len(validation)) != (2975, 500):
            raise ValueError(f"native full inventory must be 2975 train/500 val; found {len(train)}/{len(validation)}")
        step_count = args.warmup_steps + args.steps
        train_indices = list(range(args.batch_size * step_count))
        val_indices = list(range(args.batch_size))
        inference_indices = [args.batch_size]
        result["data"] = {"root": str(data_root), "train_inventory_count": len(train),
                          "validation_inventory_count": len(validation),
                          "selection": "sorted deterministic distinct prefix pairs, no resize/crop/augmentation",
                          "train_pairs": [pair_proof(train, index) for index in train_indices],
                          "validation_pairs": [pair_proof(validation, index) for index in val_indices],
                          "inference_pairs": [pair_proof(validation, index) for index in inference_indices]}
        write_json(output / "result.json", result)
        stage(context, "runtime_setup")
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for the requested hardware probe but unavailable")
        set_seed(42)
        result["environment"] = {
            "python": platform.python_version(), "platform": platform.platform(), "torch": str(torch.__version__),
            "torch_cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(), "device": str(device),
            "cudnn_enabled": torch.backends.cudnn.enabled, "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "cudnn_benchmark": torch.backends.cudnn.benchmark, "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
            "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "deterministic_algorithms_enabled": torch.are_deterministic_algorithms_enabled(),
            "num_threads": torch.get_num_threads(), "num_interop_threads": torch.get_num_interop_threads(),
            "env": {key: os.environ.get(key) for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "PYTHONUTF8",
                                                        "HF_HUB_OFFLINE", "CUBLAS_WORKSPACE_CONFIG")},
        }
        if device.type == "cuda":
            properties = torch.cuda.get_device_properties(device)
            result["environment"]["gpu"] = {"name": properties.name, "total_memory_bytes": properties.total_memory,
                                               "capability": [properties.major, properties.minor]}
        stage(context, "model_initialization")
        model = build_model(arch, num_classes=4, base_channels=16, normalization="imagenet")
        if initialization == "pretrained":
            result["pretrained"] = initialize_pretrained(model, args.pretrained_weights)
        result["parameter_count"] = sum(parameter.numel() for parameter in model.parameters())
        result["initial_parameter_sha256"] = parameter_digest(model)
        model.to(device)
        model.train()
        optimizer = build_optimizer(model, 1e-4)
        criterion = build_loss(255, loss="ce_dice").to(device)
        validation_criterion = build_loss(255, loss="cross_entropy").to(device)
        result["optimizer_defaults"] = optimizer.defaults
        result["memory_after_model_init"] = memory(device)
        write_json(output / "result.json", result)
        for index in range(step_count):
            context.update(phase="warmup" if index < args.warmup_steps else "measured_train", step=index + 1)
            indices = train_indices[index * args.batch_size:(index + 1) * args.batch_size]
            row: dict[str, Any] = {"phase": context["phase"], "optimizer_step": index + 1,
                                   "train_indices": indices, "status": "running"}
            result["train_steps"].append(row)
            write_json(output / "result.json", result)
            logger.info("track=%s batch=%s phase=%s optimizer_step=%s", args.track, args.batch_size,
                        context["phase"], context["step"])
            training_step(model, optimizer, criterion, train, indices, device, context, row)
            write_json(output / "result.json", result)
        result["final_parameter_sha256"] = parameter_digest(model)
        if result["initial_parameter_sha256"] == result["final_parameter_sha256"]:
            raise ValueError("actual optimizer steps did not change model parameters")
        result["parameters_changed"] = True
        optimizer.zero_grad(set_to_none=True)
        context.update(phase="validation", step=0)
        result["validation"] = {"indices": val_indices, "status": "running", "loss": "cross_entropy"}
        write_json(output / "result.json", result)
        evaluation_probe(model, validation_criterion, validation, val_indices, device, context,
                         result["validation"], inference=False)
        write_json(output / "result.json", result)
        context.update(phase="inference_batch1", step=0)
        result["inference_batch1"] = {"indices": inference_indices, "status": "running"}
        write_json(output / "result.json", result)
        evaluation_probe(model, validation_criterion, validation, inference_indices, device, context,
                         result["inference_batch1"], inference=True)
        if args.save_checkpoint:
            context.update(phase="checkpoint_cpu_roundtrip", stage="save_and_strict_cpu_load", step=0)
            result["checkpoint"] = checkpoint_roundtrip(model, optimizer, arch, output, step_count)
        context.update(phase="final_audit", step=0)
        stage(context, "recheck_input_source_hashes")
        result["final_hash_recheck"] = recheck_hashes(result)
        result["status"] = "passed"
        result["completed_optimizer_steps"] = step_count
        logger.info("PASS track=%s batch=%s completed_optimizer_steps=%s", args.track, args.batch_size, step_count)
        return_code = 0
    except Exception as error:
        oom = isinstance(error, torch.cuda.OutOfMemoryError)
        result.update(status="out_of_memory" if oom else "failed", failure_context=dict(context),
                      error_type=type(error).__name__, error=str(error), traceback=traceback.format_exc())
        try:
            result["failure_memory"] = memory(device)
        except Exception as memory_error:
            result["failure_memory_error"] = str(memory_error)
        logger.exception("%s track=%s batch=%s context=%s", result["status"], args.track, args.batch_size, context)
        return_code = 2 if oom else 1
    result["invocation_seconds"] = time.perf_counter() - started
    result["finished_utc"] = datetime.now(timezone.utc).isoformat()
    write_json(output / "result.json", result)
    stage(context, "case_complete" if return_code == 0 else "case_failed")
    for handler in owned_handlers:
        logger.removeHandler(handler)
        handler.close()
    logger.setLevel(previous_level)
    logger.propagate = previous_propagate
    return return_code


if __name__ == "__main__":
    raise SystemExit(main())
