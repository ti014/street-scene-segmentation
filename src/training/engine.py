"""Device-agnostic training, validation, and checkpoint utilities."""

from __future__ import annotations

import math
import logging
import os
import random
import tempfile
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
from torch.optim import Optimizer

from src.evaluation.metrics import SegmentationMetrics

from .early_stopping import EarlyStoppingConfig, EarlyStoppingTracker

Batch = tuple[Tensor, Tensor]
logger = logging.getLogger(__name__)


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch for repeatable experiments."""
    if seed < 0:
        raise ValueError("seed must be non-negative")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def resolve_device(device: str | torch.device | None = None) -> torch.device:
    """Resolve an explicit device or choose CUDA when it is available."""
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _capture_rng_state() -> dict[str, Any]:
    """Capture serializable Python, NumPy, and PyTorch RNG state."""
    numpy_state = np.random.get_state()
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": {
            "algorithm": numpy_state[0],
            "state": torch.from_numpy(numpy_state[1].astype(np.int64, copy=True)),
            "position": int(numpy_state[2]),
            "has_gauss": int(numpy_state[3]),
            "cached_gaussian": float(numpy_state[4]),
        },
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(state: dict[str, Any]) -> None:
    """Restore RNG state written by :func:`_capture_rng_state`."""
    random.setstate(tuple(state["python"]))
    numpy_state = state["numpy"]
    numpy_values = numpy_state["state"].cpu().numpy().astype(np.uint32, copy=False)
    np.random.set_state(
        (
            str(numpy_state["algorithm"]),
            numpy_values,
            int(numpy_state["position"]),
            int(numpy_state["has_gauss"]),
            float(numpy_state["cached_gaussian"]),
        )
    )
    torch.set_rng_state(state["torch"].cpu())
    if torch.cuda.is_available() and "cuda" in state:
        torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda"]])


def _capture_loader_generator(dataloader: Iterable[Batch]) -> Tensor | None:
    """Capture a DataLoader or sampler generator when one is explicitly set."""
    generator = getattr(dataloader, "generator", None)
    if generator is None:
        generator = getattr(getattr(dataloader, "sampler", None), "generator", None)
    if generator is None:
        return None
    return generator.get_state().clone()


def _restore_loader_generator(dataloader: Iterable[Batch], state: Tensor | None) -> None:
    """Restore a DataLoader or sampler generator state when available."""
    if state is None:
        return
    generator = getattr(dataloader, "generator", None)
    if generator is None:
        generator = getattr(getattr(dataloader, "sampler", None), "generator", None)
    if generator is not None:
        generator.set_state(state.cpu())


def build_optimizer(model: nn.Module, learning_rate: float = 1e-4, optimizer: str = "adam",
                    weight_decay: float = 0.0) -> Optimizer:
    """Build the baseline Adam optimizer, or AdamW for the X02 recipe.

    ``adam`` is the unchanged baseline: one parameter group, no weight decay.
    ``adamw`` applies decoupled weight decay to weight matrices and kernels
    only; biases and normalisation parameters (all 1-D tensors) are not decayed.
    """
    if (
        isinstance(learning_rate, bool)
        or not isinstance(learning_rate, (int, float))
        or not math.isfinite(float(learning_rate))
        or learning_rate <= 0
    ):
        raise ValueError("learning_rate must be a finite positive number")
    if optimizer == "adam":
        if weight_decay != 0:
            raise ValueError("weight_decay requires optimizer adamw")
        return torch.optim.Adam(model.parameters(), lr=learning_rate)
    if optimizer != "adamw":
        raise ValueError("optimizer must be adam or adamw")
    if (isinstance(weight_decay, bool) or not isinstance(weight_decay, (int, float))
            or not math.isfinite(float(weight_decay)) or weight_decay < 0):
        raise ValueError("weight_decay must be a finite non-negative number")
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    decay = [parameter for parameter in parameters if parameter.ndim > 1]
    no_decay = [parameter for parameter in parameters if parameter.ndim <= 1]
    return torch.optim.AdamW([{"params": decay, "weight_decay": float(weight_decay)},
                              {"params": no_decay, "weight_decay": 0.0}], lr=learning_rate)


def _criterion_ignore_index(criterion: nn.Module) -> int:
    """Read the configured ignore label from a loss module."""
    return int(getattr(criterion, "ignore_index", 255))


def _loss_normalization_weight(criterion: nn.Module, target: Tensor, valid_pixels: int) -> float:
    """Use the loss denominator when aggregating batches with class weights."""
    normalizer = getattr(criterion, "normalization_weight", None)
    return normalizer(target) if normalizer is not None else float(valid_pixels)


def _prepare_batch(batch: Batch, device: torch.device) -> Batch:
    images, masks = batch
    if images.ndim != 4 or masks.ndim != 3:
        raise ValueError("a batch must contain images [B,C,H,W] and masks [B,H,W]")
    return images.to(device, non_blocking=True), masks.to(device, non_blocking=True)


def train_one_epoch(
    model: nn.Module,
    dataloader: Iterable[Batch],
    optimizer: Optimizer,
    criterion: nn.Module,
    device: torch.device,
    grad_clip_norm: float | None = None,
) -> float:
    """Run one training epoch and aggregate loss over valid target weights."""
    if grad_clip_norm is not None and (
        isinstance(grad_clip_norm, bool)
        or not isinstance(grad_clip_norm, (int, float))
        or not math.isfinite(float(grad_clip_norm))
        or grad_clip_norm <= 0
    ):
        raise ValueError("grad_clip_norm must be a finite positive number")
    model.train()
    total_loss = 0.0
    total_weight = 0.0

    for batch_index, batch in enumerate(dataloader, 1):
        images, masks = _prepare_batch(batch, device)
        valid_pixels = int((masks != _criterion_ignore_index(criterion)).sum().item())
        if valid_pixels == 0:
            continue
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, masks)
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite training loss detected")
        loss.backward()
        if grad_clip_norm is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
        optimizer.step()

        batch_weight = _loss_normalization_weight(criterion, masks, valid_pixels)
        total_loss += loss.detach().item() * batch_weight
        total_weight += batch_weight
        if batch_index % 50 == 0:
            logger.info("train batch %d: loss=%.6f", batch_index, total_loss / total_weight)

    if total_weight == 0:
        raise ValueError("training dataloader contains no valid mask pixels")
    return total_loss / total_weight


@torch.no_grad()
def validate_one_epoch(
    model: nn.Module,
    dataloader: Iterable[Batch],
    criterion: nn.Module,
    device: torch.device,
    metrics: SegmentationMetrics | None = None,
) -> float:
    """Run validation and aggregate loss over its valid target weights."""
    model.eval()
    total_loss = 0.0
    total_weight = 0.0

    for batch in dataloader:
        images, masks = _prepare_batch(batch, device)
        valid_pixels = int((masks != _criterion_ignore_index(criterion)).sum().item())
        if valid_pixels == 0:
            continue
        logits = model(images)
        loss = criterion(logits, masks)
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite validation loss detected")
        batch_weight = _loss_normalization_weight(criterion, masks, valid_pixels)
        total_loss += loss.item() * batch_weight
        total_weight += batch_weight
        if metrics is not None:
            metrics.update(logits.argmax(dim=1), masks)

    if total_weight == 0:
        raise ValueError("validation dataloader contains no valid mask pixels")
    return total_loss / total_weight


def fit(
    model: nn.Module,
    train_dataloader: Iterable[Batch],
    validation_dataloader: Iterable[Batch],
    optimizer: Optimizer,
    criterion: nn.Module,
    epochs: int,
    device: torch.device,
    checkpoint_dir: str | Path | None = None,
    config: dict[str, Any] | None = None,
    grad_clip_norm: float | None = None,
    resume_from: str | Path | None = None,
    num_classes: int | None = None,
    on_epoch_end: Callable[[int, dict[str, list[Any]]], None] | None = None,
    validation_criterion: nn.Module | None = None,
    early_stopping: EarlyStoppingConfig | None = None,
) -> dict[str, list[Any]]:
    """Train, validate, and optionally resume/save checkpoints.

    ``last.pt`` is written after every epoch. ``best.pt`` is replaced only when
    validation loss improves. ``epochs`` is the number of epochs run by this
    call; when resuming, the checkpoint epoch and history are preserved.
    A separate validation criterion can retain unweighted CE for model selection
    when the training criterion uses class weights. Otherwise both use criterion.
    Optional mIoU early stopping replays history on resume. The final epoch is
    saved and its callback completes before stopping; no weights are restored.
    """
    if epochs <= 0:
        raise ValueError("epochs must be positive")
    if early_stopping is not None:
        if not isinstance(early_stopping, EarlyStoppingConfig):
            raise ValueError("early_stopping must be an EarlyStoppingConfig or None")
        if num_classes is None:
            raise ValueError("mIoU early stopping requires num_classes for validation metrics")
    model.to(device)
    criterion.to(device)
    validation_criterion = criterion if validation_criterion is None else validation_criterion.to(device)
    history = {"train_loss": [], "val_loss": []}
    best_val_loss = float("inf")
    start_epoch = 0
    if resume_from is not None:
        checkpoint = load_checkpoint(
            resume_from,
            model,
            optimizer,
            device=device,
            restore_rng=True,
        )
        checkpoint_history = checkpoint.get("history", {})
        history = {key: list(values) for key, values in checkpoint_history.items()}
        history.setdefault("train_loss", [])
        history.setdefault("val_loss", [])
        start_epoch = int(checkpoint.get("epoch", 0))
        best_val_loss = float(checkpoint.get("best_val_loss", checkpoint.get("val_loss", float("inf"))))
        sampler_state = checkpoint.get("sampler_state", {})
        _restore_loader_generator(train_dataloader, sampler_state.get("train"))
        _restore_loader_generator(validation_dataloader, sampler_state.get("validation"))
    checkpoint_path = Path(checkpoint_dir) if checkpoint_dir is not None else None
    if num_classes is not None:
        for key in ("val_miou", "val_pixel_accuracy", "val_iou", "val_confusion_matrix", "epoch_seconds"):
            history.setdefault(key, [None] * start_epoch)
        for key in ("peak_cuda_allocated_mib", "peak_cuda_reserved_mib"):
            history.setdefault(key, [None] * start_epoch)

    stopping_tracker = None
    if early_stopping is not None:
        if len(history["val_miou"]) != start_epoch:
            raise ValueError("early stopping val_miou history must match the resume epoch")
        stopping_tracker = EarlyStoppingTracker.from_history(early_stopping, history["val_miou"])
        if stopping_tracker.stopped_epoch is not None:
            raise ValueError(
                f"early stopping already reached at epoch {stopping_tracker.stopped_epoch}; "
                "start a new experiment with a separately approved policy"
            )

    for epoch in range(start_epoch + 1, start_epoch + epochs + 1):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        started_at = time.perf_counter()
        logger.info("epoch %d/%d started", epoch, start_epoch + epochs)
        train_loss = train_one_epoch(
            model,
            train_dataloader,
            optimizer,
            criterion,
            device,
            grad_clip_norm=grad_clip_norm,
        )
        metrics = (SegmentationMetrics(num_classes, _criterion_ignore_index(validation_criterion), device)
                   if num_classes is not None else None)
        val_loss = validate_one_epoch(model, validation_dataloader, validation_criterion, device, metrics)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        if metrics is not None:
            scores = metrics.compute()
            history["val_miou"].append(scores["miou"])
            history["val_pixel_accuracy"].append(scores["pixel_accuracy"])
            history["val_iou"].append(scores["iou"])
            history["val_confusion_matrix"].append(scores["confusion_matrix"])
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            history["epoch_seconds"].append(time.perf_counter() - started_at)
            history["peak_cuda_allocated_mib"].append(
                torch.cuda.max_memory_allocated(device) / 1024 ** 2 if device.type == "cuda" else None)
            history["peak_cuda_reserved_mib"].append(
                torch.cuda.max_memory_reserved(device) / 1024 ** 2 if device.type == "cuda" else None)
        is_best = val_loss < best_val_loss
        if is_best:
            best_val_loss = val_loss

        if checkpoint_path is not None:
            if is_best:
                save_checkpoint(
                    checkpoint_path / "best.pt",
                    model,
                    optimizer,
                    epoch,
                    train_loss,
                    val_loss,
                    history,
                    config=config,
                    best_val_loss=best_val_loss,
                    sampler_state={
                        "train": _capture_loader_generator(train_dataloader),
                        "validation": _capture_loader_generator(validation_dataloader),
                    },
                )
            save_checkpoint(
                checkpoint_path / "last.pt", model, optimizer, epoch, train_loss,
                val_loss, history, config=config, best_val_loss=best_val_loss,
                sampler_state={
                    "train": _capture_loader_generator(train_dataloader),
                    "validation": _capture_loader_generator(validation_dataloader),
                },
            )
        logger.info("epoch %d completed: train_loss=%.6f val_loss=%.6f", epoch, train_loss, val_loss)
        if on_epoch_end is not None:
            on_epoch_end(epoch, history)
        if stopping_tracker is not None and stopping_tracker.observe(epoch, history["val_miou"][-1]):
            logger.info(
                "early stopping at epoch %d: val_miou failed to exceed anchor %.6f + %.6f "
                "for %d eligible epochs (anchor epoch %d)",
                epoch, stopping_tracker.best_anchor, early_stopping.min_delta,
                stopping_tracker.wait, stopping_tracker.best_anchor_epoch,
            )
            break

    return history


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: Optimizer,
    epoch: int,
    train_loss: float,
    val_loss: float,
    history: dict[str, list[Any]],
    config: dict[str, Any] | None = None,
    best_val_loss: float | None = None,
    sampler_state: dict[str, Tensor | None] | None = None,
) -> None:
    """Save model, optimizer, history, RNG, and sampler state for resumption."""
    checkpoint_path = Path(path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "train_loss": train_loss,
        "val_loss": val_loss,
        "history": history,
        "config": config or {},
        "best_val_loss": val_loss if best_val_loss is None else best_val_loss,
        "rng_state": _capture_rng_state(),
        "sampler_state": sampler_state or {},
    }
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{checkpoint_path.name}.",
        suffix=".tmp",
        dir=checkpoint_path.parent,
    )
    os.close(file_descriptor)
    try:
        torch.save(payload, temporary_name)
        os.replace(temporary_name, checkpoint_path)
    except BaseException:
        Path(temporary_name).unlink(missing_ok=True)
        raise


def load_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: Optimizer | None = None,
    device: str | torch.device = "cpu",
    restore_rng: bool = False,
) -> dict[str, Any]:
    """Load a checkpoint and optionally restore optimizer and RNG state."""
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    if restore_rng and "rng_state" in checkpoint:
        _restore_rng_state(checkpoint["rng_state"])
    return checkpoint
