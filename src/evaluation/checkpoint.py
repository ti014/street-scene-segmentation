"""Re-evaluate a saved checkpoint on a labelled split with the training metrics."""

from __future__ import annotations

import hashlib
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from src.data import build_cityscapes_dataset
from src.evaluation.metrics import SegmentationMetrics
from src.inference.pipeline import CLASS_NAMES, Segmenter
from src.training import build_loss, validate_one_epoch


def _class_scores(confusion: list[list[int]]) -> list[dict]:
    """Per-class IoU, precision, recall and GT support from target-row counts."""
    rows = []
    for index, name in CLASS_NAMES.items():
        tp = confusion[index][index]
        support = sum(confusion[index])
        predicted = sum(row[index] for row in confusion)
        union = support + predicted - tp
        rows.append({"class_id": index, "name": name, "support_pixels": support,
                     "iou": tp / union if union else None,
                     "precision": tp / predicted if predicted else None,
                     "recall": tp / support if support else None})
    return rows


def _recorded_epoch(state: dict) -> dict | None:
    """Return the validation metrics stored in the checkpoint for its own epoch."""
    history = state.get("history") or {}
    index = state["epoch"] - 1
    if len(history.get("val_confusion_matrix", [])) <= index:
        return None
    return {key: history[key][index]
            for key in ("val_loss", "val_miou", "val_pixel_accuracy", "val_iou", "val_confusion_matrix")}


def evaluate_checkpoint(checkpoint: Path, data_root: Path, split: str = "val",
                        device: str = "cpu", batch_size: int = 4, num_workers: int = 0,
                        max_samples: int | None = None) -> dict:
    """Run eval-mode inference over a labelled processed split; never train."""
    if split not in ("train", "val"):
        raise ValueError("Only train/val have usable ground truth; Cityscapes test masks are not labelled")
    if max_samples is not None and max_samples <= 0:
        raise ValueError("max_samples must be positive")
    checkpoint = Path(checkpoint)
    sha256 = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    segmenter = Segmenter(checkpoint, sha256)
    state = torch.load(checkpoint, weights_only=True, map_location="cpu")
    config = state["config"]
    dataset = build_cityscapes_dataset(data_root, split, segmenter.image_size, "processed")
    manifest_sha256 = hashlib.sha256((Path(data_root) / "manifest.json").read_bytes()).hexdigest()
    if max_samples is not None:
        dataset = Subset(dataset, range(min(max_samples, len(dataset))))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    torch_device = torch.device(device)
    model = segmenter.model.to(torch_device)
    criterion = build_loss(config["ignore_index"]).to(torch_device)
    metrics = SegmentationMetrics(len(CLASS_NAMES), config["ignore_index"], torch_device)
    loss = validate_one_epoch(model, loader, criterion, torch_device, metrics)
    scores = metrics.compute()

    recorded = _recorded_epoch(state) if split == "val" and max_samples is None else None
    return {
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_sha256": sha256,
        "epoch": state["epoch"],
        "loss_recipe": segmenter.loss,
        "arch": segmenter.arch,
        "backend": segmenter.backend,
        "data_root": str(Path(data_root).resolve()),
        "data_manifest_sha256": manifest_sha256,
        "data_manifest_matches_checkpoint": manifest_sha256 == config.get("processed_manifest_sha256"),
        "split": split,
        "samples": len(dataset),
        "device": str(torch_device),
        "image_size_hw": list(segmenter.image_size),
        "ignore_index": config["ignore_index"],
        "loss_name": "unweighted_cross_entropy",
        "loss": loss,
        "miou": scores["miou"],
        "pixel_accuracy": scores["pixel_accuracy"],
        "classes": _class_scores(scores["confusion_matrix"]),
        "confusion_matrix": scores["confusion_matrix"],
        "confusion_matrix_axes": "rows=ground truth, columns=prediction, ignore pixels excluded",
        "recorded_at_training": recorded,
        "training_record_comparison": _compare(recorded, loss, scores) if recorded else None,
    }


def _compare(recorded: dict, loss: float, scores: dict) -> dict:
    """Quantify drift from the training-time record (e.g. CUDA vs CPU arithmetic)."""
    old, new = recorded["val_confusion_matrix"], scores["confusion_matrix"]
    return {
        "same_valid_pixel_count": sum(map(sum, old)) == sum(map(sum, new)),
        "confusion_abs_diff_sum": sum(abs(a - b) for row_a, row_b in zip(old, new)
                                      for a, b in zip(row_a, row_b)),
        "miou_delta": scores["miou"] - recorded["val_miou"],
        "pixel_accuracy_delta": scores["pixel_accuracy"] - recorded["val_pixel_accuracy"],
        "loss_delta": loss - recorded["val_loss"],
    }


def _percent(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.4f}%"


def format_markdown(report: dict) -> str:
    """Render the per-class IoU table plus mIoU and Pixel Accuracy."""
    lines = [
        f"# Evaluation — epoch {report['epoch']} ({report['loss_recipe']}) on {report['split']}",
        "",
        *([f"- Owner: {report['owner']} — MSHV {report['student_id']}"] if "owner" in report else []),
        f"- Checkpoint: `{report['checkpoint']}`",
        f"- SHA-256: `{report['checkpoint_sha256']}`",
        f"- Samples: {report['samples']}, device: {report['device']}, "
        f"size H×W: {report['image_size_hw'][0]}×{report['image_size_hw'][1]}, "
        f"ignore index {report['ignore_index']} excluded",
        f"- Data manifest matches checkpoint: {report['data_manifest_matches_checkpoint']}",
        "",
        "| Class | IoU | Precision | Recall | GT pixels |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in report["classes"]:
        lines.append(f"| {row['name']} | {_percent(row['iou'])} | {_percent(row['precision'])} | "
                     f"{_percent(row['recall'])} | {row['support_pixels']:,} |")
    lines += [
        f"| **mIoU** | **{_percent(report['miou'])}** | | | |",
        "",
        f"- Pixel Accuracy: {_percent(report['pixel_accuracy'])}",
        f"- Validation CE loss: {report['loss']:.6f}",
    ]
    comparison = report["training_record_comparison"]
    if comparison is not None:
        lines.append(f"- Versus training record of epoch {report['epoch']}: mIoU "
                     f"{comparison['miou_delta'] * 100:+.4f} pp, Pixel Accuracy "
                     f"{comparison['pixel_accuracy_delta'] * 100:+.4f} pp, confusion |diff| sum "
                     f"{comparison['confusion_abs_diff_sum']:,}, same valid pixels "
                     f"{comparison['same_valid_pixel_count']}")
    return "\n".join(lines) + "\n"
