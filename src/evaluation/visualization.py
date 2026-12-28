"""Compare a checkpoint's predictions with ground truth on labelled processed images.

Each sample gets the RGB image, colour ground truth, colour prediction, both
overlays and a correct/wrong error map, using the repository class colours so
figures match the data inspection tools and the Streamlit demo.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.patches import Patch
import numpy as np
from PIL import Image
import torch

from src.data import IGNORE_INDEX, ProcessedCityscapesDataset
from src.data.inspection import CLASS_COLORS, colorize_mask, overlay_mask
from src.evaluation.metrics import SegmentationMetrics
from src.inference.pipeline import CLASS_NAMES, Segmenter

ERROR_COLORS = {"correct": (44, 160, 44), "wrong": (214, 39, 40), "ignore": CLASS_COLORS[IGNORE_INDEX]}
PANEL_FILES = ("image.png", "ground-truth.png", "prediction.png", "overlay.png", "error.png")


def _check_pair(target: np.ndarray, prediction: np.ndarray) -> None:
    if target.shape != prediction.shape or target.ndim != 2:
        raise ValueError("target and prediction must be [H, W] arrays with the same shape")
    if not np.isin(target, [*CLASS_NAMES, IGNORE_INDEX]).all():
        raise ValueError("target must contain only class ids 0-3 or the ignore label")
    if not np.isin(prediction, list(CLASS_NAMES)).all():
        raise ValueError("prediction must contain only class ids 0-3")


def error_map(target: np.ndarray, prediction: np.ndarray) -> np.ndarray:
    """Colour pixels green when correct, red when wrong and black where ignored."""
    _check_pair(target, prediction)
    result = np.empty((*target.shape, 3), dtype=np.uint8)
    result[target == prediction] = ERROR_COLORS["correct"]
    result[target != prediction] = ERROR_COLORS["wrong"]
    result[target == IGNORE_INDEX] = ERROR_COLORS["ignore"]
    return result


def sample_scores(target: np.ndarray, prediction: np.ndarray) -> dict:
    """Per-image IoU and Pixel Accuracy with the training metric definitions."""
    _check_pair(target, prediction)
    metrics = SegmentationMetrics(len(CLASS_NAMES), IGNORE_INDEX)
    metrics.update(torch.from_numpy(prediction.astype(np.int64)), torch.from_numpy(target.astype(np.int64)))
    scores = metrics.compute()
    ignored = int((target == IGNORE_INDEX).sum())
    return {
        "valid_pixels": int(target.size - ignored),
        "ignore_pixels": ignored,
        "pixel_accuracy": scores["pixel_accuracy"],
        "miou": scores["miou"],
        "iou": {name: scores["iou"][index] for index, name in CLASS_NAMES.items()},
        "confusion_matrix": scores["confusion_matrix"],
    }


def render_comparison(image: np.ndarray, target: np.ndarray, prediction: np.ndarray,
                      title: str, alpha: float = 0.45) -> Figure:
    """Two-row figure: image/GT/prediction above, GT overlay/prediction overlay/errors below."""
    panels = [
        ("Image", image),
        ("Ground truth", colorize_mask(target)),
        ("Prediction", colorize_mask(prediction)),
        ("Ground truth overlay", overlay_mask(image, target, alpha)),
        ("Prediction overlay", overlay_mask(image, prediction, alpha)),
        ("Error (green correct, red wrong, black ignore)", error_map(target, prediction)),
    ]
    height, width = target.shape
    # Each panel is 5 in wide; leave room for its title, the suptitle and the legend.
    figure = Figure(figsize=(15, 2 * (5 * height / width + 0.3) + 1.0), layout="constrained")
    axes = figure.subplots(2, 3)
    for axis, (label, panel) in zip(axes.flat, panels):
        axis.imshow(panel)
        axis.set_title(label, fontsize=9, loc="left")
        axis.set_xticks([])
        axis.set_yticks([])
    legend = [Patch(color=np.array(CLASS_COLORS[c]) / 255, label=name)
              for c, name in [*CLASS_NAMES.items(), (IGNORE_INDEX, "ignore")]]
    figure.legend(handles=legend, loc="outside lower center", ncol=len(legend), fontsize=9, frameon=False)
    figure.suptitle(title, fontsize=10)
    return figure


def select_indices(dataset: ProcessedCityscapesDataset, names: list[str] | None = None,
                   count: int = 10) -> list[int]:
    """Pick named images in the given order, or ``count`` evenly spaced over the split."""
    stems = [image.stem for image, _ in dataset.pairs]
    if names:
        if len(set(names)) != len(names):
            raise ValueError("names must not repeat an image")
        missing = [name for name in names if name not in stems]
        if missing:
            raise ValueError(f"Images not found in split {dataset.split}: {missing}")
        return [stems.index(name) for name in names]
    if not 1 <= count <= len(stems):
        raise ValueError(f"count must lie in [1, {len(stems)}]")
    return sorted({int(i) for i in np.linspace(0, len(stems) - 1, count).round()})


def _percent(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.2f}%"


def visualize_checkpoint(checkpoint: Path, data_root: Path, output_dir: Path, *,
                         split: str = "val", names: list[str] | None = None, count: int = 10,
                         expected_sha256: str | None = None, device: str = "cpu",
                         alpha: float = 0.45, owner: str | None = None,
                         student_id: str | None = None) -> dict:
    """Predict selected labelled images and write per-sample panels plus summary.json.

    ``owner`` and ``student_id`` lead summary.json and caption each figure,
    matching the E03 evaluation report.
    """
    if split not in ("train", "val"):
        raise ValueError("Only train/val have usable ground truth; Cityscapes test masks are not labelled")
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must lie in [0, 1]")
    if (owner is None) != (student_id is None):
        raise ValueError("owner and student_id must be given together")
    credit = {"owner": owner, "student_id": student_id} if owner is not None else {}
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"{output_dir} already exists; choose a new directory")
    checkpoint = Path(checkpoint)
    sha256 = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    segmenter = Segmenter(checkpoint, expected_sha256 or sha256, device=device)
    # No transform: validation-style pixels exactly as stored in the processed cache.
    dataset = ProcessedCityscapesDataset(data_root, split, segmenter.image_size)
    indices = select_indices(dataset, names, count)

    output_dir.mkdir(parents=True)
    samples = []
    for index in indices:
        image, target = dataset.read_pair(index)
        prediction = segmenter.predict(Image.fromarray(image)).mask
        scores = sample_scores(target, prediction)
        stem = dataset.pairs[index][0].stem
        folder = output_dir / stem
        folder.mkdir()
        arrays = (image, colorize_mask(target), colorize_mask(prediction),
                  overlay_mask(image, prediction, alpha), error_map(target, prediction))
        for filename, array in zip(PANEL_FILES, arrays):
            Image.fromarray(array).save(folder / filename)
        title = (f"{stem} | epoch {segmenter.epoch} {segmenter.loss} | pixel accuracy "
                 f"{_percent(scores['pixel_accuracy'])} | pedestrian IoU {_percent(scores['iou']['pedestrian'])}")
        if credit:
            title += f"\n{owner} — MSHV {student_id}"
        figure = render_comparison(image, target, prediction, title, alpha)
        figure.savefig(folder / "comparison.png", dpi=100)
        entry = dataset.entries[index]
        samples.append({"index": index, "name": stem, "image": entry["image"], "mask": entry["mask"], **scores})

    summary = {
        **credit,
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_sha256": sha256,
        "epoch": segmenter.epoch,
        "loss_recipe": segmenter.loss,
        "data_root": str(Path(data_root).resolve()),
        "split": split,
        "device": str(segmenter.device),
        "image_size_hw": list(segmenter.image_size),
        "alpha": alpha,
        "selection": "named" if names else f"{len(indices)} evenly spaced of {len(dataset)}",
        "class_colors": {name: list(CLASS_COLORS[c]) for c, name in CLASS_NAMES.items()},
        "error_colors": {name: list(color) for name, color in ERROR_COLORS.items()},
        "files_per_sample": [*PANEL_FILES, "comparison.png"],
        "confusion_matrix_axes": "rows=ground truth, columns=prediction, ignore pixels excluded",
        "samples": samples,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary
