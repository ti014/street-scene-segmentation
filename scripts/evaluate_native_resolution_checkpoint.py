"""Re-evaluate native checkpoints on full raw validation with pinned runtime.

Street Scene Segmentation.
This evaluator preserves image/mask pixels and never updates checkpoint state.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data import CityscapesDataset
from src.evaluation.checkpoint import _class_scores, _compare, _recorded_epoch, format_markdown
from src.evaluation.metrics import SegmentationMetrics
from src.inference.pipeline import Segmenter
from src.training import build_loss, validate_one_epoch

RUNTIME_FIELDS = ("cudnn_enabled", "cudnn_deterministic", "cudnn_benchmark",
                  "cudnn_allow_tf32", "matmul_allow_tf32")
SUPPORTS = [345264442, 74574583, 13889020, 527540881]


def sha256_file(path: Path) -> str:
    """Hash large input artifacts without reading them all into memory."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path: Path) -> Any:
    """Read UTF-8 artifacts, including an optional PowerShell BOM."""
    return json.loads(path.read_text(encoding="utf-8-sig"))


def validate_recorded_metrics(recorded: dict[str, Any]) -> None:
    """Reject malformed/truncated training confusion before exact comparison."""
    matrix = recorded.get("val_confusion_matrix")
    if (not isinstance(matrix, list) or len(matrix) != 4
            or any(not isinstance(row, list) or len(row) != 4 for row in matrix)
            or any(type(value) is not int or value < 0 for row in matrix for value in row)):
        raise ValueError("recorded training confusion must be a 4x4 nonnegative integer matrix")
    if [sum(row) for row in matrix] != SUPPORTS:
        raise ValueError("recorded training confusion row supports differ from native500 masks")
    ious = [row["iou"] for row in _class_scores(matrix)]
    expected = {"val_miou": sum(ious) / 4,
                "val_pixel_accuracy": sum(matrix[i][i] for i in range(4)) / sum(SUPPORTS)}
    for key, value in expected.items():
        actual = recorded.get(key)
        if (isinstance(actual, bool) or not isinstance(actual, (int, float))
                or not math.isfinite(actual) or not math.isclose(actual, value, rel_tol=1e-12, abs_tol=1e-12)):
            raise ValueError(f"recorded {key} does not match full confusion arithmetic")
    loss = recorded.get("val_loss")
    if isinstance(loss, bool) or not isinstance(loss, (int, float)) or not math.isfinite(loss) or loss < 0:
        raise ValueError("recorded validation CE must be finite and nonnegative")
    old_ious = recorded.get("val_iou")
    if (not isinstance(old_ious, list) or len(old_ious) != 4
            or any(isinstance(value, bool) or not isinstance(value, (int, float))
                   or not math.isfinite(value) or not math.isclose(value, expected_value, rel_tol=1e-12, abs_tol=1e-12)
                   for value, expected_value in zip(old_ious, ious))):
        raise ValueError("recorded per-class IoU does not match full confusion arithmetic")


def validate_runtime(environment: dict[str, Any]) -> None:
    """Reject missing runtime settings and an unapproved training backend."""
    if any(type(environment.get(key)) is not bool for key in RUNTIME_FIELDS):
        raise ValueError("training environment requires every cuDNN/TF32 boolean; restore its actual JSON")
    if (not environment["cudnn_enabled"] or not environment["cudnn_deterministic"]
            or environment["cudnn_benchmark"]):
        raise ValueError("native evaluation requires enabled deterministic cuDNN, benchmark=False")
    if environment.get("torch") != str(torch.__version__):
        raise ValueError("evaluation Torch version differs from the actual training environment")


@contextmanager
def training_runtime(environment: dict[str, Any]):
    """Use both recorded TF32 flags and restore the caller's flags afterwards."""
    validate_runtime(environment)
    old_matmul = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = environment["matmul_allow_tf32"]
        with torch.backends.cudnn.flags(
                enabled=environment["cudnn_enabled"],
                deterministic=environment["cudnn_deterministic"],
                benchmark=environment["cudnn_benchmark"],
                allow_tf32=environment["cudnn_allow_tf32"]):
            yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_matmul


def verify_raw_inventory(data_root: Path, path: Path, expected_sha256: str,
                         dataset: CityscapesDataset) -> str:
    """Check complete metadata identity and byte hashes of all 500 val pairs."""
    if sha256_file(path) != expected_sha256:
        raise ValueError("frozen raw manifest bytes changed; restore the original inventory")
    inventory = read_json(path)
    if inventory.get("schema_version") != 1 or Path(inventory["data_root"]).resolve() != data_root:
        raise ValueError("raw manifest schema or data root differs from evaluation")
    metadata = {}
    for split, count in (("train", 2975), ("val", 500)):
        rows = inventory["splits"][split]
        if len(rows) != count:
            raise ValueError(f"raw {split} inventory requires exactly {count} pairs")
        metadata[split] = []
        for index, row in enumerate(rows):
            item = {}
            for field in ("image", "mask"):
                entry = row[field]
                actual = (data_root / entry["path"]).resolve()
                if not actual.is_relative_to(data_root):
                    raise ValueError("raw inventory path escapes data root")
                if (entry.get("height"), entry.get("width")) != (1024, 2048):
                    raise ValueError("raw evaluation geometry must remain 1024x2048")
                stat = actual.stat()
                if (stat.st_size, stat.st_mtime_ns) != (entry["size"], entry["mtime_ns"]):
                    raise ValueError(f"raw input metadata changed: {actual}")
                if split == "val":
                    pair_index = 0 if field == "image" else 1
                    if actual != dataset.pairs[index][pair_index].resolve():
                        raise ValueError("raw validation ordered pair identity changed")
                    if sha256_file(actual) != entry["sha256"]:
                        raise ValueError(f"raw validation bytes changed: {actual}")
                item[field] = {key: entry[key] for key in ("path", "size", "mtime_ns")}
            metadata[split].append(item)
    return hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()


class NativeValidationDataset(Dataset):
    """Keep actual decoded tensors at native geometry without augmentation."""

    def __init__(self, dataset: CityscapesDataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        image, mask = self.dataset[index]
        if image.shape != (3, 1024, 2048) or mask.shape != (1024, 2048):
            raise ValueError("decoded validation image/mask differs from native geometry")
        return image, mask


def evaluate_native_checkpoint(checkpoint: Path, data_root: Path, raw_manifest: Path,
                               raw_manifest_sha256: str, environment_path: Path,
                               device: str, batch_size: int, num_workers: int) -> dict:
    """Evaluate full validation using the checkpoint's actual training batch."""
    checkpoint, data_root = checkpoint.resolve(), data_root.resolve()
    before = sha256_file(checkpoint)
    manifest_before = sha256_file(raw_manifest)
    environment_before = sha256_file(environment_path)
    environment = read_json(environment_path)
    validate_runtime(environment)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = state["config"]
    if any(value.is_floating_point() and (value.dtype != torch.float32 or not torch.isfinite(value).all())
           for value in state["model_state_dict"].values()):
        raise ValueError("saved native checkpoint weights must be finite float32 before loading")
    if (config.get("protocol") not in ("native-resolution-smoke", "native-resolution-convergence")
            or config.get("data_format") != "raw" or config.get("image_size") != [1024, 2048]
            or config.get("native_data_geometry") != "raw_no_resize_1024x2048"
            or config.get("ignore_index") != 255 or config.get("num_classes") != 4):
        raise ValueError("checkpoint is outside the explicit raw native-resolution protocols")
    if (type(batch_size) is not int or batch_size != config.get("batch_size")
            or num_workers != 2 or num_workers != config.get("num_workers")):
        raise ValueError("native re-evaluation requires the actual training batch and two workers")
    if Path(config["data_root"]).resolve() != data_root:
        raise ValueError("evaluation data root differs from checkpoint provenance")
    if config.get("torch_version") != environment.get("torch"):
        raise ValueError("checkpoint and training environment Torch identities differ")
    if state["epoch"] < 1 or len(state["history"]["val_miou"]) != state["epoch"]:
        raise ValueError("checkpoint requires complete epoch-aligned validation history")
    dataset = CityscapesDataset(data_root, "val", transform=None)
    if len(dataset) != 500:
        raise ValueError("native evaluation requires all 500 validation pairs")
    metadata_sha = verify_raw_inventory(data_root, raw_manifest, raw_manifest_sha256, dataset)
    if metadata_sha != config.get("data_manifest_sha256"):
        raise ValueError("raw data metadata digest differs from the checkpoint identity")
    segmenter = Segmenter(checkpoint, before)
    torch_device = torch.device(device)
    if torch_device.type == "cuda":
        if (not torch.cuda.is_available() or environment.get("device") != str(torch_device)
                or environment.get("cuda") != torch.version.cuda
                or environment.get("gpu") != torch.cuda.get_device_name(torch_device)):
            raise ValueError("CUDA evaluation device/runtime differs from actual local training")
    model = segmenter.model.to(torch_device)
    if any(value.is_floating_point() and value.dtype != torch.float32
           for value in model.state_dict().values()):
        raise ValueError("native evaluation requires float32 model weights and buffers")
    loader = DataLoader(NativeValidationDataset(dataset), batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=torch_device.type == "cuda",
                        generator=torch.Generator().manual_seed(config["seed"] + 1))
    metrics = SegmentationMetrics(4, 255, torch_device)
    with training_runtime(environment):
        loss = validate_one_epoch(model, loader, build_loss(255).to(torch_device), torch_device, metrics)
    scores = metrics.compute()
    confusion = scores["confusion_matrix"]
    if [sum(row) for row in confusion] != SUPPORTS:
        raise ValueError("full native confusion supports differ from the independent decoded mask proof")
    recorded = _recorded_epoch(state)
    if recorded is None:
        raise ValueError("selected checkpoint lacks its training-time full500 confusion matrix")
    validate_recorded_metrics(recorded)
    comparison = _compare(recorded, loss, scores)
    if (sha256_file(checkpoint) != before or sha256_file(raw_manifest) != manifest_before
            or sha256_file(environment_path) != environment_before):
        raise ValueError("checkpoint or pinned evaluation identities changed during evaluation")
    return {
        "checkpoint": str(checkpoint), "checkpoint_sha256": before,
        "epoch": state["epoch"], "protocol": config["protocol"], "arch": segmenter.arch,
        "loss_recipe": segmenter.loss, "data_root": str(data_root),
        "raw_data_manifest_sha256": raw_manifest_sha256,
        "data_manifest_sha256": metadata_sha, "data_manifest_matches_checkpoint": True,
        "training_environment_sha256": environment_before,
        "split": "val", "samples": 500, "device": str(torch_device),
        "batch_size": batch_size, "num_workers": num_workers, "image_size_hw": [1024, 2048],
        "ignore_index": 255, "data_format": "raw", "native_data_geometry": config["native_data_geometry"],
        "loss_name": "unweighted_cross_entropy", "loss": loss, "miou": scores["miou"],
        "pixel_accuracy": scores["pixel_accuracy"], "classes": _class_scores(confusion),
        "valid_pixels": sum(map(sum, confusion)), "confusion_matrix": confusion,
        "confusion_matrix_axes": "rows=ground truth, columns=prediction, ignore pixels excluded",
        "recorded_at_training": recorded, "training_record_comparison": comparison,
        **{key: environment[key] for key in RUNTIME_FIELDS}, "model_precision": "float32",
        "validation_input_files_rehashed": 1000,
        "exact_local_cuda_confusion_verified": (
            torch_device.type == "cuda" and comparison["confusion_abs_diff_sum"] == 0),
        "cuda_trajectory_bit_equality_claimed": False,
    }


def main():
    """Write immutable evaluation artifacts to a fresh output directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--raw-data-manifest", type=Path, required=True)
    parser.add_argument("--raw-data-manifest-sha256", required=True)
    parser.add_argument("--training-environment", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("output-dir already exists; preserve previous evaluation and choose a fresh path")
    report = evaluate_native_checkpoint(args.checkpoint, args.data_root, args.raw_data_manifest,
                                        args.raw_data_manifest_sha256, args.training_environment,
                                        args.device, args.batch_size, args.num_workers)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    with (args.output_dir / "metrics.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    (args.output_dir / "metrics.md").write_text(format_markdown(report), encoding="utf-8")
    if args.device == "cuda" and not report["exact_local_cuda_confusion_verified"]:
        raise ValueError("exact local full500 confusion gate failed; metrics retained; diagnose runtime drift")
    print(f"Evaluated full500 native masks: mIoU={report['miou']:.8f}; "
          f"confusion abs diff={report['training_record_comparison']['confusion_abs_diff_sum']}")


if __name__ == "__main__":
    main()
