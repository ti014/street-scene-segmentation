"""Compare parameter count and model-only FPS of checkpoints on one device.

Each checkpoint is loaded through the inference ``Segmenter`` (arch from the
checkpoint, strict load, SHA-256 recorded). Timing covers one FP32 forward pass
of a fixed batch-1 tensor already on the device, bracketed by
``torch.cuda.synchronize``; preprocessing, transfer and argmax are excluded.
Models are measured in interleaved rounds so drift (clocks, temperature)
affects them alike.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform
import statistics
import sys
from time import perf_counter

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from src.inference.pipeline import Segmenter


def _time_forward(model: torch.nn.Module, image: torch.Tensor, runs: int, device: torch.device) -> list[float]:
    seconds = []
    with torch.inference_mode():
        for _ in range(runs):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            started = perf_counter()
            model(image)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            seconds.append(perf_counter() - started)
    return seconds


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--runs", type=int, default=100, help="Timed passes per model per round")
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    if min(args.warmup, args.runs, args.rounds) < 1:
        parser.error("warmup, runs and rounds must be positive")
    if args.output.exists():
        parser.error("output already exists; choose a new path")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")

    models = []
    for path in args.checkpoints:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        segmenter = Segmenter(path, digest, device=args.device)
        models.append((path, digest, segmenter))
    sizes = {segmenter.image_size for _, _, segmenter in models}
    if len(sizes) != 1:
        parser.error("checkpoints use different image sizes")
    height, width = sizes.pop()
    torch.manual_seed(0)
    image = torch.rand(1, 3, height, width, device=device)

    timings: dict[int, list[float]] = {index: [] for index in range(len(models))}
    for index, (_, _, segmenter) in enumerate(models):
        _time_forward(segmenter.model, image, args.warmup, device)
    for _ in range(args.rounds):
        for index, (_, _, segmenter) in enumerate(models):
            timings[index] += _time_forward(segmenter.model, image, args.runs, device)

    report = {
        "torch": torch.__version__, "cuda": torch.version.cuda, "platform": platform.platform(),
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "input_shape": [1, 3, height, width], "precision": "fp32",
        "warmup_passes": args.warmup, "timed_passes": args.runs * args.rounds, "rounds": args.rounds,
        "timing_scope": "model forward only on a device-resident tensor, synchronize before and after",
        "models": [],
    }
    for index, (path, digest, segmenter) in enumerate(models):
        seconds = timings[index]
        mean = statistics.fmean(seconds)
        report["models"].append({
            "checkpoint": str(path.resolve()), "sha256": digest, "arch": segmenter.arch,
            "backend": segmenter.backend,
            "epoch": segmenter.epoch,
            "parameters": sum(parameter.numel() for parameter in segmenter.model.parameters()),
            "mean_ms": mean * 1000, "median_ms": statistics.median(seconds) * 1000,
            "stdev_ms": statistics.stdev(seconds) * 1000 if len(seconds) > 1 else None,
            "fps_from_mean": 1 / mean,
        })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for row in report["models"]:
        print(f"{row['arch']} epoch {row['epoch']}: {row['parameters']:,} parameters, "
              f"{row['mean_ms']:.2f} ms mean, {row['fps_from_mean']:.1f} FPS")


if __name__ == "__main__":
    main()
