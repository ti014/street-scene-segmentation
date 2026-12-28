"""Measure a demo or explicit checkpoint on CPU/CUDA, with warm-up excluded."""

from __future__ import annotations

import argparse
import hashlib
from importlib.metadata import PackageNotFoundError, version
import io
import json
from pathlib import Path
import platform
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from src.inference.pipeline import decode_image, load_demo_segmenter, load_demo_spec, png_bytes


def checkpoint_spec(checkpoint: Path | None) -> dict:
    """Use the approved demo by default or derive identity from an explicit file."""
    if checkpoint is None:
        return load_demo_spec()
    checkpoint = checkpoint.resolve()
    payload = checkpoint.read_bytes()
    state = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
    config = state["config"]
    return {
        "checkpoint": checkpoint,
        "sha256": hashlib.sha256(payload).hexdigest(),
        "epoch": state["epoch"],
        "loss": config.get("loss", "cross_entropy"),
        "image_size": config["image_size"],
        "arch": config.get("arch", "unet"),
    }


def main(argv: list[str] | None = None) -> None:
    """Benchmark sequential predictions and save artifact identity with measurements."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path,
                        help="Experiment checkpoint; defaults to the approved demo manifest")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--video", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--devices", choices=["cpu", "cuda"], nargs="+", default=["cpu", "cuda"])
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--cpu-threads", type=int,
                        help="PyTorch CPU threads; omit to preserve the runtime default")
    args = parser.parse_args(argv)
    if args.runs < 1 or args.warmup < 1:
        parser.error("runs and warmup must be positive")
    if args.cpu_threads is not None and args.cpu_threads < 1:
        parser.error("cpu-threads must be positive")
    if args.output_dir.exists():
        parser.error("output-dir already exists; choose a new directory")
    if "cuda" in args.devices and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable; run with GPU access or select --devices cpu")
    if args.cpu_threads is not None:
        torch.set_num_threads(args.cpu_threads)
    try:
        av_version = version("av")
    except PackageNotFoundError:
        av_version = None
    if args.video is not None:
        try:
            import av
            from src.inference.video import predict_video
        except ModuleNotFoundError as error:
            if error.name != "av":
                raise
            parser.error("Video benchmark requires PyAV; install the project requirements")
    payload = args.image.read_bytes()
    image = decode_image(payload)
    video = args.video.read_bytes() if args.video else None
    spec = checkpoint_spec(args.checkpoint)
    report = {
        "torch": torch.__version__, "av": av_version, "platform": platform.platform(),
        "cpu_threads": torch.get_num_threads(),
        "gpu": torch.cuda.get_device_name(0) if "cuda" in args.devices else None,
        "capability": list(torch.cuda.get_device_capability(0)) if "cuda" in args.devices else None,
        "checkpoint_sha256": spec["sha256"], "epoch": spec["epoch"],
        "checkpoint": str(spec["checkpoint"]),
        "checkpoint_selection": "explicit_path" if args.checkpoint else "demo_manifest",
        "arch": None, "parameter_count": None, "batch_size": 1, "dtype": "float32",
        "image": str(args.image.resolve()), "image_sha256": hashlib.sha256(payload).hexdigest(),
        "image_size_wh": list(image.size), "model_size_hw": spec["image_size"],
        "warmup_runs": args.warmup, "measured_runs": args.runs,
        "timing_scope": "preprocess, device transfer, FP32 model, argmax, CPU transfer, restored mask",
        "excluded": ["model loading", "warmup", "upload", "image overlay", "rendering"],
        "metrics": None, "note": "Throughput measurement; no ground truth or accuracy claim.",
        "devices": {},
    }
    args.output_dir.mkdir(parents=True, exist_ok=False)
    masks = {}
    for device in dict.fromkeys(args.devices):
        model = load_demo_segmenter(spec, device=device)
        report["arch"] = getattr(model, "arch", spec.get("arch", "unet"))
        report["parameter_count"] = sum(parameter.numel() for parameter in model.model.parameters())
        for _ in range(args.warmup):
            model.predict(image)
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        timings = []
        for _ in range(args.runs):
            prediction = model.predict(image)
            timings.append(prediction.elapsed_seconds)
        masks[device] = prediction.mask.copy()
        entry = {
            "device": str(next(model.model.parameters()).device),
            "seconds": timings, "mean_ms": float(np.mean(timings) * 1000),
            "median_ms": float(np.median(timings) * 1000),
            "p95_ms": float(np.percentile(timings, 95) * 1000),
            "inference_fps": len(timings) / sum(timings),
            "labels": [int(value) for value in np.unique(prediction.mask)],
            "peak_allocated_mib": torch.cuda.max_memory_allocated() / 1024 ** 2 if device == "cuda" else None,
        }
        for name, array in [("mask", prediction.mask), ("overlay", prediction.overlay())]:
            (args.output_dir / f"{device}-{name}.png").write_bytes(png_bytes(array))
        if video is not None:
            result = predict_video(video, model)
            (args.output_dir / f"{device}-overlay.mp4").write_bytes(result.mp4)
            with av.open(str(args.output_dir / f"{device}-overlay.mp4")) as output:
                frame_times = [float(frame.pts * frame.time_base) for frame in output.decode(video=0)]
                if len(frame_times) != result.frame_count:
                    raise RuntimeError("Output video lost frames")
            entry["video"] = {
                "input": str(args.video.resolve()), "input_sha256": hashlib.sha256(video).hexdigest(),
                "frame_count": result.frame_count, "decoded_output_frames": len(frame_times),
                "output_frame_times": frame_times, "source_fps": result.source_fps,
                "inference_fps": result.inference_fps, "processing_fps": result.processing_fps,
                "elapsed_seconds": result.elapsed_seconds,
            }
        report["devices"][device] = entry
        del model
    if "cpu" in masks and "cuda" in masks:
        report["cpu_cuda_mask_agreement"] = float(np.mean(masks["cpu"] == masks["cuda"]))
        report["cuda_speedup"] = report["devices"]["cuda"]["inference_fps"] / report["devices"]["cpu"]["inference_fps"]
    (args.output_dir / "benchmark.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    for device, entry in report["devices"].items():
        print(f"{device}: {entry['inference_fps']:.2f} FPS, mean {entry['mean_ms']:.2f} ms")
        if "video" in entry:
            print(f"  video: {entry['video']['processing_fps']:.2f} FPS total, {entry['video']['frame_count']} frames")
    print(f"Evidence: {args.output_dir.resolve() / 'benchmark.json'}")


if __name__ == "__main__":
    main()
