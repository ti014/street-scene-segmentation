"""Stream decode/predict/overlay repeatedly without retaining or encoding a video."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import math
import os
from pathlib import Path
import platform
import re
import sqlite3
import sys
from time import perf_counter
from typing import Callable, Iterator

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image
import torch

from src.inference.pipeline import Segmenter

ROOT = Path(__file__).resolve().parents[1]
MIB = 1024 ** 2


def utc_now() -> str:
    """Return an aware UTC timestamp, independently of the host timezone."""
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    """Hash a file in bounded chunks, including large videos/checkpoints."""
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 ** 2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def positive_seconds(value: str) -> float:
    """Reject zero, negative and non-finite durations at the CLI boundary."""
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("seconds must be finite and positive")
    return number


def parse_proc_memory(text: str) -> dict[str, float | None]:
    """Read Linux VmRSS/VmHWM values; absent fields remain unavailable."""
    result: dict[str, float | None] = {"rss_mib": None, "peak_rss_mib": None}
    for field, output in (("VmRSS", "rss_mib"), ("VmHWM", "peak_rss_mib")):
        match = re.search(rf"^{field}:\s+(\d+)\s+kB\s*$", text, re.MULTILINE)
        if match:
            result[output] = int(match.group(1)) / 1024
    return result


def read_telemetry(device: str, thermal_root: Path = Path("/sys/class/thermal"),
                   proc_status: Path = Path("/proc/self/status")) -> dict:
    """Sample read-only thermal zones and this process's memory, with errors kept."""
    result: dict = {"utc": utc_now(), "thermal_celsius": {}, "errors": []}
    try:
        result.update(parse_proc_memory(proc_status.read_text(encoding="ascii")))
    except OSError as error:
        result.update({"rss_mib": None, "peak_rss_mib": None})
        result["errors"].append(f"process memory unavailable: {error}")
    for zone in sorted(thermal_root.glob("thermal_zone*")):
        try:
            label = zone.joinpath("type").read_text(encoding="ascii").strip()
            raw = zone.joinpath("temp").read_text(encoding="ascii").strip()
            temperature = float(raw) / 1000
            if not math.isfinite(temperature):
                raise ValueError("non-finite temperature")
            result["thermal_celsius"][f"{zone.name}:{label}"] = temperature
        except (OSError, ValueError) as error:
            result["errors"].append(f"{zone.name}: {error}")
    if not result["thermal_celsius"]:
        result["errors"].append("no readable sysfs thermal zones")
    result["cuda_allocated_mib"] = (
        torch.cuda.memory_allocated() / MIB if device == "cuda" else None)
    result["peak_cuda_allocated_mib"] = (
        torch.cuda.max_memory_allocated() / MIB if device == "cuda" else None)
    return result


class FrameStore:
    """Keep raw frame timing on disk and calculate exact percentiles using SQL."""

    def __init__(self, path: Path) -> None:
        self.connection = sqlite3.connect(path)
        self.connection.execute("PRAGMA cache_size = -8192")
        self.connection.execute("PRAGMA temp_store = FILE")
        self.connection.execute(
            "CREATE TABLE frames (frame INTEGER PRIMARY KEY, window INTEGER, "
            "start_seconds REAL, end_seconds REAL, pipeline_seconds REAL, "
            "prediction_seconds REAL, loop INTEGER, pts INTEGER)")

    def append(self, frame: int, window: int, start: float, end: float,
               prediction_seconds: float, loop: int, pts: int | None) -> None:
        """Write a completed frame, excluding database work from frame latency."""
        self.connection.execute("INSERT INTO frames VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                                (frame, window, start, end, end - start,
                                 prediction_seconds, loop, pts))

    def metrics(self, window: int | None = None) -> dict:
        """Match NumPy's linear percentile interpolation without loading all rows."""
        where = "" if window is None else " WHERE window = ?"
        parameters = () if window is None else (window,)
        count, total, mean, minimum, maximum, inference = self.connection.execute(
            "SELECT COUNT(*), SUM(pipeline_seconds), AVG(pipeline_seconds), "
            "MIN(pipeline_seconds), MAX(pipeline_seconds), SUM(prediction_seconds) "
            f"FROM frames{where}", parameters).fetchone()
        if count == 0:
            return {"frame_count": 0, "pipeline_latency_mean_ms": None,
                    "pipeline_latency_p95_ms": None, "prediction_fps": None}
        index = (count - 1) * 0.95
        lower, upper = math.floor(index), math.ceil(index)
        values = [self.connection.execute(
            f"SELECT pipeline_seconds FROM frames{where} "
            "ORDER BY pipeline_seconds LIMIT 1 OFFSET ?", (*parameters, offset)
        ).fetchone()[0] for offset in (lower, upper)]
        percentile = values[0] + (values[1] - values[0]) * (index - lower)
        return {"frame_count": count, "pipeline_latency_mean_ms": mean * 1000,
                "pipeline_latency_p95_ms": percentile * 1000,
                "pipeline_latency_min_ms": minimum * 1000,
                "pipeline_latency_max_ms": maximum * 1000,
                "pipeline_work_seconds": total,
                "prediction_seconds": inference,
                "prediction_fps": count / inference if inference > 0 else None}

    def commit(self) -> None:
        """Persist each finished window so partial evidence survives failure."""
        self.connection.commit()

    def close(self) -> None:
        """Close only the timing database opened by this run."""
        self.connection.commit()
        self.connection.close()


def looping_video(video: Path, metadata: dict, decode_threads: int = 1
                  ) -> Iterator[tuple[Image.Image, int, int | None]]:
    """Decode one frame at a time; reopen at EOF and preserve display geometry."""
    import av

    loop = 0
    while True:
        decoded = 0
        with av.open(str(video)) as source:
            if not source.streams.video:
                raise ValueError("Input has no video stream")
            stream = source.streams.video[0]
            stream.codec_context.thread_count = decode_threads
            rate = stream.average_rate or stream.guessed_rate
            metadata.update({"source_fps": float(rate) if rate else None,
                             "encoded_size_wh": [stream.width, stream.height],
                             "time_base": str(stream.time_base) if stream.time_base else None,
                             "decode_threads": decode_threads})
            aspect = stream.sample_aspect_ratio
            metadata["sample_aspect_ratio"] = str(aspect) if aspect else None
            for frame in source.decode(stream):
                image = Image.fromarray(frame.to_ndarray(format="rgb24"))
                if aspect and aspect > 0 and aspect != 1:
                    image = image.resize((max(1, round(image.width * aspect)), image.height),
                                         Image.Resampling.BILINEAR)
                if frame.rotation:
                    image = image.rotate(frame.rotation, resample=Image.Resampling.BILINEAR,
                                         expand=True)
                if "display_size_wh" not in metadata:
                    metadata["display_size_wh"] = list(image.size)
                    metadata["first_frame_rotation_degrees"] = frame.rotation
                elif metadata["display_size_wh"] != list(image.size):
                    raise ValueError("Video display geometry changed between frames")
                decoded += 1
                yield image, loop, frame.pts
        if decoded == 0:
            raise ValueError("Input video has no decodable frames")
        metadata["frames_per_completed_loop"] = decoded
        loop += 1


def run_stream(segmenter: Segmenter, frames: Iterator, output_dir: Path,
               duration_seconds: float, window_seconds: float, device: str,
               clock: Callable[[], float] = perf_counter,
               telemetry: Callable[[], dict] | None = None) -> dict:
    """Run until the deadline, finishing the current frame and retaining errors."""
    if any(not math.isfinite(value) or value <= 0
           for value in (duration_seconds, window_seconds)):
        raise ValueError("duration and window seconds must be finite and positive")
    sample = telemetry or (lambda: read_telemetry(device))
    store = FrameStore(output_dir / "frames.sqlite3")
    started = clock()
    count = 0
    window = 0
    window_started = started
    window_count = 0
    last_telemetry = started
    errors: list[dict] = []
    sampled_peak: dict[str, float] = {}
    thermal_peak: dict[str, float] = {}

    def emit_telemetry(handle, elapsed: float) -> None:
        entry = sample()
        entry["elapsed_seconds"] = elapsed
        handle.write(json.dumps(entry, allow_nan=False) + "\n")
        handle.flush()
        for key in ("rss_mib", "peak_rss_mib", "peak_cuda_allocated_mib"):
            value = entry.get(key)
            if value is not None:
                sampled_peak[key] = max(sampled_peak.get(key, value), value)
        for key, value in entry.get("thermal_celsius", {}).items():
            thermal_peak[key] = max(thermal_peak.get(key, value), value)

    def emit_window(handle, ended: float) -> None:
        entry = {"window": window, "utc": utc_now(),
                 "start_seconds": window_started - started,
                 "end_seconds": ended - started,
                 "elapsed_seconds": ended - window_started,
                 "processing_fps": window_count / (ended - window_started)}
        entry.update(store.metrics(window))
        handle.write(json.dumps(entry, allow_nan=False) + "\n")
        handle.flush()
        store.commit()

    try:
        with (output_dir / "windows.jsonl").open("w", encoding="utf-8") as windows, \
                (output_dir / "telemetry.jsonl").open("w", encoding="utf-8") as samples:
            emit_telemetry(samples, 0.0)
            try:
                while clock() - started < duration_seconds:
                    frame_started = clock()
                    image, loop, pts = next(frames)
                    prediction = segmenter.predict(image)
                    prediction.overlay()
                    if device == "cuda":
                        torch.cuda.synchronize(segmenter.device)
                    frame_ended = clock()
                    count += 1
                    window_count += 1
                    store.append(count, window, frame_started - started,
                                 frame_ended - started, prediction.elapsed_seconds, loop, pts)
                    del image, prediction
                    if frame_ended - last_telemetry >= 1:
                        emit_telemetry(samples, frame_ended - started)
                        last_telemetry = frame_ended
                    if frame_ended - window_started >= window_seconds:
                        emit_window(windows, frame_ended)
                        window += 1
                        window_count = 0
                        window_started = clock()
            except Exception as error:
                errors.append({"type": type(error).__name__, "message": str(error),
                               "after_completed_frames": count})
            if count == 0 and not errors:
                errors.append({"type": "NoMeasuredFrames", "message": "No frame completed before finalization",
                               "after_completed_frames": 0})
            ended = clock()
            if window_count:
                emit_window(windows, ended)
            emit_telemetry(samples, ended - started)
        result = {"status": "failed" if errors else "completed", "errors": errors,
                  "error_count": len(errors), "elapsed_seconds": ended - started,
                  "processing_fps": count / (ended - started) if ended > started else None,
                  "sampled_memory_peaks": sampled_peak,
                  "sampled_thermal_peaks_celsius": thermal_peak,
                  "deadline_overshoot_seconds": max(0.0, ended - started - duration_seconds),
                  **store.metrics()}
        return result
    finally:
        close = getattr(frames, "close", None)
        if close is not None:
            close()
        store.close()


def source_hashes() -> dict[str, str]:
    """Identify this CLI and the inference/model/preprocessing implementation."""
    paths = [Path(__file__).resolve()]
    for directory in ("src/inference", "src/models", "src/data"):
        paths.extend((ROOT / directory).rglob("*.py"))
    return {path.relative_to(ROOT).as_posix(): sha256_file(path) for path in sorted(paths)}


def main(argv: list[str] | None = None) -> None:
    """Validate identities, warm up separately, then persist an endurance report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--expected-sha256")
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--duration-seconds", type=positive_seconds, required=True)
    parser.add_argument("--window-seconds", type=positive_seconds, default=30.0)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--cpu-threads", type=int)
    parser.add_argument("--decode-threads", type=int, default=1)
    args = parser.parse_args(argv)
    if args.output_dir.exists():
        parser.error("output-dir already exists; choose a new directory")
    if args.warmup < 1 or args.decode_threads < 1:
        parser.error("warmup and decode-threads must be positive")
    if args.cpu_threads is not None and args.cpu_threads < 1:
        parser.error("cpu-threads must be positive")
    for path in (args.checkpoint, args.video):
        if not path.is_file():
            parser.error(f"input file does not exist: {path}")
    if args.expected_sha256 and not re.fullmatch(r"[0-9a-fA-F]{64}", args.expected_sha256):
        parser.error("expected-sha256 must be a 64-character hexadecimal SHA-256")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    checkpoint = args.checkpoint.resolve()
    video = args.video.resolve()
    checkpoint_sha = sha256_file(checkpoint)
    if args.expected_sha256 and checkpoint_sha != args.expected_sha256.lower():
        parser.error("checkpoint SHA-256 differs from expected-sha256")
    try:
        av_version = version("av")
    except PackageNotFoundError:
        parser.error("Streaming video requires PyAV; install the project requirements")
    try:
        transformers_version = version("transformers")
    except PackageNotFoundError:
        transformers_version = None
    if args.cpu_threads is not None:
        torch.set_num_threads(args.cpu_threads)
    initial_sources = source_hashes()
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = state["config"]
    del state
    segmenter = Segmenter(checkpoint, checkpoint_sha, device=args.device)
    if any(value.is_floating_point() and value.dtype != torch.float32
           for value in segmenter.model.state_dict().values()):
        raise ValueError("Endurance protocol requires FP32 model weights")
    video_sha = sha256_file(video)
    metadata: dict = {}
    warmup_frames = looping_video(video, metadata, args.decode_threads)
    try:
        for _ in range(args.warmup):
            image, _, _ = next(warmup_frames)
            segmenter.predict(image).overlay()
    finally:
        warmup_frames.close()
    if args.device == "cuda":
        torch.cuda.synchronize(segmenter.device)
        torch.cuda.reset_peak_memory_stats(segmenter.device)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    report = {
        "started_utc": utc_now(), "pid": os.getpid(),
        "checkpoint": str(checkpoint), "checkpoint_sha256_before": checkpoint_sha,
        "video": str(video), "video_sha256_before": video_sha,
        "source_sha256_before": initial_sources,
        "config": config, "epoch": segmenter.epoch, "arch": segmenter.arch,
        "parameter_count": sum(parameter.numel() for parameter in segmenter.model.parameters()),
        "batch_size": 1, "dtype": "float32", "input_shape_nchw": [1, 3, *segmenter.image_size],
        "device": args.device, "requested_duration_seconds": args.duration_seconds,
        "window_seconds": args.window_seconds, "warmup_frames_excluded": args.warmup,
        "environment": {"python": sys.version, "platform": platform.platform(),
                        "torch": torch.__version__, "cuda": torch.version.cuda,
                        "av": av_version, "transformers": transformers_version,
                        "cpu_threads": torch.get_num_threads(),
                        "cpu_interop_threads": torch.get_num_interop_threads(),
                        "gpu": torch.cuda.get_device_name() if args.device == "cuda" else None,
                        "cudnn_enabled": torch.backends.cudnn.enabled,
                        "cudnn_deterministic": torch.backends.cudnn.deterministic,
                        "cudnn_benchmark": torch.backends.cudnn.benchmark,
                        "cudnn_tf32": torch.backends.cudnn.allow_tf32,
                        "matmul_tf32": torch.backends.cuda.matmul.allow_tf32},
        "pipeline_latency_scope": "file decode/reopen, display geometry, Segmenter.predict, overlay, CUDA sync",
        "processing_fps_scope": "completed frames / measured wall seconds, including telemetry and disk timing writes",
        "excluded": ["model loading", "warmup", "video hashing", "video encoding", "display", "playback pacing"],
        "notes": ["Video is repeated as fast as processing permits; it is not paced to source FPS.",
                  "Only one decoded frame/prediction/overlay is live; timing rows are stored on disk.",
                  "Thermal/RSS values are sampled; peaks between samples may be missed.",
                  "measurement.error_count covers decode/prediction failures; telemetry availability errors are recorded separately in telemetry.jsonl.",
                  "No ground truth, accuracy claim, automatic thermal throttling conclusion or power change.",
                  "A frame started before the deadline is completed; overshoot is reported."],
    }
    (args.output_dir / "identity.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    report["measurement"] = run_stream(
        segmenter, looping_video(video, metadata, args.decode_threads), args.output_dir,
        args.duration_seconds, args.window_seconds, args.device)
    report["video_metadata"] = metadata
    report["finished_utc"] = utc_now()
    report["checkpoint_sha256_after"] = sha256_file(checkpoint)
    report["video_sha256_after"] = sha256_file(video)
    report["source_sha256_after"] = source_hashes()
    report["identities_unchanged"] = (
        report["checkpoint_sha256_after"] == checkpoint_sha
        and report["video_sha256_after"] == video_sha
        and report["source_sha256_after"] == initial_sources)
    report["status"] = ("completed" if report["identities_unchanged"]
                        and report["measurement"]["status"] == "completed" else "failed")
    (args.output_dir / "endurance.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Evidence: {args.output_dir.resolve() / 'endurance.json'}")
    if report["status"] != "completed":
        raise RuntimeError("Endurance failed; inspect endurance.json errors and identity checks")


if __name__ == "__main__":
    main()
