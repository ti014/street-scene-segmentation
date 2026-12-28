"""CPU-only proof of streaming deadlines, exact latency and read-only telemetry."""

import argparse
from contextlib import closing, redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch

from scripts.benchmark_jetson_endurance import (
    FrameStore, main, parse_proc_memory, positive_seconds, read_telemetry, run_stream,
)
from src.inference.pipeline import CLASS_NAMES
from src.models import UNet


class FakeClock:
    def __init__(self) -> None:
        self.seconds = 0.0

    def __call__(self) -> float:
        return self.seconds


class FakePrediction:
    elapsed_seconds = 0.2

    def __init__(self, clock: FakeClock) -> None:
        self.clock = clock

    def overlay(self) -> None:
        self.clock.seconds += 0.1


class FakeSegmenter:
    def __init__(self, clock: FakeClock) -> None:
        self.clock = clock

    def predict(self, image: Image.Image) -> FakePrediction:
        self.clock.seconds += 0.2
        return FakePrediction(self.clock)


class EnduranceTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name)

    def test_deadline_finishes_current_frame_windows_and_exact_fps(self) -> None:
        clock = FakeClock()
        closed = []

        def frames():
            try:
                while True:
                    clock.seconds += 0.1
                    yield Image.new("RGB", (4, 2)), 0, 1
            finally:
                closed.append(True)

        report = run_stream(FakeSegmenter(clock), frames(), self.folder, 1.0, 0.7,
                            "cpu", clock, lambda: {"thermal_celsius": {"cpu": 40.0},
                                                   "rss_mib": 12.0, "errors": []})
        self.assertEqual(report["status"], "completed")
        self.assertEqual(report["frame_count"], 3)
        self.assertAlmostEqual(report["elapsed_seconds"], 1.2)
        self.assertAlmostEqual(report["processing_fps"], 2.5)
        self.assertAlmostEqual(report["prediction_fps"], 5.0)
        self.assertAlmostEqual(report["pipeline_latency_p95_ms"], 400)
        self.assertAlmostEqual(report["deadline_overshoot_seconds"], 0.2)
        windows = [json.loads(line) for line in (self.folder / "windows.jsonl").read_text().splitlines()]
        self.assertEqual([entry["frame_count"] for entry in windows], [2, 1])
        self.assertEqual(closed, [True])
        with closing(sqlite3.connect(self.folder / "frames.sqlite3")) as connection:
            self.assertEqual(connection.execute("SELECT COUNT(*) FROM frames").fetchone()[0], 3)

    def test_disk_percentile_matches_numpy_linear_interpolation(self) -> None:
        store = FrameStore(self.folder / "percentile.sqlite3")
        self.addCleanup(store.close)
        values = [0.001, 0.3, 0.01, 0.1, 0.2]
        for index, value in enumerate(values):
            store.append(index, index % 2, 0.0, value, value / 2, 0, index)
        self.assertAlmostEqual(store.metrics()["pipeline_latency_p95_ms"],
                               np.percentile(values, 95) * 1000)
        self.assertAlmostEqual(store.metrics(1)["pipeline_latency_p95_ms"],
                               np.percentile([values[1], values[3]], 95) * 1000)

    def test_prediction_failure_retains_partial_evidence_and_stops(self) -> None:
        clock = FakeClock()

        def broken_frames():
            clock.seconds += 0.1
            yield Image.new("RGB", (4, 2)), 0, 1
            clock.seconds += 0.1
            raise ValueError("corrupt decoder frame")

        report = run_stream(FakeSegmenter(clock), broken_frames(), self.folder, 2.0, 1.0,
                            "cpu", clock, lambda: {"thermal_celsius": {}, "errors": []})
        self.assertEqual(report["status"], "failed")
        self.assertEqual(report["frame_count"], 1)
        self.assertEqual(report["error_count"], 1)
        self.assertEqual(report["errors"][0]["message"], "corrupt decoder frame")

    def test_thermal_and_proc_memory_units_missing_and_invalid_zone(self) -> None:
        thermal = self.folder / "thermal"
        zone = thermal / "thermal_zone0"
        zone.mkdir(parents=True)
        (zone / "type").write_text("CPU-therm\n")
        (zone / "temp").write_text("42500\n")
        invalid = thermal / "thermal_zone1"
        invalid.mkdir()
        (invalid / "type").write_text("bad\n")
        (invalid / "temp").write_text("nan\n")
        status = self.folder / "status"
        status.write_text("Name: python\nVmRSS: 2048 kB\nVmHWM: 3072 kB\n")
        result = read_telemetry("cpu", thermal, status)
        self.assertEqual(result["thermal_celsius"], {"thermal_zone0:CPU-therm": 42.5})
        self.assertEqual(result["rss_mib"], 2.0)
        self.assertEqual(result["peak_rss_mib"], 3.0)
        self.assertIsNone(result["peak_cuda_allocated_mib"])
        self.assertIn("non-finite", result["errors"][0])
        self.assertEqual(parse_proc_memory(""), {"rss_mib": None, "peak_rss_mib": None})

    def test_output_refusal_precedes_loading_and_does_not_overwrite(self) -> None:
        sentinel = self.folder / "keep.txt"
        sentinel.write_text("keep me")
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
            main(["--checkpoint", "missing.pt", "--video", "missing.mp4",
                  "--output-dir", str(self.folder), "--duration-seconds", "1"])
        self.assertEqual(error.exception.code, 2)
        self.assertEqual(sentinel.read_text(), "keep me")

    def test_actual_tiny_video_cpu_cli_loops_and_records_verified_identity(self) -> None:
        import av

        previous_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, previous_threads)
        checkpoint = self.folder / "model.pt"
        config = {"arch": "unet", "num_classes": 4, "classes": CLASS_NAMES,
                  "ignore_index": 255, "image_size": [16, 32], "base_channels": 2,
                  "loss": "ce_dice"}
        torch.save({"epoch": 1, "config": config,
                    "model_state_dict": UNet(num_classes=4, base_channels=2).state_dict()},
                   checkpoint)
        video = self.folder / "tiny.mp4"
        with av.open(str(video), mode="w") as output:
            stream = output.add_stream("mpeg4", rate=10)
            stream.width, stream.height, stream.pix_fmt = 32, 16, "yuv420p"
            for number in range(2):
                image = np.full((16, 32, 3), number * 100, dtype=np.uint8)
                frame = av.VideoFrame.from_ndarray(image, format="rgb24")
                for packet in stream.encode(frame):
                    output.mux(packet)
            for packet in stream.encode():
                output.mux(packet)
        destination = self.folder / "evidence"
        with redirect_stdout(io.StringIO()):
            main(["--checkpoint", str(checkpoint), "--video", str(video),
                  "--output-dir", str(destination), "--duration-seconds", "0.15",
                  "--window-seconds", "0.05", "--device", "cpu", "--cpu-threads", "1"])
        report = json.loads((destination / "endurance.json").read_text(encoding="utf-8"))
        self.assertEqual(report["status"], "completed")
        self.assertTrue(report["identities_unchanged"])
        self.assertEqual(report["video_metadata"]["display_size_wh"], [32, 16])
        self.assertEqual(report["input_shape_nchw"], [1, 3, 16, 32])
        self.assertEqual(report["dtype"], "float32")
        for name in ("enabled", "deterministic", "benchmark"):
            self.assertEqual(report["environment"][f"cudnn_{name}"],
                             getattr(torch.backends.cudnn, name))
        self.assertEqual(report["video_metadata"]["frames_per_completed_loop"], 2)
        self.assertGreater(report["measurement"]["frame_count"], 2)

    def test_reject_nonfinite_and_nonpositive_durations(self) -> None:
        for value in ("0", "-1", "nan", "inf", "-inf"):
            with self.subTest(value=value), self.assertRaises(argparse.ArgumentTypeError):
                positive_seconds(value)
        self.assertEqual(positive_seconds("0.1"), 0.1)


if __name__ == "__main__":
    unittest.main()
