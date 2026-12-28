"""Check benchmark reports at the minimum accepted timing sample count."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from torch import nn

from scripts import benchmark_model_fps as benchmark


class BenchmarkModelFPSTest(unittest.TestCase):
    def test_single_sample_reports_null_stdev_and_multiple_samples_report_zero(self):
        for runs in (1, 2):
            with self.subTest(runs=runs), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                checkpoint, output = root / "model.pt", root / "report.json"
                checkpoint.write_bytes(b"test checkpoint")
                segmenter = SimpleNamespace(model=nn.Identity(), image_size=(16, 16),
                                            arch="unet", backend="pytorch", epoch=1)
                argv = ["benchmark", "--checkpoints", str(checkpoint), "--output", str(output),
                        "--device", "cpu", "--warmup", "1", "--runs", str(runs), "--rounds", "1"]
                with patch("sys.argv", argv), patch.object(benchmark, "Segmenter", return_value=segmenter), \
                        patch.object(benchmark, "_time_forward", side_effect=lambda m, x, n, d: [0.01] * n):
                    benchmark.main()
                report = json.loads(output.read_text(encoding="utf-8"))
                self.assertEqual(report["timed_passes"], runs)
                self.assertEqual(report["models"][0]["stdev_ms"], None if runs == 1 else 0.0)
                self.assertEqual(report["models"][0]["fps_from_mean"], 100.0)
