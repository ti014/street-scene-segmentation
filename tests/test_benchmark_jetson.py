"""Proof that benchmark artifact selection and CPU settings match the CLI request."""

from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from scripts import benchmark_jetson
from src.inference.pipeline import CLASS_NAMES
from src.models import UNet


class BenchmarkJetsonTest(unittest.TestCase):
    def setUp(self) -> None:
        previous_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, previous_threads)
        torch.set_num_threads(2)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name)
        self.checkpoint = self.folder / "experiment.pt"
        self.image = self.folder / "street.png"
        self.output = self.folder / "benchmark"
        Image.new("RGB", (67, 35), (10, 20, 30)).save(self.image)
        self.model = UNet(num_classes=4, base_channels=2)
        with torch.no_grad():
            self.model.head.weight.zero_()
            self.model.head.bias.copy_(torch.tensor([0., 0., 2., 0.]))
        torch.save({
            "epoch": 42,
            "config": {
                "classes": CLASS_NAMES, "num_classes": 4, "ignore_index": 255,
                "image_size": [16, 32], "base_channels": 2, "loss": "ce_dice",
            },
            "model_state_dict": self.model.state_dict(),
        }, self.checkpoint)

    def arguments(self) -> list[str]:
        return [
            "--checkpoint", str(self.checkpoint), "--image", str(self.image),
            "--output-dir", str(self.output), "--devices", "cpu",
            "--cpu-threads", "2", "--warmup", "1", "--runs", "2",
        ]

    def test_explicit_checkpoint_benchmarks_real_weights_without_demo_selection(self) -> None:
        with patch.object(benchmark_jetson, "load_demo_spec", side_effect=AssertionError("demo selected")):
            with redirect_stdout(io.StringIO()):
                benchmark_jetson.main(self.arguments())
        report = json.loads((self.output / "benchmark.json").read_text(encoding="utf-8"))
        self.assertEqual(report["checkpoint_sha256"], hashlib.sha256(self.checkpoint.read_bytes()).hexdigest())
        self.assertEqual(report["checkpoint"], str(self.checkpoint.resolve()))
        self.assertEqual(report["checkpoint_selection"], "explicit_path")
        self.assertEqual(report["epoch"], 42)
        self.assertEqual(report["arch"], "unet")
        self.assertEqual(report["parameter_count"], sum(p.numel() for p in self.model.parameters()))
        self.assertEqual(report["cpu_threads"], 2)
        self.assertEqual(report["batch_size"], 1)
        self.assertEqual(report["dtype"], "float32")
        entry = report["devices"]["cpu"]
        self.assertEqual(len(entry["seconds"]), 2)
        self.assertGreater(entry["inference_fps"], 0)
        self.assertGreater(entry["median_ms"], 0)
        self.assertGreaterEqual(entry["p95_ms"], entry["median_ms"])
        self.assertIsNone(entry["peak_allocated_mib"])
        mask = np.array(Image.open(self.output / "cpu-mask.png"))
        self.assertEqual(mask.shape, (35, 67))
        self.assertEqual(set(np.unique(mask)), {2})

    def test_omitted_checkpoint_retains_manifest_identity_checks(self) -> None:
        spec = {
            "checkpoint": self.checkpoint,
            "sha256": hashlib.sha256(self.checkpoint.read_bytes()).hexdigest(),
            "epoch": 99, "loss": "ce_dice", "image_size": [16, 32],
        }
        argv = self.arguments()[2:]
        with patch.object(benchmark_jetson, "load_demo_spec", return_value=spec) as load:
            with self.assertRaisesRegex(ValueError, "epoch/loss/image_size"):
                benchmark_jetson.main(argv)
        load.assert_called_once_with()

    def test_nonpositive_cpu_threads_rejected_before_output_creation(self) -> None:
        argv = self.arguments()
        argv[argv.index("--cpu-threads") + 1] = "0"
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as raised:
            benchmark_jetson.main(argv)
        self.assertEqual(raised.exception.code, 2)
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
