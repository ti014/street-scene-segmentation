"""Prevent CUDA evaluation from disabling cuDNN through its context defaults."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

from scripts.evaluate_checkpoint import main


class EvaluationCliFlagsTest(unittest.TestCase):
    def test_evaluation_keeps_cudnn_enabled_and_restores_process_flags(self) -> None:
        def evaluate(*args):
            self.assertTrue(torch.backends.cudnn.enabled)
            self.assertTrue(torch.backends.cudnn.deterministic)
            self.assertFalse(torch.backends.cudnn.benchmark)
            return {"samples": 500}

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "evaluation"
            argv = ["evaluate_checkpoint.py", "--checkpoint", str(Path(directory) / "weights.pt"),
                    "--device", "cuda", "--output-dir", str(output)]
            with torch.backends.cudnn.flags(enabled=True, benchmark=True, deterministic=False):
                with patch.object(sys, "argv", argv), \
                        patch("scripts.evaluate_checkpoint.evaluate_checkpoint", side_effect=evaluate), \
                        patch("scripts.evaluate_checkpoint.format_markdown", return_value="Evaluation proof\n"):
                    main()
                self.assertTrue(torch.backends.cudnn.enabled)
                self.assertTrue(torch.backends.cudnn.benchmark)
                self.assertFalse(torch.backends.cudnn.deterministic)
            record = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
            self.assertTrue(record["cudnn_enabled"])
            self.assertTrue(record["cudnn_deterministic"])
            self.assertFalse(record["cudnn_benchmark"])


if __name__ == "__main__":
    unittest.main()
