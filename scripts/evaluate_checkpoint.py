"""Evaluate a checkpoint on the processed validation split: per-class IoU and mIoU."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.checkpoint import evaluate_checkpoint, format_markdown
from src.inference.pipeline import DEFAULT_MANIFEST, load_demo_spec


def main() -> None:
    """Write metrics.json and metrics.md to a new directory and print the table."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=None,
                        help="Defaults to the reviewed demo checkpoint in configs/demo.json")
    parser.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "data/processed/cityscapes-256x512")
    parser.add_argument("--split", choices=("val", "train"), default="val")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-samples", type=int, default=None,
                        help="Deterministic prefix for a smoke run; full split when omitted")
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("output-dir already exists; choose a new directory")
    checkpoint = args.checkpoint or load_demo_spec(DEFAULT_MANIFEST)["checkpoint"]
    with torch.backends.cudnn.flags(enabled=True, deterministic=True, benchmark=False,
                                    allow_tf32=torch.backends.cudnn.allow_tf32):
        report = {"cudnn_enabled": True, "cudnn_deterministic": True, "cudnn_benchmark": False,
                  **evaluate_checkpoint(checkpoint, args.data_root, args.split, args.device,
                                        args.batch_size, args.num_workers, args.max_samples)}
    table = format_markdown(report)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                                  encoding="utf-8")
    (args.output_dir / "metrics.md").write_text(table, encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print(table)
    print(f"Saved evaluation: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
