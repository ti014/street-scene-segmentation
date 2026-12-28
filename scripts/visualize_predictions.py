"""Render image, ground truth, prediction, overlays and error map for validation images."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.visualization import visualize_checkpoint
from src.inference.pipeline import DEFAULT_MANIFEST, load_demo_spec

def main() -> None:
    """Write one folder per image plus summary.json to a new output directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=None,
                        help="Defaults to the reviewed demo checkpoint in configs/demo.json")
    parser.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "data/processed/cityscapes-256x512")
    parser.add_argument("--split", choices=("val", "train"), default="val")
    parser.add_argument("--output-dir", type=Path, required=True)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--names", nargs="+", default=None,
                           help="Processed image stems, e.g. munster_000104_000019")
    selection.add_argument("--count", type=int, default=10, help="Evenly spaced images over the split")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--alpha", type=float, default=0.45, help="Mask opacity in overlays")
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("output-dir already exists; choose a new directory")
    if args.checkpoint is None:
        spec = load_demo_spec(DEFAULT_MANIFEST)
        checkpoint, expected = spec["checkpoint"], spec["sha256"]
    else:
        checkpoint, expected = args.checkpoint, None
    summary = visualize_checkpoint(checkpoint, args.data_root, args.output_dir, split=args.split,
                                   names=args.names, count=args.count, expected_sha256=expected,
                                   device=args.device, alpha=args.alpha)
    sys.stdout.reconfigure(encoding="utf-8")
    for sample in summary["samples"]:
        scores = [("pixel accuracy", sample["pixel_accuracy"]), *sample["iou"].items()]
        print(sample["name"] + ": " + ", ".join(
            f"{name} {'n/a' if value is None else f'{value * 100:.2f}%'}" for name, value in scores))
    print(f"Saved visualizations: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
