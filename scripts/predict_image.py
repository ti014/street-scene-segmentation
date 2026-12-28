"""Predict one image on CPU or CUDA using the reviewed demo model manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.inference.pipeline import (
    DEFAULT_MANIFEST, decode_image, load_demo_segmenter, load_demo_spec, png_bytes,
)


def main() -> None:
    """Write class IDs, colour mask, overlay and provenance to a new directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("output-dir already exists; choose a new directory")
    image = decode_image(args.image.read_bytes())
    spec = load_demo_spec(args.manifest)
    model = load_demo_segmenter(spec, device=args.device)
    prediction = model.predict(image)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    for filename, array in [("mask.png", prediction.mask), ("mask-model.png", prediction.model_mask),
                            ("mask-color.png", prediction.color_mask()), ("overlay.png", prediction.overlay())]:
        (args.output_dir / filename).write_bytes(png_bytes(array))
    report = {"checkpoint": str(spec["checkpoint"]), "checkpoint_sha256": model.sha256,
              "epoch": model.epoch, "device": str(model.device), "image": str(args.image.resolve()),
              "elapsed_seconds": prediction.elapsed_seconds, "inference_fps": prediction.fps,
              "original_size_wh": list(image.size), "model_size_hw": list(model.image_size),
              "classes": ["road", "vehicle", "pedestrian", "background"],
              "metrics": None, "note": "No ground truth; no image-level accuracy claimed."}
    (args.output_dir / "prediction.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved prediction: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
