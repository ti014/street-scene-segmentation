"""Materialize deterministic resize + four-class masks as a verified PNG dataset.

Random augmentation stays in the training Dataset. A new directory is published
only after every saved pair has been decoded and verified. Existing data is never
overwritten. Failed builds keep a separate .building-* directory for inspection.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import PIL
from PIL import Image

from src.data.dataset import IMAGE_SUFFIX, MASK_SUFFIX, CityscapesDataset
from src.data.label_mapping import map_label_ids
from src.data.processed import ProcessedCityscapesDataset, processing_contract
from src.data.transforms import Resize

SPLITS = ("train", "val", "test")


def verify_processed(root: Path, image_size: tuple[int, int]) -> dict:
    """Read every output, check hashes/shape/labels, and count pixels by split."""
    report = {}
    for split in SPLITS:
        dataset = ProcessedCityscapesDataset(root, split, image_size)
        counts = np.zeros(256, dtype=np.int64)
        ignored = 0
        for index in range(len(dataset)):
            _, mask = dataset.read_pair(index)
            counts += np.bincount(mask.ravel(), minlength=256)
            ignored += int(np.all(mask == 255))
        report[split] = {"pairs": len(dataset), "fully_ignored_masks": ignored,
                         "pixel_counts": {str(label): int(counts[label]) for label in (0, 1, 2, 3, 255)}}
        print(f"verified {split}: {len(dataset)} pairs, fully ignored={ignored}", flush=True)
    return report


def preprocess(source: Path, output: Path, image_size: tuple[int, int] = (256, 512),
               workers: int = 4) -> dict:
    """Process with bounded worker memory, then publish a complete directory."""
    contract = processing_contract(image_size)
    if type(workers) is not int or workers <= 0:
        raise ValueError("workers must be a positive integer")
    source, output = source.resolve(), output.resolve()
    if source == output or source in output.parents or output in source.parents:
        raise ValueError("Source and processed output must be separate directory trees")
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}; use --verify-only or choose a new directory")
    pairs = {}
    for split in SPLITS:
        dataset = CityscapesDataset(source, split)
        masks = set((source / "gtFine" / split).glob(f"*/*{MASK_SUFFIX}"))
        if masks != {mask for _, mask in dataset.pairs}:
            raise ValueError(f"Orphan masks in source split {split}")
        pairs[split] = dataset.pairs
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.building-", dir=output.parent))
    print(f"building at {staging}", flush=True)
    resize = Resize(image_size)

    def convert(item: tuple[str, Path, Path]) -> dict:
        split, image_path, mask_path = item
        image_bytes, mask_bytes = image_path.read_bytes(), mask_path.read_bytes()
        with Image.open(io.BytesIO(image_bytes)) as image_file:
            image = np.array(image_file.convert("RGB"), dtype=np.uint8)
        with Image.open(io.BytesIO(mask_bytes)) as mask_file:
            raw = np.array(mask_file, dtype=np.int16)
        if image.shape[:2] != raw.shape:
            raise ValueError(f"Source image/mask size mismatch: {image_path}")
        image, mask = resize(image, map_label_ids(raw))
        name = image_path.name[:-len(IMAGE_SUFFIX)] + ".png"
        row = {"source_image": image_path.relative_to(source).as_posix(),
               "source_mask": mask_path.relative_to(source).as_posix(),
               "source_image_sha256": hashlib.sha256(image_bytes).hexdigest(),
               "source_mask_sha256": hashlib.sha256(mask_bytes).hexdigest()}
        for kind, folder, array in (("image", "images", image), ("mask", "masks", mask)):
            relative = Path(folder) / split / image_path.parent.name / name
            destination = staging / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(array).save(destination, compress_level=1)
            row[kind] = relative.as_posix()
            row[f"{kind}_sha256"] = hashlib.sha256(destination.read_bytes()).hexdigest()
        return row

    manifest = {"contract": contract, "pillow_version": PIL.__version__, "splits": {}}
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for split in SPLITS:
            items = ((split, image, mask) for image, mask in pairs[split])
            rows = []
            for row in executor.map(convert, items):
                rows.append(row)
                if len(rows) % 250 == 0 or len(rows) == len(pairs[split]):
                    print(f"saved {split}: {len(rows)}/{len(pairs[split])}", flush=True)
            manifest["splits"][split] = rows
    (staging / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    report = verify_processed(staging, image_size)
    (staging / "validation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    # rename (not replace) prevents overwriting an output created during this run.
    staging.rename(output)
    print(f"ready: {output}", flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data/cityscapes"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/cityscapes-256x512"))
    parser.add_argument("--image-size", type=int, nargs=2, metavar=("HEIGHT", "WIDTH"), default=(256, 512))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.verify_only:
        verify_processed(args.output_dir, tuple(args.image_size))
    else:
        preprocess(args.source, args.output_dir, tuple(args.image_size), args.workers)


if __name__ == "__main__":
    main()
