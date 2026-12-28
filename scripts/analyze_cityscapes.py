"""Audit saved preprocessing, split distributions and pedestrian instance loss.

Reads source and processed pairs one at a time per worker. Produces descriptive
statistics; it does not change labels, splits, resolution or training config.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from PIL import Image

from src.data import ProcessedCityscapesDataset, map_label_ids
from src.data.transforms import Resize

CLASSES = (0, 1, 2, 3, 255)
OFFICIAL_IGNORE_GROUPED_HERE = (4, 5, 6, 9, 10, 14, 15, 16, 18, 29, 30)


def pedestrian_instances(instance_ids: np.ndarray) -> list[list[int]]:
    """Return [ID, original pixels, 256x512 pixels, 512x1024 pixels].

    IDs >= 1000 encode class*1000 + instance. Raw 24/25 represent groups;
    these are excluded from individual-instance counts, not from pixel stats.
    """
    original = np.bincount(instance_ids.ravel())
    resized_counts = []
    for width, height in ((512, 256), (1024, 512)):
        resized = np.array(Image.fromarray(instance_ids.astype(np.int32)).resize(
            (width, height), Image.Resampling.NEAREST))
        resized_counts.append(np.bincount(resized.ravel(), minlength=len(original)))
    ids = np.flatnonzero(original)
    ids = ids[(ids // 1000 == 24) | (ids // 1000 == 25)]
    return [[int(value), int(original[value]), int(resized_counts[0][value]),
             int(resized_counts[1][value])] for value in ids]


def duplicate_groups(rows: list[dict], key: str) -> dict:
    groups = defaultdict(list)
    for row in rows:
        groups[row[key]].append(f"{row['split']}/{row['name']}")
    duplicates = [items for items in groups.values() if len(items) > 1]
    cross_split = [items for items in duplicates if len({name.split('/')[0] for name in items}) > 1]
    return {"duplicate_groups": duplicates, "cross_split_groups": cross_split}


def summarize(rows: list[dict]) -> dict:
    def group_stats(group):
        raw = np.array([row["raw_class_pixels"] for row in group]).sum(0)
        processed = np.array([row["processed_class_pixels"] for row in group]).sum(0)
        instances = [instance for row in group for instance in row["pedestrian_instances"]]
        instance_stats = {"total": len(instances)}
        for column, label in ((2, "256x512"), (3, "512x1024")):
            sizes = np.array([instance[column] for instance in instances])
            instance_stats[label] = {"lost": int((sizes == 0).sum()),
                                     "remaining_1_to_4_pixels": int(((sizes >= 1) & (sizes <= 4)).sum()),
                                     "remaining_5_to_16_pixels": int(((sizes >= 5) & (sizes <= 16)).sum())}
        counts = np.array([row["processed_class_pixels"] for row in group])
        return {"images": len(group), "raw_class_pixels": raw.tolist(),
                "processed_class_pixels": processed.tolist(),
                "class_presence_images": (counts > 0).sum(0).tolist(),
                "class_fraction_quantiles": np.quantile(counts / counts.sum(1, keepdims=True),
                                                       [0, .05, .5, .95, 1], axis=0).tolist(),
                "official_ignore_grouped_pixels": sum(row["official_ignore_grouped_pixels"] for row in group),
                "pedestrian_group_pixels_raw": sum(row["pedestrian_group_pixels_raw"] for row in group),
                "pedestrian_instances": instance_stats,
                "instance_semantic_mismatch_pixels": sum(row["instance_semantic_mismatch_pixels"] for row in group)}
    split_groups = defaultdict(list)
    city_groups = defaultdict(list)
    for row in rows:
        split_groups[row["split"]].append(row)
        city_groups[f"{row['split']}/{row['city']}"].append(row)
    return {"class_order": ["road", "vehicle", "pedestrian", "background", "ignore"],
            "splits": {key: group_stats(group) for key, group in split_groups.items()},
            "cities": {key: group_stats(group) for key, group in city_groups.items()},
            "source_file_duplicates": duplicate_groups(rows, "source_image_sha256"),
            "decoded_rgb_duplicates": duplicate_groups(rows, "decoded_rgb_sha256"),
            "processed_file_duplicates": duplicate_groups(rows, "processed_image_sha256")}


def audit(source: Path, processed: Path, output: Path, workers: int = 4) -> dict:
    if workers <= 0:
        raise ValueError("workers must be positive")
    output.mkdir(parents=True, exist_ok=False)
    datasets = {split: ProcessedCityscapesDataset(processed, split) for split in ("train", "val", "test")}
    items = [(split, index) for split, data in datasets.items() for index in range(len(data))]
    resize = Resize()

    def analyze(item):
        split, index = item
        data = datasets[split]
        entry = data.entries[index]
        payloads = [(source / entry[kind]).read_bytes() for kind in ("source_image", "source_mask")]
        for payload, kind in zip(payloads, ("source_image", "source_mask")):
            if hashlib.sha256(payload).hexdigest() != entry[f"{kind}_sha256"]:
                raise ValueError(f"Source changed since preprocessing: {entry[kind]}")
        with Image.open(io.BytesIO(payloads[0])) as file:
            if file.mode != "RGB" or file.size != (2048, 1024):
                raise ValueError(f"Unexpected source image mode/shape: {entry['source_image']}")
            rgb = np.array(file)
        with Image.open(io.BytesIO(payloads[1])) as file:
            if file.mode != "L" or file.size != (2048, 1024):
                raise ValueError(f"Unexpected source mask mode/shape: {entry['source_mask']}")
            raw = np.array(file)
        mapped = map_label_ids(raw)
        image, mask = data.read_pair(index)
        expected_image, expected_mask = resize(rgb, mapped)
        if not np.array_equal(image, expected_image) or not np.array_equal(mask, expected_mask):
            raise ValueError(f"Processed pixels differ from raw pipeline: {entry['image']}")
        instance_path = source / entry['source_mask'].replace('_labelIds.png', '_instanceIds.png')
        with Image.open(instance_path) as file:
            instance_ids = np.array(file, dtype=np.int32)
        if instance_ids.shape != raw.shape or instance_ids.min() < 0 or instance_ids.max() > 33999:
            raise ValueError(f"Invalid instance mask: {instance_path}")
        semantic_ids = np.where(instance_ids >= 1000, instance_ids // 1000, instance_ids)
        original_counts = np.bincount(mapped.ravel(), minlength=256)
        resized_counts = np.bincount(mask.ravel(), minlength=256)
        raw_resized = np.array(Image.fromarray(raw).resize((512, 256), Image.Resampling.NEAREST))
        return {"split": split, "city": data.pairs[index][0].parent.name,
                "name": data.pairs[index][0].stem, "index": index,
                "source_image_sha256": entry['source_image_sha256'],
                "decoded_rgb_sha256": hashlib.sha256(rgb.tobytes()).hexdigest(),
                "processed_image_sha256": entry['image_sha256'],
                "instance_mask_sha256": hashlib.sha256(instance_path.read_bytes()).hexdigest(),
                "raw_class_pixels": original_counts[list(CLASSES)].tolist(),
                "processed_class_pixels": resized_counts[list(CLASSES)].tolist(),
                "official_ignore_grouped_pixels": int(np.isin(raw_resized, OFFICIAL_IGNORE_GROUPED_HERE).sum()),
                "pedestrian_group_pixels_raw": int(np.isin(instance_ids, (24, 25)).sum()),
                "instance_semantic_mismatch_pixels": int((semantic_ids != raw).sum()),
                "pedestrian_instances": pedestrian_instances(instance_ids)}

    rows = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for row in executor.map(analyze, items):
            rows.append(row)
            if len(rows) % 250 == 0:
                print(f"audited {len(rows)}/{len(items)}", flush=True)
    summary = summarize(rows)
    summary['manifest_sha256'] = hashlib.sha256((processed / 'manifest.json').read_bytes()).hexdigest()
    summary['all_pairs_exact_raw_vs_processed'] = len(rows)
    (output / 'per_image.json').write_text(json.dumps(rows, indent=2), encoding='utf-8')
    (output / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary['splits'], indent=2), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('data/cityscapes'))
    parser.add_argument('--processed', type=Path, default=Path('data/processed/cityscapes-256x512'))
    parser.add_argument('--output-dir', type=Path, default=Path('outputs/data-audit-20260929'))
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    audit(args.source, args.processed, args.output_dir, args.workers)


if __name__ == '__main__':
    main()
