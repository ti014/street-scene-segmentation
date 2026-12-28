"""Check Cityscapes image-mask pairs and render sample visualisations.

Scans every pair of the requested splits with ``src.data.inspection``,
summarises hard errors, ignore-heavy masks and the four-class distribution,
then saves image | mask | overlay figures at the model resolution for random
samples and for the most ignore-heavy masks. Outputs go to ``outputs/`` which
is not committed.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import CityscapesDataset, build_eval_transform  # noqa: E402
from src.data.inspection import (  # noqa: E402
    CLASS_COLORS,
    CLASS_NAMES,
    PairReport,
    colorize_mask,
    inspect_pair,
    overlay_mask,
)

CLASS_ORDER = (0, 1, 2, 3, 255)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/cityscapes"))
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/data_check"))
    parser.add_argument("--num-samples", type=int, default=12, help="Random samples to render (default: 12)")
    parser.add_argument("--num-worst", type=int, default=4, help="Most ignore-heavy masks to render per split")
    parser.add_argument(
        "--ignore-warning",
        type=float,
        default=0.5,
        help="Flag masks whose ignore ratio exceeds this fraction (default: 0.5)",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def summarise_split(split: str, reports: list[PairReport], ignore_warning: float) -> dict:
    valid = [r for r in reports if not r.errors]
    pixels = {c: sum(r.class_pixels.get(c, 0) for r in valid) for c in CLASS_ORDER}
    total = sum(pixels.values()) or 1
    ignore_ratios = np.array([r.ignore_ratio for r in valid]) if valid else np.zeros(1)
    sizes = sorted({r.image_size for r in valid})
    return {
        "split": split,
        "pairs": len(reports),
        "pairs_with_errors": len(reports) - len(valid),
        "errors": [{"image": str(r.image_path), "errors": r.errors} for r in reports if r.errors],
        "image_sizes": [list(s) for s in sizes],
        "class_pixel_percent": {CLASS_NAMES[c]: round(100 * pixels[c] / total, 3) for c in CLASS_ORDER},
        "class_image_percent": {
            CLASS_NAMES[c]: round(100 * sum(1 for r in valid if r.class_pixels.get(c)) / max(len(valid), 1), 2)
            for c in CLASS_ORDER
        },
        "ignore_ratio": {
            "mean": round(float(ignore_ratios.mean()), 4),
            "median": round(float(np.median(ignore_ratios)), 4),
            "max": round(float(ignore_ratios.max()), 4),
        },
        "ignore_heavy_masks": sum(1 for r in valid if r.ignore_ratio > ignore_warning),
        "fully_ignored_masks": sum(1 for r in valid if r.ignore_ratio == 1.0),
    }


def save_figure(dataset: CityscapesDataset, indices: list[int], title: str, path: Path) -> None:
    if not indices:
        return
    fig, axes = plt.subplots(len(indices), 3, figsize=(15, 2.7 * len(indices)), squeeze=False)
    for row, index in enumerate(indices):
        image, mask = dataset[index]
        image_np = (image.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
        mask_np = mask.numpy().astype(np.uint8)
        ignore = 100 * float((mask_np == 255).mean())
        name = dataset.pairs[index][0].name.removesuffix("_leftImg8bit.png")
        panels = (image_np, colorize_mask(mask_np), overlay_mask(image_np, mask_np))
        for col, (panel, label) in enumerate(zip(panels, ("image", "mask", "overlay"))):
            axes[row, col].imshow(panel)
            axes[row, col].set_axis_off()
            axes[row, col].set_title(f"{name} ({label})" if col == 0 else f"{label} | ignore {ignore:.1f}%", fontsize=8)
    legend = [Patch(color=np.array(CLASS_COLORS[c]) / 255, label=CLASS_NAMES[c]) for c in CLASS_ORDER]
    fig.legend(handles=legend, loc="lower center", ncol=len(legend), fontsize=9)
    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0.03, 1, 0.98))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def save_distribution(summaries: list[dict], path: Path) -> None:
    labelled = [s for s in summaries
                if s["fully_ignored_masks"] < s["pairs"] - s["pairs_with_errors"]]
    fig, ax = plt.subplots(figsize=(8, 4))
    width = 0.8 / max(len(labelled), 1)
    for offset, summary in enumerate(labelled):
        values = [summary["class_pixel_percent"][CLASS_NAMES[c]] for c in CLASS_ORDER]
        xs = np.arange(len(CLASS_ORDER)) + offset * width
        bars = ax.bar(xs, values, width, label=summary["split"])
        ax.bar_label(bars, fmt="%.1f", fontsize=7)
    ax.set_xticks(np.arange(len(CLASS_ORDER)) + width * (len(labelled) - 1) / 2)
    ax.set_xticklabels([CLASS_NAMES[c] for c in CLASS_ORDER])
    ax.set_ylabel("% pixels")
    ax.set_title("Mapped class distribution")
    if labelled:
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)
    transform = build_eval_transform()
    summaries = []
    labelled_samples: list[tuple[str, int]] = []

    for split in args.splits:
        dataset = CityscapesDataset(args.root, split, transform=transform)
        reports = [inspect_pair(image, mask) for image, mask in dataset.pairs]
        summary = summarise_split(split, reports, args.ignore_warning)
        summaries.append(summary)
        print(
            f"[{split}] pairs={summary['pairs']} errors={summary['pairs_with_errors']} "
            f"ignore>{args.ignore_warning:.0%}={summary['ignore_heavy_masks']} "
            f"fully_ignored={summary['fully_ignored_masks']} pixels%={summary['class_pixel_percent']}"
        )

        clean = [i for i, r in enumerate(reports) if not r.errors]
        if not clean:
            continue
        if summary["fully_ignored_masks"] == len(clean):
            save_figure(dataset, clean[:2], f"{split}: masks carry no labels", args.output_dir / f"{split}_unlabelled.png")
            continue
        labelled_samples.extend((split, i) for i in clean)
        worst = sorted(clean, key=lambda i: reports[i].ignore_ratio, reverse=True)[: args.num_worst]
        save_figure(dataset, worst, f"{split}: most ignore-heavy masks", args.output_dir / f"{split}_ignore_heavy.png")

    samples = sorted(rng.sample(labelled_samples, min(args.num_samples, len(labelled_samples))))
    datasets = {split: CityscapesDataset(args.root, split, transform=transform) for split, _ in samples}
    for number, start in enumerate(range(0, len(samples), 4), start=1):
        chunk = samples[start : start + 4]
        by_split: dict[str, list[int]] = {}
        for split, index in chunk:
            by_split.setdefault(split, []).append(index)
        for split, indices in by_split.items():
            save_figure(
                datasets[split],
                indices,
                f"Random samples ({split}, seed {args.seed})",
                args.output_dir / f"samples_{number:02d}_{split}.png",
            )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_distribution(summaries, args.output_dir / "class_distribution.png")
    report = {"ignore_warning": args.ignore_warning, "seed": args.seed, "samples": samples, "splits": summaries}
    (args.output_dir / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[done] {len(samples)} random samples and summary written to {args.output_dir}")


if __name__ == "__main__":
    main()
