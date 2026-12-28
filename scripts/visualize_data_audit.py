"""Render reproducible class-distribution plots and paired data audit previews."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
import numpy as np
from PIL import Image

from src.data import ProcessedCityscapesDataset

AUTHOR = 'Street Scene Segmentation'
COLORS = np.zeros((256, 3), dtype=np.uint8)
COLORS[0], COLORS[1], COLORS[2], COLORS[3] = (150, 70, 170), (35, 95, 230), (230, 45, 55), (125, 145, 135)
NAMES = ['road', 'vehicle', 'pedestrian', 'background', 'ignore']
LABELS = [0, 1, 2, 3, 255]


def render(source: Path, processed: Path, output: Path) -> None:
    rows = json.loads((output / 'per_image.json').read_text(encoding='utf-8'))
    summary = json.loads((output / 'summary.json').read_text(encoding='utf-8'))
    figures = output / 'figures'
    figures.mkdir(exist_ok=True)
    figure, axis = plt.subplots(figsize=(10, 5))
    x = np.arange(5)
    for offset, split, color in ((-.19, 'train', '#2859a6'), (.19, 'val', '#ed9a34')):
        counts = np.array(summary['splits'][split]['processed_class_pixels'])
        percentages = counts / counts.sum() * 100
        bars = axis.bar(x + offset, percentages, .36, label=split, color=color)
        axis.bar_label(bars, labels=[f'{v:.2f}%' for v in percentages], fontsize=9)
    axis.set(xticks=x, xticklabels=NAMES, ylabel='Share of ALL pixels (%)', ylim=(0, 60))
    axis.legend()
    figure.suptitle('Pixel distribution after resize (256 x 512)\n' + AUTHOR)
    figure.tight_layout()
    figure.savefig(figures / 'class_distribution.png', dpi=150)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(11, 6))
    cities = [key for key in summary['cities'] if not key.startswith('test/')]
    values = [summary['cities'][city]['processed_class_pixels'][2] /
              sum(summary['cities'][city]['processed_class_pixels']) * 100 for city in cities]
    axis.barh(cities, values, color=['#2859a6' if name.startswith('train') else '#ed9a34' for name in cities])
    axis.set_xlabel('Pedestrian share of all pixels (%)')
    axis.invert_yaxis()
    figure.suptitle('Pedestrian distribution by city\n' + AUTHOR)
    figure.tight_layout()
    figure.savefig(figures / 'pedestrian_by_city.png', dpi=150)
    plt.close(figure)

    datasets = {split: ProcessedCityscapesDataset(processed, split) for split in ('train', 'val')}
    train_cities = sorted({row['city'] for row in rows if row['split'] == 'train'})
    chosen_cities = [train_cities[index] for index in np.linspace(0, len(train_cities) - 1, 7, dtype=int)]
    selected = []
    for split, city_list in (('train', chosen_cities), ('val', ['frankfurt', 'lindau', 'munster'])):
        for city in city_list:
            group = sorted([row for row in rows if row['split'] == split and row['city'] == city
                            and row['processed_class_pixels'][2] > 0],
                           key=lambda row: row['processed_class_pixels'][2])
            selected.append(group[len(group) // 2])
    lost_candidates = sorted([row for row in rows if row['split'] in datasets],
                             key=lambda row: sum(item[2] == 0 for item in row['pedestrian_instances']),
                             reverse=True)
    for row in lost_candidates:
        if len(selected) >= 12:
            break
        if row not in selected:
            selected.append(row)
    legend = [Patch(color=COLORS[label] / 255, label=name) for label, name in zip(LABELS, NAMES)]
    preview_files = []
    for number, row in enumerate(selected, 1):
        image, mask = datasets[row['split']].read_pair(row['index'])
        figure, axes = plt.subplots(1, 3, figsize=(15, 3.3))
        for axis, content, title in zip(axes, (image, COLORS[mask],
                                               (image.astype(float) * .6 + COLORS[mask] * .4).astype(np.uint8)),
                                       ('Resized RGB', 'Ground truth (four classes)', 'Paired overlay')):
            axis.imshow(content, interpolation='nearest')
            axis.set_title(title)
            axis.axis('off')
        lost = sum(item[2] == 0 for item in row['pedestrian_instances'])
        figure.suptitle(f"{row['split']}/{row['name']} — lost person/rider instances: {lost}\n{AUTHOR}", fontsize=10)
        figure.legend(handles=legend, loc='lower center', ncol=5, fontsize=9)
        figure.tight_layout(rect=(0, .06, 1, .87))
        name = f'{number:02d}_{row["split"]}_{row["name"]}.png'
        figure.savefig(figures / name, dpi=110)
        plt.close(figure)
        preview_files.append(name)

    # Show the largest vanished instance for each split, so tiny objects are visible.
    crop_files = []
    for split in ('train', 'val'):
        candidates = [(row, item) for row in rows if row['split'] == split
                      for item in row['pedestrian_instances'] if item[2] == 0]
        if not candidates:
            continue
        row, instance = max(candidates, key=lambda pair: pair[1][1])
        instance_id = instance[0]
        folder = source / 'gtFine' / split / row['city']
        with Image.open(folder / f'{row["name"]}_gtFine_instanceIds.png') as file:
            ids = np.array(file, dtype=np.int32)
        with Image.open(source / 'leftImg8bit' / split / row['city'] / f'{row["name"]}_leftImg8bit.png') as file:
            rgb = np.array(file)
        y, x = np.where(ids == instance_id)
        x0, x1 = max(0, int(x.min()) - 30), min(2048, int(x.max()) + 31)
        y0, y1 = max(0, int(y.min()) - 30), min(1024, int(y.max()) + 31)
        x0, y0 = x0 // 4 * 4, y0 // 4 * 4
        x1, y1 = min(2048, (x1 + 3) // 4 * 4), min(1024, (y1 + 3) // 4 * 4)
        figure, axes = plt.subplots(1, 3, figsize=(11, 5))
        for axis, scale, count in zip(axes, (1, 4, 2), (instance[1], instance[2], instance[3])):
            scaled_rgb = np.array(Image.fromarray(rgb).resize((2048 // scale, 1024 // scale), Image.Resampling.BILINEAR))
            scaled_ids = np.array(Image.fromarray(ids).resize((2048 // scale, 1024 // scale), Image.Resampling.NEAREST))
            crop = scaled_rgb[y0 // scale:y1 // scale, x0 // scale:x1 // scale].copy()
            target = scaled_ids[y0 // scale:y1 // scale, x0 // scale:x1 // scale] == instance_id
            crop[target] = (.4 * crop[target] + .6 * np.array([255, 30, 30])).astype(np.uint8)
            axis.imshow(crop, interpolation='nearest')
            axis.add_patch(Rectangle(((x.min() - x0) / scale, (y.min() - y0) / scale),
                                     (x.max() - x.min() + 1) / scale, (y.max() - y.min() + 1) / scale,
                                     fill=False, edgecolor='yellow', linewidth=1.3))
            axis.set_title(f'{1024//scale} x {2048//scale}: {count} target pixels')
            axis.axis('off')
        figure.suptitle(f'{split}/{row["name"]} — instance {instance_id}\n{AUTHOR}', fontsize=10)
        figure.text(.5, .02, 'Red: pixels of this instance. Yellow: original object bounds. Crops enlarged for inspection.',
                    ha='center', fontsize=9)
        figure.tight_layout(rect=(0, .06, 1, .88))
        name = f'lost_instance_{split}.png'
        figure.savefig(figures / name, dpi=150)
        plt.close(figure)
        crop_files.append(name)
    markdown = ['# Kiểm tra trực quan Cityscapes', '', AUTHOR, '',
                '12 ví dụ: 7 thành phố train, 3 thành phố validation và 2 ảnh có nhiều instance bị mất.',
                'Mask màu: road tím, vehicle xanh, pedestrian đỏ, background xám, ignore đen.', '',
                '## Phân bố lớp', '', '![Phân bố lớp](figures/class_distribution.png)', '',
                '![Pedestrian theo thành phố](figures/pedestrian_by_city.png)', '']
    for name in crop_files + preview_files:
        markdown += [f'![{name}](figures/{name})', '']
    (output / 'preview.md').write_text('\n'.join(markdown), encoding='utf-8')
    print(f'Rendered {len(preview_files)} pairs, {len(crop_files)} detail crops and 2 charts: {figures}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('data/cityscapes'))
    parser.add_argument('--processed', type=Path, default=Path('data/processed/cityscapes-256x512'))
    parser.add_argument('--output-dir', type=Path, default=Path('outputs/data-audit-20260929'))
    args = parser.parse_args()
    render(args.source, args.processed, args.output_dir)
