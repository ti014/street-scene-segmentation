"""Behavioral proof for offline preprocessing and its training data consumer."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from scripts.preprocess_cityscapes import preprocess, verify_processed
from src.data import CityscapesDataset, ProcessedCityscapesDataset, build_cityscapes_dataset
from src.data.transforms import Resize, build_eval_transform, build_train_transform


class ProcessedDataTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.raw = self.root / "raw"
        self.output = self.root / "processed"
        self.size = (8, 12)
        rng = np.random.default_rng(42)
        for split in ("train", "val", "test"):
            for number in range(2):
                name = f"city_{number:06}_000019"
                image = self.raw / "leftImg8bit" / split / "city" / f"{name}_leftImg8bit.png"
                mask = self.raw / "gtFine" / split / "city" / f"{name}_gtFine_labelIds.png"
                image.parent.mkdir(parents=True, exist_ok=True)
                mask.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(rng.integers(0, 256, (16, 24, 3), dtype=np.uint8)).save(image)
                ids = np.arange(16 * 24, dtype=np.uint8).reshape(16, 24) % 34
                Image.fromarray(ids if split != "test" else np.zeros_like(ids)).save(mask)

    def build(self) -> None:
        preprocess(self.raw, self.output, self.size, workers=2)

    def test_saved_pixels_equal_online_pipeline_without_modifying_sources(self) -> None:
        before = {path: path.read_bytes() for path in self.raw.rglob("*.png")}
        self.build()
        for split in ("train", "val", "test"):
            raw = CityscapesDataset(self.raw, split, build_eval_transform(self.size))
            saved = ProcessedCityscapesDataset(self.output, split, self.size)
            for index in range(len(raw)):
                expected = raw[index]
                with patch.object(Resize, "__call__", side_effect=AssertionError("resized twice")):
                    actual = saved[index]
                for left, right in zip(expected, actual):
                    torch.testing.assert_close(left, right, rtol=0, atol=0)
        self.assertEqual(before, {path: path.read_bytes() for path in self.raw.rglob("*.png")})
        report = verify_processed(self.output, self.size)
        self.assertEqual(report["test"]["fully_ignored_masks"], 2)
        self.assertEqual(report["train"]["pairs"], 2)

    def test_random_flip_stays_online_and_matches_raw_path(self) -> None:
        self.build()
        raw = CityscapesDataset(self.raw, "train", build_train_transform(self.size))
        saved = build_cityscapes_dataset(self.output, "train", self.size)
        outputs = []
        for draw in (0.0, 1.0):
            with patch("torch.rand", return_value=torch.tensor([draw])):
                expected, actual = raw[0], saved[0]
            for left, right in zip(expected, actual):
                torch.testing.assert_close(left, right, rtol=0, atol=0)
            outputs.append(actual)
        torch.testing.assert_close(outputs[0][0], outputs[1][0].flip(-1), rtol=0, atol=0)
        self.assertIsNone(build_cityscapes_dataset(self.output, "val", self.size).transform)

    def test_existing_output_is_never_overwritten(self) -> None:
        self.build()
        before = (self.output / "manifest.json").read_bytes()
        with self.assertRaisesRegex(FileExistsError, "already exists"):
            self.build()
        self.assertEqual(before, (self.output / "manifest.json").read_bytes())

    def test_incomplete_cache_and_wrong_size_or_mapping_are_rejected(self) -> None:
        self.output.mkdir()
        with self.assertRaisesRegex(FileNotFoundError, "completed cache manifest"):
            ProcessedCityscapesDataset(self.output, image_size=self.size)
        self.output.rmdir()
        self.build()
        with self.assertRaisesRegex(ValueError, "contract differs"):
            ProcessedCityscapesDataset(self.output, image_size=(4, 6))
        manifest_path = self.output / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["contract"]["mapped_ids"][8] = 255
        manifest_path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "contract differs"):
            ProcessedCityscapesDataset(self.output, image_size=self.size)

    def test_corrupt_file_is_rejected_before_training(self) -> None:
        self.build()
        dataset = ProcessedCityscapesDataset(self.output, image_size=self.size)
        dataset.pairs[0][1].write_bytes(b"broken PNG")
        with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
            dataset[0]
        with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
            verify_processed(self.output, self.size)

    def test_invalid_labels_rejected_even_with_matching_checksum(self) -> None:
        self.build()
        dataset = ProcessedCityscapesDataset(self.output, image_size=self.size)
        mask_path = dataset.pairs[0][1]
        Image.fromarray(np.full(self.size, 7, dtype=np.uint8)).save(mask_path)
        dataset.entries[0]["mask_sha256"] = hashlib.sha256(mask_path.read_bytes()).hexdigest()
        with self.assertRaisesRegex(ValueError, "Invalid mapped labels"):
            dataset[0]

    def test_orphan_source_mask_fails_without_publishing_output(self) -> None:
        source = next((self.raw / "gtFine" / "train").rglob("*.png"))
        source.with_name("extra_gtFine_labelIds.png").write_bytes(source.read_bytes())
        with self.assertRaisesRegex(ValueError, "Orphan masks"):
            self.build()
        self.assertFalse(self.output.exists())

    def test_failure_during_build_does_not_publish_output(self) -> None:
        source = next((self.raw / "gtFine" / "train").rglob("*.png"))
        Image.fromarray(np.full((16, 24), 80, dtype=np.uint8)).save(source)
        with self.assertRaisesRegex(ValueError, "outside the Cityscapes"):
            self.build()
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
