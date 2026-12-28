"""Focused CPU proofs for native-resolution preflight contracts and rejection paths."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from scripts import probe_native_resolution as probe
from src.data.dataset import CityscapesDataset


class NativeResolutionProbeTest(unittest.TestCase):
    def test_cli_rejects_unbounded_steps_and_wrong_pretrained_track(self) -> None:
        base = ["--track", "unet-scratch", "--batch-size", "1", "--data-root", "unused",
                "--output-dir", "unused"]
        for additional in (["--steps", "100"], ["--warmup-steps", "0"],
                           ["--pretrained-weights", "unused"], ["--batch-size", "5"]):
            with self.subTest(additional=additional), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as raised:
                    probe.arguments(base + additional)
                self.assertEqual(raised.exception.code, 2)

    def test_existing_native_full_training_gates_remain_reported(self) -> None:
        self.assertEqual(probe.config_gate("segformer-scratch", 4)["training_config"], "blocked")
        self.assertEqual(probe.config_gate("segformer-pretrained", 4)["training_config"], "blocked")
        self.assertEqual(probe.config_gate("fast-scnn-scratch", 1)["train_cli_batch_gate"], "blocked")
        self.assertEqual(probe.config_gate("fast-scnn-scratch", 2)["train_cli_batch_gate"], "blocked")
        self.assertEqual(probe.config_gate("fast-scnn-scratch", 3)["train_cli_batch_gate"], "accepted")
        self.assertEqual(probe.config_gate("fast-scnn-scratch", 4)["train_cli_batch_gate"], "accepted")
        self.assertFalse(probe.config_gate("unet-scratch", 4)["full_run_authorized"])

    def test_raw_source_pair_mapping_and_geometry_proof(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            images = root / "leftImg8bit/train/aachen"
            masks = root / "gtFine/train/aachen"
            images.mkdir(parents=True)
            masks.mkdir(parents=True)
            image_path = images / "aachen_000000_000001_leftImg8bit.png"
            mask_path = masks / "aachen_000000_000001_gtFine_labelIds.png"
            Image.fromarray(np.zeros((1024, 2048, 3), dtype=np.uint8)).save(image_path)
            raw = np.full((1024, 2048), 7, dtype=np.uint8)
            raw[0, :4] = (26, 24, 11, 0)
            Image.fromarray(raw).save(mask_path)
            dataset = CityscapesDataset(root, "train", transform=None)
            proof = probe.pair_proof(dataset, 0)
            self.assertEqual(proof["image_shape_chw"], [3, 1024, 2048])
            self.assertEqual(proof["mapped_pixel_counts"], {
                "0": 1024 * 2048 - 4, "1": 1, "2": 1, "3": 1, "255": 1})
            self.assertEqual(proof["image_sha256"], probe.sha256(image_path))
            Image.fromarray(np.zeros((256, 512, 3), dtype=np.uint8)).save(image_path)
            Image.fromarray(np.zeros((256, 512), dtype=np.uint8)).save(mask_path)
            with self.assertRaisesRegex(ValueError, "native1024x2048 geometry"):
                probe.pair_proof(dataset, 0)

    def test_data_audit_rejects_nonfinite_invalid_and_resized_tensors(self) -> None:
        with patch.object(probe, "NATIVE_SIZE", (2, 3)):
            images = torch.zeros(1, 3, 2, 3)
            targets = torch.zeros(1, 2, 3, dtype=torch.int64)
            probe.audit_batch(images, targets, 1)
            images[0, 0, 0, 0] = float("nan")
            with self.assertRaisesRegex(ValueError, "finite float32"):
                probe.audit_batch(images, targets, 1)
            images.zero_()
            targets[0, 0, 0] = 4
            with self.assertRaisesRegex(ValueError, "canonical valid pixels"):
                probe.audit_batch(images, targets, 1)
            with self.assertRaisesRegex(ValueError, "geometry"):
                probe.audit_batch(torch.zeros(1, 3, 1, 1), targets, 1)

    def test_actual_adam_step_changes_weights_and_state_counter(self) -> None:
        model = torch.nn.Linear(2, 1)
        optimizer = probe.build_optimizer(model, 1e-4)
        before = probe.parameter_digest(model)
        loss = model(torch.ones(1, 2)).square().sum()
        loss.backward()
        proof = probe.gradient_proof(model)
        self.assertGreater(proof["l2_norm"], 0)
        optimizer.step()
        self.assertNotEqual(probe.parameter_digest(model), before)
        self.assertEqual(probe.optimizer_proof(optimizer, 1)["step"], 1)
        with self.assertRaisesRegex(ValueError, "update counters"):
            probe.optimizer_proof(optimizer, 2)

    def test_incomplete_inventory_fails_before_model_or_cuda_work(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for split in ("train", "val"):
                images = root / "data/leftImg8bit" / split / "aachen"
                masks = root / "data/gtFine" / split / "aachen"
                images.mkdir(parents=True)
                masks.mkdir(parents=True)
                Image.fromarray(np.zeros((2, 3, 3), dtype=np.uint8)).save(
                    images / "aachen_000000_000001_leftImg8bit.png")
                Image.fromarray(np.zeros((2, 3), dtype=np.uint8)).save(
                    masks / "aachen_000000_000001_gtFine_labelIds.png")
            output = root / "probe"
            with patch.object(probe, "build_model") as factory:
                code = probe.main(["--track", "unet-scratch", "--batch-size", "1",
                                   "--data-root", str(root / "data"), "--output-dir", str(output),
                                   "--device", "cpu"])
            self.assertEqual(code, 1)
            factory.assert_not_called()
            result = json.loads((output / "result.json").read_text(encoding="utf-8"))
            self.assertEqual(result["status"], "failed")
            self.assertIn("2975 train/500 val", result["error"])
            self.assertEqual(result["failure_context"]["stage"], "dataset_inventory")
            with self.assertRaises(FileExistsError):
                probe.main(["--track", "unet-scratch", "--batch-size", "1", "--data-root", str(root),
                            "--output-dir", str(output), "--device", "cpu"])

    def test_final_hash_recheck_rejects_mutated_selected_image(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image, mask = root / "image.png", root / "mask.png"
            image.write_bytes(b"original image")
            mask.write_bytes(b"original mask")
            result = {
                "source_sha256": {}, "script_sha256": probe.sha256(Path(probe.__file__)),
                "data": {"train_pairs": [{"image": str(image), "image_sha256": probe.sha256(image),
                                          "mask": str(mask), "mask_sha256": probe.sha256(mask)}],
                         "validation_pairs": [], "inference_pairs": []}}
            self.assertEqual(probe.recheck_hashes(result)["status"], "passed")
            image.write_bytes(b"mutated image")
            with self.assertRaisesRegex(ValueError, "changed during case"):
                probe.recheck_hashes(result)


if __name__ == "__main__":
    unittest.main()
