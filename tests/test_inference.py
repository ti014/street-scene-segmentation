"""CPU proof of preprocessing, model identity and decoded segmentation outputs."""

import hashlib
import io
from pathlib import Path
import tempfile
import unittest
import warnings
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from src.data.transforms import Resize
from src.inference.pipeline import (
    CLASS_NAMES, Prediction, Segmenter, decode_image, load_demo_segmenter,
    png_bytes, prepare_image,
)
from src.models import UNet


class InferenceTest(unittest.TestCase):
    def setUp(self) -> None:
        previous_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, previous_threads)
        torch.set_num_threads(2)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "model.pt"
        model = UNet(num_classes=4, base_channels=2)
        with torch.no_grad():
            model.head.weight.zero_()
            model.head.bias.copy_(torch.tensor([0., 0., 2., 0.]))
        self.state = {"epoch": 20, "config": {"classes": CLASS_NAMES, "num_classes": 4,
                      "ignore_index": 255, "image_size": [16, 32], "base_channels": 2,
                      "loss": "ce_dice"}, "model_state_dict": model.state_dict()}

    def save(self) -> str:
        torch.save(self.state, self.path)
        return hashlib.sha256(self.path.read_bytes()).hexdigest()

    def test_preprocessing_exactly_matches_validation_on_non_square_input(self) -> None:
        rgb = np.random.default_rng(42).integers(0, 256, (71, 129, 3), dtype=np.uint8)
        expected, _ = Resize((16, 32))(rgb, np.zeros(rgb.shape[:2], dtype=np.uint8))
        expected = torch.from_numpy(expected).permute(2, 0, 1).float().div(255).unsqueeze(0)
        actual = prepare_image(Image.fromarray(rgb), (16, 32))
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_inference_uses_eval_cpu_and_restores_geometry_without_new_labels(self) -> None:
        model = Segmenter(self.path, self.save())
        result = model.predict(Image.new("RGB", (67, 35), (10, 20, 30)))
        self.assertFalse(model.model.training)
        self.assertEqual(next(model.model.parameters()).device.type, "cpu")
        self.assertEqual(result.model_mask.shape, (16, 32))
        self.assertEqual(result.mask.shape, (35, 67))
        self.assertEqual(set(np.unique(result.mask)), {2})
        np.testing.assert_array_equal(result.overlay(0), result.image)
        np.testing.assert_array_equal(result.overlay(1), result.color_mask())
        restored = np.array(Image.open(io.BytesIO(png_bytes(result.mask))))
        np.testing.assert_array_equal(restored, result.mask)

    def test_mask_resize_uses_nearest_without_inventing_boundary_classes(self) -> None:
        model = Segmenter(self.path, self.save())
        labels = np.zeros((16, 32), dtype=np.uint8)
        labels[:, 16:] = 3
        logits = torch.nn.functional.one_hot(torch.from_numpy(labels).long(), 4)
        logits = logits.permute(2, 0, 1).unsqueeze(0).float()
        with patch.object(model.model, "forward", return_value=logits):
            result = model.predict(Image.new("RGB", (64, 32)))
        np.testing.assert_array_equal(result.mask, labels.repeat(2, axis=0).repeat(2, axis=1))
        self.assertEqual(set(np.unique(result.mask)), {0, 3})

    def test_wrong_hash_rejected_before_deserialization(self) -> None:
        self.path.write_bytes(b"not a checkpoint")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            Segmenter(self.path, "0" * 64)

    def test_wrong_class_order_and_nonfinite_weights_are_rejected(self) -> None:
        self.state["config"]["classes"] = {0: "pedestrian", 1: "vehicle", 2: "road", 3: "background"}
        with self.assertRaisesRegex(ValueError, "class mapping"):
            Segmenter(self.path, self.save())
        self.state["config"]["classes"] = CLASS_NAMES
        self.state["model_state_dict"]["head.bias"][0] = float("nan")
        with self.assertRaisesRegex(ValueError, "non-finite"):
            Segmenter(self.path, self.save())

    def test_manifest_epoch_and_recipe_must_match_loaded_checkpoint(self) -> None:
        spec = {"checkpoint": self.path, "sha256": self.save(), "epoch": 20,
                "loss": "ce_dice", "image_size": [16, 32]}
        self.assertEqual(load_demo_segmenter(spec).epoch, 20)
        for key, value in [("epoch", 30), ("loss", "cross_entropy"), ("image_size", [32, 16])]:
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "epoch/loss/image_size"):
                load_demo_segmenter({**spec, key: value})

    def test_upload_decoding_grayscale_exif_and_corrupt_file(self) -> None:
        image = Image.new("L", (23, 11), 128)
        encoded = io.BytesIO()
        image.save(encoded, format="JPEG")
        decoded = decode_image(encoded.getvalue())
        self.assertEqual(decoded.mode, "RGB")
        self.assertEqual(decoded.size, (23, 11))
        image = Image.new("RGB", (23, 11))
        exif = image.getexif()
        exif[274] = 6
        encoded = io.BytesIO()
        image.save(encoded, format="JPEG", exif=exif)
        self.assertEqual(decode_image(encoded.getvalue()).size, (11, 23))
        with self.assertRaises(OSError):
            decode_image(b"broken image")

    def test_colour_and_overlay_preserve_class_order(self) -> None:
        mask = np.array([[0, 1, 2, 3]], dtype=np.uint8)
        result = Prediction(np.zeros((1, 4, 3), dtype=np.uint8), mask, mask)
        expected = np.array([[[128, 64, 128], [0, 0, 142], [220, 20, 60], [107, 142, 35]]], dtype=np.uint8)
        np.testing.assert_array_equal(result.color_mask(), expected)
        with self.assertRaisesRegex(ValueError, "alpha"):
            result.overlay(1.1)

    def test_prediction_timing_includes_model_work_and_restored_mask(self) -> None:
        model = Segmenter(self.path, self.save())
        with patch("src.inference.pipeline.perf_counter", side_effect=[10.0, 10.25]):
            result = model.predict(Image.new("RGB", (67, 35)))
        self.assertEqual(result.elapsed_seconds, 0.25)
        self.assertEqual(result.fps, 4.0)
        self.assertEqual(result.mask.shape, (35, 67))

    def test_cuda_request_fails_explicitly_when_unavailable(self) -> None:
        digest = self.save()
        with patch("torch.cuda.is_available", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "CUDA was selected"):
                Segmenter(self.path, digest, device="cuda")

    def test_only_verified_orin_warning_is_filtered_during_cuda_load(self) -> None:
        digest = self.save()
        message = ("Found GPU0 Orin which is of compute capability (CC) 8.7.\n"
                   "The following list includes sm_80.\n"
                   "No published PyTorch CUDA builds for release 2.14.0+cu130 support this GPU.")

        def move(model, device):
            warnings.warn_explicit(message, UserWarning, "cuda/__init__.py", 484,
                                   module="torch.cuda")
            warnings.warn("unrelated CUDA warning", UserWarning)
            return model

        for version, archs, expected_count in [
            ("2.14.0+cu130", ["sm_80"], 1),
            ("2.15.0+cu130", ["sm_80"], 2),
            ("2.14.0+cu130", ["sm_90"], 2),
        ]:
            with (self.subTest(version=version, archs=archs),
                  patch("torch.__version__", version),
                  patch("torch.cuda.is_available", return_value=True),
                  patch("torch.cuda.get_arch_list", return_value=archs),
                  patch.object(torch.nn.Module, "to", autospec=True, side_effect=move),
                  warnings.catch_warnings(record=True) as caught):
                warnings.simplefilter("always")
                Segmenter(self.path, digest, device="cuda")
                self.assertEqual(len(caught), expected_count)
                self.assertEqual(str(caught[-1].message), "unrelated CUDA warning")

    def test_cuda_load_errors_are_not_suppressed(self) -> None:
        digest = self.save()
        with (patch("torch.__version__", "2.14.0+cu130"),
              patch("torch.cuda.is_available", return_value=True),
              patch("torch.cuda.get_arch_list", return_value=["sm_80"]),
              patch.object(torch.nn.Module, "to", side_effect=RuntimeError("CUDA kernel failed"))):
            with self.assertRaisesRegex(RuntimeError, "CUDA kernel failed"):
                Segmenter(self.path, digest, device="cuda")


if __name__ == "__main__":
    unittest.main()
