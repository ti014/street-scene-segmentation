"""Known-answer runtime and frozen raw-inventory gates for native evaluation."""

import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from scripts import evaluate_native_resolution_checkpoint as evaluator


class NativeEvaluationTests(unittest.TestCase):
    def environment(self):
        return {"torch": str(torch.__version__), "cudnn_enabled": True,
                "cudnn_deterministic": True, "cudnn_benchmark": False,
                "cudnn_allow_tf32": True, "matmul_allow_tf32": False}

    def test_pins_both_tf32_flags_and_restores_after_failure(self):
        before = {key: getattr(torch.backends.cudnn, key.removeprefix("cudnn_"))
                  for key in evaluator.RUNTIME_FIELDS if key.startswith("cudnn_")}
        matmul_before = torch.backends.cuda.matmul.allow_tf32
        with self.assertRaisesRegex(RuntimeError, "fixture interruption"):
            with evaluator.training_runtime(self.environment()):
                self.assertTrue(torch.backends.cudnn.enabled)
                self.assertTrue(torch.backends.cudnn.deterministic)
                self.assertFalse(torch.backends.cudnn.benchmark)
                self.assertTrue(torch.backends.cudnn.allow_tf32)
                self.assertFalse(torch.backends.cuda.matmul.allow_tf32)
                raise RuntimeError("fixture interruption")
        for key, value in before.items():
            self.assertEqual(getattr(torch.backends.cudnn, key.removeprefix("cudnn_")), value)
        self.assertEqual(torch.backends.cuda.matmul.allow_tf32, matmul_before)

    def test_missing_or_different_actual_runtime_is_rejected(self):
        for key in evaluator.RUNTIME_FIELDS:
            env = self.environment()
            env.pop(key)
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "every cuDNN/TF32 boolean"):
                evaluator.validate_runtime(env)
        for key, value in (("cudnn_enabled", False), ("cudnn_deterministic", False),
                           ("cudnn_benchmark", True), ("torch", "wrong-version")):
            env = self.environment()
            env[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                evaluator.validate_runtime(env)

    def inventory_fixture(self, root):
        image, mask = root / "image.png", root / "mask.png"
        image.write_bytes(b"original image bytes")
        mask.write_bytes(b"original mask bytes")
        row = {}
        for field, path in (("image", image), ("mask", mask)):
            stat = path.stat()
            row[field] = {"path": path.name, "size": stat.st_size, "mtime_ns": stat.st_mtime_ns,
                          "sha256": evaluator.sha256_file(path), "height": 1024, "width": 2048}
        inventory = {"schema_version": 1, "data_root": str(root),
                     "splits": {"train": [copy.deepcopy(row) for _ in range(2975)],
                                "val": [copy.deepcopy(row) for _ in range(500)]}}
        path = root / "raw.json"
        path.write_text(json.dumps(inventory), encoding="utf-8")
        dataset = type("DatasetFixture", (), {"pairs": [(image, mask)] * 500})()
        return path, dataset, inventory

    def test_complete_inventory_passes_with_native_metadata_digest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            path, dataset, inventory = self.inventory_fixture(root)
            digest = evaluator.verify_raw_inventory(root, path, evaluator.sha256_file(path), dataset)
            metadata = {split: [{field: {key: row[field][key] for key in ("path", "size", "mtime_ns")}
                                for field in ("image", "mask")} for row in rows]
                        for split, rows in inventory["splits"].items()}
            self.assertEqual(digest, hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest())

    def test_same_metadata_hidden_val_byte_mutation_is_rejected(self):
        import os

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            path, dataset, _ = self.inventory_fixture(root)
            target = root / "image.png"
            stat = target.stat()
            data = bytearray(target.read_bytes())
            data[0] ^= 1
            target.write_bytes(data)
            os.utime(target, ns=(stat.st_atime_ns, stat.st_mtime_ns))
            with self.assertRaisesRegex(ValueError, "validation bytes changed"):
                evaluator.verify_raw_inventory(root, path, evaluator.sha256_file(path), dataset)

    def test_manifest_hash_counts_geometry_and_order_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            path, dataset, original = self.inventory_fixture(root)
            with self.assertRaisesRegex(ValueError, "manifest bytes changed"):
                evaluator.verify_raw_inventory(root, path, "0" * 64, dataset)
            for mutate, error in ((lambda x: x["splits"]["train"].pop(), "2975 pairs"),
                                  (lambda x: x["splits"]["val"][0]["mask"].update(height=256), "geometry"),
                                  (lambda x: x["splits"]["val"][0].update(image=copy.deepcopy(x["splits"]["val"][0]["mask"])), "ordered pair")):
                inventory = copy.deepcopy(original)
                mutate(inventory)
                path.write_text(json.dumps(inventory), encoding="utf-8")
                with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                    evaluator.verify_raw_inventory(root, path, evaluator.sha256_file(path), dataset)

    def test_decoded_native_shape_guard(self):
        data = [(torch.zeros(3, 256, 512), torch.zeros(256, 512, dtype=torch.long))]
        with self.assertRaisesRegex(ValueError, "decoded validation"):
            evaluator.NativeValidationDataset(data)[0]

    def test_recorded_confusion_rejects_truncation_bool_and_false_metrics(self):
        matrix = [[value if i == j else 0 for j in range(4)]
                  for i, value in enumerate(evaluator.SUPPORTS)]
        recorded = {"val_confusion_matrix": matrix, "val_loss": 0.5,
                    "val_miou": 1.0, "val_pixel_accuracy": 1.0, "val_iou": [1.0] * 4}
        evaluator.validate_recorded_metrics(recorded)
        mutations = (lambda x: x["val_confusion_matrix"].pop(),
                     lambda x: x["val_confusion_matrix"][0].pop(),
                     lambda x: x["val_confusion_matrix"][0].__setitem__(1, False),
                     lambda x: x.update(val_miou=0.0),
                     lambda x: x.update(val_iou=[1.0]),
                     lambda x: x.update(val_loss=float("nan")))
        for mutate in mutations:
            bad = copy.deepcopy(recorded)
            mutate(bad)
            with self.subTest(mutation=mutate), self.assertRaises(ValueError):
                evaluator.validate_recorded_metrics(bad)

    def test_failed_cuda_confusion_is_saved_before_cli_rejects(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "new"
            report = {"exact_local_cuda_confusion_verified": False,
                      "training_record_comparison": {"confusion_abs_diff_sum": 2}}
            arguments = ["evaluate", "--checkpoint", "unused.pt", "--data-root", directory,
                         "--raw-data-manifest", "unused.json", "--raw-data-manifest-sha256", "0" * 64,
                         "--training-environment", "env.json", "--output-dir", str(output),
                         "--batch-size", "2", "--device", "cuda"]
            with patch("sys.argv", arguments), patch.object(evaluator, "evaluate_native_checkpoint", return_value=report), \
                    patch.object(evaluator, "format_markdown", return_value="diagnostic mismatch"), \
                    self.assertRaisesRegex(ValueError, "metrics retained"):
                evaluator.main()
            self.assertEqual(json.loads((output / "metrics.json").read_text(encoding="utf-8")), report)


if __name__ == "__main__":
    unittest.main()
