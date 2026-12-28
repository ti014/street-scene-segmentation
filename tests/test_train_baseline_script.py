"""Tests for baseline training script helpers."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.train_baseline import _checkpoint_dir_for_run, _limit_dataset, _write_run_artifacts


class _SizedDataset:
    def __len__(self) -> int:
        return 5


class TrainBaselineScriptTest(unittest.TestCase):
    def test_checkpoint_location_for_new_and_legacy_runs(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "outputs" / "example"
            checkpoints = root / "checkpoints" / "example"
            self.assertEqual(_checkpoint_dir_for_run(output, None), checkpoints)
            self.assertEqual(_checkpoint_dir_for_run(output, checkpoints / "last.pt"), checkpoints)
            self.assertEqual(_checkpoint_dir_for_run(output, output / "last.pt"), output)
            checkpoints.mkdir(parents=True)
            (checkpoints / "last.pt").write_bytes(b"checkpoint")
            self.assertEqual(_checkpoint_dir_for_run(output, output / "last.pt"), checkpoints)
            with self.assertRaisesRegex(ValueError, "must point to last.pt"):
                _checkpoint_dir_for_run(output, root / "another-run" / "last.pt")

    def test_limit_dataset_uses_deterministic_prefix(self) -> None:
        subset = _limit_dataset(_SizedDataset(), 3)

        self.assertEqual(len(subset), 3)
        self.assertEqual(list(subset.indices), [0, 1, 2])

    def test_limit_dataset_rejects_non_positive_limit(self) -> None:
        with self.assertRaisesRegex(ValueError, "sample limits"):
            _limit_dataset(_SizedDataset(), 0)

    def test_write_run_artifacts_creates_reproducibility_files(self) -> None:
        history = {"train_loss": [1.2], "val_loss": [1.1]}
        config = {"device": "cuda", "num_epochs": 1}

        with TemporaryDirectory() as directory:
            output_dir = Path(directory) / "run"
            _write_run_artifacts(history, config, output_dir)

            self.assertEqual((output_dir / "config.json").exists(), True)
            self.assertEqual((output_dir / "history.json").exists(), True)
            self.assertGreater((output_dir / "loss_curve.png").stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
