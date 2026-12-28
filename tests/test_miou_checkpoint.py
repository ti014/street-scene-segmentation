"""Verify checkpoint selection is independent of CE and honest about availability."""

import json
from pathlib import Path
import tempfile
import unittest

import torch

from scripts.train_baseline import MiouCheckpointTracker


class MiouCheckpointTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.run = Path(self.temp.name)

    def save(self, scores, losses=None):
        history = {"val_miou": scores, "val_loss": losses or [0.1] * len(scores)}
        torch.save({"epoch": len(scores), "history": history,
                    "config": {"num_epochs": 50, "pipeline_sha256": "unchanged"},
                    "model_state_dict": {"marker": torch.tensor(len(scores))}}, self.run / "last.pt")
        return history

    def best(self):
        return torch.load(self.run / "best_miou.pt", weights_only=True, map_location="cpu")

    def test_extension_excludes_unavailable_historic_best_and_keeps_earliest_tie(self):
        self.save([0.9, 0.7])
        rng = torch.get_rng_state().clone()
        tracker = MiouCheckpointTracker(self.run, self.run, 2, True)
        self.assertEqual(self.best()["epoch"], 2)
        policy = json.loads((self.run / "miou-selection.json").read_text())
        self.assertEqual(policy["first_eligible_epoch"], 2)
        history = self.save([0.9, 0.7, 0.8], [0.1, 0.1, 0.9])
        tracker.record_epoch(3, history)
        self.assertEqual(self.best()["epoch"], 3)  # mIoU improved while CE worsened.
        saved = (self.run / "best_miou.pt").read_bytes()
        history = self.save([0.9, 0.7, 0.8, 0.8], [0.1, 0.1, 0.9, 0.01])
        tracker.record_epoch(4, history)
        self.assertEqual(saved, (self.run / "best_miou.pt").read_bytes())
        MiouCheckpointTracker(self.run, self.run, 4, True)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        with self.assertRaisesRegex(ValueError, "resume with --track-miou"):
            MiouCheckpointTracker(self.run, self.run, 4, False)

    def test_recovery_after_last_saved_before_observer(self):
        self.save([0.7])
        MiouCheckpointTracker(self.run, self.run, 1, True)
        self.save([0.7, 0.8])
        MiouCheckpointTracker(self.run, self.run, 2, True)
        self.assertEqual((self.run / "last.pt").read_bytes(), (self.run / "best_miou.pt").read_bytes())

    def test_cannot_recover_missing_older_best_from_last(self):
        self.save([0.8])
        tracker = MiouCheckpointTracker(self.run, self.run, 1, True)
        tracker.record_epoch(2, self.save([0.8, 0.7]))
        (self.run / "best_miou.pt").unlink()
        with self.assertRaisesRegex(ValueError, "historical best weights cannot be recovered"):
            MiouCheckpointTracker(self.run, self.run, 2, True)

    def test_foreign_history_or_recipe_and_nonfinite_score_are_rejected(self):
        self.save([0.7])
        tracker = MiouCheckpointTracker(self.run, self.run, 1, True)
        with self.assertRaisesRegex(ValueError, "invalid mIoU"):
            tracker.record_epoch(2, {"val_miou": [0.7, float("nan")]})
        self.save([0.6, 0.8])
        with self.assertRaisesRegex(ValueError, "does not belong"):
            MiouCheckpointTracker(self.run, self.run, 2, True)
        self.save([0.7, 0.8])
        best = self.best()
        best["config"]["pipeline_sha256"] = "changed"
        torch.save(best, self.run / "best_miou.pt")
        with self.assertRaisesRegex(ValueError, "does not belong"):
            MiouCheckpointTracker(self.run, self.run, 2, True)

    def test_fresh_run_starts_at_one_and_disabled_run_has_no_side_effects(self):
        MiouCheckpointTracker(self.run, self.run, 0, False)
        self.assertEqual(list(self.run.iterdir()), [])
        tracker = MiouCheckpointTracker(self.run, self.run, 0, True)
        tracker.record_epoch(1, self.save([0.4]))
        self.assertEqual(self.best()["epoch"], 1)

    def test_explicit_window_survives_resume_before_first_eligible_epoch(self):
        tracker = MiouCheckpointTracker(self.run, self.run, 0, True, 3)
        tracker.record_epoch(1, self.save([0.99]))
        self.assertFalse((self.run / "best_miou.pt").exists())
        tracker = MiouCheckpointTracker(self.run, self.run, 1, True, 3)
        tracker.record_epoch(2, self.save([0.99, 0.9]))
        self.assertFalse((self.run / "best_miou.pt").exists())
        tracker.record_epoch(3, self.save([0.99, 0.9, 0.4]))
        self.assertEqual(self.best()["epoch"], 3)
        tracker.record_epoch(4, self.save([0.99, 0.9, 0.4, 0.5]))
        self.assertEqual(self.best()["epoch"], 4)
        MiouCheckpointTracker(self.run, self.run, 4, True, 3)
        with self.assertRaisesRegex(ValueError, "invalid.*policy"):
            MiouCheckpointTracker(self.run, self.run, 4, True, 2)


if __name__ == "__main__":
    unittest.main()
