import math
import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn
from types import SimpleNamespace
from unittest import mock

from tempolam.models import TempoLAMCore
from tempolam.training import Trainer, LEGACY_EARLY_STOPPING


class MockBridge(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(1.0))
        self.finetune = False


class TinyCore(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(1.0))
        self.config = SimpleNamespace(width=1)
        self.variant = "full"


class TinyEpisode:
    def __init__(self, entry, root, device="cpu"):
        self.queries = [0]


class EarlyStoppingTests(unittest.TestCase):
    def make_trainer(self, folder):
        return Trainer(
            TempoLAMCore(), MockBridge(), [], Path(folder), {}, Path(folder) / "run",
            window=2, effective_batch=2, early_stopping={
                "monitor": "val_action_loss", "patience": 3,
                "min_delta": 0.0, "validation_every_epochs": 1,
            },
        )

    def test_three_checks_without_new_best_stop(self):
        with tempfile.TemporaryDirectory() as folder:
            trainer = self.make_trainer(folder)
            self.assertTrue(trainer.update_validation(0.50))
            self.assertFalse(trainer.update_validation(0.52))
            self.assertFalse(trainer.update_validation(0.51))
            self.assertFalse(trainer.early_stopped)
            self.assertFalse(trainer.update_validation(0.53))
            self.assertTrue(trainer.early_stopped)
            self.assertEqual(trainer.bad_validations, 3)
            self.assertEqual(trainer.best, 0.50)
            with self.assertRaises(RuntimeError):
                trainer.update_validation(0.49)

    def test_improvement_resets_patience_and_ties_do_not_improve(self):
        with tempfile.TemporaryDirectory() as folder:
            trainer = self.make_trainer(folder)
            self.assertTrue(trainer.update_validation(0.5))
            self.assertFalse(trainer.update_validation(0.5))  # strict min_delta=0
            self.assertEqual(trainer.bad_validations, 1)
            self.assertTrue(trainer.update_validation(0.4))
            self.assertEqual(trainer.bad_validations, 0)
            trainer.update_validation(0.41)
            trainer.update_validation(0.42)
            self.assertFalse(trainer.early_stopped)

    def test_nonfinite_validation_loss_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            trainer = self.make_trainer(folder)
            for value in (math.nan, math.inf, -math.inf):
                with self.assertRaises(ValueError):
                    trainer.update_validation(value)
            self.assertEqual(trainer.validation_checks, 0)

    def test_resume_preserves_patience_counter_and_stopped_state(self):
        with tempfile.TemporaryDirectory() as folder:
            trainer = self.make_trainer(folder)
            trainer.update_validation(0.5)
            trainer.update_validation(0.6)
            trainer.save("last.pt")

            resumed = self.make_trainer(folder)
            resumed.resume(Path(folder) / "run" / "last.pt")
            self.assertEqual(resumed.bad_validations, 1)
            self.assertEqual(resumed.validation_checks, 2)
            resumed.update_validation(0.7)
            self.assertFalse(resumed.early_stopped)
            resumed.update_validation(0.8)
            self.assertTrue(resumed.early_stopped)
            resumed.save("stopped.pt")

            restored = self.make_trainer(folder)
            restored.resume(Path(folder) / "run" / "stopped.pt")
            self.assertTrue(restored.early_stopped)
            self.assertEqual(restored.bad_validations, 3)
            with self.assertRaises(RuntimeError):
                restored.update_validation(0.1)

    def test_fit_stops_after_patience_and_resume_does_not_step(self):
        with tempfile.TemporaryDirectory() as folder:
            entries = [{"id": "train", "split": "train", "task": "t", "features": "unused"}]
            trainer = Trainer(TinyCore(), MockBridge(), entries, Path(folder), {},
                              Path(folder) / "run", window=1, effective_batch=1,
                              early_stopping=LEGACY_EARLY_STOPPING)
            values = iter([0.50, 0.52, 0.51, 0.53])
            fake_result = lambda core, bridge, episode, start, length, *args, **kwargs: {
                "loss": core.weight.square(), "windows": 1,
            }
            with mock.patch("tempolam.training.Episode", TinyEpisode), \
                 mock.patch("tempolam.training.replay_window", side_effect=fake_result), \
                 mock.patch.object(trainer, "validate", side_effect=lambda: next(values)):
                trainer.fit(epochs=10)

            self.assertEqual(trainer.epoch, 4)
            self.assertEqual(trainer.updates, 4)
            self.assertEqual(trainer.bad_validations, 3)
            self.assertTrue(trainer.early_stopped)
            self.assertEqual(trainer.best, 0.50)
            best = torch.load(Path(folder) / "run" / "best.pt", map_location="cpu", weights_only=False)
            self.assertEqual(best["epoch"], 1)
            self.assertEqual(best["best"], 0.50)
            last = torch.load(Path(folder) / "run" / "last.pt", map_location="cpu", weights_only=False)
            self.assertEqual(last["epoch"], 4)
            self.assertTrue(last["early_stopping"]["early_stopped"])

            resumed = Trainer(TinyCore(), MockBridge(), entries, Path(folder), {},
                              Path(folder) / "resume_run", window=1, effective_batch=1,
                              early_stopping=LEGACY_EARLY_STOPPING)
            resumed.resume(Path(folder) / "run" / "last.pt")
            copied_best = torch.load(Path(folder) / "resume_run" / "best.pt", map_location="cpu", weights_only=False)
            self.assertEqual(copied_best["epoch"], 1)
            self.assertEqual(copied_best["best"], 0.50)
            before = resumed.updates
            with mock.patch("tempolam.training.Episode", TinyEpisode), \
                 mock.patch("tempolam.training.replay_window", side_effect=fake_result):
                resumed.fit(epochs=10)
            self.assertEqual(resumed.updates, before)
            self.assertEqual(resumed.epoch, 4)
            self.assertTrue(resumed.early_stopped)

    def test_update_budget_can_end_before_early_stop(self):
        with tempfile.TemporaryDirectory() as folder:
            entries = [{"id": "train", "split": "train", "task": "t", "features": "unused"},
                       {"id": "val", "split": "val", "task": "t", "features": "unused"}]
            trainer = Trainer(TinyCore(), MockBridge(), entries, Path(folder), {},
                              Path(folder) / "run", window=1, effective_batch=1)
            fake_result = lambda core, bridge, episode, start, length, *args, **kwargs: {
                "loss": core.weight.square(), "windows": 1,
            }
            with mock.patch("tempolam.training.Episode", TinyEpisode), \
                 mock.patch("tempolam.training.replay_window", side_effect=fake_result), \
                 mock.patch.object(trainer, "validate", return_value=0.5):
                trainer.fit(epochs=10, max_updates=1)
            self.assertEqual(trainer.updates, 1)
            self.assertEqual(trainer.validation_checks, 1)
            self.assertFalse(trainer.early_stopped)
            summary = __import__("json").loads((Path(folder) / "run" / "training_summary.json").read_text())
            self.assertEqual(summary["stop_reason"], "max_updates")

    def test_protocol_cannot_silently_change(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(ValueError):
                Trainer(TempoLAMCore(), MockBridge(), [], Path(folder), {}, Path(folder) / "run",
                        early_stopping={"monitor":"train_loss", "patience":3, "min_delta":0.0,
                                         "validation_every_epochs":1})


if __name__ == "__main__":
    unittest.main()
