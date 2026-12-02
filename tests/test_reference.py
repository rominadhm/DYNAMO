"""Verify the documented inference and metrics APIs using generated arrays."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from dynamo import evaluation, inference, science, workflow


class ReferenceTests(unittest.TestCase):
    def test_load_and_decode_unified_export(self):
        torch.set_num_threads(2)
        config, entries, _ = workflow.package()
        packed = [{"X": np.zeros((1, 60, width), np.float32),
                   "y_reg": np.zeros((1, 60, 17), np.float32)} for width in science.WIDTHS]
        model = workflow.build(config, packed, 8043)
        state = model.state_dict()
        scalers = {}
        for prefix, width, count in [
            *((f"x{s}", width, sum(entry.session == s for entry in entries.values()))
              for s, width in enumerate(science.WIDTHS)),
            ("y", 17, len(entries)),
        ]:
            scalers.update({
                f"{prefix}_mean": torch.zeros(width, dtype=torch.float64),
                f"{prefix}_scale": torch.ones(width, dtype=torch.float64),
                f"{prefix}_var": torch.ones(width, dtype=torch.float64),
                f"{prefix}_n_samples_seen": torch.tensor(count * 60),
                f"{prefix}_n_features_in": torch.tensor(width),
            })
        with TemporaryDirectory() as temp:
            path = Path(temp) / "reference.pt"
            torch.save({
                "format_version": 1, "display_variant": "F9", "best_epoch": 38,
                "model_config": config["architecture"], "model_state_dict": state,
                "model_state_sha256": science._state_dict_sha256(state), "scalers": scalers,
            }, path)
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                inference.load_reference(path)
            with patch.object(inference, "REFERENCE_SHA256", workflow.sha(path)):
                decoder = inference.load_reference(path)
            for session, width in enumerate(science.WIDTHS):
                result = decoder.predict(np.zeros((60, width)), session=session, mode=session % 2)
                self.assertEqual(result["regression"].shape, (40, 17))
                self.assertEqual(result["direction_logits"].shape, (40, 4))
                np.testing.assert_array_equal(result["time_bin"], np.arange(20, 60))
            with self.assertRaisesRegex(ValueError, "shape"):
                decoder.predict(np.zeros((60, 23)), session=0, mode=0)
            for session, mode in ((0.0, 0), (0, 0.0), (True, 0), (0, True), (-1, 0), (0, 2)):
                with self.subTest(session=session, mode=mode), self.assertRaisesRegex(ValueError, "session"):
                    decoder.predict(np.zeros((60, 29)), session=session, mode=mode)

    def test_saved_multitask_scores(self):
        entries = [science.Entry(session, mode, mode, mode, session, science.HOLDOUT)
                   for session in range(4) for mode in range(2)]
        predictions = science.identities(entries)
        labels = np.repeat([entry.direction for entry in entries], 40)
        targets = np.random.default_rng(42).normal(size=(320, 17)).astype(np.float32)
        predictions.update(direction_true=labels, direction_pred=labels,
                           direction_logits=np.eye(4)[labels],
                           Y_true=targets, Y_pred=targets)
        with TemporaryDirectory() as temp:
            path = Path(temp) / "predictions.npz"
            np.savez(path, **predictions)
            scores = evaluation.evaluate_predictions(path)
        self.assertEqual(scores["mode_balanced_r2"], 1.0)
        self.assertEqual(scores["pooled_r2"], 1.0)
        self.assertEqual(scores["trial_direction_accuracy"], 1.0)
        self.assertEqual(scores["direction_correct"], 8)

    def test_rejects_malformed_saved_predictions_without_catalog(self):
        entries = [science.Entry(session, mode, mode, mode, session, science.HOLDOUT)
                   for session in range(4) for mode in range(2)]
        original = science.identities(entries)
        labels = np.repeat([entry.direction for entry in entries], 40)
        targets = np.random.default_rng(42).normal(size=(320, 17))
        original.update(direction_true=labels, direction_pred=labels,
                        direction_logits=np.eye(4)[labels], Y_true=targets, Y_pred=targets)
        def duplicate_bins(p):
            p["time_bin"][:40] = 20
        def mixed_labels(p):
            p["direction_true"][0] = 1
        def wrong_logits(p):
            p["direction_pred"][0] = 1
        def nonfinite(p):
            p["Y_pred"][0, 0] = np.nan
        for change in (duplicate_bins, mixed_labels, wrong_logits, nonfinite):
            with self.subTest(change=change.__name__), TemporaryDirectory() as temp:
                predictions = {key: value.copy() for key, value in original.items()}
                change(predictions)
                path = Path(temp) / "predictions.npz"
                np.savez(path, **predictions)
                with self.assertRaises(ValueError):
                    evaluation.evaluate_predictions(path)
