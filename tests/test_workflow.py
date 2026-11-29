"""CPU checks of the release protocol and workflow boundaries."""

from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from dynamo import science, workflow as run


class ProtocolTests(unittest.TestCase):
    def test_archived_schedule(self):
        config, by, _ = run.package()
        self.assertEqual(len(by), 2422)
        self.assertEqual([f["seed"] for f in config["cv"]["folds"]],
                         [1000 * repeat + 42 + fold for repeat in range(3, 8) for fold in range(1, 6)])
        self.assertEqual(config["refit"]["seed"], 8043)

    def test_model_outputs_and_direction_gradient(self):
        torch.set_num_threads(2)
        config, _, _ = run.package()
        data = [{"X": np.zeros((1, 60, width), np.float32),
                 "y_reg": np.zeros((1, 60, 17), np.float32)} for width in science.WIDTHS]
        seed = config["cv"]["folds"][0]["seed"]
        model = run.build(config, data, seed).eval()
        replay = run.build(config, data, seed)
        self.assertEqual(science._state_dict_sha256(model.state_dict()),
                         science._state_dict_sha256(replay.state_dict()))
        x = torch.randn((4, 40, 21, max(science.WIDTHS)), requires_grad=True)
        mode, sessions = torch.tensor([0, 1, 0, 1]), torch.arange(4)
        pred = model(x, sessions, mode)
        self.assertEqual(pred["y_pred"].shape, (4, 40, 17))
        self.assertEqual(pred["direction_logits"].shape, (4, 40, 4))
        self.assertTrue(all(torch.isfinite(v).all() for v in pred.values()))
        pred["direction_logits"].square().mean().backward()
        self.assertIsNone(x.grad)
        self.assertTrue(model.session_embedding.weight.grad.abs().sum() > 0)
        self.assertTrue(all(p.grad is None for p in model.regression_head.parameters()))
        with TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pt"
            run.atomic(path, lambda p: torch.save(model.state_dict(), p))
            replay.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            with torch.no_grad():
                first = model(x, sessions, mode)
                second = replay.eval()(x, sessions, mode)
            for key in ("y_pred", "direction_logits"):
                torch.testing.assert_close(first[key], second[key], rtol=0, atol=0)


class WorkflowTests(unittest.TestCase):
    def test_refit_resume_and_epoch_31_lr_reduction(self):
        class FixtureModel(torch.nn.Linear):
            def forward(self, x, session, mode):
                return dict(y_pred=torch.zeros(1, 40, 17), direction_logits=torch.zeros(1, 40, 4))

        class Interruption(Exception):
            pass

        config, _, manifest = run.package()
        epochs = []

        def tick(model, loader, optimizer, *unused):
            epochs.append(optimizer.param_groups[0]["lr"])
            optimizer.step()
            return {"total": 1.0}
        batch = {"X": torch.empty(1), "session_id": torch.tensor([0]), "mode": torch.tensor([0])}

        with TemporaryDirectory() as directory, redirect_stdout(StringIO()), \
             patch.object(run, "training_arrays", return_value=(None, None, None)), \
             patch.object(run, "build", side_effect=lambda *args: FixtureModel(1, 1)) as build, \
             patch.object(run, "save_scalers", side_effect=lambda p, *_: p.write_bytes(b"fixture")), \
             patch.object(science, "build_single_trial_sequence_loader",
                          side_effect=lambda *a: ([batch], None, torch.Generator())):
            root = Path(directory).resolve() / "refit"
            args = (root, config, {}, manifest, None, "refit", None, torch.device("cpu"), {})

            def interrupt(*args):
                if len(epochs) == 31:
                    raise Interruption()
                return tick(*args)
            with patch.object(science, "train_one_epoch_state_conditioned", side_effect=interrupt):
                with self.assertRaises(Interruption):
                    run.fit(*args)
            with patch.object(science, "train_one_epoch_state_conditioned", side_effect=tick):
                run.fit(*args)
                run.fit(*args)
            self.assertEqual(epochs, [0.0003] * 31 + [0.00015] * 7)
            self.assertEqual(build.call_count, 2)
            self.assertTrue(run.complete(root, run.fit_signature("refit", manifest, None, config)))
            self.assertEqual(torch.load(root / "best_model.pt", weights_only=True)["best_epoch"], 38)

    def test_holdout_is_separate_and_runs_once(self):
        config, _, manifest = run.package()
        config = deepcopy(config)
        config["holdout"].update(entries=8, bootstrap={"resamples": 2, "seed": 18043})
        sig = run.fit_signature("refit", manifest, None, config)
        entries = [science.Entry(s, i, i, i, s, science.HOLDOUT)
                   for s in range(4) for i in range(2)]
        pred = science.identities(entries)
        pred["direction_true"] = pred["direction_pred"] = np.repeat([e.direction for e in entries], 40)
        pred["direction_logits"] = np.eye(4, dtype=np.float32)[pred["direction_true"]]
        actual = np.random.default_rng(123).normal(size=(320, 17)).astype(np.float32)
        pred.update(Y_true=actual, Y_true_scaled=actual, Y_pred=actual, Y_pred_scaled=actual)
        model = torch.nn.Linear(1, 1)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            args = (root, root / "data", root / "catalog", "cpu", config, {}, manifest)
            with patch.object(run, "load_holdout_catalog", return_value=entries) as catalog:
                with self.assertRaisesRegex(ValueError, "Complete the full-Development refit"):
                    run.evaluate_holdout(*args)
                catalog.assert_not_called()
                refit = root / "refit"
                refit.mkdir()
                run.save(refit / "fit_config.json", sig)
                for name in ("history.csv", "scalers.npz"):
                    (refit / name).write_bytes(b"fixture")
                torch.save(dict(signature=sig, model_config=config["architecture"], best_epoch=38,
                                validation_regression_loss=None, model_state_dict=model.state_dict()),
                           refit / "best_model.pt")
                files = {p.name: run.sha(p) for p in refit.iterdir()}
                run.save(refit / "complete.json", files)
                holdout = root / "holdout"
                holdout.mkdir()
                with self.assertRaisesRegex(ValueError, "already started"):
                    run.evaluate_holdout(*args)
                holdout.rmdir()

                def fetch(data, test, *, partition):
                    self.assertEqual(partition, science.HOLDOUT)
                    self.assertTrue((holdout / "started.json").is_file())
                    return {}
                with patch.object(run, "verify_data"), \
                     patch.object(run, "load_refit_scalers", return_value=(None, None)), \
                     patch.object(run, "execution", return_value=(torch.device("cpu"), {})), \
                     patch.object(science, "load_signals", side_effect=fetch) as load, \
                     patch.object(science, "pack"), \
                     patch.object(science, "build_single_trial_sequence_loader", return_value=((), None, None)), \
                     patch.object(run, "build", return_value=model), \
                     patch.object(science, "collect_predictions_state_conditioned", return_value=pred) as predict:
                    first = run.evaluate_holdout(*args)
                    self.assertEqual(run.evaluate_holdout(*args), first)
                    load.assert_called_once()
                    predict.assert_called_once()
                self.assertEqual(first["metrics"]["pooled_overall_r2"], 1.0)
                self.assertEqual(first["metrics"]["direction_all"]["accuracy"], 1.0)
                self.assertEqual({name: run.sha(refit / name) for name in files}, files)
                (holdout / "metrics.json").write_bytes(b"altered")
                with self.assertRaisesRegex(ValueError, "output checksum"):
                    run.evaluate_holdout(*args)


if __name__ == "__main__":
    unittest.main()
