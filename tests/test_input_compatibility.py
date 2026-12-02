"""Compatibility checks for independently saved MATLAB inputs."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from scipy.io import savemat

from dynamo import science, workflow


class InputCompatibilityTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.entries = [science.Entry(session, row, 100 + row, row, session, science.DEV)
                        for session in range(4) for row in (0, 1)]

    def write_sessions(self, change=None):
        for session, width in enumerate(science.WIDTHS):
            monkey, day = science.RECORDINGS[session]
            trials = []
            for entry in self.entries:
                if entry.session != session:
                    continue
                trial = dict(
                    monkey=monkey, date_time=f"{day} 12:00:00",
                    S1_unit_guide=np.column_stack((np.arange(width), np.ones(width))),
                    S1_spikes=np.ones((64, width)),
                    trialID=entry.trial, ctrHoldBump=entry.mode,
                    tgtDir=90 * entry.direction, bumpDir=90 * entry.direction,
                    idx_movement_on=3, bin_size=0.01,
                    **{name: np.ones((64, stop - start))
                       for name, (start, stop, _) in science.GROUPS.items()},
                )
                if change and entry.session == 0 and entry.row == 1:
                    change(trial)
                trials.append(trial)
            fields = list(trials[0])
            array = np.empty((1, len(trials)), dtype=[(field, "O") for field in fields])
            for column, trial in enumerate(trials):
                for field in fields:
                    array[field][0, column] = trial[field]
            savemat(self.root / f"trial_data_{session + 1}.mat", {"trial_data": array}, do_compression=True)

    def load(self):
        return workflow.load_run_signals(self.root, self.entries, {"archival_validation": False})

    def test_standard_accepts_valid_mats_and_no_archived_target_requirement(self):
        self.write_sessions(lambda row: row["pos"].fill(2))
        with patch.object(workflow, "verify_data", side_effect=AssertionError("Archival checksum called")):
            signals = self.load()
        np.testing.assert_array_equal(signals[self.entries[1]][1][:, :2], np.full((60, 2), 2))
        config, _, _ = workflow.package()
        config["archival_validation"] = False
        by = {entry.group_key: entry for entry in self.entries}
        fold = {"train": list(by)[::2], "validation": list(by)[1::2]}
        with patch.object(workflow, "verify_targets", side_effect=AssertionError("Archival targets called")):
            _, _, _, packed, _ = workflow.prepare_fold(config, by, signals, fold)
        self.assertEqual(packed[0]["y_reg"].shape, (1, 60, 17))

    def test_rejects_incompatible_exports(self):
        cases = (
            (lambda row: row.update(monkey="H"), "recording identity"),
            (lambda row: row.update(trialID=200), "match catalog"),
            (lambda row: row.update(ctrHoldBump=0), "match catalog"),
            (lambda row: row.update(bumpDir=180), "match catalog"),
            (lambda row: row.update(S1_unit_guide=row["S1_unit_guide"][::-1]), "unit order"),
            (lambda row: row.update(idx_movement_on=3.5), "movement onset"),
            (lambda row: row.update(bin_size=0.02), "10 ms"),
            (lambda row: row.update(S1_spikes=row["S1_spikes"][:, :-1]), "Invalid S1_spikes window"),
            (lambda row: row["vel"].fill(np.nan), "Invalid vel window"),
        )
        for mutate, error in cases:
            with self.subTest(error=error):
                self.write_sessions(mutate)
                with self.assertRaisesRegex(ValueError, error):
                    self.load()
