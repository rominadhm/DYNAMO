import unittest

import numpy as np
import pandas as pd

from analysis import posthoc


class PairedRegressionTest(unittest.TestCase):
    def test_each_metric_has_one_row_and_sample_series_per_baseline(self):
        rng = np.random.default_rng(4)
        truth = rng.normal(size=(12, 40, 17))
        stats = posthoc.TrialStats(
            keys=pd.DataFrame({"mode": [0] * 6 + [1] * 6}),
            n_per_trial=np.full(12, 40),
            sum_y=truth.sum(axis=1),
            sum_y2=np.square(truth).sum(axis=1),
            sse_by_model={name: np.full((12, 17), i + 1.0)
                          for i, name in enumerate(posthoc.MODEL_ORDER)},
        )
        metrics = {"overall", "mode_balanced_overall", "active_overall", "passive_overall",
                   "position", "joint_angles", "force_moment", "velocity"}
        metrics.update(f"{mode}_{group}" for mode in ("active", "passive")
                       for group in ("position", "joint_angles", "force_moment", "velocity"))
        summary, samples = posthoc.paired_regression_bootstrap(stats, n_bootstrap=8, seed=5)
        keys = {(baseline, metric) for baseline in ("mode_informed", "mode_specific")
                for metric in metrics}
        self.assertEqual(set(zip(summary.baseline, summary.metric)), keys)
        self.assertEqual(len(summary), len(keys))
        self.assertFalse(summary.duplicated(["baseline", "metric"]).any())
        self.assertEqual(samples.keys(), {f"F4_minus_{name}__{metric}" for name, metric in keys})
        self.assertTrue(all(sample.shape == (8,) for sample in samples.values()))
