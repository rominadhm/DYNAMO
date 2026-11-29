"""Recover Table 1 regression intervals from saved, original Holdout predictions."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from analysis.posthoc import extract_prediction_npz, sha256_file
from dynamo.metrics import _trial_bootstrap_primary_metrics, build_per_output_mode_metrics


def recover(archive, output):
    archive = Path(archive)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    seed, resamples = 18043, 2000
    with TemporaryDirectory(prefix="dynamo_table1_") as temporary:
        path = extract_prediction_npz(archive, "/test/fixed_holdout_predictions.npz", Path(temporary))
        member_digest = sha256_file(path)
        with np.load(path, allow_pickle=False) as predictions:
            if predictions["Y_true"].shape != (270 * 40, 17):
                raise ValueError("Expected 270 fixed Holdout entries with 40 predictions and 17 outputs")
            samples, intervals = _trial_bootstrap_primary_metrics(
                predictions, resamples, seed, include_mode_groups=True,
            )
            per_output = build_per_output_mode_metrics(predictions)
    samples.to_csv(output / "table1_regression_bootstrap_samples.csv", index=False)
    intervals.to_csv(output / "table1_regression_bootstrap_intervals.csv", index=False)
    per_output.to_csv(output / "table2_per_output_metrics.csv", index=False)
    (output / "table1_regression_provenance.json").write_text(json.dumps({
        "role": "holdout_regression",
        "archive_sha256": sha256_file(archive),
        "predictions_sha256": member_digest,
        "seed": seed,
        "resamples": resamples,
        "unit": "trial entry, independently resampled within each movement mode",
    }, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regression-archive", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    recover(args.regression_archive, args.output_dir)


if __name__ == "__main__":
    main()
