"""Recalculate the study metrics from a saved multitask prediction file."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import metrics, science, workflow


def evaluate_predictions(path, *, catalog=None):
    """Score predictions in original units and aggregate direction by trial entry."""
    with np.load(path, allow_pickle=False) as archive:
        predictions = dict(archive)
    if catalog is not None:
        config, development, _ = workflow.package()
        entries = workflow.load_holdout_catalog(Path(catalog), config, development)
        workflow.verify_predictions(entries, predictions)
    summary = metrics.summarize_predictions_for_split(
        predictions, science.SLICES, science.KEEP_DIRECTIONS, split_name=science.HOLDOUT
    )
    direction = workflow.metrics(predictions)["direction_all"]
    return {
        "mode_balanced_r2": (summary["active_overall_r2"] + summary["passive_overall_r2"]) / 2,
        "pooled_r2": summary["overall_r2"],
        "trial_direction_accuracy": summary["trial_mv_dir_acc"],
        "direction_correct": int(np.trace(direction["confusion_matrix"])),
        "n_trial_entries": summary["n_trial_entries"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--holdout-catalog", type=Path, help="Verify the locked trial identities.")
    args = parser.parse_args()
    print(json.dumps(evaluate_predictions(args.predictions, catalog=args.holdout_catalog),
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
