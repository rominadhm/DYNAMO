"""Recalculate the study metrics from a saved multitask prediction file."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import metrics, science, workflow


def _validate_predictions(predictions):
    """Require complete movement epochs and consistent categorical readouts."""
    required = (*science.IDENTITY, "Y_true", "Y_pred", "direction_true",
                "direction_pred", "direction_logits")
    workflow.require(all(key in predictions for key in required),
                     "Prediction file is missing required arrays.")
    workflow.require(predictions["Y_true"].ndim == 2,
                     "Expected a two-dimensional behavioral target array.")
    n = len(predictions["Y_true"])
    workflow.require(n > 0, "Prediction file contains no observations.")
    for key in required:
        value = predictions[key]
        shape = (n, 17) if key in ("Y_true", "Y_pred") else (n, 4) if key == "direction_logits" else (n,)
        workflow.require(value.shape == shape and np.issubdtype(value.dtype, np.number)
                         and np.isrealobj(value) and np.isfinite(value).all(),
                         f"Invalid prediction array: {key}")
        if value.ndim == 1:
            workflow.require(np.equal(value, np.floor(value)).all(),
                             f"Expected integer identities or labels: {key}")
    workflow.require(np.isin(predictions["session_id"], range(4)).all()
                     and np.isin(predictions["mode_true"], (0, 1)).all()
                     and (predictions["original_trial_index"] >= 0).all(),
                     "Invalid session, mode or movement-epoch identity.")
    for key in ("direction_true", "direction_pred"):
        workflow.require(np.isin(predictions[key], range(4)).all(),
                         f"Expected four-class direction labels: {key}")
    workflow.require(np.array_equal(predictions["direction_pred"],
                                    predictions["direction_logits"].argmax(axis=1)),
                     "Direction predictions disagree with their logits.")
    groups = {}
    for i, key in enumerate(zip(predictions["session_id"], predictions["original_trial_index"])):
        groups.setdefault(key, []).append(i)
    for indices in groups.values():
        workflow.require(np.array_equal(np.sort(predictions["time_bin"][indices]), np.arange(20, 60))
                         and all(np.unique(predictions[key][indices]).size == 1
                                 for key in ("trial_id", "mode_true", "direction_true")),
                         "Expected 40 unique bins (20-59) and consistent labels per movement epoch.")
    workflow.require(set(predictions["mode_true"]) == {0, 1},
                     "Mode-balanced evaluation requires active and passive observations.")


def evaluate_predictions(path, *, catalog=None):
    """Score predictions in original units and aggregate direction by trial entry."""
    with np.load(path, allow_pickle=False) as archive:
        predictions = dict(archive)
    _validate_predictions(predictions)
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
