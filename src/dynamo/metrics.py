"""Regression and direction summaries used for the fixed Holdout."""
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score

from .science import SLICES as REG_SLICES, majority_vote_direction


REG_GROUP_SLICES = {
    "pos": (0, 2),
    "joint_ang": (2, 9),
    "force": (9, 15),
    "vel": (15, 17),
}


OUTPUT_NAMES = (
    "pos_1", "pos_2",
    "joint_ang_1", "joint_ang_2", "joint_ang_3", "joint_ang_4",
    "joint_ang_5", "joint_ang_6", "joint_ang_7",
    "force_1", "force_2", "force_3",
    "moment_1", "moment_2", "moment_3",
    "vel_1", "vel_2",
)


def compute_group_metrics(Y_true, Y_pred, reg_slices):
    """
    Compute R² and RMSE for each regression output group.

    Inputs must be in original behavioral units,
    not scaled units.
    """

    Y_true = np.asarray(Y_true)
    Y_pred = np.asarray(Y_pred)

    results = {}

    for name, (start, end) in reg_slices.items():
        y_true_group = Y_true[:, start:end]
        y_pred_group = Y_pred[:, start:end]

        r2 = r2_score(
            y_true_group,
            y_pred_group,
            multioutput="uniform_average"
        )

        rmse = np.sqrt(
            mean_squared_error(
                y_true_group,
                y_pred_group
            )
        )

        results[name] = {
            "r2": float(r2),
            "rmse": float(rmse)
        }

    overall_r2 = r2_score(
        Y_true,
        Y_pred,
        multioutput="uniform_average"
    )

    overall_rmse = np.sqrt(
        mean_squared_error(
            Y_true,
            Y_pred
        )
    )

    results["overall"] = {
        "r2": float(overall_r2),
        "rmse": float(overall_rmse)
    }
    return results


def classification_accuracy(y_true, y_pred):
    """
    Simple classification accuracy.
    """

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    return float(np.mean(y_true == y_pred))


def direction_confusion(y_true, y_pred, n_classes=4):
    """
    Compute confusion matrix, row-normalized confusion matrix,
    accuracy, and balanced accuracy.
    """

    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)

    cm = np.zeros((n_classes, n_classes), dtype=np.int64)

    for yt, yp in zip(y_true, y_pred):
        cm[int(yt), int(yp)] += 1

    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = cm / np.maximum(row_sums, 1)

    acc = np.trace(cm) / np.maximum(cm.sum(), 1)
    balanced_acc = np.mean(np.diag(cm_norm))

    return cm, cm_norm, float(acc), float(balanced_acc)


def _safe_single_output_r2(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred shapes differ.")
    if y_true.size < 2:
        return np.nan
    if not np.isfinite(y_true).all() or not np.isfinite(y_pred).all():
        return np.nan
    if np.var(y_true) <= np.finfo(np.float64).eps:
        return np.nan
    return float(r2_score(y_true, y_pred))


def _safe_single_output_pearson_r(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred shapes differ.")
    if y_true.size < 2:
        return np.nan
    if not np.isfinite(y_true).all() or not np.isfinite(y_pred).all():
        return np.nan
    eps = np.finfo(np.float64).eps
    if np.var(y_true) <= eps or np.var(y_pred) <= eps:
        return np.nan
    return float(np.corrcoef(y_true, y_pred)[0, 1])


def _single_output_mae(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred shapes differ.")
    if y_true.size == 0:
        return np.nan
    if not np.isfinite(y_true).all() or not np.isfinite(y_pred).all():
        return np.nan
    return float(np.mean(np.abs(y_true - y_pred)))


def _single_output_rmse(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred shapes differ.")
    if y_true.size == 0:
        return np.nan
    if not np.isfinite(y_true).all() or not np.isfinite(y_pred).all():
        return np.nan
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def _metrics_for_slice(y_true, y_pred, start, end):
    y_true_group = np.asarray(y_true, dtype=np.float64)[:, start:end]
    y_pred_group = np.asarray(y_pred, dtype=np.float64)[:, start:end]
    if y_true_group.shape != y_pred_group.shape:
        raise ValueError("Group metric shapes differ.")
    if y_true_group.shape[0] < 2:
        return {
            "r": np.nan,
            "r2": np.nan,
            "rmse": np.nan,
            "mae": np.nan,
        }

    per_output_r = [
        _safe_single_output_pearson_r(
            y_true_group[:, output_offset],
            y_pred_group[:, output_offset],
        )
        for output_offset in range(y_true_group.shape[1])
    ]

    return {
        "r": float(np.nanmean(per_output_r)),
        "r2": float(
            r2_score(
                y_true_group,
                y_pred_group,
                multioutput="uniform_average",
            )
        ),
        "rmse": float(
            np.sqrt(np.mean((y_true_group - y_pred_group) ** 2))
        ),
        "mae": float(
            np.mean(np.abs(y_true_group - y_pred_group))
        ),
    }


def build_per_output_mode_metrics(
    pred_dict,
    output_names=OUTPUT_NAMES,
    reg_group_slices=REG_GROUP_SLICES,
):
    """Return 34 rows: 17 outputs × active/passive mode."""

    y_true = np.asarray(pred_dict["Y_true"], dtype=np.float64)
    y_pred = np.asarray(pred_dict["Y_pred"], dtype=np.float64)
    modes = np.asarray(pred_dict["mode_true"], dtype=np.int64)
    if y_true.shape != y_pred.shape:
        raise ValueError("Prediction and target shapes differ.")
    if y_true.ndim != 2 or y_true.shape[1] != len(output_names):
        raise ValueError(
            f"Expected [N,{len(output_names)}] outputs, got {y_true.shape}."
        )

    output_to_group = {}
    for group_name, (start, end) in reg_group_slices.items():
        for output_index in range(start, end):
            if output_index in output_to_group:
                raise ValueError("Output assigned to multiple groups.")
            output_to_group[output_index] = group_name
    if set(output_to_group) != set(range(len(output_names))):
        raise ValueError("Regression groups do not cover all outputs exactly once.")

    rows = []
    for mode_value, mode_name in ((0, "active"), (1, "passive")):
        mask = modes == mode_value
        if not np.any(mask):
            raise ValueError(f"No validation samples for mode {mode_name}.")
        for output_index, output_name in enumerate(output_names):
            rows.append({
                "mode": mode_name,
                "mode_value": int(mode_value),
                "output_index": int(output_index),
                "output_name": output_name,
                "group": output_to_group[output_index],
                "n_samples": int(mask.sum()),
                "r": _safe_single_output_pearson_r(
                    y_true[mask, output_index],
                    y_pred[mask, output_index],
                ),
                "r2": _safe_single_output_r2(
                    y_true[mask, output_index],
                    y_pred[mask, output_index],
                ),
                "rmse": _single_output_rmse(
                    y_true[mask, output_index],
                    y_pred[mask, output_index],
                ),
                "mae": _single_output_mae(
                    y_true[mask, output_index],
                    y_pred[mask, output_index],
                ),
            })

    result = pd.DataFrame(rows)
    if len(result) != 2 * len(output_names):
        raise RuntimeError("Per-output metric row count is incorrect.")
    return result


def build_group_mode_metrics(
    pred_dict,
    reg_group_slices=REG_GROUP_SLICES,
):
    """Mode-specific metrics for overall and every regression output group."""

    y_true = np.asarray(pred_dict["Y_true"], dtype=np.float64)
    y_pred = np.asarray(pred_dict["Y_pred"], dtype=np.float64)
    modes = np.asarray(pred_dict["mode_true"], dtype=np.int64)

    metric_slices = {
        "overall": (0, y_true.shape[1]),
        "pos": reg_group_slices["pos"],
        "joint_ang": reg_group_slices["joint_ang"],
        # Architecture uses one combined six-output force/moment group.
        "force_moment": reg_group_slices["force"],
        # These two are reporting-only submetrics; they are not
        # separate regression groups.
        "force_only": (9, 12),
        "moment_only": (12, 15),
        "vel": reg_group_slices["vel"],
    }

    rows = []
    for mode_value, mode_name in ((0, "active"), (1, "passive")):
        mask = modes == mode_value
        if not np.any(mask):
            raise ValueError(f"No validation samples for mode {mode_name}.")
        for group_name, (start, end) in metric_slices.items():
            metrics = _metrics_for_slice(
                y_true[mask],
                y_pred[mask],
                start,
                end,
            )
            rows.append({
                "mode": mode_name,
                "mode_value": int(mode_value),
                "group": group_name,
                "start": int(start),
                "end": int(end),
                "n_outputs": int(end - start),
                "n_samples": int(mask.sum()),
                "r": metrics["r"],
                "r2": metrics["r2"],
                "rmse": metrics["rmse"],
                "mae": metrics["mae"],
            })
    return pd.DataFrame(rows)


def summarize_predictions_for_split(
    pred_dict,
    reg_slices,
    direction_labels,
    expected_samples_per_trial=40,
    use_original_trial_index=True,
    split_name="split",
):
    reg_metrics = compute_group_metrics(
        pred_dict["Y_true"],
        pred_dict["Y_pred"],
        reg_slices,
    )

    n_classes = len(direction_labels)
    _, _, sample_acc, sample_bal_acc = direction_confusion(
        y_true=pred_dict["direction_true"],
        y_pred=pred_dict["direction_pred"],
        n_classes=n_classes,
    )

    mv = majority_vote_direction(
        pred_dict=pred_dict,
        indices=None,
        expected_samples_per_trial=expected_samples_per_trial,
        use_original_trial_index=use_original_trial_index,
    )
    _, _, mv_acc, mv_bal_acc = direction_confusion(
        y_true=mv["y_true"],
        y_pred=mv["y_pred"],
        n_classes=n_classes,
    )

    force_only = _metrics_for_slice(
        pred_dict["Y_true"], pred_dict["Y_pred"], 9, 12
    )
    moment_only = _metrics_for_slice(
        pred_dict["Y_true"], pred_dict["Y_pred"], 12, 15
    )

    row = {
        "split": split_name,
        "n_samples": int(len(pred_dict["direction_true"])),
        "n_trial_entries": int(mv["n_trials"]),
        "overall_r2": reg_metrics["overall"]["r2"],
        "pos_r2": reg_metrics["pos"]["r2"],
        "joint_ang_r2": reg_metrics["joint_ang"]["r2"],
        # Backward-compatible: original force field contains force + moment.
        "force_r2": reg_metrics["force"]["r2"],
        "force_moment_r2": reg_metrics["force"]["r2"],
        "force_only_r2": force_only["r2"],
        "moment_only_r2": moment_only["r2"],
        "vel_r2": reg_metrics["vel"]["r2"],
        "overall_rmse": reg_metrics["overall"]["rmse"],
        "pos_rmse": reg_metrics["pos"]["rmse"],
        "joint_ang_rmse": reg_metrics["joint_ang"]["rmse"],
        "force_rmse": reg_metrics["force"]["rmse"],
        "force_moment_rmse": reg_metrics["force"]["rmse"],
        "force_only_rmse": force_only["rmse"],
        "moment_only_rmse": moment_only["rmse"],
        "vel_rmse": reg_metrics["vel"]["rmse"],
        "sample_dir_acc": sample_acc,
        "sample_dir_bal_acc": sample_bal_acc,
        "trial_mv_dir_acc": mv_acc,
        "trial_mv_dir_bal_acc": mv_bal_acc,
        "mixed_label_groups": int(mv["mixed_label_groups"]),
        "bad_size_groups": int(mv["bad_size_groups"]),
    }

    per_output_df = build_per_output_mode_metrics(pred_dict)
    group_mode_df = build_group_mode_metrics(pred_dict)

    for mode_name in ("active", "passive"):
        mode_rows = group_mode_df[group_mode_df["mode"] == mode_name]
        row[f"{mode_name}_n_samples"] = int(
            mode_rows["n_samples"].iloc[0]
        )
        group_key_map = {
            "overall": "overall",
            "pos": "pos",
            "joint_ang": "joint_ang",
            "force_moment": "force_moment",
            "force_only": "force_only",
            "moment_only": "moment_only",
            "vel": "vel",
        }
        for group_name, output_key in group_key_map.items():
            selected = mode_rows[mode_rows["group"] == group_name]
            if len(selected) != 1:
                raise RuntimeError(
                    f"Missing {mode_name}/{group_name} group metric."
                )
            row[f"{mode_name}_{output_key}_r"] = float(
                selected["r"].iloc[0]
            )
            row[f"{mode_name}_{output_key}_r2"] = float(
                selected["r2"].iloc[0]
            )
            row[f"{mode_name}_{output_key}_rmse"] = float(
                selected["rmse"].iloc[0]
            )
            row[f"{mode_name}_{output_key}_mae"] = float(
                selected["mae"].iloc[0]
            )

        # Backward-compatible aliases: previous CSVs used force for the
        # combined six-dimensional force/moment field.
        row[f"{mode_name}_force_r"] = row[
            f"{mode_name}_force_moment_r"
        ]
        row[f"{mode_name}_force_r2"] = row[
            f"{mode_name}_force_moment_r2"
        ]
        row[f"{mode_name}_force_rmse"] = row[
            f"{mode_name}_force_moment_rmse"
        ]
        row[f"{mode_name}_force_mae"] = row[
            f"{mode_name}_force_moment_mae"
        ]

        mode_value = 0 if mode_name == "active" else 1
        mode_idx = np.where(pred_dict["mode_true"] == mode_value)[0]
        row[f"{mode_name}_dir_acc"] = classification_accuracy(
            pred_dict["direction_true"][mode_idx],
            pred_dict["direction_pred"][mode_idx],
        )

        mode_outputs = per_output_df[per_output_df["mode"] == mode_name]
        for _, output_row in mode_outputs.iterrows():
            prefix = f"{mode_name}_{output_row['output_name']}"
            row[f"{prefix}_r"] = float(output_row["r"])
            row[f"{prefix}_r2"] = float(output_row["r2"])
            row[f"{prefix}_rmse"] = float(output_row["rmse"])
            row[f"{prefix}_mae"] = float(output_row["mae"])

    return row


def _direction_artifact_frames(
    pred_dict,
    n_classes,
    expected_samples_per_trial,
):
    direction_true = np.asarray(
        pred_dict["direction_true"], dtype=np.int64
    )
    direction_pred = np.asarray(
        pred_dict["direction_pred"], dtype=np.int64
    )
    modes = np.asarray(pred_dict["mode_true"], dtype=np.int64)
    sessions_array = np.asarray(
        pred_dict["session_id"], dtype=np.int64
    )
    time_bins = np.asarray(
        pred_dict["time_bin"], dtype=np.int64
    )

    sample_cm, sample_cm_norm, sample_acc, sample_bal_acc = (
        direction_confusion(
            direction_true,
            direction_pred,
            n_classes=n_classes,
        )
    )

    majority_vote = majority_vote_direction(
        pred_dict=pred_dict,
        indices=None,
        expected_samples_per_trial=expected_samples_per_trial,
        use_original_trial_index=True,
    )
    trial_cm, trial_cm_norm, trial_acc, trial_bal_acc = (
        direction_confusion(
            majority_vote["y_true"],
            majority_vote["y_pred"],
            n_classes=n_classes,
        )
    )

    metric_rows = [
        {
            "scope": "sample_all",
            "mode": "all",
            "session_id": -1,
            "time_bin": -1,
            "n": int(direction_true.size),
            "accuracy": float(sample_acc),
            "balanced_accuracy": float(sample_bal_acc),
        },
        {
            "scope": "trial_majority_vote_all",
            "mode": "all",
            "session_id": -1,
            "time_bin": -1,
            "n": int(majority_vote["n_trials"]),
            "accuracy": float(trial_acc),
            "balanced_accuracy": float(trial_bal_acc),
        },
    ]

    for mode_value, mode_name in ((0, "active"), (1, "passive")):
        mode_mask = modes == mode_value
        _, _, accuracy, balanced_accuracy = direction_confusion(
            direction_true[mode_mask],
            direction_pred[mode_mask],
            n_classes=n_classes,
        )
        metric_rows.append({
            "scope": "sample_mode",
            "mode": mode_name,
            "session_id": -1,
            "time_bin": -1,
            "n": int(mode_mask.sum()),
            "accuracy": float(accuracy),
            "balanced_accuracy": float(balanced_accuracy),
        })

        for time_bin_value in sorted(
            np.unique(time_bins[mode_mask]).tolist()
        ):
            mask = mode_mask & (time_bins == time_bin_value)
            _, _, accuracy, balanced_accuracy = direction_confusion(
                direction_true[mask],
                direction_pred[mask],
                n_classes=n_classes,
            )
            metric_rows.append({
                "scope": "sample_mode_time_bin",
                "mode": mode_name,
                "session_id": -1,
                "time_bin": int(time_bin_value),
                "n": int(mask.sum()),
                "accuracy": float(accuracy),
                "balanced_accuracy": float(balanced_accuracy),
            })

        for session_id in sorted(
            np.unique(sessions_array[mode_mask]).tolist()
        ):
            mask = mode_mask & (sessions_array == session_id)
            _, _, accuracy, balanced_accuracy = direction_confusion(
                direction_true[mask],
                direction_pred[mask],
                n_classes=n_classes,
            )
            metric_rows.append({
                "scope": "sample_mode_session",
                "mode": mode_name,
                "session_id": int(session_id),
                "time_bin": -1,
                "n": int(mask.sum()),
                "accuracy": float(accuracy),
                "balanced_accuracy": float(balanced_accuracy),
            })

    confusion_rows = []
    for scope, cm, cm_norm in (
        ("sample", sample_cm, sample_cm_norm),
        ("trial_majority_vote", trial_cm, trial_cm_norm),
    ):
        for true_class in range(n_classes):
            for predicted_class in range(n_classes):
                confusion_rows.append({
                    "scope": scope,
                    "true_class": int(true_class),
                    "predicted_class": int(predicted_class),
                    "count": int(cm[true_class, predicted_class]),
                    "row_fraction": float(
                        cm_norm[true_class, predicted_class]
                    ),
                })

    trial_prediction_df = pd.DataFrame({
        "direction_true": majority_vote["y_true"],
        "direction_pred": majority_vote["y_pred"],
    })

    return (
        pd.DataFrame(metric_rows),
        pd.DataFrame(confusion_rows),
        trial_prediction_df,
    )


def _trial_bootstrap_primary_metrics(pred_dict, n_bootstrap, seed, *, include_mode_groups=False):
    groups = {}
    for i in range(len(pred_dict["mode_true"])):
        key = (
            int(pred_dict["session_id"][i]),
            int(pred_dict["original_trial_index"][i]),
            int(pred_dict["mode_true"][i]),
        )
        groups.setdefault(key, []).append(i)
    for key, indices in groups.items():
        if len(indices) != 40:
            raise RuntimeError(f"Bootstrap group {key} has {len(indices)} rows.")

    by_mode = {
        0: [np.asarray(v, dtype=np.int64) for k, v in groups.items() if k[2] == 0],
        1: [np.asarray(v, dtype=np.int64) for k, v in groups.items() if k[2] == 1],
    }
    rng = np.random.default_rng(int(seed))
    rows = []

    def metric_set(indices):
        yt = pred_dict["Y_true"][indices]
        yp = pred_dict["Y_pred"][indices]
        gm = compute_group_metrics(yt, yp, REG_SLICES)
        return {
            "overall_r2": gm["overall"]["r2"],
            "pos_r2": gm["pos"]["r2"],
            "joint_ang_r2": gm["joint_ang"]["r2"],
            "force_moment_r2": gm["force"]["r2"],
            "vel_r2": gm["vel"]["r2"],
        }

    for bootstrap_id in range(int(n_bootstrap)):
        sampled = {}
        for mode_value in (0, 1):
            pools = by_mode[mode_value]
            draw = rng.integers(0, len(pools), size=len(pools))
            sampled[mode_value] = np.concatenate([pools[j] for j in draw])
        combined = np.concatenate([sampled[0], sampled[1]])
        all_metrics = metric_set(combined)
        active_metrics = metric_set(sampled[0])
        passive_metrics = metric_set(sampled[1])
        rows.append({
            "bootstrap_id": bootstrap_id + 1,
            **all_metrics,
            "active_overall_r2": active_metrics["overall_r2"],
            "passive_overall_r2": passive_metrics["overall_r2"],
            "mode_balanced_overall_r2": 0.5 * (
                active_metrics["overall_r2"] + passive_metrics["overall_r2"]
            ),
        })
        if include_mode_groups:
            for mode, metrics in (("active", active_metrics), ("passive", passive_metrics)):
                rows[-1].update({f"{mode}_{name}": value for name, value in metrics.items()
                                 if name != "overall_r2"})
    samples = pd.DataFrame(rows)
    ci_rows = []
    names = [
        "overall_r2", "mode_balanced_overall_r2",
        "active_overall_r2", "passive_overall_r2",
        "pos_r2", "joint_ang_r2", "force_moment_r2", "vel_r2",
    ]
    if include_mode_groups:
        names.extend(f"{mode}_{group}_r2" for mode in ("active", "passive")
                     for group in ("pos", "joint_ang", "force_moment", "vel"))
    for metric in names:
        values = samples[metric].to_numpy(dtype=np.float64)
        ci_rows.append({
            "metric": metric,
            "bootstrap_mean": float(np.mean(values)),
            "ci_2_5": float(np.quantile(values, 0.025)),
            "ci_97_5": float(np.quantile(values, 0.975)),
            "n_bootstrap": int(n_bootstrap),
            "bootstrap_unit": "trial_entry_stratified_by_mode",
        })
    return samples, pd.DataFrame(ci_rows)
