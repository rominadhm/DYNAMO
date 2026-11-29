#!/usr/bin/env python3
"""
Post-hoc statistical analysis of LOCKED DYNAMO/F4 and classical-baseline
fixed-holdout predictions.

This script NEVER loads a model checkpoint, NEVER performs inference, and NEVER
trains/refits a model. It only analyzes predictions already saved during the
single fixed-holdout evaluation.

Outputs
-------
- audit.json
- run_manifest.json
- direction_trial_predictions_joined.csv
- direction_bootstrap_summary.csv
- direction_bootstrap_samples.npz
- paired_r2_bootstrap_summary.csv
- paired_r2_bootstrap_samples.npz
- mcnemar_direction.csv
- manuscript_ready_summary.csv

Example
-------
python DYNAMO_locked_holdout_posthoc_analysis.py \
  --f4-zip F4_RESULTS_TESTt.zip \
  --baseline-zip final_refit_and_test.zip \
  --output-dir DYNAMO_POSTHOC_LOCKED \
  --n-bootstrap 10000 \
  --seed 20260804
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd
import scipy
from scipy.stats import binomtest


MODEL_ORDER = ("F4", "mode_informed", "mode_specific")
GROUPS: Mapping[str, np.ndarray] = {
    "overall": np.arange(17, dtype=int),
    "position": np.arange(0, 2, dtype=int),
    "joint_angles": np.arange(2, 9, dtype=int),
    "force_moment": np.arange(9, 15, dtype=int),
    "velocity": np.arange(15, 17, dtype=int),
}
DIRECTION_CLASSES = np.array([0, 1, 2, 3], dtype=int)


@dataclass(frozen=True)
class PredictionData:
    name: str
    y_true: np.ndarray
    y_pred: np.ndarray
    direction_true: np.ndarray
    direction_pred: np.ndarray
    direction_score: np.ndarray
    mode: np.ndarray
    session: np.ndarray
    original_trial_index: np.ndarray
    time_bin: np.ndarray
    output_names: np.ndarray


@dataclass(frozen=True)
class TrialStats:
    keys: pd.DataFrame
    n_per_trial: np.ndarray
    sum_y: np.ndarray
    sum_y2: np.ndarray
    sse_by_model: Dict[str, np.ndarray]


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            block = f.read(chunk_size)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def json_dump(path: Path, obj: object) -> None:
    path.write_text(json.dumps(obj, indent=2, sort_keys=True), encoding="utf-8")


def _find_member(zf: zipfile.ZipFile, suffix: str) -> str:
    matches = [n for n in zf.namelist() if n.replace("\\", "/").endswith(suffix)]
    if len(matches) != 1:
        raise RuntimeError(
            f"Expected exactly one ZIP member ending with {suffix!r}; found {len(matches)}: {matches[:10]}"
        )
    return matches[0]


def extract_prediction_npz(zip_path: Path, suffix: str, temp_root: Path) -> Path:
    with zipfile.ZipFile(zip_path, "r") as zf:
        member = _find_member(zf, suffix)
        safe_name = suffix.strip("/").replace("/", "__")
        destination = temp_root / safe_name
        with zf.open(member, "r") as src, destination.open("wb") as dst:
            while True:
                chunk = src.read(1024 * 1024)
                if not chunk:
                    break
                dst.write(chunk)
    return destination


def _require_array(z: np.lib.npyio.NpzFile, key: str) -> np.ndarray:
    if key not in z.files:
        raise KeyError(f"Required array {key!r} is absent. Available keys: {z.files}")
    return np.asarray(z[key])


def load_prediction_npz(name: str, path: Path) -> PredictionData:
    with np.load(path, allow_pickle=False) as z:
        y_true = _require_array(z, "Y_true").astype(np.float64, copy=False)
        y_pred = _require_array(z, "Y_pred").astype(np.float64, copy=False)
        direction_true = _require_array(z, "direction_true").astype(np.int64, copy=False)
        direction_pred = _require_array(z, "direction_pred").astype(np.int64, copy=False)
        mode = _require_array(z, "mode_true").astype(np.int64, copy=False)
        session = _require_array(z, "session_id").astype(np.int64, copy=False)
        original_trial_index = _require_array(z, "original_trial_index").astype(np.int64, copy=False)
        time_bin = _require_array(z, "time_bin").astype(np.int64, copy=False)

        if "direction_logits" in z.files:
            direction_score = np.asarray(z["direction_logits"], dtype=np.float64)
        elif "direction_proba" in z.files:
            direction_score = np.asarray(z["direction_proba"], dtype=np.float64)
        else:
            raise KeyError(f"{name}: neither direction_logits nor direction_proba was found")

        if "output_names" in z.files:
            output_names = np.asarray(z["output_names"]).astype(str)
        else:
            output_names = np.array(
                [
                    "pos_1", "pos_2",
                    *[f"joint_ang_{i}" for i in range(1, 8)],
                    *[f"force_{i}" for i in range(1, 4)],
                    *[f"moment_{i}" for i in range(1, 4)],
                    "vel_1", "vel_2",
                ],
                dtype=str,
            )

    n = y_true.shape[0]
    expected_1d = {
        "direction_true": direction_true,
        "direction_pred": direction_pred,
        "mode": mode,
        "session": session,
        "original_trial_index": original_trial_index,
        "time_bin": time_bin,
    }
    if y_true.shape != (n, 17) or y_pred.shape != (n, 17):
        raise ValueError(f"{name}: expected Y arrays of shape (n,17); got {y_true.shape}, {y_pred.shape}")
    if direction_score.shape != (n, 4):
        raise ValueError(f"{name}: expected direction score shape (n,4); got {direction_score.shape}")
    for key, arr in expected_1d.items():
        if arr.shape != (n,):
            raise ValueError(f"{name}: {key} has shape {arr.shape}; expected {(n,)}")
    if output_names.shape != (17,):
        raise ValueError(f"{name}: output_names has shape {output_names.shape}; expected (17,)")

    return PredictionData(
        name=name,
        y_true=y_true,
        y_pred=y_pred,
        direction_true=direction_true,
        direction_pred=direction_pred,
        direction_score=direction_score,
        mode=mode,
        session=session,
        original_trial_index=original_trial_index,
        time_bin=time_bin,
        output_names=output_names,
    )


def sort_prediction_data(data: PredictionData) -> PredictionData:
    order = np.lexsort((data.time_bin, data.mode, data.original_trial_index, data.session))
    return PredictionData(
        name=data.name,
        y_true=data.y_true[order],
        y_pred=data.y_pred[order],
        direction_true=data.direction_true[order],
        direction_pred=data.direction_pred[order],
        direction_score=data.direction_score[order],
        mode=data.mode[order],
        session=data.session[order],
        original_trial_index=data.original_trial_index[order],
        time_bin=data.time_bin[order],
        output_names=data.output_names.copy(),
    )


def validate_alignment(data_by_model: Mapping[str, PredictionData]) -> Dict[str, object]:
    ref = data_by_model["F4"]
    audit: Dict[str, object] = {
        "n_samples": int(ref.y_true.shape[0]),
        "n_outputs": int(ref.y_true.shape[1]),
        "output_names": ref.output_names.tolist(),
        "models": {},
    }
    key_ref = np.column_stack(
        [ref.session, ref.original_trial_index, ref.mode, ref.time_bin]
    )
    for name, data in data_by_model.items():
        key = np.column_stack([data.session, data.original_trial_index, data.mode, data.time_bin])
        checks = {
            "shape_y_true": list(data.y_true.shape),
            "shape_y_pred": list(data.y_pred.shape),
            "shape_direction_score": list(data.direction_score.shape),
            "keys_equal_to_f4": bool(np.array_equal(key, key_ref)),
            "y_true_equal_to_f4": bool(np.allclose(data.y_true, ref.y_true, rtol=0.0, atol=1e-6)),
            "direction_true_equal_to_f4": bool(np.array_equal(data.direction_true, ref.direction_true)),
            "output_names_equal_to_f4": bool(np.array_equal(data.output_names, ref.output_names)),
            "finite_y_true": bool(np.isfinite(data.y_true).all()),
            "finite_y_pred": bool(np.isfinite(data.y_pred).all()),
            "finite_direction_score": bool(np.isfinite(data.direction_score).all()),
        }
        audit["models"][name] = checks
        if not all(
            checks[k]
            for k in (
                "keys_equal_to_f4",
                "y_true_equal_to_f4",
                "direction_true_equal_to_f4",
                "finite_y_true",
                "finite_y_pred",
                "finite_direction_score",
            )
        ):
            raise RuntimeError(f"Alignment/integrity check failed for {name}: {checks}")

    key_df = pd.DataFrame(
        {
            "session_id": ref.session,
            "original_trial_index": ref.original_trial_index,
            "mode": ref.mode,
            "time_bin": ref.time_bin,
        }
    )
    trial_sizes = key_df.groupby(
        ["session_id", "original_trial_index", "mode"], sort=True
    ).size()
    direction_nunique = pd.DataFrame(
        {
            "session_id": ref.session,
            "original_trial_index": ref.original_trial_index,
            "mode": ref.mode,
            "direction_true": ref.direction_true,
        }
    ).groupby(["session_id", "original_trial_index", "mode"])["direction_true"].nunique()
    time_lists = key_df.groupby(
        ["session_id", "original_trial_index", "mode"], sort=True
    )["time_bin"].apply(lambda x: tuple(x.tolist()))
    expected_times = tuple(range(20, 60))

    audit.update(
        {
            "n_trial_entries": int(trial_sizes.size),
            "n_active_trial_entries": int((trial_sizes.reset_index()["mode"] == 0).sum()),
            "n_passive_trial_entries": int((trial_sizes.reset_index()["mode"] == 1).sum()),
            "all_trials_have_40_time_points": bool((trial_sizes == 40).all()),
            "all_trials_have_constant_direction_label": bool((direction_nunique == 1).all()),
            "all_trials_have_time_bins_20_to_59": bool(all(v == expected_times for v in time_lists)),
        }
    )
    if audit["n_trial_entries"] != 270:
        raise RuntimeError(f"Expected 270 trial entries; found {audit['n_trial_entries']}")
    if not audit["all_trials_have_40_time_points"]:
        raise RuntimeError("At least one trial does not contain exactly 40 prediction times")
    if not audit["all_trials_have_constant_direction_label"]:
        raise RuntimeError("At least one trial contains mixed direction labels")
    if not audit["all_trials_have_time_bins_20_to_59"]:
        raise RuntimeError("At least one trial does not contain ordered time bins 20..59")
    return audit


def majority_vote_with_score(pred: np.ndarray, score: np.ndarray) -> Tuple[int, bool]:
    counts = np.bincount(pred.astype(int), minlength=4)
    winners = np.flatnonzero(counts == counts.max())
    if winners.size == 1:
        return int(winners[0]), False
    summed = score.sum(axis=0)
    tied_scores = summed[winners]
    # np.argmax deterministically selects the first class if summed scores also tie.
    return int(winners[int(np.argmax(tied_scores))]), True


def build_trial_direction_table(data_by_model: Mapping[str, PredictionData]) -> pd.DataFrame:
    ref = data_by_model["F4"]
    key_df = pd.DataFrame(
        {
            "session_id": ref.session,
            "original_trial_index": ref.original_trial_index,
            "mode": ref.mode,
            "time_bin": ref.time_bin,
            "direction_true": ref.direction_true,
        }
    )
    grouped_indices = key_df.groupby(
        ["session_id", "original_trial_index", "mode"], sort=True
    ).indices

    rows: List[Dict[str, object]] = []
    for (session, original_trial, mode), idx_raw in grouped_indices.items():
        idx = np.asarray(idx_raw, dtype=int)
        idx = idx[np.argsort(ref.time_bin[idx], kind="stable")]
        true_values = np.unique(ref.direction_true[idx])
        if true_values.size != 1 or idx.size != 40:
            raise RuntimeError("Invalid trial group encountered during direction aggregation")
        row: Dict[str, object] = {
            "group_key": f"S{int(session)}_orig{int(original_trial)}_M{int(mode)}",
            "session_id": int(session),
            "original_trial_index": int(original_trial),
            "mode": int(mode),
            "mode_label": "active" if int(mode) == 0 else "passive",
            "direction_true": int(true_values[0]),
            "n_time_points": int(idx.size),
        }
        for name in MODEL_ORDER:
            d = data_by_model[name]
            vote, tied = majority_vote_with_score(d.direction_pred[idx], d.direction_score[idx])
            row[f"{name}_direction_pred"] = vote
            row[f"{name}_correct"] = bool(vote == int(true_values[0]))
            row[f"{name}_tie_resolved"] = bool(tied)
        rows.append(row)

    out = pd.DataFrame(rows).sort_values(
        ["session_id", "original_trial_index", "mode"], kind="stable"
    ).reset_index(drop=True)
    if out.shape[0] != 270:
        raise RuntimeError(f"Expected 270 trial rows; found {out.shape[0]}")
    return out


def balanced_accuracy_fixed_classes(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    recalls = []
    for c in DIRECTION_CLASSES:
        mask = y_true == c
        if mask.any():
            recalls.append(float(np.mean(y_pred[mask] == c)))
    return float(np.mean(recalls)) if recalls else float("nan")


def direction_metrics(df: pd.DataFrame, model: str, indices: np.ndarray) -> Tuple[float, float]:
    sub = df.iloc[indices]
    y = sub["direction_true"].to_numpy(dtype=int)
    p = sub[f"{model}_direction_pred"].to_numpy(dtype=int)
    return float(np.mean(y == p)), balanced_accuracy_fixed_classes(y, p)


def bootstrap_direction(
    trial_df: pd.DataFrame,
    n_bootstrap: int,
    seed: int,
) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
    """Bootstrap trial-level direction metrics using vectorized resampling."""
    rng = np.random.default_rng(seed)
    summary_rows: List[Dict[str, object]] = []
    samples: Dict[str, np.ndarray] = {}

    scopes: List[Tuple[str, np.ndarray, bool]] = [
        ("overall", np.arange(len(trial_df), dtype=int), True),
        ("active", np.flatnonzero(trial_df["mode"].to_numpy() == 0), False),
        ("passive", np.flatnonzero(trial_df["mode"].to_numpy() == 1), False),
    ]
    for session in sorted(trial_df["session_id"].unique()):
        sidx = np.flatnonzero(trial_df["session_id"].to_numpy() == session)
        smode = trial_df.iloc[sidx]["mode"].to_numpy(dtype=int)
        scopes.append((f"session_{int(session)}_overall", sidx, True))
        scopes.append((f"session_{int(session)}_active", sidx[smode == 0], False))
        scopes.append((f"session_{int(session)}_passive", sidx[smode == 1], False))

    for scope_name, base_indices, stratify_mode in scopes:
        if base_indices.size == 0:
            continue
        sub = trial_df.iloc[base_indices].reset_index(drop=True)
        y = sub["direction_true"].to_numpy(dtype=int)
        mode = sub["mode"].to_numpy(dtype=int)
        n_scope = len(sub)

        if stratify_mode and np.any(mode == 0) and np.any(mode == 1):
            local_a = np.flatnonzero(mode == 0)
            local_p = np.flatnonzero(mode == 1)
            draw_a = local_a[rng.integers(0, len(local_a), size=(n_bootstrap, len(local_a)))]
            draw_p = local_p[rng.integers(0, len(local_p), size=(n_bootstrap, len(local_p)))]
            draws = np.concatenate([draw_a, draw_p], axis=1)
            used_stratification = True
        else:
            draws = rng.integers(0, n_scope, size=(n_bootstrap, n_scope))
            used_stratification = False

        y_draw = y[draws]
        for model in MODEL_ORDER:
            p = sub[f"{model}_direction_pred"].to_numpy(dtype=int)
            correct = (p == y).astype(np.float64)
            boot_acc = correct[draws].mean(axis=1)

            recall_columns = []
            for c in DIRECTION_CLASSES:
                class_mask = (y == c).astype(np.int64)
                denom = class_mask[draws].sum(axis=1)
                numer = (class_mask * correct)[draws].sum(axis=1)
                recall = np.full(n_bootstrap, np.nan, dtype=np.float64)
                valid = denom > 0
                recall[valid] = numer[valid] / denom[valid]
                recall_columns.append(recall)
            boot_bal = np.nanmean(np.column_stack(recall_columns), axis=1)

            point_acc = float(correct.mean())
            point_bal = balanced_accuracy_fixed_classes(y, p)
            key_acc = f"{model}__{scope_name}__accuracy"
            key_bal = f"{model}__{scope_name}__balanced_accuracy"
            samples[key_acc] = boot_acc
            samples[key_bal] = boot_bal

            for metric_name, point, vals in (
                ("accuracy", point_acc, boot_acc),
                ("balanced_accuracy", point_bal, boot_bal),
            ):
                summary_rows.append(
                    {
                        "model": model,
                        "scope": scope_name,
                        "metric": metric_name,
                        "n_trials": int(n_scope),
                        "point_estimate": point,
                        "bootstrap_mean": float(np.mean(vals)),
                        "bootstrap_sd": float(np.std(vals, ddof=1)),
                        "ci95_low": float(np.percentile(vals, 2.5)),
                        "ci95_high": float(np.percentile(vals, 97.5)),
                        "n_bootstrap": int(n_bootstrap),
                        "bootstrap_seed": int(seed),
                        "stratified_by_mode": bool(used_stratification),
                    }
                )

    return pd.DataFrame(summary_rows), samples


def build_trial_stats(data_by_model: Mapping[str, PredictionData]) -> TrialStats:
    ref = data_by_model["F4"]
    df = pd.DataFrame(
        {
            "session_id": ref.session,
            "original_trial_index": ref.original_trial_index,
            "mode": ref.mode,
        }
    )
    grouped = df.groupby(["session_id", "original_trial_index", "mode"], sort=True).indices
    key_rows: List[Dict[str, int]] = []
    n_rows: List[int] = []
    sum_y_rows: List[np.ndarray] = []
    sum_y2_rows: List[np.ndarray] = []
    sse_rows: Dict[str, List[np.ndarray]] = {name: [] for name in MODEL_ORDER}

    for (session, original_trial, mode), idx_raw in grouped.items():
        idx = np.asarray(idx_raw, dtype=int)
        y = ref.y_true[idx]
        key_rows.append(
            {
                "session_id": int(session),
                "original_trial_index": int(original_trial),
                "mode": int(mode),
            }
        )
        n_rows.append(int(idx.size))
        sum_y_rows.append(y.sum(axis=0))
        sum_y2_rows.append(np.square(y).sum(axis=0))
        for name in MODEL_ORDER:
            residual = y - data_by_model[name].y_pred[idx]
            sse_rows[name].append(np.square(residual).sum(axis=0))

    return TrialStats(
        keys=pd.DataFrame(key_rows),
        n_per_trial=np.asarray(n_rows, dtype=np.int64),
        sum_y=np.vstack(sum_y_rows),
        sum_y2=np.vstack(sum_y2_rows),
        sse_by_model={name: np.vstack(rows) for name, rows in sse_rows.items()},
    )


def r2_outputs_from_trial_draw(stats: TrialStats, model: str, draw: np.ndarray) -> np.ndarray:
    n = float(stats.n_per_trial[draw].sum())
    sy = stats.sum_y[draw].sum(axis=0)
    sy2 = stats.sum_y2[draw].sum(axis=0)
    sse = stats.sse_by_model[model][draw].sum(axis=0)
    tss = sy2 - np.square(sy) / n
    if np.any(tss <= 0):
        raise RuntimeError("Non-positive TSS encountered in bootstrap draw")
    return 1.0 - sse / tss


def aggregate_r2(r2_outputs: np.ndarray, group: str) -> float:
    return float(np.mean(r2_outputs[GROUPS[group]]))


def compute_r2_metrics_for_draw(
    stats: TrialStats,
    model: str,
    active_draw: np.ndarray,
    passive_draw: np.ndarray,
) -> Dict[str, float]:
    all_draw = np.concatenate([active_draw, passive_draw])
    r2_all = r2_outputs_from_trial_draw(stats, model, all_draw)
    r2_a = r2_outputs_from_trial_draw(stats, model, active_draw)
    r2_p = r2_outputs_from_trial_draw(stats, model, passive_draw)
    metrics = {
        "overall": aggregate_r2(r2_all, "overall"),
        "mode_balanced_overall": 0.5 * (
            aggregate_r2(r2_a, "overall") + aggregate_r2(r2_p, "overall")
        ),
        "active_overall": aggregate_r2(r2_a, "overall"),
        "passive_overall": aggregate_r2(r2_p, "overall"),
        "position": aggregate_r2(r2_all, "position"),
        "joint_angles": aggregate_r2(r2_all, "joint_angles"),
        "force_moment": aggregate_r2(r2_all, "force_moment"),
        "velocity": aggregate_r2(r2_all, "velocity"),
    }
    for mode, values in (("active", r2_a), ("passive", r2_p)):
        for group in GROUPS:
            if group != "overall":
                metrics[f"{mode}_{group}"] = aggregate_r2(values, group)
    return metrics


def paired_regression_bootstrap(
    stats: TrialStats,
    n_bootstrap: int,
    seed: int,
) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    mode = stats.keys["mode"].to_numpy(dtype=int)
    active_idx = np.flatnonzero(mode == 0)
    passive_idx = np.flatnonzero(mode == 1)
    point_by_model = {
        name: compute_r2_metrics_for_draw(stats, name, active_idx, passive_idx)
        for name in MODEL_ORDER
    }
    metric_names = tuple(point_by_model["F4"])
    samples: Dict[str, np.ndarray] = {}
    summary_rows: List[Dict[str, object]] = []

    for baseline in ("mode_informed", "mode_specific"):
        delta_arrays = {metric: np.empty(n_bootstrap, dtype=np.float64) for metric in metric_names}
        for b in range(n_bootstrap):
            draw_a = rng.choice(active_idx, size=active_idx.size, replace=True)
            draw_p = rng.choice(passive_idx, size=passive_idx.size, replace=True)
            f4m = compute_r2_metrics_for_draw(stats, "F4", draw_a, draw_p)
            bm = compute_r2_metrics_for_draw(stats, baseline, draw_a, draw_p)
            for metric in metric_names:
                delta_arrays[metric][b] = f4m[metric] - bm[metric]

        for metric in metric_names:
            vals = delta_arrays[metric]
            point_delta = point_by_model["F4"][metric] - point_by_model[baseline][metric]
            n_nonpos = int(np.count_nonzero(vals <= 0.0))
            n_nonneg = int(np.count_nonzero(vals >= 0.0))
            p_two_sided = min(
                1.0,
                2.0 * min((n_nonpos + 1) / (n_bootstrap + 1), (n_nonneg + 1) / (n_bootstrap + 1)),
            )
            key = f"F4_minus_{baseline}__{metric}"
            samples[key] = vals
            summary_rows.append(
                {
                    "comparison": f"F4 - {baseline}",
                    "baseline": baseline,
                    "metric": metric,
                    "f4_point_r2": point_by_model["F4"][metric],
                    "baseline_point_r2": point_by_model[baseline][metric],
                    "point_delta_r2": point_delta,
                    "bootstrap_mean_delta_r2": float(np.mean(vals)),
                    "bootstrap_sd_delta_r2": float(np.std(vals, ddof=1)),
                    "ci95_low": float(np.percentile(vals, 2.5)),
                    "ci95_high": float(np.percentile(vals, 97.5)),
                    "bootstrap_p_two_sided": float(p_two_sided),
                    "n_bootstrap": int(n_bootstrap),
                    "bootstrap_seed": int(seed),
                    "paired_resampling": True,
                    "stratified_by_mode": True,
                }
            )

    return pd.DataFrame(summary_rows), samples


def mcnemar_table(trial_df: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    scopes = {
        "overall": np.ones(len(trial_df), dtype=bool),
        "active": trial_df["mode"].to_numpy(dtype=int) == 0,
        "passive": trial_df["mode"].to_numpy(dtype=int) == 1,
    }
    for baseline in ("mode_informed", "mode_specific"):
        for scope, mask in scopes.items():
            f4_correct = trial_df.loc[mask, "F4_correct"].to_numpy(dtype=bool)
            b_correct = trial_df.loc[mask, f"{baseline}_correct"].to_numpy(dtype=bool)
            only_f4 = int(np.count_nonzero(f4_correct & ~b_correct))
            only_baseline = int(np.count_nonzero(~f4_correct & b_correct))
            discordant = only_f4 + only_baseline
            p = 1.0 if discordant == 0 else float(
                binomtest(min(only_f4, only_baseline), n=discordant, p=0.5, alternative="two-sided").pvalue
            )
            f4_acc = float(np.mean(f4_correct))
            b_acc = float(np.mean(b_correct))
            rows.append(
                {
                    "comparison": f"F4 vs {baseline}",
                    "baseline": baseline,
                    "scope": scope,
                    "n_trials": int(mask.sum()),
                    "both_correct": int(np.count_nonzero(f4_correct & b_correct)),
                    "f4_only_correct": only_f4,
                    "baseline_only_correct": only_baseline,
                    "both_incorrect": int(np.count_nonzero(~f4_correct & ~b_correct)),
                    "f4_accuracy": f4_acc,
                    "baseline_accuracy": b_acc,
                    "accuracy_difference_f4_minus_baseline": f4_acc - b_acc,
                    "exact_mcnemar_p": p,
                }
            )
    return pd.DataFrame(rows)


def save_npz(path: Path, arrays: Mapping[str, np.ndarray]) -> None:
    # NPZ keys cannot safely include arbitrary punctuation; current keys use only underscores/hyphens.
    np.savez_compressed(path, **arrays)


def manuscript_ready_summary(
    direction_summary: pd.DataFrame,
    paired_summary: pd.DataFrame,
    mcnemar: pd.DataFrame,
) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for scope in ("overall", "active", "passive"):
        row = direction_summary[
            (direction_summary["model"] == "F4")
            & (direction_summary["scope"] == scope)
            & (direction_summary["metric"] == "accuracy")
        ].iloc[0]
        rows.append(
            {
                "analysis": "F4 trial-majority direction",
                "scope_or_metric": scope,
                "estimate": row["point_estimate"],
                "ci95_low": row["ci95_low"],
                "ci95_high": row["ci95_high"],
                "p_value": np.nan,
            }
        )
    for metric in (
        "overall",
        "mode_balanced_overall",
        "active_overall",
        "passive_overall",
        "position",
        "joint_angles",
        "force_moment",
        "velocity",
    ):
        row = paired_summary[
            (paired_summary["baseline"] == "mode_specific")
            & (paired_summary["metric"] == metric)
        ].iloc[0]
        rows.append(
            {
                "analysis": "Paired R2: F4 - mode-specific PLSR",
                "scope_or_metric": metric,
                "estimate": row["point_delta_r2"],
                "ci95_low": row["ci95_low"],
                "ci95_high": row["ci95_high"],
                "p_value": row["bootstrap_p_two_sided"],
            }
        )
    for scope in ("overall", "active", "passive"):
        row = mcnemar[
            (mcnemar["baseline"] == "mode_specific") & (mcnemar["scope"] == scope)
        ].iloc[0]
        rows.append(
            {
                "analysis": "Direction McNemar: F4 vs mode-specific logistic",
                "scope_or_metric": scope,
                "estimate": row["accuracy_difference_f4_minus_baseline"],
                "ci95_low": np.nan,
                "ci95_high": np.nan,
                "p_value": row["exact_mcnemar_p"],
            }
        )
    return pd.DataFrame(rows)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Analyze locked F4 and baseline holdout predictions without model reruns."
    )
    p.add_argument("--f4-zip", type=Path, required=True, help="Path to F4_RESULTS_TESTt.zip")
    direction = p.add_mutually_exclusive_group()
    direction.add_argument("--direction-zip", type=Path, help="Archive containing dir_test/result2.zip")
    direction.add_argument("--direction-npz", type=Path, help="Extracted final D025/PW100 direction predictions")
    p.add_argument(
        "--baseline-zip", type=Path, required=True, help="Path to final_refit_and_test.zip"
    )
    p.add_argument("--output-dir", type=Path, required=True, help="New or existing output directory")
    p.add_argument("--n-bootstrap", type=int, default=10000, help="Bootstrap replicates (default: 10000)")
    p.add_argument("--seed", type=int, default=20260804, help="Random seed (default: 20260804)")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    f4_zip = args.f4_zip.expanduser().resolve()
    baseline_zip = args.baseline_zip.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    final_direction = args.direction_zip is not None or args.direction_npz is not None

    if not f4_zip.is_file():
        raise FileNotFoundError(f"F4 ZIP not found: {f4_zip}")
    if not baseline_zip.is_file():
        raise FileNotFoundError(f"Baseline ZIP not found: {baseline_zip}")
    if args.n_bootstrap < 1000:
        raise ValueError("Use at least 1000 bootstrap replicates; 10000 is recommended for manuscript analysis")
    output_dir.mkdir(parents=True, exist_ok=True)

    source_hashes = {
        "f4_zip_sha256": sha256_file(f4_zip),
        "baseline_zip_sha256": sha256_file(baseline_zip),
    }

    with tempfile.TemporaryDirectory(prefix="dynamo_locked_posthoc_") as td:
        temp = Path(td)
        npz_paths = {
            "F4": extract_prediction_npz(
                f4_zip, "/test/fixed_holdout_predictions.npz", temp
            ),
            "mode_informed": extract_prediction_npz(
                baseline_zip, "/mode_informed/fixed_holdout_predictions.npz", temp
            ),
            "mode_specific": extract_prediction_npz(
                baseline_zip, "/mode_specific/fixed_holdout_predictions.npz", temp
            ),
        }
        input_npz_hashes = {f"{k}_npz_sha256": sha256_file(v) for k, v in npz_paths.items()}

        data_by_model = {
            name: sort_prediction_data(load_prediction_npz(name, path))
            for name, path in npz_paths.items()
        }
        audit = validate_alignment(data_by_model)
        audit.update(source_hashes)
        audit.update(input_npz_hashes)

        direction_data = dict(data_by_model)
        if final_direction:
            if args.direction_zip:
                with zipfile.ZipFile(args.direction_zip) as outer:
                    nested = temp / "result2.zip"
                    nested.write_bytes(outer.read("dir_test/result2.zip"))
                direction_dir = temp / "direction"
                direction_dir.mkdir()
                path = extract_prediction_npz(nested, "/test/fixed_holdout_predictions.npz", direction_dir)
                source_hashes["direction_archive_sha256"] = sha256_file(args.direction_zip)
            else:
                path = args.direction_npz
            source_hashes["direction_npz_sha256"] = sha256_file(path)
            direction_data["F4"] = sort_prediction_data(load_prediction_npz("F4", path))
            audit["direction_alignment"] = validate_alignment(direction_data)
            audit["direction_source_sha256"] = source_hashes["direction_npz_sha256"]

        trial_direction = build_trial_direction_table(direction_data)
        direction_summary, direction_samples = bootstrap_direction(
            trial_direction, args.n_bootstrap, args.seed
        )

        trial_stats = build_trial_stats(data_by_model)
        paired_summary, paired_samples = paired_regression_bootstrap(
            trial_stats, args.n_bootstrap, args.seed + 1
        )
        mcnemar = mcnemar_table(trial_direction)
        manuscript = manuscript_ready_summary(direction_summary, paired_summary, mcnemar)

        # Point-estimate audit against expected locked results.
        f4_overall_dir = float(trial_direction["F4_correct"].mean())
        f4_active_dir = float(trial_direction.loc[trial_direction["mode"] == 0, "F4_correct"].mean())
        f4_passive_dir = float(trial_direction.loc[trial_direction["mode"] == 1, "F4_correct"].mean())
        ms_overall_dir = float(trial_direction["mode_specific_correct"].mean())
        audit["locked_point_estimates"] = {
            "f4_trial_direction_overall": f4_overall_dir,
            "f4_trial_direction_active": f4_active_dir,
            "f4_trial_direction_passive": f4_passive_dir,
            "mode_specific_trial_direction_overall": ms_overall_dir,
        }
        expected = {
            "f4_trial_direction_overall": (259 if final_direction else 257) / 270,
            "f4_trial_direction_active": 132 / 134,
            "f4_trial_direction_passive": (127 if final_direction else 125) / 136,
            "mode_specific_trial_direction_overall": 258 / 270,
        }
        audit["point_estimate_checks"] = {
            key: bool(np.isclose(audit["locked_point_estimates"][key], value, atol=1e-12, rtol=0.0))
            for key, value in expected.items()
        }
        if not all(audit["point_estimate_checks"].values()):
            raise RuntimeError(f"Locked point-estimate audit failed: {audit['point_estimate_checks']}")

        trial_direction.to_csv(output_dir / "direction_trial_predictions_joined.csv", index=False)
        direction_summary.to_csv(output_dir / "direction_bootstrap_summary.csv", index=False)
        save_npz(output_dir / "direction_bootstrap_samples.npz", direction_samples)
        paired_summary.to_csv(output_dir / "paired_r2_bootstrap_summary.csv", index=False)
        save_npz(output_dir / "paired_r2_bootstrap_samples.npz", paired_samples)
        mcnemar.to_csv(output_dir / "mcnemar_direction.csv", index=False)
        manuscript.to_csv(output_dir / "manuscript_ready_summary.csv", index=False)
        json_dump(output_dir / "audit.json", audit)

    output_names = ("direction_trial_predictions_joined.csv", "direction_bootstrap_summary.csv",
                    "direction_bootstrap_samples.npz", "paired_r2_bootstrap_summary.csv",
                    "paired_r2_bootstrap_samples.npz", "mcnemar_direction.csv",
                    "manuscript_ready_summary.csv", "audit.json")
    output_files = [output_dir / name for name in output_names]
    file_hashes = {p.name: sha256_file(p) for p in output_files}
    manifest = {
        "analysis_type": "post_hoc_statistics_on_locked_fixed_holdout_predictions",
        "model_training_performed": False,
        "model_inference_performed": False,
        "checkpoint_loaded": False,
        "holdout_predictions_reused": True,
        "n_bootstrap": int(args.n_bootstrap),
        "direction_bootstrap_seed": int(args.seed),
        "paired_regression_bootstrap_seed": int(args.seed + 1),
        "source_files": {
            "regression_archive": f4_zip.name,
            "baseline_archive": baseline_zip.name,
            "direction_source": (args.direction_zip or args.direction_npz or f4_zip).name,
            "direction_protocol": "D025/PW100" if final_direction else "original historical refit",
            **source_hashes,
        },
        "software": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
        },
        "output_sha256": file_hashes,
    }
    json_dump(output_dir / "run_manifest.json", manifest)

    print("LOCKED post-hoc analysis completed successfully.")
    print(f"Output directory: {output_dir}")
    print(f"Bootstrap replicates: {args.n_bootstrap}")
    print("No model was trained, loaded, or evaluated by this script.")
    print("\nManuscript-ready results:")
    print(pd.read_csv(output_dir / "manuscript_ready_summary.csv").to_string(index=False))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
