"""Summarize the submitted Table 5 paired routing comparison from saved predictions."""

import argparse
import io
import json
import re
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from experiments.mlp.DYNAMO_MLP_Historical_CV import IDENTITY, canonical, scores


CONDITIONS = ("oracle", "saved_mean_logistic", "temporal_logistic", "temporal_cnn")
FOLD_PATTERN = re.compile(r"full/(F4_r(0[3-7])f([1-5])s\d+)/complete\.json")
METRICS = ("pooled_overall_r2", "active_overall_r2", "passive_overall_r2", "mode_balanced_overall_r2")


def read_fold(archive, historical, folder, record):
    payload = archive.read(f"full/{folder}/predictions.npz")
    metadata = json.loads(archive.read(record))
    replay = archive.read(f"full/{folder}/replay_audit.json")
    for name, data in (("predictions.npz", payload), ("replay_audit.json", replay)):
        if sha256(data).hexdigest() != metadata[name]:
            raise ValueError(f"Checksum mismatch for {folder}/{name}")
    with np.load(io.BytesIO(payload), allow_pickle=False) as raw:
        fields = (*IDENTITY, "Y_true", "fold", *(f"Y_{c}" for c in CONDITIONS),
                  *(f"mode_{c}" for c in CONDITIONS))
        data = canonical({key: raw[key] for key in fields})
    path = f"F1-F5/results/variant_runs/F4/{folder}/pred_val.npz"
    with np.load(io.BytesIO(historical.read(path)), allow_pickle=False) as raw:
        reference = canonical({key: raw[key] for key in (*IDENTITY, "Y_true")})
    for key in IDENTITY:
        np.testing.assert_array_equal(data[key], reference[key], err_msg=f"{folder}: {key}")
    np.testing.assert_allclose(data["Y_true"], reference["Y_true"], atol=3e-5, rtol=4e-7)
    for condition in CONDITIONS:
        prediction = data[f"Y_{condition}"]
        if prediction.shape != data["Y_true"].shape or not np.isfinite(prediction).all():
            raise ValueError(f"Invalid predictions: {folder}, {condition}")
        labels = data[f"mode_{condition}"].reshape(-1, 40)
        if not np.isin(labels, [0, 1]).all() or not np.all(labels == labels[:, :1]):
            raise ValueError(f"Invalid movement-mode labels: {folder}, {condition}")
    np.testing.assert_array_equal(data["mode_oracle"], data["mode_true"])
    return data


def recover(routing_path, historical_path):
    repeat_scores = []
    with ZipFile(routing_path) as routing, ZipFile(historical_path) as historical:
        config = json.loads(routing.read("full/run_config.json"))
        if tuple(config["model_conditions"]) != CONDITIONS:
            raise ValueError("Expected the four submitted routing conditions")
        records = {}
        for name in routing.namelist():
            match = FOLD_PATTERN.fullmatch(name)
            if match:
                folder, repeat, fold = match.groups()
                key = int(repeat), int(fold)
                if key in records:
                    raise ValueError(f"Duplicate routing fold: {key}")
                if folder != f"F4_r{int(repeat):02}f{fold}s{1000 * int(repeat) + 42 + int(fold)}":
                    raise ValueError(f"Unexpected historical fit identifier: {folder}")
                records[key] = folder, name
        if set(records) != {(r, f) for r in range(3, 8) for f in range(1, 6)}:
            raise ValueError("Expected all 25 Development routing folds")
        for repeat in range(3, 8):
            parts = [
                read_fold(routing, historical, *records[repeat, fold])
                for fold in range(1, 6)
            ]
            pooled = canonical({key: np.concatenate([part[key] for part in parts])
                                for key in parts[0]})
            if pooled["Y_true"].shape != (2422 * 40, 17):
                raise ValueError(f"Incomplete Development coverage in repeat {repeat}")
            for condition in CONDITIONS:
                y_true, y_pred = pooled["Y_true"], pooled[f"Y_{condition}"]
                modes = pooled["mode_true"]
                metrics = scores({"Y_true": y_true, "Y_pred": y_pred, "mode_true": modes})
                accuracy = (None if condition == "oracle" else
                            100 * np.mean(pooled[f"mode_{condition}"][::40] == modes[::40]))
                repeat_scores.append(dict(repeat=repeat, condition=condition,
                                          mode_accuracy=accuracy, **{k: metrics[k] for k in METRICS}))
    results = pd.DataFrame(repeat_scores)
    if not results[["repeat", "condition"]].value_counts().eq(1).all():
        raise ValueError("Expected one score per repeat and condition")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--routing-archive", type=Path, required=True)
    parser.add_argument("--historical-archive", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    scores_by_repeat = recover(args.routing_archive, args.historical_archive)
    summary = scores_by_repeat.groupby("condition", sort=False)[["mode_accuracy", *METRICS]].mean()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    scores_by_repeat.to_csv(args.output_dir / "table5_routing_repeats.csv", index=False)
    summary.to_csv(args.output_dir / "table5_routing_summary.csv")
    print(summary.to_string(float_format=lambda value: f"{value:.6f}"))


if __name__ == "__main__":
    main()

