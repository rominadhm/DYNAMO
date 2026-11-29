"""Reproduce the archived epoch-based ablation folds and train only the MLP.

Run with --verify-only first. Training repeats verification before creating a
new output directory. The historical CV has physical-trial overlap across
train/validation. Only Development observations are decoded.
"""
import argparse
import csv
import hashlib
import io
import json
import platform
import shutil
import subprocess
import time
import zipfile
from pathlib import Path

import numpy as np
import sklearn
import torch
from sklearn.metrics import r2_score

from . import DYNAMO_MLP_Baseline as mlp

ROOT = "F1-F5/results/"
REPEATS = range(3, 8)
FOLDS = range(1, 6)
IDENTITY = ("session_id", "original_trial_index", "time_bin", "trial_id", "mode_true")
GROUPS = {k: (a, b) for k, (a, b, _) in mlp.GROUPS.items()}
GROUPS.update(overall=(0, 17), force_only=(9, 12), moment_only=(12, 15))
NOTE = ("Historical epoch-based CV. Movement epochs of shared physical trials "
        "cross train/validation. These results do not estimate physically independent "
        "trial generalization. The fixed Holdout was not loaded or evaluated.")


def digest(keys):
    return hashlib.sha256("\n".join(sorted(keys)).encode()).hexdigest()


def write_json(path, content):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(content, stream, indent=2, allow_nan=False)
        stream.write("\n")


def write_csv(path, rows):
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def archive_csv(archive, path):
    return list(csv.DictReader(io.StringIO(archive.read(ROOT + path).decode("utf-8-sig"))))


def archive_predictions(archive, path, keys):
    with np.load(io.BytesIO(archive.read(ROOT + path)), allow_pickle=False) as arrays:
        return {key: arrays[key] for key in keys}


def tag(variant, repeat, fold):
    return f"{variant}_r{repeat:02d}f{fold}s{1000 * repeat + 42 + fold}"


def predictions_path(variant, repeat, fold):
    return f"variant_runs/{variant}/{tag(variant, repeat, fold)}/"


def canonical(predictions):
    order = np.lexsort(tuple(predictions[k] for k in reversed(IDENTITY[:3])))
    return {key: value[order] for key, value in predictions.items()}


def identities(entries):
    steps = mlp.CROP_BINS - mlp.LAGS + 1
    return dict(
        session_id=np.repeat([e.session for e in entries], steps),
        original_trial_index=np.repeat([e.row for e in entries], steps),
        time_bin=np.tile(np.arange(mlp.LAGS - 1, mlp.CROP_BINS), len(entries)),
        trial_id=np.repeat([e.trial for e in entries], steps),
        mode_true=np.repeat([e.mode for e in entries], steps),
    )


def scores(pred):
    true, estimate = (pred[key] for key in ("Y_true", "Y_pred"))
    mode = pred["mode_true"]
    result = {}
    for name, (a, b) in GROUPS.items():
        for label, mask in (("pooled", slice(None)), ("active", mode == 0),
                            ("passive", mode == 1)):
            observed, predicted = true[mask, a:b], estimate[mask, a:b]
            if label != "pooled":
                observed, predicted = observed.astype(np.float64), predicted.astype(np.float64)
            result[f"{label}_{name}_r2"] = float(
                r2_score(observed, predicted, multioutput="uniform_average"))
        result[f"mode_balanced_{name}_r2"] = (
            result[f"active_{name}_r2"] + result[f"passive_{name}_r2"]) / 2
    return result


def historical_folds(entries, archive):
    by_position = {(e.session, e.row): i for i, e in enumerate(entries)}
    folds = []
    for repeat in REPEATS:
        split_seed = repeat * 1000 + 42
        seen = []
        for fold in FOLDS:
            # Read each exact validation membership from the archived F4 identities.
            # Cross-check it against both archives' independently recorded split
            # hashes, F5 row identities and the complement in the frozen catalog.
            path = predictions_path("F4", repeat, fold)
            reference = archive_predictions(archive, path + "pred_val.npz", IDENTITY)
            rows = set(zip(reference["session_id"], reference["original_trial_index"]))
            val_idx = sorted(by_position[row] for row in rows)
            membership = set(val_idx)
            train = [e for index, e in enumerate(entries) if index not in membership]
            val = [entries[i] for i in val_idx]
            train_hash = digest([e.group_key for e in train])
            val_hash = digest([e.group_key for e in val])
            expected = canonical(identities(val))
            for variant in ("F4", "F5"):
                path = predictions_path(variant, repeat, fold)
                cfg = json.loads(archive.read(ROOT + path + "config.json"))
                if (cfg["seed"] != split_seed + fold or cfg["split_seed"] != split_seed
                        or cfg["holdout_evaluated"] or
                        (cfg["split_hashes"]["train"], cfg["split_hashes"]["val"])
                        != (train_hash, val_hash)):
                    raise ValueError(f"Archived split hash or seed mismatch: {path}")
                actual = canonical(archive_predictions(archive, path + "pred_val.npz", IDENTITY))
                for key in IDENTITY:
                    np.testing.assert_array_equal(actual[key], expected[key], err_msg=f"{path} {key}")
            seen.extend(val_idx)
            overlap = len({e.physical_key for e in train} & {e.physical_key for e in val})
            folds.append(dict(repeat=repeat, fold=fold, seed=split_seed + fold,
                              split_seed=split_seed, train=train, validation=val,
                              train_sha256=train_hash, validation_sha256=val_hash,
                              shared_physical_trials=overlap))
        if sorted(seen) != list(range(len(entries))):
            raise ValueError(f"Incomplete Development OOF coverage: repeat {repeat}")
    return folds


def prepare(item, signals):
    return mlp.prepare_fold(item["train"], item["validation"], signals,
                            allow_historical_overlap=True)


def verify_targets(folds, signals, archive):
    max_scaled_error = max_raw_error = 0.
    for item in folds:
        _, val_data, scaler = prepare(item, signals)
        expected = canonical({**identities(item["validation"]),
                              "Y_true_scaled": np.concatenate([y for _, _, y in val_data])})
        scaled = expected["Y_true_scaled"]
        raw = scaler.inverse_transform(scaled)
        for variant in ("F4", "F5"):
            path = predictions_path(variant, item["repeat"], item["fold"]) + "pred_val.npz"
            ref = canonical(archive_predictions(archive, path,
                                                 (*IDENTITY, "Y_true", "Y_true_scaled")))
            np.testing.assert_array_equal(scaled, ref["Y_true_scaled"], err_msg=path)
            np.testing.assert_array_equal(raw, ref["Y_true"], err_msg=path)
    return {"scaled_target_max_abs_error": max_scaled_error, "raw_target_max_abs_error": max_raw_error}


def archived_scores(archive, entries):
    rows = []
    expected = canonical(identities(entries))
    for variant in ("F4", "F5"):
        summaries = archive_csv(archive, f"reports/{variant}/tables/pooled_oof_repeat_summary.csv")
        for repeat in REPEATS:
            path = f"reports/{variant}/oof/{variant}_repeat_{repeat}_pooled_oof.npz"
            pred = canonical(archive_predictions(archive, path, (*IDENTITY, "Y_true", "Y_pred")))
            for key in IDENTITY:
                np.testing.assert_array_equal(pred[key], expected[key])
            metrics = scores(pred)
            summary = next(r for r in summaries if int(r["repeat_id"]) == repeat)
            for column in ("overall", "pos", "joint_ang", "force", "force_only", "moment_only", "vel"):
                np.testing.assert_allclose(metrics[f"pooled_{column}_r2"],
                                           float(summary[f"{column}_r2"]), atol=2e-6, rtol=0)
            for mode in ("active", "passive", "mode_balanced"):
                np.testing.assert_allclose(metrics[f"{mode}_overall_r2"],
                                           float(summary[f"{mode}_overall_r2"]), atol=2e-6, rtol=0)
            counts = {int(archive_csv(archive, predictions_path(variant, repeat, fold) + "result.csv")
                          [0]["n_model_params"]) for fold in FOLDS}
            if len(counts) != 1:
                raise ValueError(f"Model parameter count changed within {variant}, repeat {repeat}")
            rows.append(dict(model=variant, repeat=repeat, parameters=counts.pop(), **metrics))
    return rows


def run_fold(item, signals, output):
    repeat, fold, seed = (item[key] for key in ("repeat", "fold", "seed"))
    name = tag("MLP", repeat, fold)
    folder = output / name
    folder.mkdir()
    started = time.perf_counter()
    torch.manual_seed(seed)
    model = mlp.RegressionMLP().cuda()
    train, val, scaler = prepare(item, signals)
    history = []
    result = mlp.fit_fold(model, train, val, scaler, torch.device("cuda"),
                          epochs=mlp.CONFIG["max_epochs"], seed=seed, history=history,
                          progress=lambda row: print(
                              f"{name} epoch {row['epoch']}: val={row['val_reg_loss']:.6f}",
                              flush=True))
    model.eval()
    with torch.no_grad():
        inference = [model(torch.as_tensor(x, device="cuda"), e.session).cpu().numpy()
                     for e, x, _ in val]
    scaled_pred = np.concatenate(inference)
    scaled_true = np.concatenate([y for _, _, y in val])
    pred = {**identities(item["validation"]), "Y_true_scaled": scaled_true,
            "Y_pred_scaled": scaled_pred, "Y_true": scaler.inverse_transform(scaled_true),
            "Y_pred": scaler.inverse_transform(scaled_pred)}
    pred = canonical(pred)
    np.savez_compressed(folder / "pred_val.npz", **pred)
    write_csv(folder / "history.csv", history)
    torch.save({"model_state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                "seed": seed, "widths": mlp.WIDTHS, "lags": mlp.LAGS, "hidden": mlp.HIDDEN,
                "dropout": mlp.DROPOUT, "outputs": 17, "best_epoch": result["best_epoch"]},
               folder / "best_model.pt")
    # Store standalone scaler state as numeric arrays for the checkpoint.
    scaler_state = {f"y_{key}": getattr(scaler, f"{key}_") for key in ("mean", "scale", "var")}
    for session in range(len(mlp.WIDTHS)):
        neural_scaler = mlp.StandardScaler().fit(np.concatenate([
            np.sqrt(np.maximum(signals[e][0], 0.)) for e in item["train"] if e.session == session]))
        for key in ("mean", "scale", "var"):
            scaler_state[f"x{session}_{key}"] = getattr(neural_scaler, f"{key}_")
    np.savez(folder / "scalers.npz", **scaler_state)
    del result["validation_r2"]
    row = {key: item[key] for key in ("repeat", "fold", "seed", "shared_physical_trials")}
    row.update(parameters=mlp.parameter_count(model), seconds=time.perf_counter() - started,
               **result, **scores(pred))
    write_json(folder / "result.json", row)
    print(f"Completed {name}, best epoch {result['best_epoch']}, {row['seconds']:.1f} s", flush=True)
    return row, pred


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--mat-data", required=True, type=Path)
    parser.add_argument("--split-catalog", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[2]
    branch = subprocess.check_output(["git", "-C", str(repo), "branch", "--show-current"],
                                     text=True).strip()
    if not args.verify_only:
        if (not args.output_dir or args.output_dir.exists() or
                not args.output_dir.resolve().is_relative_to(repo / "outputs")):
            parser.error("Training requires a new directory inside this repository's outputs/")
        subprocess.run(["git", "-C", str(repo), "check-ignore", "-q",
                        str(args.output_dir.resolve())], check=True)
        if not torch.cuda.is_available():
            parser.error("CUDA GPU is required for this run")

    entries, _ = mlp.read_catalog(args.split_catalog, include_historical_development=True)
    with zipfile.ZipFile(args.archive) as archive:
        folds = historical_folds(entries, archive)
        print("All 25 split hashes and validation identities match both F4 and F5.", flush=True)
        signals = mlp.load_signals(args.mat_data, entries)
        verification = verify_targets(folds, signals, archive)
        reference_rows = archived_scores(archive, entries)
        protocol = json.loads(archive.read(ROOT + "protocol.json"))
    print(f"Verified {len(entries)} Development entries, exact scaled and unscaled targets.",
          flush=True)
    if args.verify_only:
        for variant in ("F4", "F5"):
            print(variant, {k: np.mean([row[k] for row in reference_rows if row["model"] == variant])
                            for k in reference_rows[0] if k.endswith("_r2") and
                            (k.startswith("pooled_") or k.endswith("_overall_r2"))})
        return

    output = args.output_dir
    output.mkdir(parents=True)
    for name in ("DYNAMO_MLP_Baseline.py", "DYNAMO_MLP_Historical_CV.py"):
        shutil.copyfile(Path(__file__).with_name(name), output / name)
    write_json(output / "protocol.json", {
        "limitations": NOTE, "historical_protocol": protocol, "training": mlp.CONFIG,
        "membership_source": "Archived F4 validation identities, checked against F4 and F5 train/validation hashes and F5 identities",
        "architecture": {"widths": mlp.WIDTHS, "lags": mlp.LAGS, "hidden": mlp.HIDDEN,
                         "activation": "GELU", "dropout": mlp.DROPOUT, "outputs": 17},
        "batch_order": "NumPy default_rng permutation seeded by historical fold seed",
        "optimizer": "AdamW", "group_loss": mlp.GROUPS,
        "python": platform.python_version(), "numpy": np.__version__, "sklearn": sklearn.__version__,
        "torch": torch.__version__, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(),
        "branch": branch, "source_head": subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip(),
        "archive": str(args.archive.resolve()), "mat_data": str(args.mat_data.resolve()),
        "catalog": str(args.split_catalog.resolve()), "source_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in output.glob("*.py")},
        **verification,
    })
    write_json(output / "fold_manifest.json", [{
        **{key: val for key, val in item.items() if key not in ("train", "validation")},
        "train": [e.group_key for e in item["train"]],
        "validation": [e.group_key for e in item["validation"]],
    } for item in folds])
    write_csv(output / "archived_f4_f5_repeat_scores.csv", reference_rows)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.use_deterministic_algorithms(True)
    fold_rows, repeat_rows, failures = [], [], []
    for repeat in REPEATS:
        parts = []
        for item in [item for item in folds if item["repeat"] == repeat]:
            try:
                row, pred = run_fold(item, signals, output)
                fold_rows.append(row)
                parts.append(pred)
            except Exception as error:
                import traceback
                traceback.print_exc()
                failures.append(dict(repeat=repeat, fold=item["fold"], error=repr(error),
                                     traceback=traceback.format_exc()))
                write_json(output / f"failure_r{repeat}_f{item['fold']}.json", failures[-1])
        if len(parts) == len(FOLDS):
            pred = canonical({key: np.concatenate([part[key] for part in parts])
                              for key in parts[0]})
            for key, expected in canonical(identities(entries)).items():
                np.testing.assert_array_equal(pred[key], expected)
            np.savez_compressed(output / f"MLP_repeat_{repeat}_pooled_oof.npz", **pred)
            repeat_rows.append(dict(model="MLP", repeat=repeat,
                                    parameters=fold_rows[-1]["parameters"], **scores(pred)))
    if fold_rows:
        write_csv(output / "fold_scores.csv", fold_rows)
    write_csv(output / "repeat_scores.csv", reference_rows + repeat_rows)
    write_json(output / "complete.json", dict(completed_folds=len(fold_rows),
                                             completed_repeats=len(repeat_rows), failures=failures))
    if failures:
        raise SystemExit("Incomplete MLP fit set. No partial comparison table was generated.")
    rows = reference_rows + repeat_rows
    comparison = []
    for variant in ("F4", "F5", "MLP"):
        part = [row for row in rows if row["model"] == variant]
        comparison.append(dict(model=variant, parameters=part[0]["parameters"], repeats=len(part),
                               **{key: float(np.mean([row[key] for row in part]))
                                  for key in part[0] if key.endswith("_r2")}))
    write_csv(output / "comparison.csv", comparison)
    print(f"Completed all {len(fold_rows)} fits. Comparison: {output / 'comparison.csv'}", flush=True)


if __name__ == "__main__":
    main()
