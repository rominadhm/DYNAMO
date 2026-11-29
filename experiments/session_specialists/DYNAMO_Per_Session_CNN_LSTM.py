"""Match archived F4 Development folds with independently trained session decoders."""
import argparse
import ast
import csv
import hashlib
import json
import platform
import shutil
import subprocess
import sys
import time
import traceback
import zipfile
from pathlib import Path

import numpy as np
import sklearn
import torch
from torch import nn
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
from experiments._historical_source import load_verified_source
from experiments.movement_mode_specialists import DYNAMO_Mode_Specific_CNN_LSTM as historical
from experiments.movement_mode_specialists.DYNAMO_Mode_Specific_CNN_LSTM import (
    cv, preprocessing as prep, DEVICE, SLICES, WEIGHTS, LAGS,
)

WIDTHS = prep.WIDTHS
F4_PARAMETERS = 1591910
# Adapter: Linear(N,128), LayerNorm(128), Linear(128,64), LayerNorm(64).
ADAPTER_COUNTS = tuple(128 * n + 8768 for n in WIDTHS)
PARAMETERS = tuple(F4_PARAMETERS - sum(ADAPTER_COUNTS) + n - 3 * 8
                   for n in ADAPTER_COUNTS)


def api_from_archive(source):
    # Reuse unmodified historical F4 model and training definitions. No
    # notebook-level experiment code is run. In particular both modes remain.
    api = dict(vars(historical), REG_SLICES=SLICES, EXPECTED_TRIAL_SEQUENCE_STEPS=40,
               DETERMINISTIC_RUNS=True, CANONICAL_SHARED_INITIALIZATION_VARIANT_ID="F4")
    tree = ast.Module(body=list(historical.selected_nodes(source).values()), type_ignores=[])
    exec(compile(tree, "archived_F4_selected_definitions", "exec"), api)
    return api


def session_entries(item, session):
    return tuple([e for e in item[label] if e.session == session]
                 for label in ("train", "validation"))


def prepare(train, val, signals, session):
    if set(train) & set(val) or {e.session for e in train + val} != {session}:
        raise ValueError("Invalid session partition")
    if {e.mode for e in train} != {0, 1} or {e.mode for e in val} != {0, 1}:
        raise ValueError("Every historical session subset must contain both modes")
    scale = prep.HistoricalDenseScaler
    x = {e: np.sqrt(np.maximum(signals[e][0], 0.0)) for e in train + val}
    neural = scale().fit(np.concatenate([x[e] for e in train]))
    target = scale().fit(np.concatenate([signals[e][1] for e in train]))

    def format_entries(entries):
        a = neural.transform(np.concatenate([x[e] for e in entries]))
        b = target.transform(np.concatenate([signals[e][1] for e in entries]))
        n = len(entries)
        return [dict(X=a.reshape(n, 60, WIDTHS[session]), y_reg=b.reshape(n, 60, 17),
                     mask=np.ones((n, 60), dtype=bool), session_id=np.zeros(n, dtype=np.int64),
                     mode=np.asarray([e.mode for e in entries]),
                     trial_id=np.asarray([e.trial for e in entries]),
                     original_trial_index=np.asarray([e.row for e in entries]),
                     direction=np.asarray([e.direction for e in entries]),
                     group_key=np.asarray([e.group_key for e in entries]))]

    return {"train": format_entries(train), "val": format_entries(val)}, neural, target


def projection(state, session):
    retained = {}
    for name, value in state.items():
        if name.startswith("session_adapters."):
            prefix = f"session_adapters.{session}."
            if not name.startswith(prefix):
                continue
            name = "session_adapters.0." + name[len(prefix):]
        if name == "session_embedding.weight":
            value = value[session:session + 1]
        retained[name] = value.detach().clone()
    return retained


def build(api, data, config, session, seed, reference_result):
    # Recreate only the seeded, untrained joint F4 initializer on CPU. Slice
    # its active adapter and embedding row so deleting unused sessions does
    # not shift the RNG draws for the common layers. No joint model is fit.
    dummy = {"train": [dict(X=np.empty((0, 60, n)), y_reg=np.empty((0, 60, 17)))
                       for n in WIDTHS]}
    api["set_seed"](seed, deterministic=True)
    original, _ = api["build_state_model_from_data"](dummy, LAGS, SLICES, config,
                                                    torch.device("cpu"))
    full_hash = api["_state_dict_sha256"](original.state_dict())
    if full_hash != reference_result["initial_state_sha256"]:
        raise ValueError(f"Archived F4 initialization mismatch for seed {seed}: {full_hash}")
    expected = projection(original.state_dict(), session)
    model, _ = api["build_state_model_from_data"](data, LAGS, SLICES, config, DEVICE)
    model.load_state_dict(expected, strict=True)
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == PARAMETERS[session]
    assert len(model.session_adapters) == 1 and model.session_embedding.weight.shape == (1, 8)
    assert model.use_mode_embedding and model.use_mode_gated_experts
    assert [c.kernel_size[0] for c in model.cnn_encoder.modules()
            if isinstance(c, nn.Conv1d)] == [3, 3, 5, 5]
    assert not model.trial_rnn.bidirectional and model.trial_rnn.hidden_size == 128
    return model, original, full_hash


def deterministic_loader(api, dataset):
    # Historical validation loader order and batching, also used unchanged for
    # train-set evaluation at the checkpoint. This evaluation never updates weights.
    return DataLoader(dataset, batch_size=12, shuffle=False, num_workers=0,
                      pin_memory=True, collate_fn=api["trial_sequence_padding_collate_fn"])


def audit(api, model, original, loader, session):
    batch = api["move_batch_to_device"](next(iter(loader)), DEVICE)
    x = batch["X"][:2]
    local = batch["session_id"][:2]
    modes = batch["mode"][:2]
    y = batch["direction"][:2].repeat_interleave(40)
    assert x.shape[1:] == (40, 21, WIDTHS[session])
    model.eval()
    original.to(DEVICE).eval()
    out = model(x, local, modes)
    with torch.no_grad():
        reference = original(x, torch.full_like(local, session), modes)
    for key in out:
        torch.testing.assert_close(out[key], reference[key], atol=0, rtol=0)
    assert out["y_pred"].shape == (2, 40, 17)
    assert out["direction_logits"].shape == (2, 40, 4)
    assert torch.equal(out["mode_gate"].argmax(-1), modes[:, None].expand(-1, 40))
    assert all(torch.isfinite(a).all() for a in out.values())
    named = list(model.named_parameters())
    gradients = torch.autograd.grad(torch.nn.functional.cross_entropy(
        out["direction_logits"].reshape(-1, 4), y), [p for _, p in named], allow_unused=True)
    reached = [name for (name, _), g in zip(named, gradients) if g is not None]
    assert {name.split(".")[0] for name in reached} == {
        "session_embedding", "direction_mlp_branch", "direction_head"}
    assert all(torch.isfinite(g).all() for g in gradients if g is not None)
    return reached


def validate_prediction(pred, ref, validation, signals, require_direction=True):
    expected = cv.canonical({**cv.identities(validation),
                             "direction_true": np.repeat([e.direction for e in validation], 40),
                             "raw": np.concatenate([signals[e][1][20:] for e in validation])})
    for key in (*cv.IDENTITY, "direction_true"):
        np.testing.assert_array_equal(ref[key], expected[key])
        if pred is not None:
            np.testing.assert_array_equal(pred[key], expected[key])
    np.testing.assert_allclose(ref["Y_true"], expected["raw"], atol=3e-5, rtol=4e-7)
    if pred is not None:
        assert pred["Y_pred"].shape == (40 * len(validation), 17)
        assert np.isfinite(pred["Y_pred"]).all() and np.isfinite(pred["direction_logits"]).all()
        np.testing.assert_allclose(pred["Y_true"], expected["raw"], atol=3e-5, rtol=4e-7)
        pred["Y_true_specialist_inverse"] = pred["Y_true"]
        # Use the exact same physical-unit target representation for both approaches.
        pred["Y_true"] = ref["Y_true"]


def train_one(api, item, session, folder, config, ref, initial, signals, smoke=False):
    folder.mkdir()
    train, val = session_entries(item, session)
    data, neural, target = prepare(train, val, signals, session)
    seed = item["seed"]
    model, original, full_hash = build(api, data, config, session, seed, initial)
    initial_hash = api["_state_dict_sha256"](model.state_dict())
    loaders, datasets = api["build_global_trial_sequence_loaders"](data, LAGS, train_shuffle_seed=seed)
    if smoke:
        gradients = audit(api, model, original, loaders["val"], session)
        cv.write_json(folder / "gradient_audit.json", gradients)
    del original
    api["set_seed"](seed, deterministic=True)
    start = time.perf_counter()
    train_config = dict(api["TRAIN_CONFIG"], epochs=1) if smoke else api["TRAIN_CONFIG"]
    result = api["train_state_conditioned_model"](model, loaders, DEVICE, SLICES, WEIGHTS,
                                                 config, train_config)
    fit_wall_seconds = time.perf_counter() - start
    history = result["history"]
    if result["best_epoch"] is None or not all(
            np.isfinite(values).all() for key, values in history.items() if key != "eta_max_seconds"):
        raise ValueError("Missing best epoch or nonfinite training history")
    train_loader = deterministic_loader(api, datasets["train"])
    evaluation = {}
    predictions = {}
    for label, loader in (("train", train_loader), ("val", loaders["val"])):
        evaluated = api["evaluate_state_conditioned"](model, loader, DEVICE, SLICES, WEIGHTS,
                                                       config["lambda_direction"])
        pred = api["collect_predictions_state_conditioned"](model, loader, DEVICE, target)
        pred["session_id"][:] = session
        pred = cv.canonical(pred)
        if label == "val":
            validate_prediction(pred, ref, val, signals)
        else:
            true = cv.canonical({**cv.identities(train),
                                 "raw": np.concatenate([signals[e][1][20:] for e in train])})
            for key in cv.IDENTITY:
                np.testing.assert_array_equal(pred[key], true[key])
            np.testing.assert_allclose(pred["Y_true"], true["raw"], atol=3e-5, rtol=4e-7)
            pred["Y_true"] = true["raw"]
        predictions[label] = pred
        evaluation[label] = dict(reg_loss=evaluated["reg"], total_loss=evaluated["total"],
                                 **cv.scores(pred))
    pred = predictions["val"]
    checkpoint = folder / "best_model.pt"
    best = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    assert all(torch.isfinite(value).all() for value in best.values())
    torch.save(dict(model_state_dict=best, mode_config=config, session=session + 1, seed=seed,
                    best_epoch=result["best_epoch"]), checkpoint)
    with zipfile.ZipFile(checkpoint) as archive:
        assert archive.testzip() is None
    if smoke:
        restored, _ = api["build_state_model_from_data"](data, LAGS, SLICES, config, DEVICE)
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        restored.load_state_dict(saved["model_state_dict"], strict=True)
        reread = api["collect_predictions_state_conditioned"](restored, loaders["val"], DEVICE, target)
        np.testing.assert_array_equal(reread["Y_pred"], pred["Y_pred"])
    scalers = {f"{prefix}{key}": getattr(scaler, key)
               for prefix, scaler in (("x", neural), ("y", target))
               for key in ("mean_", "var_", "scale_", "n_samples_seen_")}
    np.savez(folder / "scalers.npz", **scalers)
    np.savez_compressed(folder / "predictions.npz", **pred)
    with np.load(folder / "predictions.npz", allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["Y_pred"], pred["Y_pred"])
    cv.write_csv(folder / "history.csv", [dict(zip(history, values)) for values in zip(*history.values())])
    row = dict(session=session + 1, repeat=item["repeat"], fold=item["fold"], seed=seed,
               n_train=len(train), n_validation=len(val), parameters=PARAMETERS[session],
               best_epoch=result["best_epoch"], epochs_run=len(history["epoch"]),
               early_stopped=len(history["epoch"]) < train_config["epochs"],
               training_elapsed_seconds=history["elapsed_seconds"][-1], fit_wall_seconds=fit_wall_seconds,
               final_epoch_validation_reg_loss=history["val_reg"][-1],
               best_checkpoint_validation_reg_loss=result["best_val_reg"],
               train_validation_reg_loss_gap=evaluation["val"]["reg_loss"]-evaluation["train"]["reg_loss"],
               train_validation_pooled_r2_gap=evaluation["train"]["pooled_overall_r2"]-evaluation["val"]["pooled_overall_r2"],
               validation_loss_rise_after_best=history["val_reg"][-1]-history["val_reg"][result["best_epoch"]-1],
               training_loss_change_after_best=history["train_reg"][-1]-history["train_reg"][result["best_epoch"]-1],
               initial_sha256=initial_hash, historical_f4_initial_sha256=full_hash,
               best_sha256=api["_state_dict_sha256"](model.state_dict()),
               **{f"{split}_{key}": value for split, stats in evaluation.items()
                  for key, value in stats.items()})
    cv.write_json(folder / "result.json", row)
    print(f"Completed {folder.name}: {row['epochs_run']} epochs, best {row['best_epoch']}, "
          f"{fit_wall_seconds:.1f}s", flush=True)
    return row, pred


def counts(item, session):
    train, val = session_entries(item, session)
    return dict(repeat=item["repeat"], fold=item["fold"], seed=item["seed"], session=session + 1,
                train=len(train), validation=len(val),
                train_active=sum(e.mode == 0 for e in train), train_passive=sum(e.mode == 1 for e in train),
                validation_active=sum(e.mode == 0 for e in val), validation_passive=sum(e.mode == 1 for e in val),
                shared_physical_trials=len({e.physical_key for e in train} & {e.physical_key for e in val}))


def concat(parts):
    keys = (*cv.IDENTITY, "Y_true", "Y_pred")
    return cv.canonical({key: np.concatenate([p[key] for p in parts]) for key in keys})


def fold_reference(archive, api, item):
    stem = cv.predictions_path("F4", item["repeat"], item["fold"])
    details = json.loads(archive.read(cv.ROOT + stem + "config.json"))
    assert details["model_config"] == json.loads(json.dumps(api["F4_CONFIG"]))
    assert details["train_config"] == api["TRAIN_CONFIG"]
    assert details["group_loss_weights"] == WEIGHTS
    assert details["lag_bins"] == list(LAGS) and details["trial_batch_size"] == 12
    assert details["reset_training_rng_after_model_construction"] and not details["holdout_evaluated"]
    pred = cv.canonical(cv.archive_predictions(archive, stem + "pred_val.npz",
                                                (*cv.IDENTITY, "Y_true", "Y_pred", "direction_true")))
    initial, = cv.archive_csv(archive, stem + "result.csv")
    assert int(initial["n_model_params"]) == F4_PARAMETERS
    return initial, pred


def stats(pred, model, repeat, session, parameters):
    if session:
        pred = {key: value[pred["session_id"] == session - 1] for key, value in pred.items()}
    return dict(model=model, repeat=repeat, session=session, parameters=parameters, **cv.scores(pred))


def tables(output, scores, folds):
    cv.write_csv(output / "fold_diagnostics.csv", folds)
    cv.write_csv(output / "repeat_scores.csv", scores)
    comparisons, paired = [], []
    for session in range(5):
        by_scope = [r for r in scores if r["session"] == session]
        for model in ("F4", "Session specialists"):
            rows = [r for r in by_scope if r["model"] == model]
            keys = [k for k in rows[0] if k.endswith("_r2")]
            comparisons.append(dict(model=model, session=session, parameters=rows[0]["parameters"],
                                    **{k: float(np.mean([r[k] for r in rows])) for k in keys},
                                    **{f"{k}_min": min(r[k] for r in rows) for k in keys},
                                    **{f"{k}_max": max(r[k] for r in rows) for k in keys}))
        for repeat in cv.REPEATS:
            ref, spec = [next(r for r in by_scope if r["model"] == model and r["repeat"] == repeat)
                         for model in ("F4", "Session specialists")]
            paired.append(dict(session=session, repeat=repeat,
                               **{k: spec[k]-ref[k] for k in keys}))
    cv.write_csv(output / "comparison.csv", comparisons)
    cv.write_csv(output / "paired_repeat_differences.csv", paired)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "code-archive", "mat-data", "split-catalog", "output-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--smoke-only", action="store_true")
    args = parser.parse_args()
    out = args.output_dir.resolve()
    branch = subprocess.check_output(["git", "-C", str(REPO), "branch", "--show-current"],
                                     text=True).strip()
    if not torch.cuda.is_available():
        parser.error("A CUDA GPU is required")
    if out.exists() or not out.is_relative_to(REPO / "outputs"):
        parser.error("Use a new ignored directory under outputs/")
    subprocess.run(["git", "-C", str(REPO), "check-ignore", "-q", str(out)], check=True)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    source = load_verified_source(args.code_archive)
    api = api_from_archive(source)
    config = api["F4_CONFIG"]
    entries, _ = prep.read_catalog(args.split_catalog, include_historical_development=True)
    with zipfile.ZipFile(args.archive) as archive:
        folds = cv.historical_folds(entries, archive)
        signals = prep.load_signals(args.mat_data, entries)
        verification = cv.verify_targets(folds, signals, archive)
        references, archived_repeats = {}, {}
        for repeat in cv.REPEATS:
            archived_repeats[repeat] = cv.canonical(cv.archive_predictions(
                archive, f"reports/F4/oof/F4_repeat_{repeat}_pooled_oof.npz",
                (*cv.IDENTITY, "Y_true", "Y_pred")))
        for item in folds:
            initial, pred = fold_reference(archive, api, item)
            for session in range(4):
                train, val = session_entries(item, session)
                assert {e.mode for e in train} == {e.mode for e in val} == {0, 1}
                ref = {k: a[pred["session_id"] == session] for k, a in pred.items()}
                validate_prediction(None, ref, val, signals)
                references[(item["repeat"], item["fold"], session)] = initial, ref
    print("Archived folds, as-run F4 configuration, identities, and targets verified.", flush=True)
    out.mkdir()
    for source_file in (Path(__file__), Path(historical.__file__), Path(cv.__file__), Path(prep.__file__)):
        shutil.copyfile(source_file, out / source_file.name)
    shutil.copyfile(HERE / "README.md", out / "README.md")
    (out / "historical_archive_source.py").write_bytes(source)
    cv.write_json(out / "protocol.json", dict(
        branch=branch, architecture=config, training=api["TRAIN_CONFIG"], lag_bins=LAGS,
        neural_widths=WIDTHS, loss_group_weights=WEIGHTS, specialist_parameters=PARAMETERS,
        total_parameters=sum(PARAMETERS), f4_parameters=F4_PARAMETERS, limitations=cv.NOTE,
        initialization="One adapter and embedding row sliced from the archived seeded F4 initialization",
        scoring="Use common archived original-unit targets after verifying specialist inverse-scaled values",
        torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
        python=platform.python_version(), numpy=np.__version__, sklearn=sklearn.__version__,
        paths={k: str(v.resolve()) for k, v in vars(args).items() if isinstance(v, Path)},
        source_hashes={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in out.glob("*.py")},
        **verification))
    cv.write_csv(out / "session_fold_counts.csv",
                 [counts(item, session) for item in folds for session in range(4)])
    cv.write_json(out / "fold_manifest.json", [
        {**{k: v for k, v in item.items() if k not in ("train", "validation")},
         "sessions": {f"S{s+1}": {label: [e.group_key for e in item[label] if e.session == s]
                                  for label in ("train", "validation")}
                      for s in range(4)}} for item in folds])
    smoke = out / "smoke"
    smoke.mkdir()
    item = folds[0]
    try:
        for session in (2, 3):
            initial, ref = references[(item["repeat"], item["fold"], session)]
            train_one(api, item, session, smoke / f"S{session+1}", config, ref, initial,
                      signals, smoke=True)
    except Exception:
        cv.write_json(smoke / "failed.json", dict(traceback=traceback.format_exc()))
        raise
    cv.write_json(smoke / "passed.json", dict(sessions=[3,4], checkpoint_reload=True,
                                             archived_forward_equivalence=True))
    print("Both GPU smoke tests passed.", flush=True)
    if args.smoke_only:
        return
    runs, scores = [], []
    for repeat in cv.REPEATS:
        parts = []
        for item in [i for i in folds if i["repeat"] == repeat]:
            for session in range(4):
                tag = f"S{session+1}_{cv.tag('F4', repeat, item['fold'])}"
                try:
                    initial, reference = references[(repeat, item["fold"], session)]
                    row, pred = train_one(api, item, session, out / tag, config, reference, initial, signals)
                    parts.append(pred)
                    runs.append(row)
                except Exception:
                    cv.write_json(out / "failed.json", dict(run=tag, completed=len(runs),
                                                           traceback=traceback.format_exc()))
                    raise
        combined = concat(parts)
        archived = archived_repeats[repeat]
        for key in (*cv.IDENTITY, "Y_true"):
            np.testing.assert_array_equal(combined[key], archived[key])
        np.savez_compressed(out / f"Session_specialists_repeat_{repeat}_pooled_oof.npz", **combined)
        for session in range(5):
            scores.append(stats(archived, "F4", repeat, session, F4_PARAMETERS))
            scores.append(stats(combined, "Session specialists", repeat, session,
                                PARAMETERS[session-1] if session else sum(PARAMETERS)))
        cv.write_csv(out / f"repeat_{repeat}_scores.csv", [r for r in scores if r["repeat"] == repeat])
    tables(out, scores, runs)
    cv.write_json(out / "complete.json", dict(completed_fits=len(runs), failed_runs=[]))
    print(f"Completed {len(runs)} fits. Results in {out}", flush=True)


if __name__ == "__main__":
    main()
