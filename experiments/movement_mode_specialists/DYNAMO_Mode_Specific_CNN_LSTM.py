"""Run the historical F5 CNN-LSTM independently on each movement mode."""
import argparse
import ast
import gc
import hashlib
import json
import os
import platform
import random
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import sklearn
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
from experiments._historical_source import load_verified_source
from experiments.mlp import DYNAMO_MLP_Baseline as preprocessing
from experiments.mlp import DYNAMO_MLP_Historical_CV as cv

MODEL_SIZE = 1_278_261
DEVICE = torch.device("cuda")
MODES = ("Active", "Passive")
SLICES = {key: (a, b) for key, (a, b, _) in preprocessing.GROUPS.items()}
WEIGHTS = {key: w for key, (_, _, w) in preprocessing.GROUPS.items()}
LAGS = tuple(range(21))
DEFINITIONS = set("""
set_seed GlobalTrialSequenceDataset trial_sequence_padding_collate_fn
build_global_trial_sequence_loaders move_batch_to_device inverse_transform_y
group_weighted_mse_loss mode_balanced_group_weighted_mse_loss multitask_loss
NonlinearSessionAdapter _valid_group_count A10PlainPreActConvBlock1D
GroupConditionedRegressionExpert ModeGatedGroupConditionedRegressionHead
DYNAMOFinalTrialDecoder _make_variant build_state_model_from_data
_capture_global_rng_state _restore_global_rng_state _copy_matching_state_tensors_from_reference
apply_canonical_f4_shared_initialization _flatten_trial_batch train_one_epoch_state_conditioned
evaluate_state_conditioned train_state_conditioned_model collect_predictions_state_conditioned
_state_dict_sha256
""".split())
CONSTANTS = {"REG_GROUP_ORDER", "COMMON_MODEL_CONFIG", "F4_CONFIG", "F5_CONFIG", "TRAIN_CONFIG", "KEEP_DIRECTIONS"}
TRAIN_CALLERS = {"train_one_epoch_state_conditioned", "evaluate_state_conditioned",
                 "collect_predictions_state_conditioned"}


def selected_nodes(source):
    tree = ast.parse(source)
    nodes = {}
    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in DEFINITIONS:
            nodes[node.name] = node
        elif (isinstance(node, ast.Assign) and len(node.targets) == 1
              and isinstance(node.targets[0], ast.Name) and node.targets[0].id in CONSTANTS):
            nodes[node.targets[0].id] = node
    if nodes.keys() != DEFINITIONS | CONSTANTS:
        raise ValueError(f"Missing historical definitions: {(DEFINITIONS | CONSTANTS) - nodes.keys()}")
    return nodes


class SpecialistCalls(ast.NodeTransformer):
    """Pass only X/session to the model and evaluate the one populated mode."""
    def __init__(self, validation):
        self.validation = validation
        self.call_changes = self.mode_changes = 0

    def visit_Call(self, node):
        if isinstance(node.func, ast.Name) and node.func.id == "model":
            for item in node.keywords:
                if item.arg == "mode_true_for_reg":
                    node.keywords.remove(item)
                    self.call_changes += 1
                    break
        return self.generic_visit(node)

    def visit_Assign(self, node):
        if (self.validation and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id == "mode_values"):
            if ast.unparse(node.value) != "(0, 1)":
                raise ValueError("Unexpected historical evaluator")
            node.value = ast.parse("(loader.dataset[0]['mode'],)", mode="eval").body
            self.mode_changes += 1
        return self.generic_visit(node)


def historical_api(archived_source):
    # This is the original code delivered together with the historical study.
    # The packaged ablation copy omits an unused residual variant.
    nodes = selected_nodes(archived_source)
    for name in TRAIN_CALLERS:
        adapter = SpecialistCalls(name == "evaluate_state_conditioned")
        adapter.visit(nodes[name])
        if adapter.call_changes != 1 or adapter.mode_changes != int(adapter.validation):
            raise ValueError(f"Unexpected number of specialist adaptations in {name}")
    api = dict(globals(), REG_SLICES=SLICES, EXPECTED_TRIAL_SEQUENCE_STEPS=40,
               DETERMINISTIC_RUNS=True, CANONICAL_SHARED_INITIALIZATION_VARIANT_ID="F4")
    tree = ast.fix_missing_locations(ast.Module(body=list(nodes.values()), type_ignores=[]))
    exec(compile(tree, "archived_F5_selected_definitions", "exec"), api)
    reference_class = api["DYNAMOFinalTrialDecoder"]

    class Specialist(reference_class):
        def forward(self, X_padded, session_id):
            if self.use_mode_embedding or self.use_mode_gated_experts:
                raise ValueError("Specialist requires the mode-agnostic F5 graph")
            # The historical F5 public forward uses only the shape of this
            # placeholder in its disabled gate, never its values.
            return super().forward(X_padded, session_id,
                                   torch.zeros_like(session_id))

    return api, Specialist


def prepare(train, validation, signals):
    if not train or not validation or {e.mode for e in train + validation} not in ({0}, {1}):
        raise ValueError("Specialist partition must contain exactly one mode")
    if set(train) & set(validation):
        raise ValueError("An epoch crosses the fold")
    scaler_type = preprocessing.HistoricalDenseScaler
    neural = [scaler_type().fit(np.concatenate([
        np.sqrt(np.maximum(signals[e][0], 0.0)) for e in train if e.session == s]))
        for s in range(len(preprocessing.WIDTHS))]
    target = scaler_type().fit(np.concatenate([signals[e][1] for e in train]))

    def transform(entries, session):
        subset = [e for e in entries if e.session == session]
        x = neural[session].transform(np.concatenate([
            np.sqrt(np.maximum(signals[e][0], 0.0)) for e in subset]))
        y = target.transform(np.concatenate([signals[e][1] for e in subset]))
        return dict(X=x.reshape(len(subset), 60, -1), y_reg=y.reshape(len(subset), 60, 17),
                    mask=np.ones((len(subset), 60), dtype=bool),
                    session_id=np.asarray([e.session for e in subset]),
                    mode=np.asarray([e.mode for e in subset]),
                    trial_id=np.asarray([e.trial for e in subset]),
                    original_trial_index=np.asarray([e.row for e in subset]),
                    direction=np.asarray([e.direction for e in subset]),
                    group_key=np.asarray([e.group_key for e in subset]))

    data = {name: [transform(part, s) for s in range(len(neural))]
            for name, part in (("train", train), ("val", validation))}
    return data, neural, target


def model_for_fold(api, specialist, data, seed):
    api["set_seed"](seed, deterministic=True)
    model, info = api["build_state_model_from_data"](data, LAGS, SLICES, api["F5_CONFIG"], DEVICE)
    init = api["apply_canonical_f4_shared_initialization"](model, data, LAGS, SLICES, seed)
    # Rebind the class in-place. The inherited constructor and every tensor are
    # unchanged, including RNG order and the historical F4 canonical initialization.
    model.__class__ = specialist
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == MODEL_SIZE
    assert isinstance(model.regression_head, api["GroupConditionedRegressionExpert"])
    assert len(model.session_adapters) == 4 and isinstance(model.session_embedding, nn.Embedding)
    assert not model.use_mode_embedding and not model.use_mode_gated_experts
    assert [c.kernel_size[0] for c in model.cnn_encoder.modules()
            if isinstance(c, nn.Conv1d)] == [3, 3, 5, 5]
    assert not model.trial_rnn.bidirectional and model.trial_rnn.hidden_size == 128
    return model, init


def verify_reference(archive, api, item):
    path = cv.predictions_path("F5", item["repeat"], item["fold"])
    config = json.loads(archive.read(cv.ROOT + path + "config.json"))
    config_json = json.loads(json.dumps(api["F5_CONFIG"]))
    for key, value in config_json.items():
        if config["model_config"].get(key) != value:
            raise ValueError(f"F5 configuration differs: {key}")
    assert config["train_config"] == api["TRAIN_CONFIG"]
    assert config["lag_bins"] == list(LAGS) and config["trial_batch_size"] == 12
    assert config["group_loss_weights"] == WEIGHTS
    if not config["reset_training_rng_after_model_construction"]:
        raise ValueError("Training RNG protocol differs from archive")
    return cv.archive_csv(archive, path + "result.csv")[0], cv.canonical(
        cv.archive_predictions(archive, path + "pred_val.npz",
                               (*cv.IDENTITY, "Y_true", "direction_true")))


def validate_alignment(pred, reference, validation, signals, require_predictions):
    expected = cv.canonical({**cv.identities(validation),
                             "direction_true": np.repeat([e.direction for e in validation], 40),
                             "raw": np.concatenate([signals[e][1][20:] for e in validation])})
    for key in (*cv.IDENTITY, "direction_true"):
        np.testing.assert_array_equal(expected[key], reference[key])
    np.testing.assert_allclose(expected["raw"], reference["Y_true"], atol=3e-5, rtol=4e-7)
    if require_predictions:
        for key in (*cv.IDENTITY, "direction_true"):
            np.testing.assert_array_equal(pred[key], expected[key])
        y = pred["Y_true"]
        assert y.shape == pred["Y_pred"].shape == (40 * len(validation), 17)
        assert np.isfinite(pred["Y_pred"]).all() and np.isfinite(pred["direction_logits"]).all()
        np.testing.assert_allclose(y, expected["raw"], atol=3e-5, rtol=4e-7)
        pred["Y_true_specialist_inverse"] = y
        # Use the exact archived original-unit target array for all three approaches.
        pred["Y_true"] = reference["Y_true"]


def direction_gradient_audit(api, model, loader):
    model.eval()
    batch = api["move_batch_to_device"](next(iter(loader)), DEVICE)
    x = batch["X"][:2]
    sessions = batch["session_id"][:2]
    y = batch["direction"][:2].repeat_interleave(40)
    out = model(x, sessions)
    # Verify the wrapper is numerically identical to historical F5 with either
    # movement label, including direction logits.
    for value in (0, 1):
        reference = type(model).__bases__[0].forward(model, x, sessions,
                                                      torch.full_like(sessions, value))
        for key in out:
            torch.testing.assert_close(reference[key], out[key], atol=0, rtol=0)
    params = list(model.named_parameters())
    grads = torch.autograd.grad(F.cross_entropy(out["direction_logits"].reshape(-1, 4), y),
                                [p for _, p in params], allow_unused=True)
    reached = [name for (name, _), gradient in zip(params, grads) if gradient is not None]
    assert {n.split(".")[0] for n in reached} == {
        "session_embedding", "direction_mlp_branch", "direction_head"}
    assert all(torch.isfinite(g).all() for g in grads if g is not None)
    return reached


def partition(item, mode):
    return ([e for e in item[key] if e.mode == mode] for key in ("train", "validation"))


def train_one(api, model, data, target, neural, item, mode, folder, config, reference,
              validation, signals, archived_initial, initialization):
    folder.mkdir()
    seed = item["seed"]
    initial = api["_state_dict_sha256"](model.state_dict())
    if (initial != archived_initial["initial_state_sha256"] or
            initialization["n_copied_tensors"] != int(archived_initial["canonical_shared_initialization_copied_tensors"])):
        raise ValueError(f"Historical initial-state verification failed: {folder.name}; "
                         f"actual={initial}, archived={archived_initial['initial_state_sha256']}")
    loaders, _ = api["build_global_trial_sequence_loaders"](data, LAGS, train_shuffle_seed=seed)
    api["set_seed"](seed, deterministic=True)
    start = time.perf_counter()
    result = api["train_state_conditioned_model"](model, loaders, DEVICE, SLICES, WEIGHTS,
                                                  api["F5_CONFIG"], config)
    pred = cv.canonical(api["collect_predictions_state_conditioned"](model, loaders["val"],
                                                                       DEVICE, target))
    validate_alignment(pred, reference, validation, signals, require_predictions=True)
    if not all(np.isfinite(p.detach().cpu().numpy()).all() for p in model.parameters()):
        raise ValueError("Nonfinite checkpoint weights")
    best = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    checkpoint = folder / "best_model.pt"
    torch.save(dict(model_state_dict=best, mode=MODES[mode], seed=seed,
                    best_epoch=result["best_epoch"], config=api["F5_CONFIG"]), checkpoint)
    with zipfile.ZipFile(checkpoint) as archive:
        assert archive.testzip() is None
    scalers = {}
    for label, scaler in [("y", target), *[(f"x{i}", sc) for i, sc in enumerate(neural)]]:
        for field in ("mean_", "var_", "scale_", "n_samples_seen_"):
            scalers[f"{label}_{field}"] = getattr(scaler, field)
    np.savez(folder / "scalers.npz", **scalers)
    np.savez_compressed(folder / "predictions.npz", **pred)
    with np.load(folder / "predictions.npz", allow_pickle=False) as saved:
        for key in (*cv.IDENTITY, "Y_true", "Y_pred"):
            np.testing.assert_array_equal(saved[key], pred[key])
    history = result["history"]
    cv.write_csv(folder / "history.csv",
                 [dict(zip(history, row)) for row in zip(*history.values())])
    row = dict(mode=MODES[mode], repeat=item["repeat"], fold=item["fold"], seed=seed,
               parameters=MODEL_SIZE, best_epoch=result["best_epoch"],
               best_val_reg=result["best_val_reg"],
               seconds=time.perf_counter() - start, initial_state_sha256=initial,
               best_state_sha256=api["_state_dict_sha256"](model.state_dict()),
               **{f"{key}_r2": float(cv.r2_score(
                   pred["Y_true"][:, a:b].astype(np.float64), pred["Y_pred"][:, a:b].astype(np.float64)))
                  for key, (a, b) in cv.GROUPS.items()})
    cv.write_json(folder / "result.json", row)
    print(f"Completed {folder.name} in {row['seconds']:.1f}s", flush=True)
    return row, pred


def combine(parts):
    keys = (*cv.IDENTITY, "Y_true", "Y_pred")
    return cv.canonical({key: np.concatenate([part[key] for part in parts]) for key in keys})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "code-archive", "mat-data", "split-catalog", "output-dir"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--smoke-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    branch = subprocess.check_output(["git", "-C", str(REPO), "branch", "--show-current"],
                                     text=True).strip()
    if not torch.cuda.is_available():
        parser.error("A CUDA GPU is required")
    if output.exists() or not output.is_relative_to(REPO / "outputs"):
        parser.error("Use a new directory under outputs/")
    subprocess.run(["git", "-C", str(REPO), "check-ignore", "-q", str(output)], check=True)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    reference_source = REPO / "ablations" / "historical_f_series" / "train.py"
    archived_source = load_verified_source(args.code_archive)
    api, specialist = historical_api(archived_source)
    entries, _ = preprocessing.read_catalog(args.split_catalog, include_historical_development=True)
    with zipfile.ZipFile(args.archive) as archive:
        folds = cv.historical_folds(entries, archive)
        signals = preprocessing.load_signals(args.mat_data, entries)
        verification = cv.verify_targets(folds, signals, archive)
        references = cv.archived_scores(archive, entries)
        checks = {}
        for item in folds:
            archived_initial, pred = verify_reference(archive, api, item)
            for mode in (0, 1):
                _, val = partition(item, mode)
                ref = {key: value[pred["mode_true"] == mode] for key, value in pred.items()}
                validate_alignment(None, ref, val, signals, require_predictions=False)
                checks[(item["repeat"], item["fold"], mode)] = archived_initial, ref
    print("Verified all archived folds, full-model targets, specialist identities and F5 configuration.",
          flush=True)
    output.mkdir()
    for file in (Path(__file__), Path(preprocessing.__file__), Path(cv.__file__), reference_source):
        shutil.copyfile(file, output / file.name)
    (output / "historical_archive_source.py").write_bytes(archived_source)
    cv.write_json(output / "protocol.json", dict(
        branch=branch, training=api["TRAIN_CONFIG"], architecture=api["F5_CONFIG"],
        notes=cv.NOTE, parameters_per_model=MODEL_SIZE, parameters_combined=2 * MODEL_SIZE,
        input_neurons=preprocessing.WIDTHS, lags=LAGS, loss_group_weights=WEIGHTS,
        torch=torch.__version__, numpy=np.__version__, sklearn=sklearn.__version__,
        cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(), python=platform.python_version(),
        initialization="Separate storages, same archived fold seed and F4 canonical initialization",
        path_args={k: str(v.resolve()) for k, v in vars(args).items() if isinstance(v, Path)},
        source_hashes={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in output.glob("*.py")},
        **verification))
    cv.write_json(output / "fold_manifest.json", [
        {**{k: v for k, v in item.items() if k not in ("train", "validation")},
         **{label: {MODES[m]: [e.group_key for e in item[label] if e.mode == m] for m in (0, 1)}
            for label in ("train", "validation")}} for item in folds])
    cv.write_csv(output / "archived_repeat_scores.csv", references)
    smoke_dir = output / "smoke"
    smoke_dir.mkdir()
    fold = folds[0]
    prepared = [prepare(*partition(fold, mode), signals) for mode in (0, 1)]
    models = [model_for_fold(api, specialist, data, fold["seed"]) for data, _, _ in prepared]
    pointers = [{p.untyped_storage().data_ptr() for p in model.parameters()} for model, _ in models]
    assert not pointers[0].intersection(pointers[1])
    for mode, ((data, neural, target), (model, init)) in enumerate(zip(prepared, models)):
        loaders, _ = api["build_global_trial_sequence_loaders"](data, LAGS, train_shuffle_seed=fold["seed"])
        reached = direction_gradient_audit(api, model, loaders["val"])
        cv.write_json(smoke_dir / f"{MODES[mode]}_gradients.json", reached)
        ref_init, ref = checks[(fold["repeat"], fold["fold"], mode)]
        train_one(api, model, data, target, neural, fold, mode, smoke_dir / MODES[mode],
                  dict(api["TRAIN_CONFIG"], epochs=1), ref, list(partition(fold, mode))[1],
                  signals, ref_init, init)
    del models, prepared, model, data, loaders
    gc.collect()
    torch.cuda.empty_cache()
    cv.write_json(smoke_dir / "passed.json", dict(independent_storage=True,
                                                 historical_direction_gradient_audit=True))
    print("Both GPU smoke tests passed.", flush=True)
    if args.smoke_only:
        return
    rows, scores, failures = [], [], []
    for repeat in cv.REPEATS:
        repeat_parts = []
        for item in [f for f in folds if f["repeat"] == repeat]:
            for mode in (0, 1):
                name = f"{MODES[mode]}_{cv.tag('F5', repeat, item['fold'])}"
                try:
                    train, validation = partition(item, mode)
                    data, neural, target = prepare(train, validation, signals)
                    model, init = model_for_fold(api, specialist, data, item["seed"])
                    ref_init, ref = checks[(repeat, item["fold"], mode)]
                    row, prediction = train_one(api, model, data, target, neural, item, mode,
                                                output / name, api["TRAIN_CONFIG"], ref,
                                                validation, signals, ref_init, init)
                    repeat_parts.append(prediction)
                    rows.append(row)
                    del model
                except Exception:
                    import traceback
                    failures.append(dict(run=name, traceback=traceback.format_exc()))
                    cv.write_json(output / "failed.json", failures)
                    raise
        sweep = combine(repeat_parts)
        for key, val in cv.canonical(cv.identities(entries)).items():
            np.testing.assert_array_equal(sweep[key], val)
        np.savez_compressed(output / f"Specialists_repeat_{repeat}_pooled_oof.npz", **sweep)
        scores.append(dict(model="Specialists", repeat=repeat, parameters=2 * MODEL_SIZE,
                           **cv.scores(sweep)))
    cv.write_csv(output / "fold_scores.csv", rows)
    cv.write_csv(output / "repeat_scores.csv", references + scores)
    comparisons, differences = [], []
    for variant in ("F4", "F5", "Specialists"):
        by_model = [row for row in references + scores if row["model"] == variant]
        comparisons.append(dict(model=variant, parameters=by_model[0]["parameters"],
                                parameters_per_decoder=MODEL_SIZE if variant == "Specialists"
                                else by_model[0]["parameters"],
                                **{k: float(np.mean([row[k] for row in by_model]))
                                   for k in by_model[0] if k.endswith("_r2")}))
        if variant != "Specialists":
            for specialist_score, reference in zip(scores, by_model):
                assert specialist_score["repeat"] == reference["repeat"]
                differences.append(dict(reference=variant, repeat=reference["repeat"],
                                        **{k: specialist_score[k] - reference[k]
                                           for k in reference if k.endswith("_r2")}))
    cv.write_csv(output / "comparison.csv", comparisons)
    cv.write_csv(output / "paired_repeat_differences.csv", differences)
    cv.write_json(output / "complete.json", dict(completed_fits=len(rows), failed_runs=failures))
    print(f"Completed {len(rows)} specialist fits. Results in {output}", flush=True)


if __name__ == "__main__":
    main()
