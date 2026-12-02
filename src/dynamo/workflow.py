"""Train and evaluate the frozen DYNAMO multitask protocol."""
import argparse
from collections import Counter
from contextlib import contextmanager
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import signal
import sys
import tempfile
import time
import uuid

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch
from torch import nn
from . import metrics as test_metrics, science

HOME = Path(__file__).resolve().parent
PROTOCOL = HOME / "protocol"
HOLDOUT_CONFIRM = "EVALUATE FIXED HOLDOUT"
UNLOCK_CONFIRM = "PREVIOUS DYNAMO PROCESS HAS ENDED"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def key_hash(keys):
    return hashlib.sha256("\n".join(sorted(keys)).encode()).hexdigest()


def target_hash(array):
    return hashlib.sha256(np.ascontiguousarray(array, dtype="<f4").tobytes()).hexdigest()


def atomic(path, write):
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", suffix=".tmp",
                                     delete=False) as handle:
        tmp = Path(handle.name)
    try:
        write(tmp)
        with tmp.open("r+b") as handle:
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def save(path, value):
    atomic(path, lambda p:p.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n", encoding="utf8"))


def save_arrays(path, arrays):
    def write(p):
        with p.open("wb") as handle:
            np.savez_compressed(handle, **arrays)
    atomic(path, write)


def save_history(path, rows):
    def write(p):
        with p.open("w", newline="", encoding="utf8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    atomic(path, write)


def catalog_entries(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        entries = []
        for row in csv.DictReader(handle):
            entry = science.Entry(*(int(row[key]) for key in (
                "session_id", "original_trial_index", "trial_id", "mode", "direction")), row["final_split"])
            require(entry.group_key == row["group_key"] and entry.session in range(4)
                    and entry.row >= 0 and entry.mode in (0, 1) and entry.direction in range(4),
                    f"Invalid catalog row in {path}")
            entries.append(entry)
    require(len({(entry.session, entry.row) for entry in entries}) == len(entries),
            f"Duplicate epoch identities in {path}")
    return entries


def package():
    hashes = read(PROTOCOL / "sha256.json")
    for name, digest in hashes.items():
        require(sha(PROTOCOL / name) == digest, f"Protocol checksum mismatch: {name}")
    manifest = {**hashes, **{name: sha(HOME / name) for name in ("science.py", "metrics.py", "workflow.py")}}
    config = read(PROTOCOL / "frozen_config.json")
    entries = catalog_entries(PROTOCOL / "development_catalog.csv")
    by = {entry.group_key: entry for entry in entries}
    require(all(entry.split == science.DEV for entry in entries)
            and len(by) == 2422 and key_hash(by) == config["development_sha256"],
            "Development membership differs from the archive")
    folds = read(PROTOCOL / "fold_manifest.json")
    refs = read(PROTOCOL / "fold_reference.json")
    require([(f["repeat"], f["fold"]) for f in folds] ==
            [(r, k) for r in range(3, 8) for k in range(1, 6)] and set(refs) == {tag(f) for f in folds},
            "Expected historical repeats 3–7 with exactly five folds each")
    for fold in folds:
        train, val = map(set, (fold["train"], fold["validation"]))
        require(not train & val and train | val == by.keys()
                and len(train) == len(fold["train"]) and len(val) == len(fold["validation"])
                and key_hash(train) == fold["train_sha256"] and key_hash(val) == fold["validation_sha256"]
                and fold["split_seed"] == 1000 * fold["repeat"] + 42
                and fold["seed"] == fold["split_seed"] + fold["fold"],
                f"Archived split or seed mismatch: {tag(fold)}")
    for repeat in config["cv"]["repeats"]:
        require(Counter(key for f in folds if f["repeat"] == repeat for key in f["validation"]) == Counter(by.keys()),
                f"Incomplete OOF coverage for repeat {repeat}")
    config["cv"].update(folds=folds, archive_reference=refs)
    return config, by, manifest


def tag(fold):
    return f"r{fold['repeat']:02d}f{fold['fold']}s{fold['seed']}"


def verify_data(data_dir):
    for name, digest in read(PROTOCOL / "matlab_sha256.json").items():
        path = data_dir / name
        require(path.is_file() and sha(path) == digest, f"Missing or altered MATLAB file: {path}")
    print("Verified four original MATLAB files.", flush=True)


def load_run_signals(data_dir, entries, config, *, partition=science.DEV):
    if config.get("archival_validation", True):
        return science.load_signals(data_dir, entries, partition=partition)
    return science.load_signals(data_dir, entries, partition=partition, check_compatibility=True)


def record_inputs(root, data_dir, action, config):
    folder = root / "input-verification"
    folder.mkdir(exist_ok=True)
    save(folder / f"{action}-{uuid.uuid4().hex}.json", {
        "action": action,
        "validation": "archival" if config["archival_validation"] else "compatibility",
        "recorded_utc": datetime.now(timezone.utc).isoformat(),
        "matlab_file_sha256": {name: sha(data_dir / name) for name in read(PROTOCOL / "matlab_sha256.json")},
    })


def training_arrays(train, signals):
    neural = [science.HistoricalDenseScaler().fit(np.concatenate([
              np.sqrt(np.maximum(signals[e][0],0.)) for e in train if e.session==s])) for s in range(4)]
    target = science.HistoricalDenseScaler().fit(np.concatenate([signals[e][1] for e in train]))
    return neural,target,science.pack(train,signals,neural,target)


def verify_identities(entries, pred):
    ordered = science.canonical(science.identities(entries))
    for key, value in ordered.items():
        np.testing.assert_array_equal(pred[key],value)
    direction={(e.session,e.row):e.direction for e in entries}
    np.testing.assert_array_equal(pred["direction_true"],[
        direction[s,r] for s,r in zip(pred["session_id"],pred["original_trial_index"],strict=True)])


def verify_targets(entries, pred, expected):
    verify_identities(entries, pred)
    require(target_hash(pred["Y_true"]) == expected["original_targets_sha256"], "Behavior targets differ")
    require(target_hash(pred["Y_true_scaled"]) == expected["scaled_targets_sha256"], "Scaled targets differ")


def check_packed_validation(entries, packed, target, expected):
    order=[e for s in range(4) for e in entries if e.session==s]
    ids=science.identities(order)
    scaled=np.concatenate([p["y_reg"][:,20:60,:].reshape(-1,17) for p in packed])
    p=dict(ids,Y_true_scaled=scaled,Y_true=science.inverse_transform_y(scaled,target),
           direction_true=np.repeat([e.direction for e in order],40))
    verify_targets(entries, science.canonical(p), expected)
    print("Checked original and scaled targets for",len(entries),"validation entries",flush=True)


def prepare_fold(config, by, signals, fold):
    train,val=([by[k] for k in fold[name]] for name in ("train","validation"))
    neural,target,packed=training_arrays(train,signals)
    pv=science.pack(val,signals,neural,target)
    if config.get("archival_validation", True):
        check_packed_validation(val,pv,target,config["cv"]["archive_reference"][tag(fold)])
    return neural,target,packed,pv,val


def build(config, packed, seed):
    science.set_seed(seed, deterministic=True)
    model, info = science.build_state_model_from_data({"train":packed},science.LAGS,
                              science.SLICES,config["architecture"],torch.device("cpu"))
    require(info["n_params"]==1_591_910, "Wrong model parameter count")
    drops = Counter(module.p for module in model.modules() if isinstance(module,nn.Dropout))
    require(drops==Counter({.25:3,.4:14,.15:2}),f"Unexpected dropout census: {drops}")
    require(model.trial_rnn.num_layers==1 and model.trial_rnn.hidden_size==128
            and model.trial_rnn.dropout==0.0, "Unexpected trial LSTM")
    return model


def initialization_record(model, fold, config):
    label = tag(fold)
    historical = config["cv"]["archive_reference"][label]["initial_sha256"]
    observed = science._state_dict_sha256(model.state_dict())
    version = str(torch.__version__)
    matches = observed == historical
    if not matches:
        print(f"WARNING: {label} initialization SHA-256 differs from the historical reference "
              f"(PyTorch {version}; observed {observed}; historical {historical}). "
              "Continuing the controlled experiment.", file=sys.stderr, flush=True)
    return dict(pytorch_version=version, observed_sha256=observed, historical_sha256=historical,
                matches_historical=matches)


def metrics(pred):
    result = science.scores(pred)
    for label,mask in (("all",slice(None)),("active",pred["mode_true"]==0),("passive",pred["mode_true"]==1)):
        sub = {key:val[mask] for key,val in pred.items()}
        vote = science.majority_vote_direction(sub,expected_samples_per_trial=40)
        require(vote["n_trials"]>0 and vote["mixed_label_groups"]==vote["bad_size_groups"]==0,
                "Invalid trial direction grouping")
        matrix, _, accuracy, balanced = test_metrics.direction_confusion(vote["y_true"], vote["y_pred"])
        _, _, bin_accuracy, bin_balanced = test_metrics.direction_confusion(sub["direction_true"], sub["direction_pred"])
        result["direction_"+label] = dict(accuracy=accuracy, balanced_accuracy=balanced, confusion_matrix=matrix.tolist(),
            n_entries=vote["n_trials"], ties=vote["tied_vote_groups"], bin_accuracy=bin_accuracy,
            bin_balanced_accuracy=bin_balanced)
    return result


def complete(folder, signature):
    if not (folder/"complete.json").is_file():
        return False
    manifest=read(folder/"complete.json")
    expect={"fit_config.json","best_model.pt","scalers.npz","history.csv"}
    if signature["stage"]!="refit":
        expect|={"predictions.npz","metrics.json"}
    require(set(manifest)==expect and read(folder/"fit_config.json")==signature, f"Completion configuration mismatch: {folder}")
    for name,h in manifest.items():
        require(sha(folder/name)==h,f"Completion checksum mismatch: {folder/name}")
    return True


def fit_signature(stage, manifest, fold, config):
    protocol = (config["refit"] if stage == "refit" else
                {key: config["cv"][key] for key in ("training", "selection")})
    return dict(stage=stage, fold=fold, protocol=protocol, architecture=config["architecture"],
                batch_size=config["batch_size"], group_weights=config["group_weights"], immutable_inputs=manifest)


def execution(request):
    device = torch.device("cuda" if request == "auto" and torch.cuda.is_available()
                          else "cpu" if request == "auto" else request)
    info = dict(device=device.type, python=platform.python_version(), torch=str(torch.__version__),
                numpy=np.__version__, platform=platform.platform(),
                sklearn=__import__("sklearn").__version__, scipy=__import__("scipy").__version__)
    if device.type == "cuda":
        require(torch.cuda.is_available(), "CUDA is unavailable")
        free, total = torch.cuda.mem_get_info(device)
        info.update(gpu=torch.cuda.get_device_name(device), free_bytes=free, total_bytes=total,
                    cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version())
    print(json.dumps(info), flush=True)
    return device, info


@contextmanager
def writer(root):
    root.mkdir(parents=True, exist_ok=True)
    lock = root / ".writer"
    try:
        lock.mkdir()
    except FileExistsError as exc:
        raise ValueError("Writer lock exists. Verify the previous DYNAMO process stopped before unlocking.") from exc
    token = uuid.uuid4().hex
    owner = lock / "owner.json"
    save(owner, dict(token=token, host=platform.node(), pid=os.getpid(),
                     created=datetime.now(timezone.utc).isoformat()))
    try:
        yield
    finally:
        if owner.is_file() and read(owner)["token"] == token:
            owner.unlink()
            lock.rmdir()


def capture(generator, device):
    name, keys, position, has_gauss, cached = np.random.get_state()
    cuda_state = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
    return dict(python=random.getstate(), numpy=(name, keys.tolist(), position, has_gauss, cached),
                torch_cpu=torch.get_rng_state(), cuda=cuda_state, shuffle=generator.get_state())


def recover(state, generator, device):
    require((state["cuda"] is not None) == (device.type == "cuda"), "Resume requires the same CPU/CUDA backend")
    random.setstate(state["python"])
    name, keys, pos, has_gauss, cached = state["numpy"]
    np.random.set_state((name, np.array(keys, dtype=np.uint32), pos, has_gauss, cached))
    torch.set_rng_state(state["torch_cpu"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"], device)
    generator.set_state(state["shuffle"])


def save_scalers(path, neural, target):
    values={f"{name}_{k}":getattr(scaler,k+"_") for name,scaler in
            [(f"x{i}",sc) for i,sc in enumerate(neural)]+[("y",target)]
            for k in ("mean","scale","var","n_samples_seen","n_features_in")}
    save_arrays(path,values)




def fit(folder, config, by, manifest, signals, stage, fold, device, environment):
    signature = fit_signature(stage, manifest, fold, config)
    require(folder.resolve()==folder,"Unexpected fit directory alias")
    if complete(folder,signature):
        print(f"Reusing completed {folder.name}",flush=True)
        return
    fresh=not folder.exists()
    resume=folder/"resume.pt"
    if not fresh:
        require(folder.is_dir() and not folder.is_symlink() and (folder/"fit_config.json").is_file()
                and read(folder/"fit_config.json")==signature,
                f"Incomplete or incompatible fit configuration: {folder}")
        require(resume.is_file() or {path.name for path in folder.iterdir()} == {"fit_config.json"},
                f"Incomplete fit without a usable epoch checkpoint: {folder}")
    cv = stage == "cv"
    ref=config["refit"]
    if cv:
        settings=config["cv"]["training"]
        neural,target,packed,pv,val=prepare_fold(config,by,signals,fold)
        seed, max_epochs = fold["seed"], settings["epochs"]
        val_loader,_,_=science.build_single_trial_sequence_loader(pv,science.LAGS,config["batch_size"],False)
    else:
        settings=ref["training"]
        neural,target,packed=training_arrays(list(by.values()),signals)
        seed,max_epochs=ref["seed"],ref["epochs"]
    loader,_,generator=science.build_single_trial_sequence_loader(packed,science.LAGS,
                                            config["batch_size"],True,seed)
    model=build(config,packed,seed)
    initialization = (initialization_record(model, fold, config) if cv and config.get("archival_validation", True) else
                      dict(pytorch_version=str(torch.__version__), observed_sha256=science._state_dict_sha256(model.state_dict())))
    environment = {**environment, "initialization": initialization}
    model.to(device).eval()
    audit_loader=loader if cv else science.build_single_trial_sequence_loader(
        packed,science.LAGS,min(config["batch_size"],8),False)[0]
    with torch.no_grad():
        batch=science.move_batch_to_device(next(iter(audit_loader)),device)
        check=model(batch["X"],batch["session_id"],batch["mode"])
        require(check["y_pred"].shape[1:]==(40,17) and check["direction_logits"].shape[1:]==(40,4)
                and all(torch.isfinite(v).all().item() for v in check.values()),"Invalid model outputs")
    del batch,check
    if cv:
        # Historical forward_sanity_check advances this shuffle generator once.
        science.set_seed(seed,deterministic=True)
    optimizer=torch.optim.AdamW(model.parameters(),lr=settings["lr"],weight_decay=settings["weight_decay"])
    if cv:
        scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode="min",
            factor=settings["scheduler_factor"],patience=settings["scheduler_patience"])
    else:
        scheduler=torch.optim.lr_scheduler.MultiStepLR(optimizer,milestones=[ref["lr_drop_after"]],
                                                        gamma=settings["lr_drop_factor"])
    status=dict(epoch=0,best_epoch=0,best_loss=float("inf"),best=None,history=[],environments=[])
    if resume.is_file():
        saved=torch.load(resume,map_location="cpu",weights_only=True)
        require(saved["signature"]==signature,"Resume provenance differs")
        status=saved["status"]
        require(1<=status["epoch"]<=max_epochs and [row["epoch"] for row in status["history"]]==
                list(range(1,status["epoch"]+1)),"Resume history is invalid")
        require(1<=status["best_epoch"]<=status["epoch"] and status["best"] is not None,
                "Best checkpoint state invalid")
        model.load_state_dict(saved["model"],strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        recover(saved["rng"], generator, device)
    elif fresh:
        folder.mkdir(parents=True,exist_ok=False)
        save(folder/"fit_config.json",signature)
    status["environments"].append(environment)
    weights=config["group_weights"]
    for epoch in range(status["epoch"]+1,max_epochs+1):
        if cv and status["epoch"]-status["best_epoch"]>=settings["patience"]:
            break
        start=time.monotonic()
        lr=optimizer.param_groups[0]["lr"]
        tr=science.train_one_epoch_state_conditioned(model,loader,optimizer,device,
                        science.SLICES,weights,config["architecture"]["lambda_direction"],settings["grad_clip"])
        row=dict(epoch=epoch,lr=lr,**{"train_"+k:v for k,v in tr.items()})
        if cv:
            va=science.evaluate_state_conditioned(model,val_loader,device,science.SLICES,
                                                   weights,config["architecture"]["lambda_direction"])
            scheduler.step(va["reg"])
            score=va["reg"]
            row.update({"validation_"+k:v for k,v in va.items()})
        else:
            scheduler.step()
            score=None
        require(all(np.isfinite(v) for v in row.values()),"Nonfinite training or validation metrics")
        if not cv or score<status["best_loss"]-settings["min_delta"]:
            status.update(best_epoch=epoch,best_loss=score,
                          best={k:v.detach().cpu().clone() for k,v in model.state_dict().items()})
        row["seconds"]=time.monotonic()-start
        status["epoch"]=epoch
        status["history"].append(row)
        payload=dict(signature=signature,status=status,model=model.state_dict(),
                     optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),rng=capture(generator, device))
        atomic(resume,lambda p:torch.save(payload,p))
        save_history(folder/"history.csv",status["history"])
        print(f"{folder.name}: saved epoch {epoch}/{max_epochs}; validation regression loss {score}",flush=True)
    require(cv or status["epoch"]==ref["epochs"],"Refit has not reached the frozen final epoch")
    checkpoint=dict(model_state_dict=status["best"],model_config=config["architecture"],best_epoch=status["best_epoch"],
                    validation_regression_loss=status["best_loss"],signature=signature,environment=status["environments"])
    atomic(folder/"best_model.pt",lambda p:torch.save(checkpoint,p))
    save_scalers(folder/"scalers.npz",neural,target)
    names=["fit_config.json","best_model.pt","history.csv","scalers.npz"]
    if cv:
        # Both outputs are generated from the same selected weight state, reloaded from disk.
        recovered=torch.load(folder/"best_model.pt",map_location="cpu",weights_only=True)
        model.load_state_dict(recovered["model_state_dict"],strict=True)
        pred=science.canonical(science.collect_predictions_state_conditioned(model,val_loader,device,target))
        if config.get("archival_validation", True):
            verify_targets(val,pred,config["cv"]["archive_reference"][tag(fold)])
        verify_predictions(val, pred)
        save_arrays(folder/"predictions.npz",pred)
        save(folder/"metrics.json",dict(metrics=metrics(pred),parameters=1_591_910,
            best_epoch=status["best_epoch"],epochs=status["epoch"],selection=config["cv"]["selection"],
            checkpoint_sha256=sha(folder/"best_model.pt"),
            initialization=status["environments"][0]["initialization"],
            peak_cuda_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None))
        names.extend(("predictions.npz","metrics.json"))
    save(folder/"complete.json",{name:sha(folder/name) for name in names})


def verify_predictions(entries, pred):
    verify_identities(entries, pred)
    observations = len(entries) * science.EXPECTED_TRIAL_SEQUENCE_STEPS
    for key, width in (("Y_true", 17), ("Y_pred", 17), ("Y_true_scaled", 17),
                       ("Y_pred_scaled", 17), ("direction_logits", 4)):
        require(pred[key].shape == (observations, width) and np.isfinite(pred[key]).all(),
                f"Invalid prediction tensor: {key}")
    np.testing.assert_array_equal(pred["direction_pred"], pred["direction_logits"].argmax(axis=1))


def collect_cv(root, config, by, manifest):
    parts = {repeat: [] for repeat in config["cv"]["repeats"]}
    fold_results = {}
    for fold in config["cv"]["folds"]:
        label = tag(fold)
        folder = root / "cv" / label
        signature = fit_signature("cv", manifest, fold, config)
        require(complete(folder, signature), f"All 25 CV fits are required; missing {label}")
        with np.load(folder / "predictions.npz", allow_pickle=False) as raw:
            pred = dict(raw)
        entries = [by[key] for key in fold["validation"]]
        verify_predictions(entries, pred)
        if config.get("archival_validation", True):
            verify_targets(entries, pred, config["cv"]["archive_reference"][label])
        recorded = read(folder / "metrics.json")
        require(recorded["checkpoint_sha256"] == read(folder / "complete.json")["best_model.pt"],
                f"Checkpoint link mismatch in {label}")
        parts[fold["repeat"]].append(pred)
        fold_results[label] = recorded

    repeat_results = {}
    for repeat, predictions in parts.items():
        joined = science.canonical({
            key: np.concatenate([p[key] for p in predictions]) for key in predictions[0]
        })
        verify_predictions(list(by.values()), joined)
        repeat_results[str(repeat)] = metrics(joined)
    results = list(repeat_results.values())
    reported = {key: [repeat[key] for repeat in results]
                for key in results[0] if key.endswith("_r2")}
    for subset in ("all", "active", "passive"):
        for metric in ("accuracy", "balanced_accuracy", "bin_accuracy", "bin_balanced_accuracy"):
            reported[f"direction_{subset}_{metric}"] = [
                repeat[f"direction_{subset}"][metric] for repeat in results
            ]
    descriptive = {key: dict(mean=float(np.mean(values)), sd=float(np.std(values, ddof=1)))
                   for key, values in reported.items()}
    return dict(scope="Development out-of-fold, five historical repeats", n_fits=len(fold_results),
                n_development_entries=len(by), parameters=1_591_910,
                repeats=repeat_results, mean_and_sample_sd=descriptive, folds=fold_results)


def load_holdout_catalog(path, config, development):
    expected = config["holdout"]
    require(sha(path) == expected["catalog_sha256"], "Use the unmodified archived split_catalog.csv")
    entries = catalog_entries(path)
    dev = [entry for entry in entries if entry.split == science.DEV]
    test = [entry for entry in entries if entry.split == science.HOLDOUT]
    require(dev == list(development.values()) and len(test) == expected["entries"]
            and len(dev) + len(test) == len(entries)
            and key_hash(e.group_key for e in test) == expected["membership_sha256"],
            "Fixed Holdout catalog differs from the verified partition")
    return test


def load_refit_scalers(path, development):
    with np.load(path, allow_pickle=False) as archive:
        return restore_refit_scalers(archive, development)


def restore_refit_scalers(archive, development):
    def restore(name, width, entries):
        scaler = science.HistoricalDenseScaler()
        for key in ("mean", "scale", "var", "n_samples_seen", "n_features_in"):
            setattr(scaler, key + "_", archive[f"{name}_{key}"])
        require(scaler.mean_.shape == scaler.scale_.shape == scaler.var_.shape == (width,)
                and np.isfinite(scaler.mean_).all() and np.isfinite(scaler.scale_).all()
                and (scaler.scale_ > 0).all() and int(scaler.n_features_in_) == width
                and int(scaler.n_samples_seen_) == entries * science.CROP_BINS,
                f"Invalid saved full-Development scaler: {name}")
        return scaler

    neural = [restore(f"x{s}", width, sum(e.session == s for e in development.values()))
              for s, width in enumerate(science.WIDTHS)]
    target = restore("y", 17, len(development))
    return neural, target


def evaluate_holdout(root, data_dir, catalog_path, device_choice, config, by, manifest):
    refit = root / "refit"
    signature = fit_signature("refit", manifest, None, config)
    require(complete(refit, signature), "Complete the full-Development refit before accessing Fixed Holdout")
    refit_hashes = read(refit / "complete.json")
    expected = config["holdout"]
    binding = dict(refit_checkpoint_sha256=refit_hashes["best_model.pt"],
                   refit_scalers_sha256=refit_hashes["scalers.npz"],
                   holdout_catalog_sha256=expected["catalog_sha256"],
                   holdout_membership_sha256=expected["membership_sha256"])
    folder = root / "holdout"
    outputs = ("started.json", "metrics.json", "predictions.npz", "regression_per_output.csv",
               "regression_group_mode.csv", "direction_metrics.csv", "direction_confusion.csv",
               "trial_direction_predictions.csv", "bootstrap_samples.csv", "bootstrap_95ci.csv")
    if (folder / "complete.json").is_file():
        checks = read(folder / "complete.json")
        require(set(checks) == set(outputs) and read(folder / "started.json")["inputs"] == binding,
                "Existing Holdout evaluation belongs to a different refit or catalog")
        for name, digest in checks.items():
            require(sha(folder / name) == digest, f"Holdout output checksum mismatch: {name}")
        return read(folder / "metrics.json")
    require(not folder.exists(), "A Holdout evaluation was already started; automatic re-evaluation is refused.")
    test = load_holdout_catalog(catalog_path, config, by)
    if config.get("archival_validation", True):
        verify_data(data_dir)
    neural, target = load_refit_scalers(refit / "scalers.npz", by)
    checkpoint = torch.load(refit / "best_model.pt", map_location="cpu", weights_only=True)
    require(checkpoint["signature"] == signature and checkpoint["model_config"] == config["architecture"]
            and checkpoint["best_epoch"] == config["refit"]["epochs"]
            and checkpoint["validation_regression_loss"] is None, "Invalid full-Development checkpoint")
    device, environment = execution(device_choice)
    # Persist the one-attempt marker before decoding or evaluating any Holdout observations.
    folder.mkdir(exist_ok=False)
    save(folder / "started.json", dict(inputs=binding, timestamp_utc=datetime.now(timezone.utc).isoformat(),
                                       inference_environment=environment))

    signals = load_run_signals(data_dir, test, config, partition=science.HOLDOUT)
    if "archival_validation" in config:
        record_inputs(root, data_dir, "holdout", config)
    packed = science.pack(test, signals, neural, target)
    loader, _, _ = science.build_single_trial_sequence_loader(packed, science.LAGS, config["batch_size"], False)
    model = build(config, packed, config["refit"]["seed"])
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.requires_grad_(False).to(device).eval()
    pred = science.canonical(science.collect_predictions_state_conditioned(model, loader, device, target))
    verify_predictions(test, pred)

    summary = test_metrics.summarize_predictions_for_split(
        pred, science.SLICES, science.KEEP_DIRECTIONS, split_name=science.HOLDOUT)
    summary["mode_balanced_overall_r2"] = 0.5 * (summary["active_overall_r2"] + summary["passive_overall_r2"])
    # Undefined per-output correlations are serialized as JSON null.
    summary = {key: None if isinstance(value, float) and not np.isfinite(value) else value
               for key, value in summary.items()}
    assert summary["n_trial_entries"] == expected["entries"]
    reg_output = test_metrics.build_per_output_mode_metrics(pred)
    reg_group = test_metrics.build_group_mode_metrics(pred)
    direction, confusion, trial = test_metrics._direction_artifact_frames(pred, len(science.KEEP_DIRECTIONS), 40)
    boot = config["holdout"]["bootstrap"]
    samples, intervals = test_metrics._trial_bootstrap_primary_metrics(pred, boot["resamples"], boot["seed"])
    for name, table in zip(outputs[3:], (reg_output, reg_group, direction, confusion, trial, samples, intervals), strict=True):
        atomic(folder / name, lambda path: table.to_csv(path, index=False))

    report = dict(inputs=binding, parameters=1_591_910, checkpoint_epoch=checkpoint["best_epoch"],
                  metrics=metrics(pred), summary=summary, bootstrap=boot)
    save_arrays(folder / "predictions.npz", pred)
    save(folder / "metrics.json", report)
    save(folder / "complete.json", {name: sha(folder / name) for name in outputs})
    return report


def status(root, config, manifest):
    fits = {}
    for stage, folds in (("cv", config["cv"]["folds"]), ("refit", [None])):
        for fold in folds:
            folder = root / "cv" / tag(fold) if fold else root / "refit"
            done = complete(folder, fit_signature(stage, manifest, fold, config))
            fits[str(folder.relative_to(root))] = ("verified complete" if done else
                "interrupted, checkpoint present" if (folder / "resume.pt").is_file() else
                "needs inspection" if folder.exists() else "not started")
    folder = root / "holdout"
    test_state = ("artifacts present" if (folder / "complete.json").is_file() else
                  "incomplete, no automatic retry" if folder.exists() else "not started")
    return dict(fits=fits, holdout=test_state, writer_locked=(root / ".writer").exists())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("preflight", "status", "cv", "summarize", "refit", "holdout", "unlock"))
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--run-dir", type=Path, default=Path("outputs/dynamo_f4_release"))
    p.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    p.add_argument("--holdout-catalog", type=Path)
    p.add_argument("--confirm", default="")
    p.add_argument("--token", default="")
    p.add_argument("--archival", action="store_true",
                   help="Require the original MATLAB file and Development target checksums.")
    args = p.parse_args()
    if args.holdout_catalog is not None and args.action != "holdout":
        p.error("--holdout-catalog is only accepted by the holdout command")
    config, by, manifest = package()
    config["archival_validation"] = args.archival
    if not args.archival:
        manifest["matlab_validation"] = "compatibility"
    root = args.run_dir.resolve()

    if args.action == "status":
        print(json.dumps(status(root, config, manifest), indent=2))
        return
    if args.action == "summarize":
        print(json.dumps(collect_cv(root, config, by, manifest), indent=2))
        return
    if args.action == "preflight":
        if args.archival:
            verify_data(args.data_dir)
        signals = load_run_signals(args.data_dir, list(by.values()), config)
        if args.archival:
            for fold in config["cv"]["folds"]:
                prepare_fold(config, by, signals, fold)
            print("Verified Development data, 25 historical folds, seeds, and archived targets.")
        else:
            print(f"Validated {len(signals)} Development entries against the locked catalog and 25 frozen folds.")
        return
    if args.action == "unlock":
        lock = root / ".writer"
        require(args.confirm == UNLOCK_CONFIRM and len(args.token) == 32
                and all(char in "0123456789abcdef" for char in args.token)
                and read(lock / "owner.json")["token"] == args.token, "Writer confirmation or token mismatch")
        lock.rename(root / (".stale_writer_" + args.token))
        return
    if args.action == "holdout":
        require(args.confirm == HOLDOUT_CONFIRM and args.holdout_catalog is not None,
                f'Holdout requires --holdout-catalog and --confirm "{HOLDOUT_CONFIRM}"')

    def stop(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    with writer(root):
        if args.action == "holdout":
            report = evaluate_holdout(root, args.data_dir, args.holdout_catalog, args.device, config, by, manifest)
            print(json.dumps(report, indent=2))
            return
        if args.action == "refit":
            if complete(root / "refit", fit_signature("refit", manifest, None, config)):
                print(f"Verified completed full-Development refit at {root / 'refit'}.")
                return
            collect_cv(root, config, by, manifest)
        elif all(complete(root / "cv" / tag(fold), fit_signature("cv", manifest, fold, config))
                 for fold in config["cv"]["folds"]):
            save(root / "cv_summary.json", collect_cv(root, config, by, manifest))
            return

        if args.archival:
            verify_data(args.data_dir)
        device, environment = execution(args.device)
        signals = load_run_signals(args.data_dir, list(by.values()), config)
        record_inputs(root, args.data_dir, args.action, config)
        if args.action == "refit":
            fit(root / "refit", config, by, manifest, signals, "refit", None, device, environment)
        else:
            (root / "cv").mkdir(exist_ok=True)
            for fold in config["cv"]["folds"]:
                fit(root / "cv" / tag(fold), config, by, manifest, signals, "cv", fold, device, environment)
            save(root / "cv_summary.json", collect_cv(root, config, by, manifest))


if __name__ == "__main__":
    main()
