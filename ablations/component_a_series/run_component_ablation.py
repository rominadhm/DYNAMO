"""Train the four prespecified DYNAMO component ablations."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import zipfile
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import numpy as np
import torch
from . import frozen_core as c

ROOT=Path(__file__).resolve().parent
CONFIRM="TRAIN 100 NEW DYNAMO ABLATIONS"
VARIANTS=("A1","A2","A3","A4")
WEIGHTS=dict(pos=1.,joint_ang=2.,force=1.,vel=1.)
TRAIN=dict(epochs=100,lr=.0003,weight_decay=.001,patience=10,min_delta=.0001,
           scheduler_patience=5,scheduler_factor=.5,grad_clip=1.,batch_size=12)


def require(ok,message):
    if not ok:raise ValueError(message)


def read_rows(path):
    with path.open(newline="",encoding="utf8") as f:return list(csv.DictReader(f))


def hash_file(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1048576),b""):h.update(b)
    return h.hexdigest()


def digest(keys):
    return hashlib.sha256("\n".join(sorted(keys)).encode()).hexdigest()


def atomic(path,writer):
    t=path.with_name(path.name+".tmp")
    writer(t)
    os.replace(t,path)


def save(path,obj):
    atomic(path,lambda p:p.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf8"))


def csv_file(path,rows):
    def write(p):
        with p.open("w",newline="",encoding="utf8") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    atomic(path,write)


def seed(seed_value):
    c.set_seed(seed_value,deterministic=True)


def fit_scalers(entries,signals):
    neural=[c.HistoricalDenseScaler().fit(np.concatenate([
        np.sqrt(np.maximum(signals[e][0],0.)) for e in entries if e.session==s])) for s in range(4)]
    target=c.HistoricalDenseScaler().fit(np.concatenate([signals[e][1] for e in entries]))
    return neural,target


def save_scalers(path,x,y):
    values={f"{n}_{k}":getattr(a,k+"_")
            for n,a in [(f"x{s}",b) for s,b in enumerate(x)]+[("y",y)]
            for k in ("mean","scale","var","n_samples_seen","n_features_in")}
    def writer(p):
        with p.open("wb") as f:np.savez(f,**values)
    atomic(path,writer)


def config_for(base,variant):
    require(variant in VARIANTS,"Only A1–A4 are trainable")
    return dict(base,variant_id=variant,model_variant=variant,variant_label=variant,
                use_mode_embedding=variant!="A1",use_mode_gated_experts=variant!="A2",
                mode_gate_strategy="none" if variant=="A2" else "true",
                shared_adapter=variant=="A3",use_direction_branch=variant!="A4",
                lambda_direction=0. if variant=="A4" else base["lambda_direction"])


def build(base,variant,data,fold_seed,device):
    config=config_for(base,variant)
    seed(fold_seed)
    model,_=c.build_state_model_from_data(data,c.LAGS,c.SLICES,config,device)
    # Match the historical initialization of common tensors using a newly
    # initialized CPU reference only. No reference fit or saved weight import.
    seed(fold_seed)
    reference,_=c.build_state_model_from_data(data,c.LAGS,c.SLICES,base,torch.device("cpu"))
    saved=reference.state_dict()
    state=model.state_dict()
    for k in state:
        if variant=="A3" and k.startswith("session_adapters."):continue
        if k in saved and saved[k].shape==state[k].shape:state[k]=saved[k]
    model.load_state_dict(state,strict=True)
    require((model.mode_embedding is None)==(variant=="A1"),"Unexpected mode embedding")
    require(model.use_mode_gated_experts==(variant!="A2"),"Unexpected expert gate")
    require(len(model.session_adapters)==(1 if variant=="A3" else 4),"Unexpected adapter count")
    require((model.direction_head is None)==(variant=="A4"),"Unexpected direction branch")
    return model,config


def identities_and_targets(pred,entries,audit):
    expected=c.canonical(c.identities(entries))
    for name in c.IDENTITY:np.testing.assert_array_equal(pred[name],expected[name])
    h=hashlib.sha256(np.ascontiguousarray(pred["Y_true"],dtype="<f4").tobytes()).hexdigest()
    require(h==audit["original_unit_targets_sha256"],"Archived original-unit target mismatch")
    require(np.isfinite(pred["Y_pred"]).all(),"Nonfinite regression predictions")


def fit_fold(out,variant,item,base,entries,signals,device,audit,smoke,source_signature):
    repeat,fold,fold_seed=(item[k] for k in ("repeat","fold","seed"))
    path=out/f"{variant}_r{repeat:02d}f{fold}"
    path.mkdir(exist_ok=True)
    config=dict(repeat=repeat,fold=fold,seed=fold_seed,model=config_for(base,variant),training=TRAIN,
                smoke=smoke,train_sha256=item["train_sha256"],validation_sha256=item["validation_sha256"],
                inputs=source_signature)
    if (path/"config.json").exists():
        require(json.loads((path/"config.json").read_bytes())==config,"Resume configuration differs")
    else:save(path/"config.json",config)
    if (path/"complete.json").exists():
        for name,h in json.loads((path/"complete.json").read_bytes()).items():
            require(hash_file(path/name)==h,f"Completed output checksum mismatch: {path/name}")
        print(f"Reusing {path.name}",flush=True)
        return path
    train,val=([entries[k] for k in item[n]] for n in ("train","validation"))
    neural,target=fit_scalers(train,signals)
    data={k:c.pack(v,signals,neural,target) for k,v in (("train",train),("val",val))}
    model,model_config=build(base,variant,data,fold_seed,device)
    loaders,_=c.build_global_trial_sequence_loaders(data,c.LAGS,trial_batch_size=12,
                                                    train_shuffle_seed=fold_seed)
    train_loader=loaders["train"]
    optimizer=torch.optim.AdamW(model.parameters(),lr=TRAIN["lr"],weight_decay=TRAIN["weight_decay"])
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode="min",factor=.5,patience=5)
    seed(fold_seed)
    state=dict(epoch=0,best_epoch=0,best_loss=float("inf"),history=[],best=None)
    checkpoint=path/"resume.pt"
    if checkpoint.is_file():
        state=torch.load(checkpoint,map_location="cpu",weights_only=True)
        model.load_state_dict(state["current"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"],device)
        train_loader.generator.set_state(state["shuffle_rng"])
    for epoch in range(state["epoch"]+1,(1 if smoke else TRAIN["epochs"])+1):
        if state["epoch"]-state["best_epoch"]>=TRAIN["patience"]:break
        tr=c.train_one_epoch_state_conditioned(model,train_loader,optimizer,device,c.SLICES,WEIGHTS,
                                               model_config["lambda_direction"],TRAIN["grad_clip"])
        va=c.evaluate_state_conditioned(model,loaders["val"],device,c.SLICES,WEIGHTS,
                                        model_config["lambda_direction"])
        require(np.isfinite(tr["total"]) and np.isfinite(va["reg"]),"Nonfinite loss")
        scheduler.step(va["reg"])
        state["history"].append(dict(epoch=epoch,train_regression=tr["reg"],
            validation_regression=va["reg"],train_total=tr["total"],validation_total=va["total"],
            train_direction=tr["direction"] if variant!="A4" else "",
            validation_direction=va["direction"] if variant!="A4" else "",lr=optimizer.param_groups[0]["lr"]))
        if va["reg"]<state["best_loss"]-TRAIN["min_delta"]:
            state.update(best_epoch=epoch,best_loss=va["reg"],
                         best={k:w.detach().cpu().clone() for k,w in model.state_dict().items()})
        state.update(epoch=epoch,current=model.state_dict(),optimizer=optimizer.state_dict(),
                     scheduler=scheduler.state_dict(),cpu_rng=torch.get_rng_state(),
                     cuda_rng=torch.cuda.get_rng_state(device),shuffle_rng=train_loader.generator.get_state())
        atomic(checkpoint,lambda p:torch.save(state,p))
        csv_file(path/"history.csv",state["history"])
        print(f"{path.name} epoch {epoch}: validation regression loss={va['reg']:.5f}",flush=True)
    model.load_state_dict(state["best"])
    atomic(path/"best_model.pt",lambda p:torch.save(dict(state_dict=state["best"],config=config,
                                                         best_epoch=state["best_epoch"]),p))
    save_scalers(path/"scalers.npz",neural,target)
    pred=c.canonical(c.collect_predictions_state_conditioned(model,loaders["val"],device,target))
    identities_and_targets(pred,val,audit)
    keys=(*c.IDENTITY,"Y_true","Y_pred")
    def write_npz(p):
        with p.open("wb") as f:np.savez_compressed(f,**{k:pred[k] for k in keys})
    atomic(path/"predictions.npz",write_npz)
    save(path/"metrics.json",dict(best_epoch=state["best_epoch"],validation_loss=state["best_loss"],
                                  parameters=sum(p.numel() for p in model.parameters()),**c.scores(pred)))
    if smoke:
        best=torch.load(path/"best_model.pt",map_location="cpu",weights_only=True)
        model.load_state_dict(best["state_dict"],strict=True)
        again=c.canonical(c.collect_predictions_state_conditioned(model,loaders["val"],device,target))
        np.testing.assert_array_equal(again["Y_pred"],pred["Y_pred"])
    names=("best_model.pt","scalers.npz","predictions.npz","history.csv","metrics.json","config.json")
    save(path/"complete.json",{n:hash_file(path/n) for n in names})
    return path

SCOPES={"overall":(0,1,2,3),"S1":(0,),"S2":(1,),"S3":(2,),"S4":(3,)}


def csv_scores(pred,model,repeat,fold,source):
    return [dict(model=model,source=source,repeat=repeat,fold=fold,scope=scope,
                 **c.scores({k:v[np.isin(pred["session_id"],sessions)] for k,v in pred.items()}))
            for scope,sessions in SCOPES.items()]


def aggregate(out,paths,by_key,folds,reference_metrics):
    refs=read_rows(reference_metrics)
    metrics=[n for n in refs[0] if n.endswith("_r2")]
    for row in refs:
        for n in metrics:row[n]=float(row[n])
        row["repeat"],row["fold"]=int(row["repeat"]),int(row["fold"])
    scores=refs.copy()
    for variant in VARIANTS:
        for repeat in range(3,8):
            parts=[]
            for fold in range(1,6):
                with np.load(paths[variant,repeat,fold]/"predictions.npz",allow_pickle=False) as a:
                    pred=dict(a)
                scores.extend(csv_scores(pred,variant,repeat,fold,"new_ablation"))
                parts.append(pred)
            oof=c.canonical({k:np.concatenate([a[k] for a in parts]) for k in parts[0]})
            for k,v in c.canonical(c.identities(list(by_key.values()))).items():
                np.testing.assert_array_equal(oof[k],v)
            scores.extend(csv_scores(oof,variant,repeat,0,"new_ablation"))
    csv_file(out/"fold_and_repeat_metrics.csv",scores)
    repeats={(r["model"],r["repeat"],r["scope"]):r for r in scores if r["fold"]==0}
    summary,paired=[],[]
    for model,scope in dict.fromkeys((k[0],k[2]) for k in repeats):
        for metric in metrics:
            matched=[(repeat,repeats[model,repeat,scope]) for repeat in range(3,8) if (model,repeat,scope) in repeats]
            vals=np.asarray([r[metric] for _,r in matched])
            summary.append(dict(model=model,scope=scope,metric=metric,source=matched[0][1]["source"],
                repeats=len(vals),mean=vals.mean(),sd=vals.std(ddof=1)))
            if model not in VARIANTS:continue
            for repeat,row in matched:
                for ref in ("F4_FULL","F5_NO_MODE_CONDITIONING"):
                    old=repeats.get((ref,repeat,scope))
                    if old is not None:
                        paired.append(dict(model=model,reference=ref,repeat=repeat,scope=scope,metric=metric,
                                           new=row[metric],archived=old[metric],new_minus_archived=row[metric]-old[metric]))
    csv_file(out/"summary.csv",summary)
    csv_file(out/"paired_repeat_differences.csv",paired)
    fits=[]
    for (variant,repeat,fold),path in sorted(paths.items()):
        fits.append(dict(model=variant,repeat=repeat,fold=fold,**json.loads((path/"metrics.json").read_bytes())))
    csv_file(out/"fit_records.csv",fits)
    def write_zip(path):
        with zipfile.ZipFile(path,"w",compression=zipfile.ZIP_DEFLATED) as z:
            for n in ("summary.csv","fold_and_repeat_metrics.csv","paired_repeat_differences.csv","fit_records.csv"):
                z.write(out/n,n)
    atomic(out/"DYNAMO_Component_Ablation_Results.zip",write_zip)


def run(data, output, reference_metrics, mode="smoke", confirmation=""):
    from dynamo.workflow import package, verify_data, writer

    require(mode in ("smoke", "full") and (mode == "smoke" or confirmation == CONFIRM),
            "Full training requires explicit confirmation")
    require(torch.cuda.is_available(), "CUDA is required for this archived fit procedure")
    device = torch.device("cuda:0")
    gpu = torch.cuda.get_device_properties(device)
    print(f"{gpu.name}: {gpu.total_memory / 2**30:.2f} GiB visible", flush=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    config, development, shared = package()
    folds = config["cv"]["folds"]
    target = json.loads((ROOT / "fold_target_checks.json").read_bytes())
    base = json.loads((ROOT / "archived_F4_config.json").read_bytes())["model_config"]
    entries = [c.Entry(e.session, e.row, e.trial, e.mode, e.direction, e.split) for e in development.values()]
    by_key = {e.group_key: e for e in entries}
    archive_pins = json.loads((ROOT / "archived_inputs.json").read_bytes())
    require(hash_file(ROOT / "archived_F4_config.json") == archive_pins["inputs/archived_F4_config.json"]
            and hash_file(ROOT / "fold_target_checks.json") == archive_pins["inputs/fold_target_checks.json"],
            "Component protocol checksums differ")
    if mode == "full":
        require(reference_metrics is not None and
                hash_file(reference_metrics) == archive_pins["inputs/archived_reference_metrics.csv"],
                "Supply the verified archived reference metrics for full aggregation")
    verify_data(data)
    sources = dict(scientific_inputs={**shared,
                       **{name: hash_file(ROOT / name) for name in ("frozen_core.py", "run_component_ablation.py",
                                                                    "fold_target_checks.json", "archived_F4_config.json")}},
                   torch=str(torch.__version__), cuda=torch.version.cuda, gpu=gpu.name, memory=gpu.total_memory)
    out = output.resolve() / mode
    jobs = [(v, f) for f in (folds[:1] if mode == "smoke" else folds) for v in VARIANTS]
    with writer(out):
        signals = None
        paths = {}
        for v, f in jobs:
            key = (v, f["repeat"], f["fold"])
            path = out / f"{v}_r{f['repeat']:02d}f{f['fold']}"
            if not (path / "complete.json").is_file() and signals is None:
                signals = c.load_signals(data, entries)
            paths[key] = fit_fold(out, v, f, base, by_key, signals, device,
                                  target[f"{f['repeat']}/{f['fold']}"], mode == "smoke", sources)
        if mode == "full":
            aggregate(out, paths, by_key, folds, reference_metrics)
    print(out, flush=True)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--reference-metrics", type=Path)
    p.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    p.add_argument("--confirm", default="")
    a = p.parse_args()
    run(a.data, a.output, a.reference_metrics, a.mode, a.confirm)
