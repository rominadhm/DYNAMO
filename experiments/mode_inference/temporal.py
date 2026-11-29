"""Run Development temporal movement-mode classifiers on a CUDA GPU."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import numpy as np
import sklearn
import torch
from torch import nn
from torch.nn import functional as F

from .mode_data import WIDTHS, catalog_and_folds, digest, features, require, read_csv

MODELS=("temporal_logistic","temporal_cnn")
FULL_CONFIRM="RUN ALL DYNAMO FOLDS"
GROUPED_CONFIRM="RUN GROUPED SENSITIVITY"
CNN=dict(epochs=50,batch_size=32,lr=.001,weight_decay=.001,patience=8,min_delta=.0001,
         scheduler_factor=.5,scheduler_patience=5)
LABELS=("Active","Passive")


def gpu():
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required")
    props = torch.cuda.get_device_properties(0)
    return torch.device("cuda:0"), props.name, props.total_memory


def atomic(path,write):
    partial=path.with_name(path.name+".tmp")
    write(partial)
    os.replace(partial,path)


def textfile(path,content):
    atomic(path,lambda p:p.write_text(content,encoding="utf8"))


def dump(path,obj):
    textfile(path,json.dumps(obj,indent=2,allow_nan=False)+"\n")


def csvfile(path,rows):
    def write(p):
        with p.open("w",newline="",encoding="utf8") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    atomic(path,write)


def signature(key,train,val,inputs,dev,smoke):
    return dict(protocol=key[0],repeat=key[1],fold=key[2],session=key[3],
                stage="smoke" if smoke else "full",device=dev[1],gpu_total_bytes=dev[2],
                torch=str(torch.__version__),cuda=torch.version.cuda,numpy=np.__version__,sklearn=sklearn.__version__,
                inputs=inputs,training_sha256=digest(train),validation_sha256=digest(val),
                training_seed=1000*key[1]+42+key[2],cnn=CNN,
                checkpoint_selection="CNN validation BCE on the reported fold; fixed logistic optimization",
                validation_estimate="CNN validation-selected; logistic fixed configuration",
                feature_version="sqrt-first-21 / 3×7-bin means + least-squares slope for logistic",
                logistic="weighted L2 C=1; unpenalized bias; float64 CUDA L-BFGS",
                code={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in (Path(__file__),Path(__file__).with_name("mode_data.py"))})


def temporal(x):
    # One feature per unit from each contiguous 70-ms segment and one slope
    # per unit across the entire 21-bin window. No future bins enter this map.
    t=np.arange(21,dtype=np.float64)-10
    slope=np.einsum("t,ntc->nc",t,x)/np.sum(t*t)
    return np.concatenate([x[:,:7].mean(1),x[:,7:14].mean(1),x[:,14:].mean(1),slope],axis=1)


def scale_and_tensor(parts,model,device):
    if model=="temporal_logistic":
        parts=[temporal(x) for x in parts]
        mu=parts[0].mean(0,dtype=np.float64)
        sd=parts[0].std(0,dtype=np.float64)
        dtype=torch.float64
    else:
        mu=parts[0].mean((0,1),dtype=np.float64)
        sd=parts[0].std((0,1),dtype=np.float64)
        dtype=torch.float32
    sd[sd==0]=1
    parts=[torch.as_tensor((x-mu)/sd,dtype=dtype,device=device) for x in parts]
    return parts,mu,sd


class FixedTemporalMeanPool(nn.Module):
    """Mean-pool exactly 21 time bins into three consecutive 7-bin windows.

    For this fixed-length experiment this is the same window partition as
    AdaptiveAvgPool1d(3), but uses reshape/mean for a deterministic CUDA
    backward path under torch.use_deterministic_algorithms(True).
    """
    def forward(self, x):
        if x.ndim != 3 or x.shape[-1] != 21:
            raise ValueError(f"Expected (batch, channels, 21) features, got {tuple(x.shape)}")
        return x.reshape(x.shape[0], x.shape[1], 3, 7).mean(dim=-1)


class TemporalCNN(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.net=nn.Sequential(nn.Conv1d(width,16,5,padding=2),nn.GELU(),
            nn.Conv1d(16,32,3,padding=1),nn.GELU(),FixedTemporalMeanPool(),
            nn.Flatten(),nn.Dropout(.15),nn.Linear(96,1))

    def forward(self,x):
        return self.net(x.transpose(1,2)).squeeze(-1)


def make_model(method,width,device):
    if method=="temporal_logistic":
        return nn.Sequential(nn.Linear(width,1,dtype=torch.float64),nn.Flatten(0)).to(device)
    return TemporalCNN(width).to(device)


def balance(y):
    counts=torch.bincount(y.long(),minlength=2)
    return len(y)/(2*counts)


def validation(model,x,y):
    model.eval()
    with torch.no_grad():
        p=model(x)
        return dict(validation_bce=float(F.binary_cross_entropy_with_logits(p,y)),
                    validation_accuracy=float(((p>0)==y.bool()).float().mean()))


def fit_logistic(model,x,y,v,t,d):
    trained=d/"trained.pt"
    if trained.is_file():
        return torch.load(trained,map_location=x.device,weights_only=True)
    with torch.no_grad():
        model[0].weight.zero_()
        model[0].bias.zero_()
    optimizer=torch.optim.LBFGS(model.parameters(),max_iter=150,max_eval=200,history_size=12,
                                line_search_fn="strong_wolfe",tolerance_grad=1e-9,tolerance_change=1e-12)
    weights=balance(y)[y.long()]
    history=[]
    def closure():
        optimizer.zero_grad(set_to_none=True)
        nll=F.binary_cross_entropy_with_logits(model(x),y,weight=weights,reduction="sum")
        loss=(nll+.5*model[0].weight.square().sum())/len(y)
        loss.backward()
        history.append(dict(closure=len(history)+1,objective=float(loss.detach())))
        return loss
    optimizer.step(closure)
    final=closure()
    gradient=max(float(p.grad.abs().max()) for p in model.parameters())
    require(np.isfinite(float(final.detach())) and gradient<1e-5,
            f"Temporal logistic optimization failed convergence check, gradient={gradient:g}")
    result=dict(state=model.state_dict(),history=history,best_epoch=None,
                final_gradient_max=gradient,validation=validation(model,v,t))
    atomic(trained,lambda p:torch.save(result,p))
    return result


def fit_cnn(model,x,y,v,t,d,seed,smoke):
    trained=d/"trained.pt"
    if trained.is_file():
        return torch.load(trained,map_location=x.device,weights_only=True)
    resume=d/"resume.pt"
    opt=torch.optim.AdamW(model.parameters(),lr=CNN["lr"],weight_decay=CNN["weight_decay"])
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt,mode="min",factor=CNN["scheduler_factor"],patience=CNN["scheduler_patience"])
    state=dict(epoch=0,best_epoch=0,best_loss=float("inf"),history=[],best_state=None)
    if resume.is_file():
        state=torch.load(resume,map_location=x.device,weights_only=True)
        model.load_state_dict(state["current_state"])
        opt.load_state_dict(state["optimizer_state"])
        scheduler.load_state_dict(state["scheduler_state"])
    weight=balance(y)
    for epoch in range(state["epoch"]+1,(2 if smoke else CNN["epochs"])+1):
        if state["epoch"]-state["best_epoch"]>=CNN["patience"]:
            break
        # Restarting an interrupted epoch uses the same order and dropout seed.
        torch.manual_seed(seed+epoch)
        rng=np.random.default_rng(seed+epoch)
        model.train()
        losses=[]
        for idx in np.array_split(rng.permutation(len(y)),int(np.ceil(len(y)/CNN["batch_size"]))):
            opt.zero_grad(set_to_none=True)
            targets=y[idx]
            loss=F.binary_cross_entropy_with_logits(model(x[idx]),targets,weight=weight[targets.long()])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True)
            opt.step()
            losses.append(float(loss.detach()))
        val=validation(model,v,t)
        require(np.isfinite(val["validation_bce"]),"Nonfinite validation loss")
        scheduler.step(val["validation_bce"])
        state["history"].append(dict(epoch=epoch,train_weighted_bce=float(np.mean(losses)),
                                     lr=opt.param_groups[0]["lr"],**val))
        if val["validation_bce"]<state["best_loss"]-CNN["min_delta"]:
            state.update(best_loss=val["validation_bce"],best_epoch=epoch,
                         best_state={k:w.detach().cpu().clone() for k,w in model.state_dict().items()})
        state.update(epoch=epoch,current_state=model.state_dict(),optimizer_state=opt.state_dict(),
                     scheduler_state=scheduler.state_dict())
        atomic(resume,lambda p:torch.save(state,p))
        csvfile(d/"history.csv",state["history"])
        print(f"{d.parent.name} CNN epoch {epoch}: validation BCE {val['validation_bce']:.4f}",flush=True)
    model.load_state_dict(state["best_state"])
    result=dict(state=model.state_dict(),history=state["history"],best_epoch=state["best_epoch"],
                validation=validation(model,v,t))
    atomic(trained,lambda p:torch.save(result,p))
    return result


def metrics(rows):
    cm=np.zeros((2,2),dtype=np.int64)
    for r in rows:cm[int(r["true_mode"]),int(r["predicted_mode"])]+=1
    require(np.all(cm.sum(1)>0),"Both modes are required when reporting recall")
    recall=cm.diagonal()/cm.sum(1)
    return dict(n_epochs=int(cm.sum()),accuracy=float(np.trace(cm)/cm.sum()),
                balanced_accuracy=float(recall.mean()),active_recall=float(recall[0]),
                passive_recall=float(recall[1]),active_active=int(cm[0,0]),
                active_passive=int(cm[0,1]),passive_active=int(cm[1,0]),passive_passive=int(cm[1,1]))


def epoch_rows(key,entries,keys,results):
    protocol,repeat,fold,session=key
    return [dict(protocol=protocol,repeat=repeat,fold=fold,session=session,
                 monkey="C" if session<3 else "H",group_key=k,
                 original_trial_index=entries[k]["row"],trial_id=entries[k]["trial"],
                 true_mode=entries[k]["mode"],predicted_mode=int(pred),
                 probability_active=float(a),probability_passive=float(b))
            for k,(pred,a,b) in zip(keys,results)]


def fit_run(d,key,train,val,entries,raw,method,dev,meta,smoke):
    d.mkdir(parents=True,exist_ok=True)
    done=d/"complete.json"
    cfg=d/"config.json"
    if cfg.exists():
        require(json.loads(cfg.read_bytes())==meta,f"Run configuration changed: {d}")
    else:
        dump(cfg,meta)
    if done.is_file():
        completion=json.loads(done.read_bytes())
        for name,expected in completion["files"].items():
            require(hashlib.sha256((d/name).read_bytes()).hexdigest()==expected,
                    f"Completed artifact failed checksum: {d/name}")
        rows=read_csv(d/"predictions.csv")
        require([r["group_key"] for r in rows]==val,"Completed epoch order mismatch")
        print(f"Reuse {d.parent.name}/{method}",flush=True)
        return rows
    seed=1000*key[1]+42+key[2]
    torch.manual_seed(seed)
    training_raw=np.stack([raw[k] for k in train])
    validation_raw=np.stack([raw[k] for k in val])
    (x,v),mu,sd=scale_and_tensor([training_raw,validation_raw],method,dev)
    y=torch.tensor([entries[k]["mode"] for k in train],dtype=x.dtype,device=dev)
    t=torch.tensor([entries[k]["mode"] for k in val],dtype=x.dtype,device=dev)
    model=make_model(method,x.shape[-1],dev)
    checkpoint=(fit_logistic(model,x,y,v,t,d) if method=="temporal_logistic"
                else fit_cnn(model,x,y,v,t,d,seed,smoke))
    model.load_state_dict(checkpoint["state"],strict=True)
    model.eval()
    with torch.no_grad():
        logits=torch.cat([model(v[i:i+32]) for i in range(0,len(v),32)])
        b=logits.sigmoid().cpu().numpy()
    require(np.isfinite(b).all(),"Nonfinite probabilities")
    rows=epoch_rows(key,entries,val,[(int(p>.5),1-p,p) for p in b])
    csvfile(d/"predictions.csv",rows)
    csvfile(d/"history.csv",checkpoint["history"])
    dump(d/"metrics.json",dict(**metrics(rows),**checkpoint["validation"],
                               n_training_epochs=len(train),n_validation_epochs=len(val),
                               validation_selected=method=="temporal_cnn",
                               best_epoch=checkpoint["best_epoch"],
                               parameters=sum(p.numel() for p in model.parameters())))
    dump(d/"scaler.json",dict(mean=mu.tolist(),scale=sd.tolist(),fit_scope="full_fold_training_partition"))
    files=("trained.pt","config.json","predictions.csv","history.csv","metrics.json","scaler.json")
    dump(done,dict(files={n:hashlib.sha256((d/n).read_bytes()).hexdigest() for n in files}))
    print(f"Completed {d.parent.name}/{method}",flush=True)
    return rows


def summarize(root,rows,entries):
    repeats=[]
    scopes={"all":(1,2,3,4),"session_1":(1,),"session_2":(2,),"session_3":(3,),"session_4":(4,),
            "monkey_C":(1,2),"monkey_H":(3,4)}
    for protocol,model,repeat in dict.fromkeys((r["protocol"],r["model"],int(r["repeat"])) for r in rows):
        p=[r for r in rows if r["protocol"]==protocol and r["model"]==model and int(r["repeat"])==repeat]
        require(len(p)==len({r["group_key"] for r in p}),"Duplicate OOF prediction")
        require({r["group_key"] for r in p}==set(entries),"Incomplete OOF repeat")
        for scope,sessions in scopes.items():
            repeats.append(dict(protocol=protocol,model=model,repeat=repeat,scope=scope,
                                 **metrics([r for r in p if int(r["session"]) in sessions])))
    summary=[]
    for protocol,model,scope in dict.fromkeys((r["protocol"],r["model"],r["scope"]) for r in repeats):
        part=[r for r in repeats if (r["protocol"],r["model"],r["scope"])==(protocol,model,scope)]
        result=dict(protocol=protocol,model=model,scope=scope,repeats=len(part))
        for m in ("accuracy","balanced_accuracy","active_recall","passive_recall"):
            vals=[r[m] for r in part]
            result.update({f"{m}_mean":float(np.mean(vals)),f"{m}_sd":float(np.std(vals,ddof=1))})
        summary.append(result)
    csvfile(root/"all_predictions.csv",rows)
    csvfile(root/"repeat_metrics.csv",repeats)
    csvfile(root/"summary.csv",summary)


def input_signature(root,s):
    result={k:hashlib.sha256((root/"inputs"/k).read_bytes()).hexdigest()
            for k in ("split_catalog.csv","fold_manifest.json","epoch_mode_probabilities.csv","classifier_fit_records.csv")}
    mat=root/"data"/f"trial_data_{s}.mat"
    stat=mat.stat()
    result[mat.name]={"size_bytes":stat.st_size,"mtime_ns":stat.st_mtime_ns}
    return result


def run(root,mode="smoke",confirmation="",session=1):
    confirmations={"full":FULL_CONFIRM,"grouped":GROUPED_CONFIRM}
    if mode not in ("smoke",*confirmations) or (
            mode in confirmations and confirmation!=confirmations[mode]):
        raise ValueError("Full or grouped mode requires its exact confirmation token.")
    protocol="grouped_trial_id" if mode=="grouped" else "historical_epoch"
    device=gpu()
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    print(f"{device[1]} | {device[2]/2**30:.2f} GiB visible to PyTorch",flush=True)
    entries,folds,baseline=catalog_and_folds(root)
    folders={"smoke":"mode_temporal_historical_smoke","full":"mode_temporal_historical_full",
             "grouped":"mode_temporal_grouped_sensitivity"}
    out=root/"outputs"/folders[mode]
    out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for s in ((session,) if mode=="smoke" else range(1,5)):
        jobs=[k for k in folds if k[0]==protocol and k[3]==s and
              (mode!="smoke" or k[1:3]==(3,1))]
        require(len(jobs)==(1 if mode=="smoke" else 25),"Unexpected session-fold job count")
        raw=None
        inputs=input_signature(root,s)
        for key in jobs:
            train,val=folds[key]
            path=out/f"{key[0]}_r{key[1]}_f{key[2]}_s{s}"
            path.mkdir(exist_ok=True)
            meta=signature(key,train,val,inputs,device,mode=="smoke")
            manifest=dict(training=train,validation=val)
            if (path/"memberships.json").is_file():
                require(json.loads((path/"memberships.json").read_bytes())==manifest,"Split changed")
            else:dump(path/"memberships.json",manifest)
            rows.extend(dict(model="saved_mean_logistic",**r)
                        for r in epoch_rows(key,entries,val,[baseline[key][k] for k in val]))
            for method in MODELS:
                folder=path/method
                if not (folder/"complete.json").is_file() and raw is None:
                    keys=[k for k,e in entries.items() if e["session"]==s]
                    raw=features(root/"data"/f"trial_data_{s}.mat",entries,keys,WIDTHS[s-1])
                try:
                    p=fit_run(folder,key,train,val,entries,raw,method,device[0],meta,mode=="smoke")
                except Exception as error:
                    dump(folder/"last_error.json",dict(type=type(error).__name__,message=str(error)))
                    raise
                rows.extend(dict(model=method,**r) for r in p)
            if mode=="smoke":
                for method in ("saved_mean_logistic",*MODELS):
                    print(method,metrics([r for r in rows if r["model"]==method]))
    if mode!="smoke":summarize(out,rows,entries)
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path.cwd())
    p.add_argument("--mode",choices=("smoke","full","grouped"),default="smoke")
    p.add_argument("--confirm",default="")
    p.add_argument("--session",type=int,choices=range(1,5),default=1)
    a=p.parse_args()
    print(run(a.root.resolve(),a.mode,a.confirm,a.session))

