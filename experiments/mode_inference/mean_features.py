"""Stage A CPU mode inference using saved Development folds and raw S1 counts."""
import argparse
import ast
import csv
import hashlib
import io
import json
import shutil
import struct
import warnings
import zipfile
import zlib
from collections import Counter
from pathlib import Path

import numpy as np
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

WIDTHS = (29, 23, 65, 56)
MODES = ((466,468),(544,545),(91,107),(96,105))
REPEATS = range(3,8)
ROOT = "F1-F5/results/"
PARAMETERS = dict(C=1.0, l1_ratio=0.0, class_weight="balanced", solver="lbfgs", max_iter=2000, tol=1e-6)
SCOPES = {"overall":range(4), "session_1":[0], "session_2":[1], "session_3":[2],
          "session_4":[3], "monkey_C":[0,1], "monkey_H":[2,3]}


def save(path, records):
    with path.open("x",newline="",encoding="utf8") as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def digest(keys):
    return hashlib.sha256("\n".join(sorted(keys)).encode()).hexdigest()


def extract(path, rows, reader, width):
    by_idx={int(r["original_trial_index"]):r for r in rows}
    required={"S1_spikes","S1_unit_guide","bin_size","idx_movement_on","trialID","ctrHoldBump","monkey"}
    result, guide, animals = {},None,set()
    with path.open("rb") as f:
        m=reader(f)
        flags,dims,name,fields,_=m.matrix()
        assert name=="trial_data" and flags&255==2 and required.issubset(fields)
        for i in range(max(by_idx)+1):
            wanted=i in by_idx
            vals={}
            for field in fields:
                if not wanted or field not in required:
                    _,_,_,end=m.tag();m.skip_to(end)
                elif field=="monkey":
                    _,_,_,_,end=m.matrix()
                    kind,b=m.element()
                    vals[field]=b.decode({16:"utf-8",17:"utf-16-le",18:"utf-32-le",4:"utf-16-le",2:"utf-8"}[kind]).strip()
                    m.skip_to(end)
                else:
                    vals[field]=m.numeric_matrix()
            if not wanted:continue
            row=by_idx[i]
            for field,key in (("trialID","trial_id"),("ctrHoldBump","mode")):
                assert vals[field].item()==int(row[key])
            animals.add(vals["monkey"])
            assert vals["bin_size"].item()==.01
            start=int(round(float(vals["idx_movement_on"].item())))-1
            mat=vals["S1_spikes"]
            assert mat.ndim==2 and mat.shape[1]==width and 0<=start<=mat.shape[0]-60
            x=mat[start:start+21].astype(np.float32)
            assert x.shape==(21,width) and np.isfinite(x).all() and (x>=0).all()
            g=vals["S1_unit_guide"]
            assert g.shape==(width,2) and len(set(map(tuple,g)))==width
            if guide is None:guide=g.copy()
            else:np.testing.assert_array_equal(guide,g)
            result[row["group_key"]]=np.sqrt(np.maximum(x,0.)).mean(axis=0,dtype=np.float64)
    assert len(result)==len(rows)
    return result,guide,animals


def archive_folds(path, catalog):
    folds, audit = {}, []
    keys=("session_id","original_trial_index","time_bin","mode_true","trial_id")
    with zipfile.ZipFile(path) as z:
        for repeat in REPEATS:
            seen=set()
            per_fold=[]
            for fold in range(1,6):
                seed=repeat*1000+42+fold
                tag=f"F4_r{repeat:02d}f{fold}s{seed}"
                p=ROOT+f"variant_runs/F4/{tag}/"
                cfg=json.loads(z.read(p+"config.json"))
                assert (cfg["repeat_id"],cfg["fold_id"],cfg["seed"])==(repeat,fold,seed)
                assert cfg["model_config"]["use_mode_embedding"] and cfg["model_config"]["use_mode_gated_experts"]
                assert cfg["lag_bins"]==list(range(21)) and not cfg["holdout_evaluated"]
                done=json.loads(z.read(p+"complete.json"))
                payload=z.read(p+"pred_val.npz")
                assert hashlib.sha256(payload).hexdigest()==done["artifact_sha256"]["predictions"]
                with np.load(io.BytesIO(payload),allow_pickle=False) as a:
                    assert a["Y_true"].shape==a["Y_pred"].shape==(len(a["time_bin"]),17)
                    data={k:a[k] for k in (*keys,"Y_true","Y_pred")}
                ix=np.lexsort(tuple(data[k] for k in ("time_bin","original_trial_index","session_id")))
                data={k:a[ix] for k,a in data.items()}
                n=len(ix)
                assert np.array_equal(data["time_bin"].reshape(-1,40),np.tile(np.arange(20,60),(n//40,1)))
                val=set()
                for i in range(0,n,40):
                    assert all((data[k][i:i+40]==data[k][i]).all() for k in keys if k!="time_bin")
                    s,j,m,t=(int(data[k][i]) for k in ("session_id","original_trial_index","mode_true","trial_id"))
                    epoch=f"S{s}_orig{j}_M{m}"
                    assert epoch in catalog and int(catalog[epoch]["trial_id"])==t and epoch not in seen
                    val.add(epoch)
                    seen.add(epoch)
                train=set(catalog)-val
                assert digest(train)==cfg["split_hashes"]["train"]
                assert digest(val)==cfg["split_hashes"]["val"]
                folds[repeat,fold]=train,val
                per_fold.append(data)
                members=[n.lower() for n in z.namelist() if n.startswith(p)]
                assert not cfg["save_checkpoint"]
                assert not any(n.endswith((".pt",".pth",".ckpt",".pkl",".safetensors")) or "scaler" in n for n in members)
                audit.append(dict(repeat=repeat,fold=fold,seed=seed,run_tag=tag,
                                  checkpoint_saving_enabled=False,checkpoint_found=False,
                                  exact_scalers_found=False,validation_epochs=len(val),
                                  validation_prediction_sha256=hashlib.sha256(payload).hexdigest(),
                                  split_and_identity_checks="pass"))
            assert seen==set(catalog)
            pooled={k:np.concatenate([a[k] for a in per_fold]) for k in per_fold[0]}
            ix=np.lexsort((pooled["time_bin"],pooled["original_trial_index"],pooled["session_id"]))
            with np.load(io.BytesIO(z.read(ROOT+f"reports/F4/oof/F4_repeat_{repeat}_pooled_oof.npz")),allow_pickle=False) as a:
                jx=np.lexsort((a["time_bin"],a["original_trial_index"],a["session_id"]))
                for k in pooled:np.testing.assert_array_equal(pooled[k][ix],a[k][jx])
    return folds,audit


def fit(train,val,seed):
    x=np.asarray([e["feature"] for e in train])
    y=np.asarray([e["mode"] for e in train])
    vx=np.asarray([e["feature"] for e in val])
    assert set(y)=={0,1} and np.isfinite(x).all() and np.isfinite(vx).all()
    scaler=StandardScaler().fit(x)
    with warnings.catch_warnings():
        warnings.simplefilter("error",ConvergenceWarning)
        model=LogisticRegression(**PARAMETERS,random_state=seed).fit(scaler.transform(x),y)
    assert model.l1_ratio==0.0 and list(model.classes_)==[0,1]
    h=scaler.transform(vx)
    prob=model.predict_proba(h)
    pred=model.predict(h)
    assert np.isfinite(prob).all() and np.allclose(prob.sum(1),1)
    return scaler,model,prob,pred


def classify(entries, historical):
    fit_rows,coefficients,predictions=[],[],[]
    for protocol in ("historical_epoch","grouped_trial_id"):
        for repeat in REPEATS:
            expected=set(entries)
            for s in range(4):
                all_s=[e for e in entries.values() if e["session_id"]==s]
                keys=[e["group_key"] for e in all_s]
                groups=np.array([e["trial_id"] for e in all_s])
                y=np.array([e["mode"] for e in all_s])
                split_seed=repeat*1000+42
                if protocol=="grouped_trial_id":
                    splitter=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=split_seed)
                    schedules=[([keys[i] for i in a],[keys[i] for i in b])
                               for a,b in splitter.split(np.zeros(len(keys)),y,groups)]
                else:
                    schedules=[tuple([k for k in keys if k in part] for part in historical[repeat,f])
                               for f in range(1,6)]
                for fold,(train,val) in enumerate(schedules,1):
                    train_e,val_e=([entries[k] for k in part] for part in (train,val))
                    group_cross=len({e["trial_id"] for e in train_e}&{e["trial_id"] for e in val_e})
                    assert protocol!="grouped_trial_id" or group_cross==0
                    seed=split_seed+fold
                    scaler,model,prob,pred=fit(train_e,val_e,seed)
                    fit_rows.append(dict(protocol=protocol,repeat=repeat,fold=fold,session=s+1,
                                         seed=seed,features=WIDTHS[s],train_epochs=len(train),validation_epochs=len(val),
                                         train_active=sum(e["mode"]==0 for e in train_e),
                                         train_passive=sum(e["mode"]==1 for e in train_e),
                                         trial_ids_crossing=group_cross,iterations=int(model.n_iter_[0]),
                                         train_sha256=digest(train),validation_sha256=digest(val),status="converged"))
                    for i,(mean,scale,var,w) in enumerate(zip(scaler.mean_,scaler.scale_,scaler.var_,model.coef_[0])):
                        guide=train_e[0]["guide"][i]
                        coefficients.append(dict(protocol=protocol,repeat=repeat,fold=fold,session=s+1,
                            feature_1based=i+1,guide_col1=int(guide[0]),guide_col2=int(guide[1]),
                            scaler_mean=mean,scaler_scale=scale,scaler_variance=var,
                            log_odds_passive_coefficient=w,intercept=model.intercept_[0]))
                    for k,e,p,hat in zip(val,val_e,prob,pred):
                        expected.remove(k)
                        predictions.append(dict(protocol=protocol,repeat=repeat,fold=fold,session=s+1,
                            monkey=e["monkey"],original_trial_index=e["original_trial_index"],trial_id=e["trial_id"],
                            group_key=k,true_mode=e["mode"],predicted_mode=int(hat),
                            probability_active=p[0],probability_passive=p[1]))
            assert not expected
    return fit_rows,coefficients,predictions


def scoring(pred):
    rows=[]
    for protocol in ("historical_epoch","grouped_trial_id"):
        for repeat in REPEATS:
            for scope,sessions in SCOPES.items():
                subset=[p for p in pred if p["protocol"]==protocol and p["repeat"]==repeat
                        and p["session"]-1 in sessions]
                counts=Counter((r["true_mode"],r["predicted_mode"]) for r in subset)
                aa,ap,pa,pp=(counts[x] for x in ((0,0),(0,1),(1,0),(1,1)))
                ar,pr=aa/(aa+ap),pp/(pa+pp)
                rows.append(dict(protocol=protocol,repeat=repeat,scope=scope,n_epochs=len(subset),
                                 true_active_pred_active=aa,true_active_pred_passive=ap,
                                 true_passive_pred_active=pa,true_passive_pred_passive=pp,
                                 accuracy=(aa+pp)/len(subset),balanced_accuracy=(ar+pr)/2,
                                 active_recall=ar,passive_recall=pr))
    aggregate=[]
    for protocol in ("historical_epoch","grouped_trial_id"):
        for scope in SCOPES:
            subset=[r for r in rows if r["protocol"]==protocol and r["scope"]==scope]
            out=dict(protocol=protocol,scope=scope,repeats=len(subset),epochs_per_repeat=subset[0]["n_epochs"])
            for key in ("accuracy","balanced_accuracy","active_recall","passive_recall"):
                values=[r[key] for r in subset]
                out.update({f"{key}_{k}":float(f(values)) for k,f in
                            (("mean",np.mean),("sd",lambda a:np.std(a,ddof=1)),("min",min),("max",max))})
            aggregate.append(out)
    return rows,aggregate


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ("data","catalog","reader","archive","output"):
        ap.add_argument(f"--{name}",type=Path,required=True)
    args=ap.parse_args()
    with args.catalog.open(newline="",encoding="utf-8-sig") as f:
        dev={r["group_key"]:r for r in csv.DictReader(f) if r["final_split"]=="development_train"}
    assert len(dev)==2422 and digest(dev)=="9eff04211fd02b290328b94cbadd24156c8c3394ac94a372dce616117ff12105"
    folds,audit=archive_folds(args.archive,dev)
    tree=ast.parse(args.reader.read_bytes())
    node,=[x for x in tree.body if isinstance(x,ast.ClassDef) and x.name=="MatStream"]
    state=dict(np=np,struct=struct,zlib=zlib)
    exec(compile(ast.Module(body=[node],type_ignores=[]),"MAT reader","exec"),state)
    entries={}
    for s,w in enumerate(WIDTHS):
        source=[r for r in dev.values() if int(r["session_id"])==s]
        assert tuple(sum(int(r["mode"])==m for r in source) for m in (0,1))==MODES[s]
        x,guide,animals=extract(args.data/f"trial_data_{s+1}.mat",source,state["MatStream"],w)
        monkey="C" if s<2 else "H"
        assert animals=={monkey}
        for r in source:
            key=r["group_key"]
            entries[key]=dict(group_key=key,feature=x[key],guide=guide,monkey=monkey,
                              **{k:int(r[k]) for k in ("session_id","mode","trial_id","original_trial_index")})
    train,val=folds[3,1]
    subset=lambda ks:[entries[k] for k in sorted(ks) if entries[k]["session_id"]==0]
    _,_,prob,_=fit(subset(train),subset(val),3043)
    assert prob.shape==(len(subset(val)),2)
    print("Mean-feature classifier CPU smoke passed.",flush=True)
    fits,params,pred=classify(entries,folds)
    assert len(fits)==200 and len(pred)==2*5*2422
    scores,summary=scoring(pred)
    args.output.mkdir(parents=True,exist_ok=False)
    shutil.copyfile(__file__, args.output/Path(__file__).name)
    save(args.output/"classifier_fit_records.csv",fits)
    save(args.output/"classifier_parameters.csv",params)
    save(args.output/"epoch_mode_probabilities.csv",pred)
    save(args.output/"repeat_scores_and_confusion.csv",scores)
    save(args.output/"classification_summary.csv",summary)
    save(args.output/"f4_artifact_audit.csv",audit)
    protocol=dict(primary="historical epoch-level Development CV",sensitivity="session-specific StratifiedGroupKFold grouped by trialID",
                  folds=5,repeats=list(REPEATS),sessions=4,development_epochs=2422,bins=list(range(21)),
                  widths=WIDTHS,seed_rule="1000*repeat+42+fold; grouped split seed omits fold",
                  classifier={**PARAMETERS,"penalty":"l2"},scaling="training-fold StandardScaler only",
                  numpy=np.__version__,sklearn=sklearn.__version__,historical_fits=100,grouped_fits=100,
                  smoke="repeat 3, fold 1, Session 1; one additional technical fit excluded from results")
    (args.output/"protocol.json").write_text(json.dumps(protocol,indent=2)+"\n",encoding="utf8")
    for row in summary: print(row["protocol"],row["scope"],*(round(row[f"{k}_mean"],5)
        for k in ("accuracy","balanced_accuracy","active_recall","passive_recall")))


if __name__=="__main__":
    main()

