"""Read-only reconstruction of Figure 8’s archived Development OOF scores."""
import ast
from contextlib import ExitStack
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd

from dynamo.workflow import PROTOCOL, package
from .component_a_series import run_component_ablation as runner
from .mapping import MODEL_SPECS


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


ARCHIVE_ROLES = {
    "historical_development": "historical",
    "component_metadata": "university_metadata",
    "component_predictions": "university_predictions",
    "component_repeat_6": "colab6",
    "component_repeat_7": "colab7",
}


def reconstruct(archive=None, downloads=None, models=MODEL_SPECS, *, archive_map=None):
    # Audit predictions before reporting repeat scores and provenance.
    implementation = Path(runner.__file__).resolve().parent
    core = runner.c
    if archive_map is None:
        if archive is None or downloads is None:
            raise ValueError("Supply an artifact map or both legacy archive paths")
        files = {
            "historical": archive,
            "university_metadata": downloads / "university_audit_metadata_20261119T220952Z.zip",
            "university_predictions": downloads / "university_audit_predictions_20261119T220952Z.zip",
            "colab6": downloads / "DYNAMO_Colab_Repeat6_Results.zip",
            "colab7": downloads / "DYNAMO_Colab_Repeat7_Results.zip",
        }
    else:
        missing = ARCHIVE_ROLES.keys() - archive_map.keys()
        require(not missing, f"Missing artifact roles: {', '.join(sorted(missing))}")
        files = {key: Path(archive_map[role]) for role, key in ARCHIVE_ROLES.items()}
    local_manifest = json.loads((implementation / "archived_inputs.json").read_bytes())
    config, development, _ = package()
    folds = config["cv"]["folds"]
    checks_path = implementation / "fold_target_checks.json"
    model_path = implementation / "archived_F4_config.json"
    for name, path in (("inputs/fold_manifest.json", PROTOCOL / "fold_manifest.json"),
                       ("inputs/fold_target_checks.json", checks_path),
                       ("inputs/archived_F4_config.json", model_path)):
        require(file_sha(path) == local_manifest[name], f"Scientific input hash differs: {name}")
    checks = json.loads(checks_path.read_bytes())
    base = json.loads(model_path.read_bytes())["model_config"]
    catalog = [core.Entry(e.session, e.row, e.trial, e.mode, e.direction, e.split) for e in development.values()]
    by_key = {e.group_key: e for e in catalog}
    require(len(by_key) == len(catalog) == 2422, "Development count differs")
    expected_oof = core.canonical(core.identities(catalog))
    dataset_hashes = json.loads((PROTOCOL / "matlab_sha256.json").read_bytes())
    critical = tuple(local_manifest)
    rows=[]; audit=[]; observed_configs={}
    with ExitStack() as stack:
        archives={k:stack.enter_context(zipfile.ZipFile(v)) for k,v in files.items()}
        for key,z in archives.items():
            require(len(z.namelist())==len(set(z.namelist())),f"Duplicate members: {key}")
        historical=archives["historical"]; metadata=archives["university_metadata"]
        univprefix="project/component_ablation/"
        university_manifest=metadata.read(univprefix+"integrity_manifest.json")
        univ= json.loads(university_manifest)
        for name in critical:
            stored=metadata.read(univprefix+name)
            require(digest(stored)==univ[name],f"University source hash differs: {name}")
            if name!="run_component_ablation.py":
                require(digest(stored)==local_manifest[name],f"University scientific input differs: {name}")
            else:
                # University notebook-integrity patch affects run(), not scientific fit functions.
                functions = {"config_for", "build", "fit_fold", "fit_scalers",
                             "save_scalers", "identities_and_targets", "csv_scores"}
                def scientific_code(raw):
                    return {n.name: ast.dump(n) for n in ast.parse(raw).body
                            if isinstance(n, ast.FunctionDef) and n.name in functions}
                require(scientific_code(stored) == scientific_code((implementation / name).read_bytes()),
                        "Archived scientific training code differs")
                require(ast.dump(ast.parse(metadata.read(univprefix + "frozen_core.py")))
                        == ast.dump(ast.parse((implementation / "frozen_core.py").read_bytes())),
                        "Archived model core differs")
        cloud={}
        for key,repeat in (("colab6",6),("colab7",7)):
            z=archives[key]; backup=json.loads(z.read("backup_manifest.json")); cloud[key]=backup
            expected={f"A{i}_r{repeat:02d}f{k}" for i in range(1,5) for k in range(1,6)}
            require(backup["states"]==dict.fromkeys(expected,"complete"),f"Missing cloud fits: {key}")
            science=backup["science"]
            require(science["matlab_sha256"]==dataset_hashes,f"Cloud MATLAB hashes differ: {key}")
            for name in critical:
                require(science["scientific_sha256"]["component_ablation/"+name]==local_manifest[name],
                        f"Cloud source hash differs: {key}/{name}")
        for display,(source_model,_) in models.items():
            is_original=source_model.startswith("F")
            if is_original:
                report=f"F1-F5/results/reports/{source_model}/tables/pooled_oof_repeat_summary.csv"
                archived_table=pd.read_csv(io.BytesIO(historical.read(report))).set_index("repeat_id")
            for repeat in range(3,8):
                parts=[]
                for f in (f for f in folds if f["repeat"]==repeat):
                    fold=f["fold"]; seed=f["seed"]
                    if is_original:
                        tag=f"{source_model}_r{repeat:02d}f{fold}s{seed}"
                        prefix=f"F1-F5/results/variant_runs/{source_model}/{tag}/"
                        z_meta=z_pred=historical
                        pred_name=prefix+"pred_val.npz"
                        config=json.loads(z_meta.read(prefix+"config.json"))
                        require(config["seed"]==seed and config["split_hashes"]["train"]==f["train_sha256"]
                                and config["split_hashes"]["val"]==f["validation_sha256"],f"Historical split mismatch: {tag}")
                    else:
                        tag=f"{source_model}_r{repeat:02d}f{fold}"
                        key="colab"+str(repeat)
                        if repeat<=5:
                            prefix=f"fits/{tag}/"
                            z_meta,z_pred=metadata,archives["university_predictions"]
                        else:
                            prefix=f"{tag}/"
                            z_meta=z_pred=archives[key]
                        pred_name=prefix+"predictions.npz"
                        complete=json.loads(z_meta.read(prefix+"complete.json"))
                        names=("config.json","metrics.json","history.csv","scalers.npz")
                        for name in names:
                            source=z_pred if name=="scalers.npz" else z_meta
                            require(digest(source.read(prefix+name))==complete[name],f"Completion hash mismatch: {tag}/{name}")
                        config=json.loads(z_meta.read(prefix+"config.json"))
                        expected=dict(repeat=repeat,fold=fold,seed=seed,smoke=False,
                                      model=runner.config_for(base,source_model),training=runner.TRAIN,
                                      train_sha256=f["train_sha256"],validation_sha256=f["validation_sha256"])
                        require(all(config[k]==v for k,v in expected.items()),f"Changed fit configuration: {tag}")
                        if repeat<=5:
                            require(config["inputs"]["package_sha256"]==digest(university_manifest),
                                    f"University package provenance differs: {tag}")
                            env={k:config["inputs"][k] for k in ("gpu","torch","cuda")}
                        else:
                            require(config["inputs"]["science"]==cloud[key]["science"],f"Cloud provenance differs: {tag}")
                            env=config["inputs"]["initial_environment"]
                            require(env["platform"]=="colab",f"Wrong platform: {tag}")
                        observed_configs[tag]=env
                    raw=z_pred.read(pred_name)
                    if is_original:
                        recorded=json.loads(z_meta.read(prefix+"complete.json"))
                        require(recorded["status"]=="COMPLETE" and recorded["run_tag"]==tag
                                and recorded["holdout_evaluated"] is False
                                and digest(raw)==recorded["artifact_sha256"]["predictions"]
                                and digest(z_meta.read(prefix+"config.json"))==recorded["artifact_sha256"]["config"],
                                f"Historical completion checksum differs: {tag}")
                    else:
                        require(digest(raw)==complete["predictions.npz"],f"Prediction checksum differs: {tag}")
                        if repeat>=6:
                            for name in (*names,"predictions.npz","complete.json"):
                                member=prefix+name
                                require(digest(z_meta.read(member))==cloud[key]["members"][member],
                                        f"Cloud export checksum differs: {member}")
                    with np.load(io.BytesIO(raw),allow_pickle=False) as arrays:
                        p=core.canonical({k:arrays[k] for k in (*core.IDENTITY,"Y_true","Y_pred")})
                    keys=[by_key[k] for k in f["validation"]]
                    runner.identities_and_targets(p,keys,checks[f"{repeat}/{fold}"])
                    require(p["Y_true"].shape==p["Y_pred"].shape==(len(keys)*40,17),
                            f"Wrong prediction shape: {tag}")
                    if not is_original:
                        fold_metrics=json.loads(z_meta.read(prefix+"metrics.json"))
                        for metric,value in core.scores(p).items():
                            np.testing.assert_allclose(value,fold_metrics[metric],atol=1e-7,rtol=1e-6)
                    parts.append(p)
                    audit.append(dict(display_model=display,source_model=source_model,fit_id=tag,repeat=repeat,
                                      fold=fold,seed=seed,archive=str(files[next(k for k,v in archives.items() if v is z_pred)]),
                                      member=pred_name,sha256=digest(raw),epochs=len(keys)))
                p=core.canonical({k:np.concatenate([a[k] for a in parts]) for k in parts[0]})
                for k,value in expected_oof.items():
                    np.testing.assert_array_equal(p[k],value)
                scores=core.scores(p)
                for mode in ("active","passive"):
                    scores[f"{mode}_force_moment_r2"]=scores[f"{mode}_force_r2"]
                if is_original:
                    for k in ("mode_balanced_overall_r2","active_overall_r2","passive_overall_r2",
                              *[f"{m}_{g}_r2" for m in ("active","passive")
                                for g in ("pos","joint_ang","force_moment","vel")]):
                        np.testing.assert_allclose(scores[k],archived_table.loc[repeat,k],atol=1e-7,rtol=1e-6)
                        scores[k]=archived_table.loc[repeat,k]
                rows.append(dict(variant_id=display,historical_model=source_model,repeat_id=repeat,**scores))
    require(len(rows)==45 and len(audit)==225,"Incomplete source coverage")
    provenance=dict(archives={k:dict(path=str(path),sha256=file_sha(path)) for k,path in files.items()},
                    university_manifest_sha256=digest(university_manifest),
                    university_matlab_content_sha256_at_training="not recorded",
                    cloud_matlab_sha256=dataset_hashes,fit_runtime_metadata=observed_configs,
                    historically_recomputed=125,new_recomputed=100,epochs_per_oof_repeat=len(by_key))
    return pd.DataFrame(rows),pd.DataFrame(audit),provenance

def main():
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--historical", type=Path)
    p.add_argument("--components", type=Path)
    p.add_argument("--artifact-map", type=Path, help="JSON mapping artifact roles to file paths")
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    if args.artifact_map:
        if args.historical or args.components:
            p.error("Use --artifact-map or the two legacy path options")
        from analysis.figure_assets import read_artifact_paths

        repeats, fits, provenance = reconstruct(archive_map=read_artifact_paths(args.artifact_map))
    else:
        if not args.historical or not args.components:
            p.error("Supply --artifact-map, or both --historical and --components")
        repeats, fits, provenance = reconstruct(args.historical, args.components)
    args.out.mkdir(parents=True, exist_ok=True)
    repeats.to_csv(args.out / "ablation_repeat_metrics.csv", index=False)
    fits.to_csv(args.out / "ablation_fit_provenance.csv", index=False)
    (args.out / "ablation_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
