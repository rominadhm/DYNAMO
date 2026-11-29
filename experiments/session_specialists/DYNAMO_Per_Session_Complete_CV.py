"""Complete the five archived per-session F4 Development repeats, reusing verified fits."""
import argparse
import ast
import hashlib
import json
import shutil
import subprocess
import zipfile
from pathlib import Path

import numpy as np
import torch

from experiments._historical_source import load_verified_source
from . import DYNAMO_Per_Session_CNN_LSTM as exp
from .DYNAMO_Per_Session_CNN_LSTM import cv, prep


def validate_saved(folder, item, session, ref, val, signals):
    with zipfile.ZipFile(folder / "best_model.pt") as z:
        if z.testzip() is not None:
            raise ValueError(f"Corrupt checkpoint: {folder}")
    row = json.loads((folder / "result.json").read_bytes())
    for key, expected in dict(session=session + 1, repeat=item["repeat"], fold=item["fold"],
                              seed=item["seed"], n_validation=len(val),
                              parameters=exp.PARAMETERS[session]).items():
        if row[key] != expected:
            raise ValueError(f"Saved fit disagrees with archived fold: {folder} {key}")
    if len(read_csv(folder / "history.csv")) != row["epochs_run"]:
        raise ValueError(f"Incomplete history: {folder}")
    with np.load(folder / "scalers.npz", allow_pickle=False) as a:
        assert int(a["xn_samples_seen_"]) == int(a["yn_samples_seen_"]) == 60 * row["n_train"]
    with np.load(folder / "predictions.npz", allow_pickle=False) as a:
        pred = {key: a[key] for key in (*cv.IDENTITY, "Y_true", "Y_pred", "direction_true",
                                      "direction_logits", "Y_true_specialist_inverse")}
    np.testing.assert_array_equal(pred["Y_true"], ref["Y_true"])
    pred["Y_true"] = pred["Y_true_specialist_inverse"]
    exp.validate_prediction(pred, ref, val, signals)
    return row, pred


def read_csv(path):
    import csv
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def scientific_definitions(path):
    return {node.name: ast.dump(node) for node in ast.parse(path.read_bytes()).body
            if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name != "main"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "code-archive", "mat-data", "split-catalog", "prior-run", "output-dir"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--reuse-run", type=Path, action="append", default=[])
    args = parser.parse_args()
    prior, out = args.prior_run.resolve(), args.output_dir.resolve()
    repo = exp.REPO
    if out.exists() or not out.is_relative_to(repo / "outputs"):
        parser.error("Use a new output directory in the repository's ignored outputs folder")
    subprocess.run(["git", "-C", str(repo), "check-ignore", "-q", str(out)], check=True)
    branch = subprocess.check_output(["git", "-C", str(repo), "branch", "--show-current"],
                                     text=True).strip()
    if not torch.cuda.is_available():
        parser.error("A CUDA GPU is required")
    sources = list(dict.fromkeys([prior, *(p.resolve() for p in args.reuse_run)]))
    previous = json.loads((prior / "protocol.json").read_bytes())
    smoke = json.loads((prior / "smoke" / "passed.json").read_bytes())
    if not all(smoke[key] for key in ("archived_forward_equivalence", "checkpoint_reload")):
        raise ValueError("Prior technical smoke checks did not pass")
    for source_name, expected in previous["source_hashes"].items():
        assert hashlib.sha256((prior / source_name).read_bytes()).hexdigest() == expected
    for module in (exp, exp.historical, cv, prep):
        path = Path(module.__file__)
        original = prior / path.name
        # Original bytes were checked above. The release uses package-relative
        # imports and a portable entry point, so compare its scientific definitions.
        if scientific_definitions(original) != scientific_definitions(path):
            raise ValueError(f"Scientific definitions differ from the prior run: {path.name}")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    source = load_verified_source(args.code_archive)
    if hashlib.sha256(source).hexdigest() != previous["source_hashes"]["historical_archive_source.py"]:
        raise ValueError("Verified source does not match the saved specialist run")
    api = exp.api_from_archive(source)
    config = api["F4_CONFIG"]
    entries, _ = prep.read_catalog(args.split_catalog, include_historical_development=True)
    initial, archived_reference, todo, ready = {}, {}, [], {}
    with zipfile.ZipFile(args.archive) as archive:
        folds = cv.historical_folds(entries, archive)
        assert len(folds) == 25
        signals = prep.load_signals(args.mat_data, entries)
        cv.verify_targets(folds, signals, archive)
        archived = {r: cv.canonical(cv.archive_predictions(
            archive, f"reports/F4/oof/F4_repeat_{r}_pooled_oof.npz",
            (*cv.IDENTITY, "Y_true", "Y_pred"))) for r in cv.REPEATS}
        for item in folds:
            info, ref = exp.fold_reference(archive, api, item)
            for session in range(4):
                _, val = exp.session_entries(item, session)
                current = {key: value[ref["session_id"] == session] for key, value in ref.items()}
                exp.validate_prediction(None, current, val, signals)
                key = (item["repeat"], item["fold"], session)
                tag = f"S{session+1}_{cv.tag('F4', item['repeat'], item['fold'])}"
                initial[key] = info
                archived_reference[key] = current
                folders = [run / tag for run in sources if (run / tag / "result.json").is_file()]
                if len(folders) > 1:
                    raise ValueError(f"Ambiguous completed copies: {folders}")
                if folders:
                    folder = folders[0]
                    ready[key] = (*validate_saved(folder, item, session, current, val, signals), folder)
                elif item["repeat"] == 3:
                    raise ValueError(f"Previously completed repeat 3 is missing {tag}")
                else:
                    todo.append((item, session, tag))
    print(f"Validated {len(ready)} saved fits. Starting {len(todo)} missing fits in repeats 4–7.", flush=True)
    out.mkdir()
    for file in (Path(__file__), Path(exp.__file__), Path(exp.historical.__file__),
                 Path(cv.__file__), Path(prep.__file__), prior / "historical_archive_source.py"):
        shutil.copyfile(file, out / file.name)
    shutil.copyfile(prior / "protocol.json", out / "original_protocol.json")
    cv.write_json(out / "protocol.json", dict(
        design="five historical five-fold Development CV repeats",
        repeats=list(cv.REPEATS), folds=5, sessions=4, prior_runs=[str(p) for p in sources],
        reused_fits=len(ready), missing_fits=[tag for _, _, tag in todo],
        limitations=cv.NOTE, torch=torch.__version__, cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name()))
    cv.write_csv(out / "session_fold_counts.csv",
                 [exp.counts(item, s) for item in folds for s in range(4)])
    cv.write_json(out / "fold_manifest.json", [
        {**{k: v for k, v in item.items() if k not in ("train", "validation")},
         "sessions": {f"S{s+1}": {label: [e.group_key for e in item[label] if e.session == s]
                                  for label in ("train", "validation")}
                      for s in range(4)}} for item in folds])
    import traceback
    rows, curves, provenance, scores = [], [], [], []
    for repeat in cv.REPEATS:
        for item, session, tag in todo:
            if item["repeat"] != repeat:
                continue
            key = (repeat, item["fold"], session)
            folder = out / tag
            try:
                exp.train_one(api, item, session, folder, config, archived_reference[key],
                              initial[key], signals)
                _, val = exp.session_entries(item, session)
                ready[key] = (*validate_saved(folder, item, session, archived_reference[key], val,
                                              signals), folder)
            except Exception:
                cv.write_json(out / "failed.json", dict(run=tag, validated_fits=len(ready),
                                                       traceback=traceback.format_exc()))
                raise
        predictions = []
        for r, fold, session in sorted(k for k in ready if k[0] == repeat):
            row, pred, folder = ready[r, fold, session]
            rows.append(row)
            predictions.append(pred)
            provenance.append(dict(repeat=r, fold=fold, session=session + 1, directory=str(folder)))
            curves.extend(dict(repeat=r, fold=fold, session=session + 1, **hist)
                          for hist in read_csv(folder / "history.csv"))
        assert len(predictions) == 20
        combined = exp.concat(predictions)
        for key in (*cv.IDENTITY, "Y_true"):
            np.testing.assert_array_equal(combined[key], archived[repeat][key])
        np.savez_compressed(out / f"Session_specialists_repeat_{repeat}_pooled_oof.npz", **combined)
        for session in range(5):
            scores.append(exp.stats(archived[repeat], "F4", repeat, session, exp.F4_PARAMETERS))
            scores.append(exp.stats(combined, "Session specialists", repeat, session,
                                    exp.PARAMETERS[session - 1] if session else sum(exp.PARAMETERS)))
        cv.write_csv(out / f"repeat_{repeat}_scores.csv",
                     [r for r in scores if r["repeat"] == repeat])
        print(f"Repeat {repeat} verified: 20 fits and exact archived F4 alignment.", flush=True)
    assert len(ready) == 100 and len(rows) == 100
    exp.tables(out, scores, rows)
    cv.write_csv(out / "learning_curves.csv", curves)
    cv.write_csv(out / "fit_artifact_locations.csv", provenance)
    cv.write_json(out / "complete.json", dict(repeats=list(cv.REPEATS), completed_fits=100,
                                             reused_fits=100-len(todo), new_fits=len(todo),
                                             failed_runs=[]))
    print(f"Verified all 100 fits and exact archived F4 alignment: {out}", flush=True)


if __name__ == "__main__":
    main()
