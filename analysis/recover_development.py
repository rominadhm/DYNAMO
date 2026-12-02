"""Recover v21 Tables 4 and 5 from the original Development predictions."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from analysis.figure_assets import read_artifact_paths
from experiments.mlp import DYNAMO_MLP_Historical_CV as cv
from experiments.mode_inference import mode_data, temporal


SPECIFICATIONS = (
    ("MLP", "mlp_development", "MLP", "completed_folds", 25, 484241),
    ("Mode specialists", "mode_specialists_development", "Specialists", "completed_fits", 50, 2556522),
    ("Session specialists", "session_specialists_development", "Session_specialists", "completed_fits", 100, 6195896),
)


def load_prediction(source):
    with np.load(source, allow_pickle=False) as inputs:
        return cv.canonical({key: inputs[key] for key in (*cv.IDENTITY, "Y_true", "Y_pred")})


def recover_table4(roles, output):
    rows = []
    for label, role, _, field, count, _ in SPECIFICATIONS:
        completion = json.loads((roles[role] / "complete.json").read_bytes())
        if completion[field] != count:
            raise ValueError(f"{label} archive does not contain the expected {count} completed fits")
    with ZipFile(roles["historical_development"]) as historical:
        for repeat in range(3, 8):
            references = {}
            for label, archive_label, parameters in (("F9", "F4", 1591910), ("F4", "F5", 1278261)):
                member = f"F1-F5/results/reports/{archive_label}/oof/{archive_label}_repeat_{repeat}_pooled_oof.npz"
                raw = historical.read(member)
                references[label] = load_prediction(BytesIO(raw))
                rows.append(dict(model=label, repeat=repeat, parameters=parameters, predictions_sha256=sha256(raw).hexdigest(),
                                 **cv.scores(references[label])))
            for label, role, prefix, _, _, parameters in SPECIFICATIONS:
                root = roles[role]
                raw = (root / f"{prefix}_repeat_{repeat}_pooled_oof.npz").read_bytes()
                predictions = load_prediction(BytesIO(raw))
                for key in (*cv.IDENTITY, "Y_true"):
                    np.testing.assert_array_equal(predictions[key], references["F9"][key])
                metrics = cv.scores(predictions)
                recorded = pd.read_csv(root / "repeat_scores.csv")
                archived_label = "Specialists" if label == "Mode specialists" else label
                recorded = recorded[(recorded.model == archived_label) & (recorded["repeat"] == repeat)]
                if "session" in recorded:
                    recorded = recorded[recorded.session == 0]
                if len(recorded) != 1:
                    raise ValueError(f"Expected one archived summary row for {label}, repeat {repeat}")
                for name, value in metrics.items():
                    np.testing.assert_allclose(value, recorded.iloc[0][name], atol=1e-10)
                rows.append(dict(model=label, repeat=repeat, parameters=parameters, predictions_sha256=sha256(raw).hexdigest(),
                                 **metrics))
    repeats = pd.DataFrame(rows)
    repeats.to_csv(output / "table4_repeat_scores.csv", index=False)
    repeats.drop(columns=["repeat", "predictions_sha256"]).groupby("model", sort=False).mean().to_csv(
        output / "table4_summary.csv",
    )


def recover_table5(roles, output):
    entries, folds, _ = mode_data.catalog_and_folds(roles["movement_mode_inputs"])
    with ZipFile(roles["movement_mode_results"]) as archive:
        completed = [name for name in archive.namelist() if name.endswith("/complete.json")]
        if len(completed) != 200:
            raise ValueError("Expected 200 completed movement-mode fits")
        for name in completed:
            done = json.loads(archive.read(name))
            parent = name.rsplit("/", 1)[0]
            for item, digest in done["files"].items():
                if sha256(archive.read(f"{parent}/{item}")).hexdigest() != digest:
                    raise ValueError(f"Archive checksum mismatch: {parent}/{item}")
            config = json.loads(archive.read(f"{parent}/config.json"))
            membership = json.loads(archive.read(f"{parent.rsplit('/', 1)[0]}/memberships.json"))
            key = config["protocol"], int(config["repeat"]), int(config["fold"]), int(config["session"])
            training, validation = folds[key]
            if membership != dict(training=training, validation=validation):
                raise ValueError(f"Archived fold membership differs: {key}")
        directory = "mode_temporal_historical_full"
        predictions = pd.read_csv(BytesIO(archive.read(f"{directory}/all_predictions.csv")))
        archived = pd.read_csv(BytesIO(archive.read(f"{directory}/summary.csv")))
    temporal.summarize(output, predictions.to_dict("records"), entries)
    pd.testing.assert_frame_equal(archived, pd.read_csv(output / "summary.csv"), check_exact=False, rtol=1e-12)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-map", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--table", choices=("4", "5", "both"), default="both",
                        help="Recover Table 4, Table 5, or both (default).")
    args = parser.parse_args()
    roles = read_artifact_paths(args.artifact_map)
    table4 = args.table in ("4", "both")
    table5 = args.table in ("5", "both")
    required = set()
    if table4:
        required.update(("historical_development", *(row[1] for row in SPECIFICATIONS)))
    if table5:
        required.update(("movement_mode_inputs", "movement_mode_results"))
    missing = sorted(name for name in required if name not in roles or not roles[name].exists())
    if missing:
        parser.error("Missing artifact roles: " + ", ".join(missing))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if table4:
        recover_table4(roles, args.output_dir)
    if table5:
        recover_table5(roles, args.output_dir)
    result = "Tables 4 and 5" if args.table == "both" else f"Table {args.table}"
    print(f"{result} recovered from saved Development predictions.")


if __name__ == "__main__":
    main()
