"""Session and animal Development score summaries from archived OOF predictions."""
import argparse
import io
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd

from ablations.component_a_series import frozen_core as core
from dynamo.workflow import package, tag, target_hash, verify_identities

SCOPES = {**{f"Session {s+1}": (s,) for s in range(4)}, "Monkey C": (0, 1), "Monkey H": (2, 3)}
NAMES = {"overall": "overall", "pos": "position", "joint_ang": "joint_angle",
         "force": "force_moment", "vel": "velocity"}


def scores(archive):
    config, development, _ = package()
    population = core.canonical(core.identities(list(development.values())))
    rows = []
    with zipfile.ZipFile(archive) as z:
        for repeat in config["cv"]["repeats"]:
            aligned = {}
            for model in ("F4", "F5"):
                name = f"F1-F5/results/reports/{model}/oof/{model}_repeat_{repeat}_pooled_oof.npz"
                with np.load(io.BytesIO(z.read(name)), allow_pickle=False) as saved:
                    options = (*core.IDENTITY, "Y_true", "Y_pred", "direction_true")
                    p = core.canonical({key: saved[key] for key in options})
                for field, expected in population.items():
                    np.testing.assert_array_equal(p[field], expected)
                for fold in config["cv"]["folds"]:
                    if fold["repeat"] != repeat:
                        continue
                    epochs = [development[key] for key in fold["validation"]]
                    selected = {(e.session,e.row) for e in epochs}
                    mask = np.asarray([(s,r) in selected for s,r in zip(p["session_id"],p["original_trial_index"])])
                    # Repeat predictions already carry the inverse-transformed targets.
                    part = {field: value[mask] for field,value in p.items()}
                    verify_identities(epochs, part)
                    if target_hash(part["Y_true"]) != config["cv"]["archive_reference"][tag(fold)]["original_targets_sha256"]:
                        raise ValueError(f"Regression target mismatch in repeat {repeat}")
                aligned[model] = p
                for scope, sessions in SCOPES.items():
                    mask = np.isin(p["session_id"], sessions)
                    values = core.scores({k: v[mask] for k, v in p.items()})
                    renamed = {f"{mode}_{name}_r2": values[f"{mode}_{key}_r2"]
                               for mode in ("pooled","active","passive","mode_balanced")
                               for key, name in NAMES.items()}
                    rows.append(dict(model=model, scope=scope, repeat=repeat, **renamed))
            np.testing.assert_array_equal(aligned["F4"]["Y_true"], aligned["F5"]["Y_true"])
    return pd.DataFrame(rows)


def plot(archive, out):
    from matplotlib import pyplot as plt

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    repeats = scores(archive)
    repeats.to_csv(out / "session_monkey_repeat_scores.csv", index=False)
    metric = "mode_balanced_overall_r2"
    summary = repeats.groupby(["model", "scope"], sort=False)[metric].agg(["mean", "std"])
    summary.to_csv(out / "session_monkey_summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
    for axis, scopes in zip(axes, (list(SCOPES)[:4], list(SCOPES)[4:])):
        for model, offset, color in (("F4", -.15, "#205a86"), ("F5", .15, "#838f97")):
            values = summary.loc[model].loc[scopes]
            axis.bar(np.arange(len(scopes)) + offset, values["mean"], width=.27,
                     yerr=values["std"], label={"F4": "F9: DYNAMO", "F5": "F4: no mode conditioning"}[model], color=color, capsize=3)
        axis.set_xticks(range(len(scopes)), scopes)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Mode-balanced Development $R^2$")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "session_monkey_development.pdf")
    fig.savefig(out / "session_monkey_development.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    plot(args.archive, args.out)

