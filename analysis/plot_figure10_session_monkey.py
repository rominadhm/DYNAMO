"""Plot historical F9 Development OOF performance by session and monkey.

Input: the original F1-F5.zip. This script reads historical F4 (manuscript F9)
validation predictions and does not load models or access the Fixed Holdout.
"""

import argparse
import csv
from hashlib import sha256
from io import BytesIO, StringIO
import json
from pathlib import Path
from zipfile import ZipFile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.ticker import FormatStrFormatter
import numpy as np
from sklearn.metrics import r2_score


REPEATS = range(3, 8)
FOLDS = range(1, 6)
SCOPES = {
    "Session 1": (0,), "Session 2": (1,), "Session 3": (2,), "Session 4": (3,),
    "Monkey C": (0, 1), "Monkey H": (2, 3),
}
FIELDS = (
    "session_id", "original_trial_index", "mode_true", "time_bin",
    "Y_true", "Y_pred", "direction_true", "direction_pred", "direction_logits",
)
MEMBER_ROOT = "F1-F5/results/variant_runs/F4/"
STEM = "DYNAMO_v19_session_monkey_performance_F9_blue_tall"
BLUE_PALETTE = LinearSegmentedColormap.from_list(
    "muted_blue", ("#EDF4FA", "#87A3C2", "#205289"), N=257,
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_fold(archive, member):
    folder = member.rsplit("/", 1)[0]
    payload = archive.read(member)
    config_bytes = archive.read(f"{folder}/config.json")
    config = json.loads(config_bytes)
    completed = json.loads(archive.read(f"{folder}/complete.json"))
    fit_id = tuple(config[key] for key in ("repeat_id", "fold_id"))
    expected = (config["variant_id"], *fit_id, config["holdout_evaluated"])
    require(expected == ("F4", *fit_id, False)
            and expected == tuple(completed[key] for key in
                                 ("variant_id", "repeat_id", "fold_id", "holdout_evaluated"))
            and completed["status"] == "COMPLETE", f"Wrong model, partition or fit status: {member}")
    route = config["model_config"]
    require(all(route[key] for key in ("use_mode_embedding", "use_mode_gated_experts",
                                      "use_direction_branch")), f"Incomplete F9 configuration: {member}")
    direction_bytes = archive.read(f"{folder}/trial_direction.csv")
    for name, data in (("predictions", payload), ("config", config_bytes),
                       ("trial_direction_predictions", direction_bytes)):
        require(sha256(data).hexdigest() == completed["artifact_sha256"][name],
                f"Hash mismatch: {member}, {name}")
    with np.load(BytesIO(payload), allow_pickle=False) as saved:
        fold = {key: saved[key] for key in FIELDS}
    stored = list(csv.DictReader(StringIO(direction_bytes.decode("utf-8-sig"))))
    return fit_id, fold, stored


def sort_trials(data):
    """Sort by epoch identity and then by time bin, preserving all aligned fields."""
    order = np.lexsort((data["time_bin"], data["mode_true"],
                        data["original_trial_index"], data["session_id"]))
    return {key: values[order] for key, values in data.items()}


def trial_votes(data):
    """Reconstruct the archived 40-bin vote and float64 logit tie-break."""
    n_rows = len(data["mode_true"])
    require(n_rows > 0 and n_rows % 40 == 0, "Incomplete validation epochs")
    identity = np.column_stack([data[k] for k in FIELDS[:3]]).reshape(-1, 40, 3)
    keys = identity[:, 0, :]
    require(np.all(identity == keys[:, None, :]) and len(np.unique(keys, axis=0)) == len(keys),
            "Duplicate, missing or split epoch identities")
    require(np.all(data["time_bin"].reshape(-1, 40) == np.arange(20, 60)),
            "Prediction bins differ from the historical 20–59 window")
    truth = data["direction_true"].reshape(-1, 40)
    pred = data["direction_pred"].reshape(-1, 40)
    logits = data["direction_logits"].reshape(-1, 40, 4)
    require(np.all(truth == truth[:, :1]) and np.isin(truth, range(4)).all() and
            np.isin(pred, range(4)).all() and np.isfinite(logits).all(),
            "Invalid direction labels or logits")
    counts = np.stack([(pred == direction).sum(axis=1) for direction in range(4)], axis=1)
    winners = counts == counts.max(axis=1, keepdims=True)
    tie_scores = np.where(winners, logits.sum(axis=1, dtype=np.float64), -np.inf)
    return keys, truth[:, 0], tie_scores.argmax(axis=1), int((winners.sum(axis=1) > 1).sum())


def summarize(archive_path):
    fits = {}
    tie_count = 0
    with ZipFile(archive_path) as archive:
        members = [n for n in archive.namelist()
                   if n.startswith(MEMBER_ROOT) and n.endswith("/pred_val.npz")]
        require(len(members) == 25, f"Expected 25 F9 prediction members, got {len(members)}")
        for member in members:
            fit, data, stored = read_fold(archive, member)
            require(fit not in fits, f"Duplicate fit {fit}")
            data = sort_trials(data)
            _, truth, pred, ties = trial_votes(data)
            require(np.array_equal(truth, [int(r["direction_true"]) for r in stored])
                    and np.array_equal(pred, [int(r["direction_pred"]) for r in stored]),
                    f"Reconstructed direction votes differ from the archive: {fit}")
            tie_count += ties
            fits[fit] = data
    require(set(fits) == {(r, f) for r in REPEATS for f in FOLDS},
            "Expected historical repeats 3–7 with folds 1–5 in each repeat")

    regression = np.empty((5, 6, 3))
    direction = np.empty_like(regression)
    reference = None
    max_target_delta = 0.0
    for repeat_index, repeat in enumerate(REPEATS):
        data = sort_trials({key: np.concatenate([fits[repeat, fold][key] for fold in FOLDS])
                            for key in FIELDS})
        keys, truth, pred, _ = trial_votes(data)
        y, yhat = data["Y_true"], data["Y_pred"]
        require(y.shape == yhat.shape == (2422 * 40, 17)
                and np.isfinite(y).all() and np.isfinite(yhat).all(),
                "Expected 2,422 complete epochs with 17 finite behavioral outputs")
        require(np.array_equal(np.unique(keys[:, 0]), np.arange(4))
                and np.array_equal(np.unique(keys[:, 2]), [0, 1]), "Unexpected sessions or modes")
        if reference is None:
            reference = (keys, truth, y)
        require(np.array_equal(keys, reference[0]) and np.array_equal(truth, reference[1]),
                "Validation membership or direction targets changed between repeats")
        # The archive stores float32 targets after each fold scaler's inverse transform.
        delta = float(np.max(np.abs(y - reference[2])))
        max_target_delta = max(max_target_delta, delta)
        require(np.allclose(y, reference[2], rtol=1e-6, atol=2e-5),
                f"Original-unit targets disagree beyond scaler round-off: repeat {repeat}, {delta:g}")

        correct = truth == pred
        for row, sessions in enumerate(SCOPES.values()):
            trial_subset = np.isin(keys[:, 0], sessions)
            for mode in (0, 1):  # Historical encoding: 0 = Active, 1 = Passive.
                trial_mask = trial_subset & (keys[:, 2] == mode)
                require(trial_mask.any(), f"Missing mode {mode} in {sessions}")
                mask = np.repeat(trial_mask, 40)
                regression[repeat_index, row, mode] = r2_score(
                    y[mask].astype(np.float64), yhat[mask].astype(np.float64),
                    multioutput="uniform_average",
                )
                direction[repeat_index, row, mode] = 100 * correct[trial_mask].mean()
            regression[repeat_index, row, 2] = regression[repeat_index, row, :2].mean()
            direction[repeat_index, row, 2] = 100 * correct[trial_subset].mean()

    print(f"Verified {len(fits)} archived folds, 2,422 trial entries per repeat, "
          f"{tie_count} historical direction-vote ties and all stored trial labels.")
    print(f"Maximum between-repeat original-unit target round-off: {max_target_delta:g}")
    return regression.mean(axis=0), direction.mean(axis=0), direction.std(axis=0, ddof=1)


def foreground(rgba):
    rgb = np.asarray(rgba[:3])
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    return "black" if float(linear @ (0.2126, 0.7152, 0.0722)) >= 0.179 else "white"


def heatmap(fig, bounds, values, headings, title, letter, limits, ticks, tick_format,
            direction_sd=None, show_rows=False):
    ax = fig.add_axes(bounds)
    norm = Normalize(*limits)
    require(np.all((values >= limits[0]) & (values <= limits[1])),
            f"Data outside the fixed colorbar range for {title}")
    mesh = ax.pcolormesh(values, cmap=BLUE_PALETTE, norm=norm, shading="flat",
                         edgecolors="#f5f8fb", linewidth=0.45)
    ax.set(xlim=(0, 3), ylim=(6, 0))
    ax.set_xticks(np.arange(3) + 0.5, headings)
    ax.xaxis.tick_top()
    ax.set_yticks(np.arange(6) + 0.5, list(SCOPES))
    ax.tick_params(axis="x", length=0, labelsize=9.8, pad=5)
    ax.tick_params(axis="y", labelleft=show_rows, length=0, pad=6, labelsize=10)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.axhline(4, color="white", linewidth=3.1)

    for (row, column), value in np.ndenumerate(values):
        text_color = foreground(BLUE_PALETTE(norm(value)))
        options = dict(ha="center", va="center", color=text_color)
        if direction_sd is None:
            ax.text(column + 0.5, row + 0.5, f"{value:.3f}", fontsize=10.8, **options)
        else:
            ax.text(column + 0.5, row + 0.31, f"{value:.1f}", fontsize=10.8, **options)
            ax.text(column + 0.5, row + 0.72, f"± {direction_sd[row, column]:.2f}",
                    fontsize=8.5, **options)

    x, _, width, _ = bounds
    figure_height = fig.get_figheight()
    title_y = 1 - 0.22 / figure_height
    fig.text(x, title_y, letter, fontsize=13, fontweight="bold", va="center")
    fig.text(x + width / 2, title_y, title, fontsize=11.8, ha="center", va="center")

    cax = fig.add_axes([x + 0.055 * width, 0.36 / figure_height,
                        0.89 * width, 0.09 / figure_height])
    bar = fig.colorbar(mesh, cax=cax, orientation="horizontal", ticks=ticks,
                       format=FormatStrFormatter(tick_format))
    bar.ax.tick_params(labelsize=9, length=2.5, width=0.45, pad=2.5, color="#65778a")
    bar.outline.set_visible(False)
    bar.solids.set_rasterized(False)


def plot(regression, direction, direction_sd, *, preview_font=False):
    font = "DejaVu Serif" if preview_font else "Times New Roman"
    try:
        faces = {
            findfont(FontProperties(family=font, weight=weight), fallback_to_default=False)
            for weight in ("normal", "bold")
        }
        if len(faces) != 2:
            raise ValueError("Matplotlib resolved both weights to the same font file.")
    except ValueError as error:
        raise ValueError(
            f"Figure 10 requires regular and bold {font} for this render. "
            "Install both fonts and restart Python. "
            "For a preview with DejaVu Serif, use --preview-font. See notebooks/README.md."
        ) from error
    with plt.rc_context({"font.family": font, "text.color": "#182b40",
                         "xtick.labelcolor": "#182b40", "ytick.labelcolor": "#182b40"}):
        figure_height = 3.97
        fig = plt.figure(figsize=(6.25, figure_height))
        bottom, panel_height = 0.63 / figure_height, 2.60 / figure_height
        heatmap(fig, [0.136, bottom, 0.401, panel_height], regression,
                ("Active", "Passive", "Mode-balanced"), "Regression (R²)",
                "A", (0, 1), [0, 0.2, 0.4, 0.6, 0.8, 1], "%.1f",
                show_rows=True)
        heatmap(fig, [0.576, bottom, 0.401, panel_height], direction,
                ("Active", "Passive", "Overall"), "Direction accuracy (%)",
                "B", (80, 100), [80, 85, 90, 95, 100], "%.0f",
                direction_sd=direction_sd)
        return fig


def generate(archive, output_dir, *, preview_font=False):
    output_dir = Path(output_dir)
    regression, direction, sd = summarize(archive)
    output_dir.mkdir(parents=True, exist_ok=True)
    fig = plot(regression, direction, sd, preview_font=preview_font)
    render_stem = f"{STEM}_preview_dejavu_serif" if preview_font else STEM
    with plt.rc_context({"pdf.fonttype": 42}):
        for ext in ("pdf", "png"):
            path = output_dir / f"{render_stem}.{ext}"
            fig.savefig(path, dpi=400, facecolor="white")
    plt.close(fig)
    with (output_dir / f"{STEM}.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(("scope", "active_r2", "passive_r2", "mode_balanced_r2",
                         "active_accuracy_pct", "passive_accuracy_pct", "overall_accuracy_pct",
                         "active_accuracy_sd_pct", "passive_accuracy_sd_pct", "overall_accuracy_sd_pct"))
        for scope, r, d, s in zip(SCOPES, regression, direction, sd, strict=True):
            writer.writerow((scope, *r, *d, *s))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path, help="Historical Development archive")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--preview-font", action="store_true",
        help="Render a preview in DejaVu Serif under a separate name; publication uses Times New Roman.",
    )
    args = parser.parse_args()
    generate(args.archive, args.output_dir, preview_font=args.preview_font)


if __name__ == "__main__":
    main()
