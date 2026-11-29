"""Plot archived predictions and comparison tables."""
from pathlib import Path
import io
import zipfile
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from sklearn.metrics import r2_score


def plot(regression_dir, pls_source, out):
    # ============================================================
    # Active / Passive regression R² bar plot
    # UPDATED WITH FINAL RESULTS + BLACK ERROR BARS
    # DYNAMO vs Mode-specific PLS/logistic vs Mode-informed PLS/logistic
    # ============================================================

    from pathlib import Path
    import io
    import zipfile
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt

    # ============================================================
    # Paths
    # ============================================================

    DYNAMO_DIR = Path(regression_dir)

    PLS_DIR = Path(pls_source)

    FIG_DIR = Path(out)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # ============================================================
    # Settings
    # ============================================================

    N_BOOTSTRAP = 2000
    BOOTSTRAP_SEED = 20260806

    GROUP_SLICES = {
        "overall": np.arange(0, 17),
        "pos": np.arange(0, 2),
        "joint_ang": np.arange(2, 9),
        "force_moment": np.arange(9, 15),
        "vel": np.arange(15, 17),
    }

    DISPLAY_TO_INTERNAL = {
        "Overall": "overall",
        "Position": "pos",
        "Joint angle": "joint_ang",
        "Force/moment": "force_moment",
        "Velocity": "vel",
    }

    # ============================================================
    # Helper functions
    # ============================================================

    def first_existing(paths):
        for p in paths:
            p = Path(p)
            if p.exists():
                return p
        raise FileNotFoundError(
            "None of these files were found:\n" +
            "\n".join(str(p) for p in paths)
        )

    def load_npz_direct_or_from_nested_zip(direct_candidates, zip_candidates):
        """
        direct_candidates: list of direct .npz file paths
        zip_candidates: list of tuples -> (outer_zip_path, member_path_inside_zip)
        """
        for p in direct_candidates:
            p = Path(p)
            if p.exists():
                print(f"READ NPZ: {p}")
                with np.load(p, allow_pickle=False) as data:
                    return {k: data[k] for k in data.files}

        for outer_zip_path, member_path in zip_candidates:
            outer_zip_path = Path(outer_zip_path)
            if outer_zip_path.exists():
                print(f"READ NPZ FROM ZIP: {outer_zip_path} :: {member_path}")
                with zipfile.ZipFile(outer_zip_path, "r") as zf:
                    if member_path not in zf.namelist():
                        continue
                    with zf.open(member_path) as f:
                        bio = io.BytesIO(f.read())
                        with np.load(bio, allow_pickle=False) as data:
                            return {k: data[k] for k in data.files}

        attempted = [str(Path(x)) for x in direct_candidates]
        attempted += [f"{Path(z)} :: {m}" for z, m in zip_candidates]
        raise FileNotFoundError(
            "Could not find required NPZ in any of these locations:\n" +
            "\n".join(attempted)
        )

    def normalize_mode_labels(mode_array):
        mode_array = np.asarray(mode_array)
        out = []
        for x in mode_array:
            if isinstance(x, (np.integer, int, np.int8, np.int16, np.int32, np.int64)):
                out.append("Active" if int(x) == 0 else "Passive")
            else:
                s = str(x).strip().lower()
                if s in {"0", "active"}:
                    out.append("Active")
                elif s in {"1", "passive"}:
                    out.append("Passive")
                else:
                    raise ValueError(f"Unrecognized mode label: {x}")
        return np.asarray(out)

    def mean_group_r2(y_true, y_pred, output_indices):
        """
        Uniform average of per-output R² values across the selected output indices.
        """
        vals = []
        for j in output_indices:
            yt = y_true[:, j].astype(float)
            yp = y_pred[:, j].astype(float)

            ss_res = np.sum((yt - yp) ** 2)
            ss_tot = np.sum((yt - np.mean(yt)) ** 2)

            if ss_tot <= 0:
                r2 = np.nan
            else:
                r2 = 1.0 - (ss_res / ss_tot)

            vals.append(r2)

        vals = np.asarray(vals, dtype=float)
        return float(np.nanmean(vals))

    def compute_point_metrics_by_mode(pred_dict):
        y_true = pred_dict["Y_true"]
        y_pred = pred_dict["Y_pred"]
        modes = normalize_mode_labels(pred_dict["mode_true"])

        result = {"Active": {}, "Passive": {}}

        for mode_name in ["Active", "Passive"]:
            mask = (modes == mode_name)
            yt = y_true[mask]
            yp = y_pred[mask]

            for gname, gidx in GROUP_SLICES.items():
                result[mode_name][gname] = mean_group_r2(yt, yp, gidx)

        return result

    def build_trial_groups(pred_dict):
        """
        Returns trial-entry groups stratified by (session_id, mode, direction),
        where each group contains full row indices for one trial entry.
        """
        session_id = np.asarray(pred_dict["session_id"]).astype(int)
        trial_idx = np.asarray(pred_dict["original_trial_index"]).astype(int)
        direction_true = np.asarray(pred_dict["direction_true"]).astype(int)
        modes = normalize_mode_labels(pred_dict["mode_true"])

        # map each row to a trial-entry key
        trial_key_to_rows = {}
        for i in range(len(session_id)):
            key = (session_id[i], trial_idx[i], modes[i], direction_true[i])
            trial_key_to_rows.setdefault(key, []).append(i)

        # convert to arrays and stratify by (session, mode, direction)
        stratum_to_trial_rows = {}
        for (sess, trial, mode, direction), rows in trial_key_to_rows.items():
            stratum = (sess, mode, direction)
            stratum_to_trial_rows.setdefault(stratum, []).append(np.asarray(rows, dtype=int))

        return stratum_to_trial_rows

    def bootstrap_mode_group_cis(pred_dict, n_bootstrap=2000, seed=12345):
        """
        Trial-entry bootstrap with stratification by (session, mode, direction).
        Produces point estimate + 95% CI for each mode/group.
        """
        y_true = pred_dict["Y_true"]
        y_pred = pred_dict["Y_pred"]
        modes = normalize_mode_labels(pred_dict["mode_true"])

        point_metrics = compute_point_metrics_by_mode(pred_dict)
        stratum_to_trial_rows = build_trial_groups(pred_dict)

        rng = np.random.default_rng(seed)

        boot_values = {
            "Active": {g: [] for g in GROUP_SLICES},
            "Passive": {g: [] for g in GROUP_SLICES},
        }

        # precompute list of strata
        strata = sorted(stratum_to_trial_rows.keys())

        for b in range(n_bootstrap):
            sampled_row_blocks = []

            for stratum in strata:
                trial_blocks = stratum_to_trial_rows[stratum]
                n_trials = len(trial_blocks)

                sampled_ids = rng.integers(0, n_trials, size=n_trials)
                sampled_row_blocks.extend([trial_blocks[i] for i in sampled_ids])

            rows = np.concatenate(sampled_row_blocks)

            yt = y_true[rows]
            yp = y_pred[rows]
            m_boot = modes[rows]

            for mode_name in ["Active", "Passive"]:
                mask = (m_boot == mode_name)
                yt_mode = yt[mask]
                yp_mode = yp[mask]

                for gname, gidx in GROUP_SLICES.items():
                    val = mean_group_r2(yt_mode, yp_mode, gidx)
                    boot_values[mode_name][gname].append(val)

        summary = {"Active": {}, "Passive": {}}

        for mode_name in ["Active", "Passive"]:
            for gname in GROUP_SLICES:
                arr = np.asarray(boot_values[mode_name][gname], dtype=float)
                point = point_metrics[mode_name][gname]
                ci_low = float(np.nanpercentile(arr, 2.5))
                ci_high = float(np.nanpercentile(arr, 97.5))

                summary[mode_name][gname] = {
                    "point": point,
                    "ci_low": ci_low,
                    "ci_high": ci_high,
                }

        return summary

    def extract_plot_arrays(ci_summary, legend_name):
        """
        Converts internal CI dict to plot-ready arrays in the requested order.
        """
        out = {"Active": {}, "Passive": {}}

        for mode_name in ["Active", "Passive"]:
            points = []
            lows = []
            highs = []

            for display_name in ["Overall", "Position", "Joint angle", "Force/moment", "Velocity"]:
                gname = DISPLAY_TO_INTERNAL[display_name]
                info = ci_summary[mode_name][gname]

                points.append(info["point"])
                lows.append(info["ci_low"])
                highs.append(info["ci_high"])

            out[mode_name][legend_name] = {
                "point": np.asarray(points, dtype=float),
                "ci_low": np.asarray(lows, dtype=float),
                "ci_high": np.asarray(highs, dtype=float),
            }

        return out

    # ============================================================
    # Load predictions
    # ============================================================

    # ---- DYNAMO ----
    dynamo_pred = load_npz_direct_or_from_nested_zip(
        direct_candidates=[
            DYNAMO_DIR / "test" / "fixed_holdout_predictions.npz",
            DYNAMO_DIR / "fixed_holdout_predictions.npz",
        ],
        zip_candidates=[]
    )

    # ---- Mode-specific baseline ----
    ms_pred = load_npz_direct_or_from_nested_zip(
        direct_candidates=[
            PLS_DIR / "03_final_refit_and_test" / "final_refit_and_test" / "mode_specific" / "fixed_holdout_predictions.npz",
            PLS_DIR / "final_refit_and_test" / "mode_specific" / "fixed_holdout_predictions.npz",
            PLS_DIR / "mode_specific" / "fixed_holdout_predictions.npz",
        ],
        zip_candidates=[
            (
                PLS_DIR / "03_final_refit_and_test" / "final_refit_and_test.zip",
                "final_refit_and_test/mode_specific/fixed_holdout_predictions.npz"
            ),
            (
                PLS_DIR / "final_refit_and_test.zip",
                "final_refit_and_test/mode_specific/fixed_holdout_predictions.npz"
            ),
        ]
    )

    # ---- Mode-informed baseline ----
    mi_pred = load_npz_direct_or_from_nested_zip(
        direct_candidates=[
            PLS_DIR / "03_final_refit_and_test" / "final_refit_and_test" / "mode_informed" / "fixed_holdout_predictions.npz",
            PLS_DIR / "final_refit_and_test" / "mode_informed" / "fixed_holdout_predictions.npz",
            PLS_DIR / "mode_informed" / "fixed_holdout_predictions.npz",
        ],
        zip_candidates=[
            (
                PLS_DIR / "03_final_refit_and_test" / "final_refit_and_test.zip",
                "final_refit_and_test/mode_informed/fixed_holdout_predictions.npz"
            ),
            (
                PLS_DIR / "final_refit_and_test.zip",
                "final_refit_and_test/mode_informed/fixed_holdout_predictions.npz"
            ),
        ]
    )

    # ============================================================
    # Bootstrap CIs for error bars
    # ============================================================

    print("\nBootstrapping DYNAMO...")
    dynamo_ci = bootstrap_mode_group_cis(
        dynamo_pred,
        n_bootstrap=N_BOOTSTRAP,
        seed=BOOTSTRAP_SEED
    )

    print("\nBootstrapping mode-specific baseline...")
    ms_ci = bootstrap_mode_group_cis(
        ms_pred,
        n_bootstrap=N_BOOTSTRAP,
        seed=BOOTSTRAP_SEED + 1
    )

    print("\nBootstrapping mode-informed baseline...")
    mi_ci = bootstrap_mode_group_cis(
        mi_pred,
        n_bootstrap=N_BOOTSTRAP,
        seed=BOOTSTRAP_SEED + 2
    )

    # ============================================================
    # Assemble plot data
    # ============================================================

    parameters = ["Overall", "Position", "Joint angle", "Force/moment", "Velocity"]

    plot_data = {
        "Active": {},
        "Passive": {},
    }

    plot_data_dynamo = extract_plot_arrays(dynamo_ci, "DYNAMO")
    plot_data_ms = extract_plot_arrays(ms_ci, "Mode-specific PLS/logistic")
    plot_data_mi = extract_plot_arrays(mi_ci, "Mode-informed PLS/logistic")

    for mode_name in ["Active", "Passive"]:
        plot_data[mode_name].update(plot_data_dynamo[mode_name])
        plot_data[mode_name].update(plot_data_ms[mode_name])
        plot_data[mode_name].update(plot_data_mi[mode_name])

    model_order = [
        "DYNAMO",
        "Mode-specific PLS/logistic",
        "Mode-informed PLS/logistic",
    ]

    # ============================================================
    # Style
    # ============================================================

    plt.rcParams.update({
        "font.family": "Times New Roman",
        "font.size": 11,
        "axes.labelsize": 13,
        "xtick.labelsize": 10.5,
        "ytick.labelsize": 11,
        "legend.fontsize": 10,
        "axes.linewidth": 1.0,
        "figure.dpi": 150,
        "savefig.dpi": 600,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    # رنگ‌ها بدون تغییر
    colors = {
        "DYNAMO": "#0B2E6D",
        "Mode-specific PLS/logistic": "#2E6FBB",
        "Mode-informed PLS/logistic": "#C9D6E8",
    }

    # ============================================================
    # Create figure
    # ============================================================

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2), sharey=False)

    bar_width = 0.24
    x = np.arange(len(parameters))
    offsets = [-bar_width, 0, bar_width]

    panel_info = [
        ("Active", axes[0], "(A)"),
        ("Passive", axes[1], "(B)"),
    ]

    for mode_name, ax, panel_label in panel_info:
        all_ci_lows = []
        all_ci_highs = []

        for model_name, offset in zip(model_order, offsets):
            vals = plot_data[mode_name][model_name]["point"]
            ci_low = plot_data[mode_name][model_name]["ci_low"]
            ci_high = plot_data[mode_name][model_name]["ci_high"]

            lower_err = vals - ci_low
            upper_err = ci_high - vals
            yerr = np.vstack([lower_err, upper_err])

            all_ci_lows.extend(ci_low.tolist())
            all_ci_highs.extend(ci_high.tolist())

            ax.bar(
                x + offset,
                vals,
                width=bar_width,
                color=colors[model_name],
                edgecolor="#4A6A8A",
                linewidth=0.7,
                label=model_name,
                zorder=3,
                yerr=yerr,
                error_kw={
                    "ecolor": "black",
                    "elinewidth": 1.1,
                    "capsize": 4,
                    "capthick": 1.1,
                }
            )

        ax.set_xticks(x)
        ax.set_xticklabels(parameters, rotation=20, ha="right")
        ax.set_ylabel(r"Fixed hold-out $R^2$")
        ax.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.35, zorder=0)
        ax.axhline(0, color="#4A6A8A", linewidth=0.9, zorder=2)

        ax.text(
            -0.10, 1.03,
            panel_label,
            transform=ax.transAxes,
            fontsize=16,
            fontweight="bold"
        )

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#7FA4C7")
        ax.spines["bottom"].set_color("#7FA4C7")

        ymin = min(all_ci_lows)
        ymax = max(all_ci_highs)

        if ymin < 0:
            ax.set_ylim(min(-1.05, ymin - 0.06), min(1.02, ymax + 0.04))
        else:
            ax.set_ylim(0, min(1.02, ymax + 0.04))

    # ============================================================
    # Legend
    # ============================================================

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="lower center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, -0.02)
    )

    plt.tight_layout(rect=[0, 0.08, 1, 1])

    # ============================================================
    # Save
    # ============================================================

    out_png = FIG_DIR / "active_passive_regression_r2_barplot_blue_style_with_errorbars.png"
    out_pdf = FIG_DIR / "active_passive_regression_r2_barplot_blue_style_with_errorbars.pdf"
    out_svg = FIG_DIR / "active_passive_regression_r2_barplot_blue_style_with_errorbars.svg"

    plt.savefig(out_pdf, bbox_inches="tight", pad_inches=0.02)
    plt.savefig(out_png, dpi=600, bbox_inches="tight", pad_inches=0.02)
    plt.savefig(out_svg, bbox_inches="tight", pad_inches=0.02)

    plt.show()

    print("\nSaved:")
    print(out_png)
    print(out_pdf)
    print(out_svg)
