# ============================================================
# DYNAMO F1–F9 DEVELOPMENT-OOF ABLATION FIGURE
#
# Panels:
#   (A) Primary mode-balanced overall R²
#   (B) Active / Passive overall R²
#   (C) Mode-balanced output-group R²
#   (D) Prespecified paired architectural contrasts
#
# Small points:
#   Five repeat-level pooled Development OOF estimates
#
# Large points + black error bars:
#   Mean ± SD across the five repeats
#
# IMPORTANT:
#   - Display IDs are assigned independently of historical fit IDs.
#   - Fixed hold-out results are not used.
# ============================================================

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ============================================================
# Paths
# ============================================================

import json

from ablations.evaluate import reconstruct
from ablations.mapping import MODEL_SPECS


VARIANTS = list(MODEL_SPECS)
VARIANT_LABELS = VARIANTS


EXPECTED_REPEATS_PER_VARIANT = 5

PRIMARY_METRIC = "mode_balanced_overall_r2"

REQUIRED_SOURCE_COLUMNS = [
    "variant_id",
    "repeat_id",
    "mode_balanced_overall_r2",
    "active_overall_r2",
    "passive_overall_r2",
    "active_pos_r2",
    "passive_pos_r2",
    "active_joint_ang_r2",
    "passive_joint_ang_r2",
    "active_force_moment_r2",
    "passive_force_moment_r2",
    "active_vel_r2",
    "passive_vel_r2",
]

OUTPUT_GROUP_SPECS = {
    "Position": {
        "active": "active_pos_r2",
        "passive": "passive_pos_r2",
        "derived": "mb_position_r2",
    },
    "Joint angle": {
        "active": "active_joint_ang_r2",
        "passive": "passive_joint_ang_r2",
        "derived": "mb_joint_angle_r2",
    },
    "Force/moment": {
        "active": "active_force_moment_r2",
        "passive": "passive_force_moment_r2",
        "derived": "mb_force_moment_r2",
    },
    "Velocity": {
        "active": "active_vel_r2",
        "passive": "passive_vel_r2",
        "derived": "mb_velocity_r2",
    },
}


# ============================================================
# Data-loading functions
# ============================================================

def audit_repeat_level_results(repeat_df):
    """
    Confirm:
      - only F1–F9 are retained;
      - each variant has exactly five repeats;
      - repeat IDs are paired across variants;
      - no hold-out evaluation is reported;
      - protocol hashes agree when available.
    """

    observed_variants = set(
        repeat_df["variant_id"].unique()
    )

    if observed_variants != set(VARIANTS):
        raise ValueError(
            "The available variants do not match F1–F9.\n"
            f"Observed: {sorted(observed_variants)}\n"
            f"Expected: {VARIANTS}"
        )

    repeat_sets = {}

    for variant_id in VARIANTS:
        variant_rows = repeat_df.loc[
            repeat_df["variant_id"] == variant_id
        ]

        repeat_ids = tuple(
            sorted(
                variant_rows["repeat_id"]
                .astype(int)
                .unique()
            )
        )

        repeat_sets[variant_id] = repeat_ids

        if len(repeat_ids) != EXPECTED_REPEATS_PER_VARIANT:
            raise ValueError(
                f"{variant_id} contains {len(repeat_ids)} "
                "unique repeats; expected "
                f"{EXPECTED_REPEATS_PER_VARIANT}.\n"
                f"Observed repeat IDs: {repeat_ids}"
            )

    if len(set(repeat_sets.values())) != 1:
        raise ValueError(
            "Repeat IDs are not paired identically across F1–F9:\n"
            + "\n".join(
                f"{variant}: {repeat_ids}"
                for variant, repeat_ids
                in repeat_sets.items()
            )
        )

    if "holdout_evaluated" in repeat_df.columns:
        holdout_flag = (
            repeat_df["holdout_evaluated"]
            .astype(str)
            .str.strip()
            .str.lower()
            .isin(
                {
                    "true",
                    "1",
                    "yes",
                    "y",
                }
            )
        )

        if holdout_flag.any():
            bad_rows = repeat_df.loc[
                holdout_flag,
                ["variant_id", "repeat_id"],
            ]

            raise RuntimeError(
                "Hold-out evaluation was detected in the "
                "ablation input. This figure must use "
                "Development OOF results only.\n\n"
                + bad_rows.to_string(index=False)
            )

    if "protocol_sha256" in repeat_df.columns:
        hashes = (
            repeat_df["protocol_sha256"]
            .dropna()
            .astype(str)
            .str.strip()
            .unique()
        )

        if len(hashes) > 1:
            raise RuntimeError(
                "More than one protocol hash was found across "
                "F1–F9. The variants may not belong to the "
                "same audited experiment."
            )

    print("\nAudit passed:")
    print("  Variants: F1–F9")
    print(
        "  Paired repeat IDs:",
        repeat_sets["F1"],
    )
    print("  Hold-out evaluation: False")


# ============================================================
# Metric preparation
# ============================================================

def add_mode_balanced_group_metrics(repeat_df):
    """
    Compute repeat-level mode-balanced group R²:

        0.5 × (Active group R² + Passive group R²)
    """
    result = repeat_df.copy()

    for group_name, spec in OUTPUT_GROUP_SPECS.items():
        result[spec["derived"]] = 0.5 * (
            result[spec["active"]].astype(float)
            + result[spec["passive"]].astype(float)
        )

    return result


def metric_matrix(repeat_df, metric_name):
    """
    Return repeat × variant matrix.

    Rows:
        paired repeat IDs

    Columns:
        F1, F2, F3, F4, F5
    """
    matrix_df = repeat_df.pivot(
        index="repeat_id",
        columns="variant_id",
        values=metric_name,
    )

    matrix_df = matrix_df.reindex(
        columns=VARIANTS
    )

    if matrix_df.isna().any().any():
        raise ValueError(
            f"Missing values found for metric:\n{metric_name}"
        )

    return (
        matrix_df.to_numpy(dtype=float),
        matrix_df.index.to_numpy(),
    )


def calculate_mean_sd(values):
    values = np.asarray(values, dtype=float)

    return (
        np.mean(values, axis=0),
        np.std(values, axis=0, ddof=1),
    )


# ============================================================
# Plot helper functions
# ============================================================

def style_axis(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.spines["left"].set_color("#7FA4C7")
    ax.spines["bottom"].set_color("#7FA4C7")

    ax.grid(
        axis="y",
        linestyle="--",
        linewidth=0.55,
        alpha=0.30,
        zorder=0,
    )

    ax.tick_params(
        axis="both",
        labelsize=9.3,
    )


def set_dynamic_ylim(
    ax,
    raw_values,
    lower_values=None,
    upper_values=None,
    include_zero=False,
    lower_padding=0.08,
    upper_padding=0.16,
):
    values = np.asarray(
        raw_values,
        dtype=float,
    ).reshape(-1)

    minimum = float(np.nanmin(values))
    maximum = float(np.nanmax(values))

    if lower_values is not None:
        minimum = min(
            minimum,
            float(
                np.nanmin(
                    np.asarray(
                        lower_values,
                        dtype=float,
                    )
                )
            ),
        )

    if upper_values is not None:
        maximum = max(
            maximum,
            float(
                np.nanmax(
                    np.asarray(
                        upper_values,
                        dtype=float,
                    )
                )
            ),
        )

    if include_zero:
        minimum = min(minimum, 0.0)
        maximum = max(maximum, 0.0)

    data_range = maximum - minimum

    if (
        not np.isfinite(data_range)
        or data_range <= 0
    ):
        data_range = max(
            abs(maximum),
            0.01,
        )

    ax.set_ylim(
        minimum - lower_padding * data_range,
        maximum + upper_padding * data_range,
    )


# ============================================================
# Load and validate the results
# ============================================================

def plot(historical, components, out, *, archive_map=None):
    """Render the nine-model ablation using saved Development predictions."""
    FIG_DIR = Path(out)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    repeat_metrics, fit_audit, provenance = reconstruct(
        Path(historical) if historical is not None else None,
        Path(components) if components is not None else None,
        MODEL_SPECS,
        archive_map=archive_map,
    )
    assert set(repeat_metrics["repeat_id"]) == set(range(3, 8))
    assert len(repeat_metrics) == 45
    assert not repeat_metrics.duplicated(["variant_id", "repeat_id"]).any()


    audit_repeat_level_results(
        repeat_metrics
    )

    repeat_metrics = add_mode_balanced_group_metrics(
        repeat_metrics
    )

    repeat_metrics = (
        repeat_metrics
        .sort_values(
            ["variant_id", "repeat_id"]
        )
        .reset_index(drop=True)
    )


    # ============================================================
    # Print the exact repeat-level values
    # ============================================================

    display_columns = [
        "variant_id",
        "historical_model",
        "repeat_id",
        "mode_balanced_overall_r2",
        "active_overall_r2",
        "passive_overall_r2",
        "mb_position_r2",
        "mb_joint_angle_r2",
        "mb_force_moment_r2",
        "mb_velocity_r2",
    ]

    print(
        "\nValidated repeat-level Development OOF values:"
    )

    print(
        repeat_metrics[
            display_columns
        ].round(6).to_string(index=False)
    )


    # ============================================================
    # Mean ± SD summary table
    # ============================================================

    summary_metrics = [
        "mode_balanced_overall_r2",
        "active_overall_r2",
        "passive_overall_r2",
        "mb_position_r2",
        "mb_joint_angle_r2",
        "mb_force_moment_r2",
        "mb_velocity_r2",
    ]

    summary_rows = []

    for variant_id in VARIANTS:
        variant_rows = repeat_metrics.loc[
            repeat_metrics["variant_id"] == variant_id
        ]

        summary_row = {
            "variant_id": variant_id,
            "n_repeats": variant_rows[
                "repeat_id"
            ].nunique(),
        }

        for metric_name in summary_metrics:
            values = variant_rows[
                metric_name
            ].to_numpy(dtype=float)

            summary_row[
                f"{metric_name}_mean"
            ] = float(np.mean(values))

            summary_row[
                f"{metric_name}_sd"
            ] = float(
                np.std(values, ddof=1)
            )

        summary_rows.append(summary_row)

    ablation_summary = pd.DataFrame(
        summary_rows
    )

    print(
        "\nF1–F9 summary: mean ± SD across five repeats"
    )

    print(
        ablation_summary
        .round(6)
        .to_string(index=False)
    )


    # ============================================================
    # Prespecified paired contrasts
    # ============================================================

    primary_pivot = repeat_metrics.pivot(
        index="repeat_id",
        columns="variant_id",
        values=PRIMARY_METRIC,
    ).reindex(columns=VARIANTS)

    CONTRAST_DEFINITIONS = [
        {"label": f"{comparison} − {reference}\n{description}", "comparison": comparison, "reference": reference}
        for comparison, reference, description in [
            ("F2", "F1", "Second CNN\nblock"),
            ("F3", "F2", "Trial LSTM"),
            ("F9", "F3", "LSTM capacity"),
            ("F9", "F4", "Mode package"),
            ("F9", "F5", "Mode embedding"),
            ("F9", "F6", "Mode-gated\nexperts"),
            ("F9", "F7", "Session-specific\nadapters"),
            ("F9", "F8", "Direction branch"),
        ]
    ]

    contrast_rows = []

    for contrast in CONTRAST_DEFINITIONS:
        paired_delta = (
            primary_pivot[
                contrast["comparison"]
            ]
            - primary_pivot[
                contrast["reference"]
            ]
        )

        for repeat_id, delta_value in paired_delta.items():
            contrast_rows.append(
                {
                    "contrast": contrast["label"],
                    "comparison": contrast["comparison"],
                    "reference": contrast["reference"],
                    "repeat_id": int(repeat_id),
                    "delta_r2": float(delta_value),
                }
            )

    contrast_df = pd.DataFrame(
        contrast_rows
    )


    # ============================================================
    # Plot style
    # ============================================================

    plt.rcParams.update(
        {
            "font.family": "Times New Roman",
            "font.size": 10.5,
            "axes.labelsize": 11.5,
            "axes.titlesize": 11.5,
            "xtick.labelsize": 9.3,
            "ytick.labelsize": 9.3,
            "legend.fontsize": 9.0,
            "axes.linewidth": 0.9,
            "figure.dpi": 150,
            "savefig.dpi": 600,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    COLOR_DARK = "#0B2E6D"
    COLOR_MEDIUM = "#2E6FBB"
    COLOR_LIGHT = "#8FB6DE"
    COLOR_REPEAT = "#A8A8A8"

    GROUP_COLORS = {
        "Position": "#0B2E6D",
        "Joint angle": "#2E6FBB",
        "Force/moment": "#6E9FD0",
        "Velocity": "#A9BCD3",
    }

    GROUP_MARKERS = {
        "Position": "o",
        "Joint angle": "s",
        "Force/moment": "^",
        "Velocity": "D",
    }

    GROUP_OFFSETS = {
        "Position": -0.12,
        "Joint angle": -0.04,
        "Force/moment": 0.04,
        "Velocity": 0.12,
    }

    x = np.arange(
        len(VARIANTS),
        dtype=float,
    )


    # ============================================================
    # Create figure
    # ============================================================

    fig, axes = plt.subplots(
        nrows=2,
        ncols=2,
        figsize=(14.2, 8.8),
    )

    ax_a = axes[0, 0]
    ax_b = axes[0, 1]
    ax_c = axes[1, 0]
    ax_d = axes[1, 1]


    # ============================================================
    # Panel A — Primary mode-balanced overall R²
    # ============================================================

    values_a, repeat_ids = metric_matrix(
        repeat_metrics,
        "mode_balanced_overall_r2",
    )

    mean_a, sd_a = calculate_mean_sd(
        values_a
    )

    # Paired repeat trajectories
    for repeat_values in values_a:
        ax_a.plot(
            x,
            repeat_values,
            color=COLOR_REPEAT,
            linewidth=0.8,
            alpha=0.48,
            zorder=1,
        )

        ax_a.scatter(
            x,
            repeat_values,
            s=23,
            color=COLOR_MEDIUM,
            alpha=0.50,
            edgecolors="none",
            zorder=2,
        )

    # Mean ± SD
    ax_a.errorbar(
        x,
        mean_a,
        yerr=sd_a,
        fmt="o-",
        color=COLOR_DARK,
        markerfacecolor=COLOR_DARK,
        markeredgecolor=COLOR_DARK,
        markersize=6.5,
        linewidth=1.8,
        ecolor="black",
        elinewidth=1.1,
        capsize=4,
        capthick=1.1,
        zorder=4,
    )

    for x_value, mean_value, sd_value in zip(
        x,
        mean_a,
        sd_a,
    ):
        ax_a.annotate(
            f"{mean_value:.3f}",
            xy=(
                x_value,
                mean_value + sd_value,
            ),
            xytext=(0, 7),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )

    ax_a.set_xticks(x)
    ax_a.set_xticklabels(
        VARIANT_LABELS
    )

    ax_a.set_ylabel(
        r"Development OOF mode-balanced $R^2$"
    )

    ax_a.set_title(
        "Primary regression metric",
        pad=10,
    )

    set_dynamic_ylim(
        ax_a,
        values_a,
        lower_values=mean_a - sd_a,
        upper_values=mean_a + sd_a,
        lower_padding=0.07,
        upper_padding=0.22,
    )

    style_axis(ax_a)


    # ============================================================
    # Panel B — Active / Passive overall R²
    # ============================================================

    MODE_SPECS = [
        {
            "metric": "active_overall_r2",
            "label": "Active",
            "color": COLOR_DARK,
            "offset": -0.085,
        },
        {
            "metric": "passive_overall_r2",
            "label": "Passive",
            "color": COLOR_MEDIUM,
            "offset": 0.085,
        },
    ]

    panel_b_values = []
    panel_b_lowers = []
    panel_b_uppers = []

    for mode_spec in MODE_SPECS:
        mode_values, _ = metric_matrix(
            repeat_metrics,
            mode_spec["metric"],
        )

        mode_mean, mode_sd = calculate_mean_sd(
            mode_values
        )

        panel_b_values.append(
            mode_values.reshape(-1)
        )
        panel_b_lowers.append(
            mode_mean - mode_sd
        )
        panel_b_uppers.append(
            mode_mean + mode_sd
        )

        # Repeat-level points
        for repeat_values in mode_values:
            ax_b.scatter(
                x + mode_spec["offset"],
                repeat_values,
                s=20,
                color=mode_spec["color"],
                alpha=0.34,
                edgecolors="none",
                zorder=2,
            )

        # Mean ± SD
        ax_b.errorbar(
            x + mode_spec["offset"],
            mode_mean,
            yerr=mode_sd,
            fmt="o-",
            label=mode_spec["label"],
            color=mode_spec["color"],
            markerfacecolor=mode_spec["color"],
            markeredgecolor=mode_spec["color"],
            markersize=5.8,
            linewidth=1.7,
            ecolor="black",
            elinewidth=1.0,
            capsize=3.5,
            capthick=1.0,
            zorder=4,
        )

    ax_b.set_xticks(x)
    ax_b.set_xticklabels(
        VARIANT_LABELS
    )

    ax_b.set_ylabel(
        r"Development OOF overall $R^2$"
    )

    ax_b.set_title(
        "Mode-stratified regression",
        pad=10,
    )

    ax_b.legend(
        loc="center right",
        frameon=False,
        handlelength=2.5,
    )

    set_dynamic_ylim(
        ax_b,
        np.concatenate(panel_b_values),
        lower_values=np.concatenate(
            panel_b_lowers
        ),
        upper_values=np.concatenate(
            panel_b_uppers
        ),
        lower_padding=0.07,
        upper_padding=0.12,
    )

    style_axis(ax_b)


    # ============================================================
    # Panel C — Output-group regression performance
    # ============================================================

    panel_c_all_values = []
    panel_c_all_lowers = []
    panel_c_all_uppers = []

    for group_name, group_spec in OUTPUT_GROUP_SPECS.items():
        metric_name = group_spec["derived"]

        group_values, _ = metric_matrix(
            repeat_metrics,
            metric_name,
        )

        group_mean, group_sd = calculate_mean_sd(
            group_values
        )

        group_offset = GROUP_OFFSETS[group_name]
        group_color = GROUP_COLORS[group_name]
        group_marker = GROUP_MARKERS[group_name]

        panel_c_all_values.append(
            group_values.reshape(-1)
        )
        panel_c_all_lowers.append(
            group_mean - group_sd
        )
        panel_c_all_uppers.append(
            group_mean + group_sd
        )

        # Repeat-level points
        for repeat_values in group_values:
            ax_c.scatter(
                x + group_offset,
                repeat_values,
                s=18,
                color=group_color,
                alpha=0.30,
                edgecolors="none",
                zorder=2,
            )

        # Group mean trajectory with black SD bars
        ax_c.errorbar(
            x + group_offset,
            group_mean,
            yerr=group_sd,
            fmt=f"{group_marker}-",
            label=group_name,
            color=group_color,
            markerfacecolor=group_color,
            markeredgecolor=group_color,
            markersize=5.4,
            linewidth=1.55,
            ecolor="black",
            elinewidth=0.95,
            capsize=3.2,
            capthick=0.95,
            zorder=4,
        )

    ax_c.set_xticks(x)
    ax_c.set_xticklabels(
        VARIANT_LABELS
    )

    ax_c.set_ylabel(
        "Development OOF mode-balanced\n"
        r"output-group $R^2$"
    )

    ax_c.set_title(
        "Output-group regression performance",
        pad=10,
    )

    ax_c.legend(
        loc="lower center",
        ncol=2,
        frameon=False,
        columnspacing=1.4,
        handlelength=2.2,
    )

    set_dynamic_ylim(
        ax_c,
        np.concatenate(panel_c_all_values),
        lower_values=np.concatenate(
            panel_c_all_lowers
        ),
        upper_values=np.concatenate(
            panel_c_all_uppers
        ),
        lower_padding=0.07,
        upper_padding=0.12,
    )

    style_axis(ax_c)


    # ============================================================
    # Panel D — Prespecified paired contrasts
    # ============================================================

    contrast_x = np.arange(
        len(CONTRAST_DEFINITIONS),
        dtype=float,
    )

    repeat_jitter = np.linspace(
        -0.12,
        0.12,
        EXPECTED_REPEATS_PER_VARIANT,
    )

    all_contrast_values = []
    contrast_means = []
    contrast_sds = []

    for contrast_index, contrast in enumerate(
        CONTRAST_DEFINITIONS
    ):
        contrast_values = (
            contrast_df.loc[
                contrast_df["contrast"]
                == contrast["label"],
                "delta_r2",
            ]
            .to_numpy(dtype=float)
        )

        if (
            len(contrast_values)
            != EXPECTED_REPEATS_PER_VARIANT
        ):
            raise ValueError(
                "Unexpected number of paired repeat "
                f"differences for:\n{contrast['label']}"
            )

        mean_delta = float(
            np.mean(contrast_values)
        )

        sd_delta = float(
            np.std(
                contrast_values,
                ddof=1,
            )
        )

        all_contrast_values.extend(
            contrast_values.tolist()
        )
        contrast_means.append(mean_delta)
        contrast_sds.append(sd_delta)

        # Five paired repeat-level differences
        ax_d.scatter(
            contrast_index + repeat_jitter,
            contrast_values,
            s=28,
            color=COLOR_MEDIUM,
            alpha=0.78,
            edgecolor="white",
            linewidth=0.45,
            zorder=3,
        )

        # Mean ± SD
        ax_d.errorbar(
            contrast_index,
            mean_delta,
            yerr=sd_delta,
            fmt="o",
            color=COLOR_DARK,
            markerfacecolor=COLOR_DARK,
            markeredgecolor=COLOR_DARK,
            markersize=6.8,
            ecolor="black",
            elinewidth=1.15,
            capsize=4,
            capthick=1.15,
            zorder=4,
        )

        ax_d.annotate(
            f"{mean_delta:+.3f}",
            xy=(
                contrast_index,
                mean_delta + sd_delta,
            ),
            xytext=(0, 7),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )

    ax_d.axhline(
        0,
        color="black",
        linewidth=0.9,
        linestyle="--",
        zorder=1,
    )

    ax_d.set_xticks(contrast_x)
    ax_d.set_xticklabels(
        [
            f'{contrast["comparison"]} − {contrast["reference"]}'
            for contrast in CONTRAST_DEFINITIONS
        ]
    )

    ax_d.set_ylabel(
        r"Paired repeat-level $\Delta R^2$"
    )

    ax_d.set_title(
        "Prespecified architectural contrasts",
        pad=10,
    )

    set_dynamic_ylim(
        ax_d,
        np.asarray(all_contrast_values),
        lower_values=(
            np.asarray(contrast_means)
            - np.asarray(contrast_sds)
        ),
        upper_values=(
            np.asarray(contrast_means)
            + np.asarray(contrast_sds)
        ),
        include_zero=True,
        lower_padding=0.14,
        upper_padding=0.22,
    )

    style_axis(ax_d)


    # ============================================================
    # ============================================================
    # Panel labels
    # ============================================================

    for panel_label, axis in zip(
        ["(A)", "(B)", "(C)", "(D)"],
        [ax_a, ax_b, ax_c, ax_d],
    ):
        axis.text(
            -0.12,
            1.06,
            panel_label,
            transform=axis.transAxes,
            fontsize=13,
            fontweight="bold",
            ha="left",
            va="top",
        )


    # ============================================================
    # Layout
    # ============================================================

    fig.tight_layout(
        rect=[0.01, 0.02, 0.99, 0.99],
        pad=1.5,
        h_pad=2.3,
        w_pad=2.0,
    )


    # ============================================================
    # Save figure and result tables
    # ============================================================

    FIGURE_BASENAME = (
        "Figure_8_DYNAMO_F1_F9"
    )

    out_png = (
        FIG_DIR
        / f"{FIGURE_BASENAME}.png"
    )

    out_pdf = (
        FIG_DIR
        / f"{FIGURE_BASENAME}.pdf"
    )

    out_summary_csv = (
        FIG_DIR
        / f"{FIGURE_BASENAME}_mean_sd_summary.csv"
    )

    out_repeat_csv = (
        FIG_DIR
        / f"{FIGURE_BASENAME}_repeat_level_metrics.csv"
    )

    out_contrast_csv = (
        FIG_DIR
        / f"{FIGURE_BASENAME}_paired_contrasts.csv"
    )

    fig.savefig(
        out_pdf,
        bbox_inches="tight",
        pad_inches=0.04,
    )

    fig.savefig(
        out_png,
        dpi=600,
        bbox_inches="tight",
        pad_inches=0.04,
    )

    ablation_summary.to_csv(
        out_summary_csv,
        index=False,
    )

    contrast_df["delta_r2_mean"] = contrast_df.groupby("contrast")["delta_r2"].transform("mean")
    contrast_df["delta_r2_sd"] = contrast_df.groupby("contrast")["delta_r2"].transform("std")
    contrast_df.to_csv(
        out_contrast_csv,
        index=False,
    )

    assert len(fig.axes) == 4
    assert all([tick.get_text() for tick in a.get_xticklabels()] == VARIANTS for a in (ax_a, ax_b, ax_c))
    assert [sum(len(line.get_xdata()) == 9 and line.get_linestyle() == "-"
                for line in a.lines) for a in (ax_a, ax_b, ax_c)] == [6, 2, 4]
    assert len(ax_d.get_xticklabels()) == 8
    assert contrast_df.groupby("contrast").size().eq(5).all() and len(contrast_df) == 40
    repeat_metrics.to_csv(out_repeat_csv, index=False)
    fit_audit.to_csv(FIG_DIR / "Figure_8_fit_provenance.csv", index=False)
    (FIG_DIR / "Figure_8_data_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf8")
    plt.close(fig)


    # ============================================================
    # Output report
    # ============================================================

    print("\nSaved figure files:")
    print(out_png)
    print(out_pdf)

    print("\nSaved result tables:")
    print(out_summary_csv)
    print(out_repeat_csv)
    print(out_contrast_csv)

    print(
        "\nInterpretation note:\n"
        "Small points are the five repeat-level pooled Development "
        "OOF estimates. Large points and black error bars are "
        "mean ± SD across repeats. Panel C reports the arithmetic "
        "mean of Active and Passive group-level R² within each "
        "repeat. No fixed hold-out results are used."
    )

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--historical", required=True, type=Path)
    parser.add_argument("--components", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    plot(args.historical, args.components, args.out)
