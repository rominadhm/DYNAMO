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


def plot(archive, out):
    # ============================================================
    # Cell 2 — Paths and global settings
    # ============================================================

    # Exact path supplied for the FINAL fixed hold-out results ZIP.
    F4_RESULTS_ZIP = Path(archive)

    # Exact prediction archive member used for Figure 5.
    F4_HOLDOUT_NPZ_MEMBER = (
        "F4_RESULTS_TESTt/test/fixed_holdout_predictions.npz"
    )

    # All article figures use the configured output directory.
    FIGURE_OUTPUT_DIR = Path(out)
    FIGURE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Shared export settings.
    SAVE_PDF = True
    SAVE_PNG = True
    SAVE_SVG = True
    SAVE_TIFF = True
    RASTER_DPI = 600

    # Shared plotting settings.
    RANDOM_SEED = 42
    MAX_POINTS_PER_GROUP = 60_000
    HEX_GRIDSIZE = 58

    # Final fixed hold-out mode mapping.
    NUMERIC_MODE_MAP = {
        0: "Active",
        1: "Passive",
    }
    MODE_ORDER = ["Active", "Passive"]

    # Output grouping in the final 17-dimensional behavioral vector.
    GROUPS = {
        "Position": list(range(0, 2)),
        "Joint angle": list(range(2, 9)),
        "Force/moment": list(range(9, 15)),
        "Velocity": list(range(15, 17)),
    }
    GROUP_ORDER = [
        "Position",
        "Joint angle",
        "Force/moment",
        "Velocity",
    ]

    # Audited final fixed hold-out values from fixed_holdout_predictions.npz.
    EXPECTED_FIGURE5_R2 = {
        "Active": {
            "Position": 0.9588,
            "Joint angle": 0.8778,
            "Force/moment": 0.8548,
            "Velocity": 0.8503,
        },
        "Passive": {
            "Position": 0.7896,
            "Joint angle": 0.7804,
            "Force/moment": 0.6060,
            "Velocity": 0.7514,
        },
    }

    EXPECTED_HOLDOUT_TRIAL_COUNTS = {
        "Active": 134,
        "Passive": 136,
    }

    AUDIT_TOLERANCE = 5e-4
    RAISE_ON_AUDIT_FAILURE = True

    print("Input ZIP:")
    print(F4_RESULTS_ZIP)
    print("\nFigure output directory:")
    print(FIGURE_OUTPUT_DIR)


    # ============================================================
    # Cell 3 — Shared loaders, helpers, fixed hold-out data, and audit
    # ============================================================

    def load_npz_member_from_zip(zip_path, member_name):
        """Load one NPZ member directly from a ZIP without extracting it."""
        zip_path = Path(zip_path)

        if not zip_path.exists():
            raise FileNotFoundError(
                "The result ZIP was not found.\n"
                f"Configured path:\n{zip_path}\n\n"
                "Update F4_RESULTS_ZIP in Cell 2 if the file was moved."
            )

        with zipfile.ZipFile(zip_path, "r") as zf:
            available_members = set(zf.namelist())

            if member_name not in available_members:
                similar = sorted(
                    name
                    for name in available_members
                    if "holdout" in name.lower() or "prediction" in name.lower()
                )
                raise FileNotFoundError(
                    "The required prediction member was not found inside the ZIP.\n"
                    f"Required member:\n{member_name}\n\n"
                    "Related members found:\n"
                    + "\n".join(similar[:30])
                )

            with zf.open(member_name) as source:
                npz_buffer = io.BytesIO(source.read())

        with np.load(npz_buffer, allow_pickle=False) as npz_file:
            return {key: npz_file[key] for key in npz_file.files}


    def normalize_mode_value(value):
        """Convert numeric or textual task-mode values to Active/Passive."""
        if pd.isna(value):
            return np.nan

        text = str(value).strip().lower()

        if text in {"active", "act", "a"}:
            return "Active"
        if text in {"passive", "pas", "p"}:
            return "Passive"

        try:
            numeric_value = int(float(text))
        except (TypeError, ValueError):
            numeric_value = None

        if numeric_value in NUMERIC_MODE_MAP:
            return NUMERIC_MODE_MAP[numeric_value]

        raise ValueError(f"Unknown task-mode value: {value!r}")


    def group_r2_raw_multioutput(y_true_raw, y_pred_raw, indices):
        """Uniformly averaged group-level R² computed on the original scale."""
        try:
            return float(
                r2_score(
                    y_true_raw[:, indices],
                    y_pred_raw[:, indices],
                    multioutput="uniform_average",
                    force_finite=True,
                )
            )
        except TypeError:
            # Compatibility with older scikit-learn releases.
            return float(
                r2_score(
                    y_true_raw[:, indices],
                    y_pred_raw[:, indices],
                    multioutput="uniform_average",
                )
            )


    def robust_symmetric_limits(
        x,
        y=None,
        percentile=99.2,
        minimum_limit=2.5,
    ):
        """Return symmetric plotting limits around zero."""
        if y is None:
            values = np.asarray(x)
        else:
            values = np.concatenate([np.asarray(x), np.asarray(y)])

        values = values[np.isfinite(values)]

        if values.size == 0:
            return -minimum_limit, minimum_limit

        limit = np.percentile(np.abs(values), percentile)
        limit = max(float(limit), float(minimum_limit))
        return -limit, limit


    def make_group_plot_vectors(
        z_true_all,
        z_pred_all,
        row_mask,
        indices,
        max_points=60_000,
        seed=42,
    ):
        """
        Concatenate standardized sample-output values for one output group.

        Subsampling affects visualization only. R² is always computed from all
        raw-scale observations.
        """
        true_matrix = z_true_all[row_mask][:, indices]
        pred_matrix = z_pred_all[row_mask][:, indices]

        true_vector = true_matrix.reshape(-1)
        pred_vector = pred_matrix.reshape(-1)

        finite_mask = np.isfinite(true_vector) & np.isfinite(pred_vector)
        true_vector = true_vector[finite_mask]
        pred_vector = pred_vector[finite_mask]

        if true_vector.size > max_points:
            rng = np.random.default_rng(seed)
            selected = rng.choice(
                true_vector.size,
                size=max_points,
                replace=False,
            )
            true_vector = true_vector[selected]
            pred_vector = pred_vector[selected]

        return true_vector, pred_vector


    def style_prediction_axis(ax):
        """Apply the article's shared predicted-vs-true axis styling."""
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, alpha=0.20, linewidth=0.55)
        ax.tick_params(labelsize=8.5)


    def combined_axes_bbox(axes):
        """Combined subplot bounding box in figure coordinates."""
        boxes = [ax.get_position() for ax in axes]
        return (
            min(box.x0 for box in boxes),
            max(box.x1 for box in boxes),
            min(box.y0 for box in boxes),
            max(box.y1 for box in boxes),
        )


    def save_article_figure(fig, basename):
        """Save one figure in all enabled journal/export formats."""
        output_paths = {}

        if SAVE_PDF:
            path = FIGURE_OUTPUT_DIR / f"{basename}.pdf"
            fig.savefig(path, bbox_inches="tight", pad_inches=0.035)
            output_paths["PDF"] = path

        if SAVE_PNG:
            path = FIGURE_OUTPUT_DIR / f"{basename}.png"
            fig.savefig(
                path,
                dpi=RASTER_DPI,
                bbox_inches="tight",
                pad_inches=0.035,
            )
            output_paths["PNG"] = path

        if SAVE_SVG:
            path = FIGURE_OUTPUT_DIR / f"{basename}.svg"
            fig.savefig(path, bbox_inches="tight", pad_inches=0.035)
            output_paths["SVG"] = path

        if SAVE_TIFF:
            path = FIGURE_OUTPUT_DIR / f"{basename}.tiff"
            fig.savefig(
                path,
                dpi=RASTER_DPI,
                bbox_inches="tight",
                pad_inches=0.035,
            )
            output_paths["TIFF"] = path

        print("\nSaved figure files:")
        for file_type, path in output_paths.items():
            print(f"{file_type}: {path}")

        return output_paths


    # ------------------------------------------------------------
    # Load final fixed hold-out predictions
    # ------------------------------------------------------------

    F4_HOLDOUT = load_npz_member_from_zip(
        F4_RESULTS_ZIP,
        F4_HOLDOUT_NPZ_MEMBER,
    )

    required_arrays = {
        "Y_true",
        "Y_pred",
        "mode_true",
        "session_id",
        "original_trial_index",
    }

    missing_arrays = required_arrays.difference(F4_HOLDOUT)
    if missing_arrays:
        raise KeyError(
            "Required arrays are missing from the fixed hold-out NPZ:\n"
            + "\n".join(sorted(missing_arrays))
        )

    Y_TRUE_RAW = np.asarray(F4_HOLDOUT["Y_true"], dtype=float)
    Y_PRED_RAW = np.asarray(F4_HOLDOUT["Y_pred"], dtype=float)

    if Y_TRUE_RAW.shape != Y_PRED_RAW.shape:
        raise ValueError(
            "Y_true and Y_pred do not have matching shapes:\n"
            f"Y_true: {Y_TRUE_RAW.shape}\n"
            f"Y_pred: {Y_PRED_RAW.shape}"
        )

    if Y_TRUE_RAW.ndim != 2 or Y_TRUE_RAW.shape[1] != 17:
        raise ValueError(
            "Expected fixed hold-out arrays with shape (n_samples, 17), "
            f"but received {Y_TRUE_RAW.shape}."
        )

    MODE_LABELS = (
        pd.Series(F4_HOLDOUT["mode_true"])
        .apply(normalize_mode_value)
        .to_numpy()
    )

    SESSION_IDS = np.asarray(F4_HOLDOUT["session_id"])
    ORIGINAL_TRIAL_INDICES = np.asarray(
        F4_HOLDOUT["original_trial_index"]
    )

    # Per-output standardization for visualization only.
    TRUE_MEAN = np.mean(Y_TRUE_RAW, axis=0, keepdims=True)
    TRUE_STD = np.std(Y_TRUE_RAW, axis=0, keepdims=True)
    TRUE_STD[TRUE_STD == 0] = 1.0

    Z_TRUE = (Y_TRUE_RAW - TRUE_MEAN) / TRUE_STD
    Z_PRED = (Y_PRED_RAW - TRUE_MEAN) / TRUE_STD

    # ------------------------------------------------------------
    # Fixed hold-out trial-count audit
    # ------------------------------------------------------------

    trial_audit_rows = []

    for mode_name in MODE_ORDER:
        mode_mask = MODE_LABELS == mode_name

        trial_pairs = set(
            zip(
                SESSION_IDS[mode_mask].tolist(),
                ORIGINAL_TRIAL_INDICES[mode_mask].tolist(),
            )
        )

        observed_count = len(trial_pairs)
        expected_count = EXPECTED_HOLDOUT_TRIAL_COUNTS[mode_name]

        trial_audit_rows.append(
            {
                "Mode": mode_name,
                "Observed trials": observed_count,
                "Expected trials": expected_count,
                "Pass": observed_count == expected_count,
            }
        )

    TRIAL_AUDIT = pd.DataFrame(trial_audit_rows)

    # ------------------------------------------------------------
    # Figure 5 R² audit
    # ------------------------------------------------------------

    r2_audit_rows = []

    for mode_name in MODE_ORDER:
        mode_mask = MODE_LABELS == mode_name

        for group_name in GROUP_ORDER:
            indices = GROUPS[group_name]

            computed_r2 = group_r2_raw_multioutput(
                Y_TRUE_RAW[mode_mask],
                Y_PRED_RAW[mode_mask],
                indices,
            )
            expected_r2 = EXPECTED_FIGURE5_R2[mode_name][group_name]
            absolute_difference = abs(computed_r2 - expected_r2)

            r2_audit_rows.append(
                {
                    "Mode": mode_name,
                    "Group": group_name,
                    "Computed R2": computed_r2,
                    "Expected R2": expected_r2,
                    "Absolute difference": absolute_difference,
                    "Pass": absolute_difference <= AUDIT_TOLERANCE,
                }
            )

    FIGURE5_R2_AUDIT = pd.DataFrame(r2_audit_rows)

    print("Fixed hold-out arrays loaded:")
    for key in sorted(F4_HOLDOUT):
        value = F4_HOLDOUT[key]
        print(f"  {key}: shape={getattr(value, 'shape', None)}")

    print("\nTrial-count audit:")
    print(TRIAL_AUDIT.to_string(index=False))

    print("\nFigure 5 raw-scale R² audit:")
    print(FIGURE5_R2_AUDIT.round(4).to_string(index=False))

    audit_failed = (
        not bool(TRIAL_AUDIT["Pass"].all())
        or not bool(FIGURE5_R2_AUDIT["Pass"].all())
    )

    if audit_failed:
        message = (
            "Fixed hold-out audit failed. Do not generate publication figures "
            "until the ZIP path, member, mode mapping, and result version are checked."
        )
        if RAISE_ON_AUDIT_FAILURE:
            raise RuntimeError(message)
        warnings.warn(message)
    else:
        print("\nAll fixed hold-out audits passed.")


    # ============================================================
    # Figure 5 — Task-mode-specific predicted-vs-true diagnostics
    # Residual panels intentionally removed.
    #
    # This entire article figure is generated in this single cell.
    # Data source:
    #   F4_RESULTS_TESTt.zip
    #   F4_RESULTS_TESTt/test/fixed_holdout_predictions.npz
    # ============================================================

    # Shared standardized limits across Active and Passive within each group.
    figure5_axis_limits = {}

    for group_index, group_name in enumerate(GROUP_ORDER):
        indices = GROUPS[group_name]
        combined_true = []
        combined_pred = []

        for mode_index, mode_name in enumerate(MODE_ORDER):
            mode_mask = MODE_LABELS == mode_name

            true_vector, pred_vector = make_group_plot_vectors(
                z_true_all=Z_TRUE,
                z_pred_all=Z_PRED,
                row_mask=mode_mask,
                indices=indices,
                max_points=MAX_POINTS_PER_GROUP,
                seed=RANDOM_SEED + 100 * group_index + mode_index,
            )

            combined_true.append(true_vector)
            combined_pred.append(pred_vector)

        combined_true = np.concatenate(combined_true)
        combined_pred = np.concatenate(combined_pred)

        figure5_axis_limits[group_name] = robust_symmetric_limits(
            combined_true,
            combined_pred,
            percentile=99.2,
            minimum_limit=2.5,
        )


    plt.rcParams.update(
        {
            "font.family": "Times New Roman",
            "font.size": 10,
            "axes.labelsize": 10,
            "axes.titlesize": 10.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "figure.dpi": 150,
            "savefig.dpi": RASTER_DPI,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    figure5 = plt.figure(figsize=(14.2, 8.8))

    figure5_grid = GridSpec(
        nrows=2,
        ncols=5,
        figure=figure5,
        width_ratios=[1, 1, 1, 1, 0.055],
        height_ratios=[1, 1],
        left=0.095,
        right=0.94,
        bottom=0.08,
        top=0.94,
        wspace=0.34,
        hspace=0.42,
    )

    figure5_row_axes = {
        0: [],
        1: [],
    }
    figure5_last_hexbin = {}

    for mode_name, row_index in [("Active", 0), ("Passive", 1)]:
        mode_mask = MODE_LABELS == mode_name

        for column_index, group_name in enumerate(GROUP_ORDER):
            indices = GROUPS[group_name]

            r2_value = group_r2_raw_multioutput(
                Y_TRUE_RAW[mode_mask],
                Y_PRED_RAW[mode_mask],
                indices,
            )

            true_vector, pred_vector = make_group_plot_vectors(
                z_true_all=Z_TRUE,
                z_pred_all=Z_PRED,
                row_mask=mode_mask,
                indices=indices,
                max_points=MAX_POINTS_PER_GROUP,
                seed=(
                    RANDOM_SEED
                    + 1000 * MODE_ORDER.index(mode_name)
                    + column_index
                ),
            )

            limit_low, limit_high = figure5_axis_limits[group_name]

            ax = figure5.add_subplot(
                figure5_grid[row_index, column_index]
            )
            figure5_row_axes[row_index].append(ax)

            hexbin = ax.hexbin(
                true_vector,
                pred_vector,
                gridsize=HEX_GRIDSIZE,
                extent=(
                    limit_low,
                    limit_high,
                    limit_low,
                    limit_high,
                ),
                cmap="Blues",
                mincnt=1,
                bins="log",
                linewidths=0,
                rasterized=True,
            )
            figure5_last_hexbin[mode_name] = hexbin

            ax.plot(
                [limit_low, limit_high],
                [limit_low, limit_high],
                linestyle="--",
                color="black",
                linewidth=0.85,
                alpha=0.9,
            )

            ax.set_xlim(limit_low, limit_high)
            ax.set_ylim(limit_low, limit_high)
            ax.set_aspect("equal", adjustable="box")

            ax.set_title(
                f"{group_name}\nraw-scale $R^2 = {r2_value:.3f}$",
                pad=5,
            )
            ax.set_xlabel(
                "True value, standardized",
                labelpad=4,
            )

            if column_index == 0:
                ax.set_ylabel(
                    "Predicted value,\nstandardized",
                    labelpad=5,
                )
            else:
                ax.set_ylabel("")

            style_prediction_axis(ax)

        colorbar_ax = figure5.add_subplot(
            figure5_grid[row_index, 4]
        )
        colorbar = figure5.colorbar(
            figure5_last_hexbin[mode_name],
            cax=colorbar_ax,
        )
        colorbar.set_label(
            "Point density\n(log scale)",
            rotation=270,
            labelpad=18,
        )
        colorbar.ax.tick_params(labelsize=7.5)


    # Panel and row labels aligned to actual subplot positions.
    figure5.canvas.draw()

    all_figure5_axes = (
        figure5_row_axes[0]
        + figure5_row_axes[1]
    )
    plot_left = min(
        ax.get_position().x0
        for ax in all_figure5_axes
    )
    row_label_x = max(0.018, plot_left - 0.050)

    _, _, _, active_top = combined_axes_bbox(
        figure5_row_axes[0]
    )
    _, _, _, passive_top = combined_axes_bbox(
        figure5_row_axes[1]
    )

    figure5.text(
        plot_left,
        active_top + 0.020,
        "(A)",
        ha="left",
        va="bottom",
        fontsize=12,
        fontweight="bold",
    )
    figure5.text(
        plot_left,
        passive_top + 0.020,
        "(B)",
        ha="left",
        va="bottom",
        fontsize=12,
        fontweight="bold",
    )

    for row_index in [0, 1]:
        _, _, row_bottom, row_top = combined_axes_bbox(
            figure5_row_axes[row_index]
        )
        row_center = 0.5 * (row_bottom + row_top)

        figure5.text(
            row_label_x,
            row_center,
            "Predicted vs. true",
            rotation=90,
            ha="center",
            va="center",
            fontsize=10.5,
            fontweight="bold",
        )


    FIGURE5_OUTPUTS = save_article_figure(
        figure5,
        "Figure_5_predict_vs_true_only_fixed_holdout",
    )

    plt.show()
    plt.close(figure5)
