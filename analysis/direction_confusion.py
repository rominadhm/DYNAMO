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


def plot(direction_dir, out):
    # ============================================================
    # DYNAMO direction confusion matrices
    #
    # Regression results:
    #     Keep the ORIGINAL F4 regression results separately.
    #
    # Direction results:
    #     Read ONLY from the new D025-PW100 result directory.
    #
    # New direction performance:
    #     Overall = 259 / 270 = 0.959259
    #     Active  = 132 / 134 = 0.985075
    #     Passive = 127 / 136 = 0.933824
    # ============================================================

    from pathlib import Path
    from collections import defaultdict, Counter

    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from sklearn.metrics import confusion_matrix


    # ============================================================
    # Paths
    # ============================================================

    # New D025-PW100 results:
    # direction_dropout = 0.25
    # passive_direction_weight = 1.00
    DIRECTION_RESULT_DIR = Path(direction_dir)

    NPZ_PATH = (
        DIRECTION_RESULT_DIR
        / "test"
        / "fixed_holdout_predictions.npz"
    )

    TRIAL_PREDICTIONS_PATH = (
        DIRECTION_RESULT_DIR
        / "test"
        / "trial_direction_predictions.csv"
    )

    FIG_DIR = Path(out)

    FIG_DIR.mkdir(
        parents=True,
        exist_ok=True
    )


    # ============================================================
    # Validate paths
    # ============================================================

    if not DIRECTION_RESULT_DIR.is_dir():
        raise FileNotFoundError(
            "New direction result directory was not found:\n"
            f"{DIRECTION_RESULT_DIR}"
        )

    if not NPZ_PATH.is_file():
        raise FileNotFoundError(
            "Fixed-holdout prediction file was not found:\n"
            f"{NPZ_PATH}"
        )

    if not TRIAL_PREDICTIONS_PATH.is_file():
        raise FileNotFoundError(
            "Stored trial-level direction prediction file "
            "was not found:\n"
            f"{TRIAL_PREDICTIONS_PATH}"
        )


    # ============================================================
    # Load ONLY direction-related fixed-holdout arrays
    #
    # Regression arrays such as Y_true and Y_pred are deliberately
    # not loaded or used in this figure.
    # ============================================================

    required_keys = {
        "direction_true",
        "direction_pred",
        "direction_logits",
        "mode_true",
        "session_id",
        "original_trial_index",
        "time_bin",
    }

    with np.load(
        NPZ_PATH,
        allow_pickle=False
    ) as npz_file:

        missing_keys = required_keys.difference(
            npz_file.files
        )

        if missing_keys:
            raise KeyError(
                "Required direction arrays are missing from "
                "fixed_holdout_predictions.npz:\n"
                f"{sorted(missing_keys)}"
            )

        predictions = {
            key: npz_file[key].copy()
            for key in required_keys
        }


    # ============================================================
    # Basic validation
    # ============================================================

    n_samples = len(
        predictions["direction_true"]
    )

    if n_samples != 10800:
        raise ValueError(
            "Expected 10,800 time-resolved holdout direction "
            f"predictions, but found {n_samples}."
        )

    for key in required_keys:
        if len(predictions[key]) != n_samples:
            raise ValueError(
                f"Array '{key}' has "
                f"{len(predictions[key])} rows; "
                f"expected {n_samples}."
            )

    observed_time_bins = np.sort(
        np.unique(
            predictions["time_bin"].astype(int)
        )
    )

    expected_time_bins = np.arange(
        20,
        60,
        dtype=int
    )

    np.testing.assert_array_equal(
        observed_time_bins,
        expected_time_bins,
        err_msg=(
            "The direction prediction time bins are not "
            "exactly 20 through 59."
        )
    )


    # ============================================================
    # Reconstruct exact trial-majority direction predictions
    # ============================================================

    group_predictions = defaultdict(list)
    group_true_labels = defaultdict(list)
    group_logits = defaultdict(list)
    group_time_bins = defaultdict(list)

    for i in range(n_samples):

        trial_key = (
            int(predictions["session_id"][i]),
            int(
                predictions[
                    "original_trial_index"
                ][i]
            ),
            int(predictions["mode_true"][i]),
        )

        group_predictions[trial_key].append(
            int(predictions["direction_pred"][i])
        )

        group_true_labels[trial_key].append(
            int(predictions["direction_true"][i])
        )

        group_logits[trial_key].append(
            np.asarray(
                predictions["direction_logits"][i],
                dtype=np.float64
            )
        )

        group_time_bins[trial_key].append(
            int(predictions["time_bin"][i])
        )


    trial_rows = []
    tied_vote_groups = 0

    for trial_key in sorted(
        group_predictions.keys()
    ):

        (
            session_id,
            original_trial_index,
            mode_value,
        ) = trial_key

        pred_list = group_predictions[trial_key]
        true_list = group_true_labels[trial_key]
        logits_list = group_logits[trial_key]
        time_bin_list = group_time_bins[trial_key]

        if len(pred_list) != 40:
            raise ValueError(
                f"Trial group {trial_key} contains "
                f"{len(pred_list)} predictions; "
                "expected exactly 40."
            )

        np.testing.assert_array_equal(
            np.sort(
                np.asarray(
                    time_bin_list,
                    dtype=int
                )
            ),
            expected_time_bins,
            err_msg=(
                "Incorrect direction prediction time bins "
                f"in trial group {trial_key}."
            )
        )

        if len(set(true_list)) != 1:
            raise ValueError(
                f"Trial group {trial_key} contains mixed "
                "true direction labels:\n"
                f"{sorted(set(true_list))}"
            )

        true_label = int(true_list[0])

        # --------------------------------------------------------
        # Majority vote over the 40 prediction times
        # --------------------------------------------------------

        vote_counts = Counter(pred_list)
        maximum_votes = max(
            vote_counts.values()
        )

        tied_classes = sorted(
            class_id
            for class_id, count
            in vote_counts.items()
            if count == maximum_votes
        )

        if len(tied_classes) == 1:
            predicted_label = int(
                tied_classes[0]
            )

        else:
            tied_vote_groups += 1

            # Tie-break rule:
            # choose the tied class with the largest summed logits
            summed_logits = np.sum(
                np.stack(
                    logits_list,
                    axis=0
                ),
                axis=0
            )

            tied_scores = np.asarray(
                [
                    summed_logits[class_id]
                    for class_id in tied_classes
                ],
                dtype=np.float64
            )

            predicted_label = int(
                tied_classes[
                    int(np.argmax(tied_scores))
                ]
            )

        trial_rows.append(
            {
                "session_id": session_id,
                "original_trial_index":
                    original_trial_index,
                "mode_value": mode_value,
                "mode": (
                    "Active"
                    if mode_value == 0
                    else "Passive"
                ),
                "direction_true": true_label,
                "direction_pred_mv":
                    predicted_label,
            }
        )


    trial_df = pd.DataFrame(
        trial_rows
    )

    if len(trial_df) != 270:
        raise ValueError(
            "Expected 270 fixed-holdout trial entries, "
            f"but reconstructed {len(trial_df)}."
        )

    if trial_df[
        [
            "session_id",
            "original_trial_index",
            "mode_value",
        ]
    ].duplicated().any():
        raise ValueError(
            "Duplicated trial identifiers were detected."
        )


    # ============================================================
    # Audit against stored new trial-majority CSV
    # ============================================================

    stored_trial_df = pd.read_csv(
        TRIAL_PREDICTIONS_PATH
    )

    required_csv_columns = {
        "direction_true",
        "direction_pred",
    }

    missing_csv_columns = (
        required_csv_columns.difference(
            stored_trial_df.columns
        )
    )

    if missing_csv_columns:
        raise KeyError(
            "Required columns are missing from "
            "trial_direction_predictions.csv:\n"
            f"{sorted(missing_csv_columns)}"
        )

    if len(stored_trial_df) != 270:
        raise ValueError(
            "Expected 270 rows in "
            "trial_direction_predictions.csv, "
            f"but found {len(stored_trial_df)}."
        )

    np.testing.assert_array_equal(
        trial_df[
            "direction_true"
        ].to_numpy(dtype=int),
        stored_trial_df[
            "direction_true"
        ].to_numpy(dtype=int),
        err_msg=(
            "Reconstructed true direction labels do not "
            "match the new stored CSV."
        )
    )

    np.testing.assert_array_equal(
        trial_df[
            "direction_pred_mv"
        ].to_numpy(dtype=int),
        stored_trial_df[
            "direction_pred"
        ].to_numpy(dtype=int),
        err_msg=(
            "Reconstructed majority-vote direction "
            "predictions do not match the new stored CSV."
        )
    )


    # ============================================================
    # Locked expected NEW direction confusion matrices
    #
    # Source:
    # D025-PW100 direction results
    #
    # Active:
    #     132 / 134 correct
    #
    # Passive:
    #     127 / 136 correct
    # ============================================================

    expected_confusion_matrices = {

        "Active": np.array(
            [
                [35, 0, 1, 0],
                [0, 31, 1, 0],
                [0, 0, 33, 0],
                [0, 0, 0, 33],
            ],
            dtype=int
        ),

        "Passive": np.array(
            [
                [34, 2, 0, 0],
                [1, 33, 0, 1],
                [0, 0, 32, 1],
                [0, 2, 2, 28],
            ],
            dtype=int
        ),
    }

    class_ids = [0, 1, 2, 3]

    tick_labels = [
        r"0°",
        r"90°",
        r"180°",
        r"270°",
    ]


    # ============================================================
    # Helper to compute and audit confusion matrices
    # ============================================================

    def get_confusion_data(
        dataframe,
        mode_name,
    ):
        y_true = dataframe[
            "direction_true"
        ].to_numpy(dtype=int)

        y_pred = dataframe[
            "direction_pred_mv"
        ].to_numpy(dtype=int)

        cm = confusion_matrix(
            y_true,
            y_pred,
            labels=class_ids
        )

        np.testing.assert_array_equal(
            cm,
            expected_confusion_matrices[
                mode_name
            ],
            err_msg=(
                f"{mode_name} confusion matrix does not "
                "match the locked D025-PW100 direction "
                "result."
            )
        )

        row_sums = cm.sum(
            axis=1,
            keepdims=True
        )

        cm_norm = np.divide(
            cm.astype(float),
            row_sums,
            out=np.zeros_like(
                cm,
                dtype=float
            ),
            where=row_sums != 0
        )

        return cm, cm_norm


    # ============================================================
    # Build Active / Passive direction data
    # ============================================================

    active_df = trial_df[
        trial_df["mode"] == "Active"
    ].copy()

    passive_df = trial_df[
        trial_df["mode"] == "Passive"
    ].copy()

    if len(active_df) != 134:
        raise ValueError(
            "Expected 134 Active holdout trials, "
            f"but found {len(active_df)}."
        )

    if len(passive_df) != 136:
        raise ValueError(
            "Expected 136 Passive holdout trials, "
            f"but found {len(passive_df)}."
        )

    cm_active, cmn_active = (
        get_confusion_data(
            active_df,
            "Active"
        )
    )

    cm_passive, cmn_passive = (
        get_confusion_data(
            passive_df,
            "Passive"
        )
    )


    # ============================================================
    # Combined side-by-side figure
    #
    # Original dimensions, colors, fonts, line widths, and layout
    # are preserved.
    # ============================================================

    fig, axes = plt.subplots(
        nrows=1,
        ncols=2,
        figsize=(12.4, 5.6)
    )

    panel_data = [
        (
            "Active",
            cm_active,
            cmn_active,
            "(A)"
        ),
        (
            "Passive",
            cm_passive,
            cmn_passive,
            "(B)"
        ),
    ]

    for ax, (
        mode_name,
        cm,
        cm_norm,
        panel_title,
    ) in zip(
        axes,
        panel_data
    ):

        im = ax.imshow(
            cm_norm,
            cmap="Blues_r",
            vmin=0,
            vmax=1
        )

        ax.set_xticks(
            np.arange(
                len(tick_labels)
            )
        )

        ax.set_yticks(
            np.arange(
                len(tick_labels)
            )
        )

        ax.set_xticklabels(
            tick_labels,
            fontsize=13
        )

        ax.set_yticklabels(
            tick_labels,
            fontsize=13
        )

        ax.set_xlabel(
            "Predicted direction",
            fontsize=16
        )

        ax.set_ylabel(
            "True direction",
            fontsize=16
        )

        # Panel label
        ax.set_title(
            panel_title,
            fontsize=15,
            pad=10,
            loc="left"
        )

        # Grid lines between cells
        ax.set_xticks(
            np.arange(
                -0.5,
                len(tick_labels),
                1
            ),
            minor=True
        )

        ax.set_yticks(
            np.arange(
                -0.5,
                len(tick_labels),
                1
            ),
            minor=True
        )

        ax.grid(
            which="minor",
            color="#8fa6bf",
            linestyle="--",
            linewidth=0.6,
            alpha=0.7
        )

        ax.tick_params(
            which="minor",
            bottom=False,
            left=False
        )

        # Annotate non-zero cells
        for row_index in range(
            cm_norm.shape[0]
        ):
            for column_index in range(
                cm_norm.shape[1]
            ):

                value = cm_norm[
                    row_index,
                    column_index
                ]

                if value > 0:

                    text = (
                        f"{value * 100:.2f}%"
                    )

                    text_color = (
                        "#3b3b3b"
                        if value >= 0.6
                        else "white"
                    )

                    ax.text(
                        column_index,
                        row_index,
                        text,
                        ha="center",
                        va="center",
                        fontsize=14,
                        color=text_color
                    )

        # Frame styling
        for spine in ax.spines.values():
            spine.set_linewidth(1.0)
            spine.set_color("#7aa6d1")

        # Separate colorbar for each panel
        cbar = fig.colorbar(
            im,
            ax=ax,
            fraction=0.046,
            pad=0.03
        )

        cbar.set_ticks(
            np.linspace(
                0,
                1,
                11
            )
        )

        cbar.ax.tick_params(
            labelsize=12
        )


    plt.tight_layout()


    # ============================================================
    # Save figure
    # ============================================================

    combined_png_path = (
        FIG_DIR
        / "dynamo_direction_confusion_active_passive_D025_PW100.png"
    )

    combined_pdf_path = (
        FIG_DIR
        / "dynamo_direction_confusion_active_passive_D025_PW100.pdf"
    )

    fig.savefig(
        combined_png_path,
        dpi=600,
        bbox_inches="tight"
    )

    fig.savefig(
        combined_pdf_path,
        bbox_inches="tight"
    )

    plt.show()


    # ============================================================
    # Final direction-only audit
    # ============================================================

    overall_correct = int(
        (
            trial_df["direction_true"]
            ==
            trial_df["direction_pred_mv"]
        ).sum()
    )

    active_correct = int(
        (
            active_df["direction_true"]
            ==
            active_df["direction_pred_mv"]
        ).sum()
    )

    passive_correct = int(
        (
            passive_df["direction_true"]
            ==
            passive_df["direction_pred_mv"]
        ).sum()
    )


    # Locked result checks
    if overall_correct != 259:
        raise AssertionError(
            "Expected 259 correct direction predictions "
            f"overall, but found {overall_correct}."
        )

    if active_correct != 132:
        raise AssertionError(
            "Expected 132 correct Active direction "
            f"predictions, but found {active_correct}."
        )

    if passive_correct != 127:
        raise AssertionError(
            "Expected 127 correct Passive direction "
            f"predictions, but found {passive_correct}."
        )


    print("\n" + "=" * 72)
    print("D025-PW100 FIXED-HOLDOUT DIRECTION AUDIT")
    print("=" * 72)

    print(
        f"Overall: {overall_correct}/270"
        f" = {overall_correct / 270:.6f}"
    )

    print(
        f"Active:  {active_correct}/134"
        f" = {active_correct / 134:.6f}"
    )

    print(
        f"Passive: {passive_correct}/136"
        f" = {passive_correct / 136:.6f}"
    )

    print(
        f"Tied majority-vote trial groups: "
        f"{tied_vote_groups}"
    )

    print("\nActive count confusion matrix:")
    print(cm_active)

    print("\nPassive count confusion matrix:")
    print(cm_passive)

    print(
        "\nRegression source: "
        "original F4 results — not read or modified here."
    )

    print(
        "Direction source: "
        f"{DIRECTION_RESULT_DIR}"
    )

    print(
        f"\nSaved PNG:\n{combined_png_path}"
    )

    print(
        f"\nSaved PDF:\n{combined_pdf_path}"
    )
