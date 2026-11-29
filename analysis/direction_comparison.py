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


def plot(direction_dir, pls_source, out):
    # ============================================================
    # Direction-classification comparison between models
    #
    # DYNAMO direction:
    #   D025-PW100 results from result2
    #
    # Classical direction baselines:
    #   Mode-informed multinomial logistic regression
    #   Mode-specific multinomial logistic regression
    #
    # IMPORTANT:
    #   This cell does not load, calculate, or modify regression
    #   predictions or regression metrics.
    # ============================================================

    from pathlib import Path
    from collections import defaultdict, Counter
    from io import BytesIO

    import zipfile
    import math

    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt


    # ============================================================
    # Paths
    # ============================================================

    # New DYNAMO direction results:
    DYNAMO_DIRECTION_DIR = Path(direction_dir)

    # This may point either to:
    #   1) PLS_BASELINES_COMPLETE_RECOVERY_V1.zip
    #   2) the extracted PLS_BASELINES_COMPLETE_RECOVERY_V1 folder
    PLS_SOURCE = Path(pls_source)

    FIG_DIR = Path(out)

    FIG_DIR.mkdir(
        parents=True,
        exist_ok=True
    )


    # ============================================================
    # Analysis settings
    # ============================================================

    N_BOOTSTRAP = 10_000
    BOOTSTRAP_SEED = 20_260_807

    MODEL_ORDER = [
        "Mode-informed logistic",
        "Mode-specific logistic",
        "DYNAMO",
    ]

    SCOPE_ORDER = [
        "Overall",
        "Active",
        "Passive",
    ]


    # ============================================================
    # Plot style
    # ============================================================

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": [
                "Times New Roman",
                "DejaVu Serif",
            ],
            "font.size": 12,
            "axes.labelsize": 14,
            "axes.titlesize": 15,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "legend.fontsize": 10,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


    # ============================================================
    # Exact two-sided McNemar test
    # ============================================================

    def exact_mcnemar_pvalue(
        model_a_only_correct,
        model_b_only_correct,
    ):
        """
        Exact two-sided McNemar p-value using the binomial test.

        model_a_only_correct:
            Number of paired trials correct only for model A.

        model_b_only_correct:
            Number of paired trials correct only for model B.
        """

        a_only = int(model_a_only_correct)
        b_only = int(model_b_only_correct)

        discordant_total = a_only + b_only

        if discordant_total == 0:
            return 1.0

        smaller_count = min(
            a_only,
            b_only,
        )

        lower_tail_probability = sum(
            math.comb(
                discordant_total,
                k,
            )
            for k in range(
                smaller_count + 1
            )
        ) / (2 ** discordant_total)

        return float(
            min(
                1.0,
                2.0 * lower_tail_probability,
            )
        )


    # ============================================================
    # Read baseline trial predictions
    #
    # Supports:
    #   - extracted final_refit_and_test folder
    #   - final_refit_and_test.zip
    #   - outer PLS_BASELINES_COMPLETE_RECOVERY_V1.zip containing
    #     a nested final_refit_and_test.zip
    # ============================================================

    def read_baseline_trial_predictions(
        source,
        family,
    ):
        """
        family must be:
            mode_informed
            mode_specific
        """

        source = Path(source)

        if family not in {
            "mode_informed",
            "mode_specific",
        }:
            raise ValueError(
                "family must be 'mode_informed' "
                "or 'mode_specific'."
            )

        csv_suffix = (
            f"{family}/trial_direction_predictions.csv"
        )

        # --------------------------------------------------------
        # Source is an extracted directory
        # --------------------------------------------------------

        if source.is_dir():

            all_prediction_csvs = sorted(
                source.rglob(
                    "trial_direction_predictions.csv"
                )
            )

            direct_matches = [
                path
                for path in all_prediction_csvs
                if path.parent.name == family
            ]

            if direct_matches:
                return pd.read_csv(
                    direct_matches[0]
                )

            nested_final_zips = sorted(
                source.rglob(
                    "final_refit_and_test.zip"
                )
            )

            if not nested_final_zips:
                raise FileNotFoundError(
                    "Could not locate baseline trial predictions "
                    "or final_refit_and_test.zip under:\n"
                    f"{source}"
                )

            source = nested_final_zips[0]

        # --------------------------------------------------------
        # Source must now be a ZIP file
        # --------------------------------------------------------

        if not source.is_file():
            raise FileNotFoundError(
                "PLS baseline source does not exist:\n"
                f"{source}"
            )

        if source.suffix.lower() != ".zip":
            raise ValueError(
                "PLS_SOURCE must point to either an extracted "
                "directory or a ZIP file."
            )

        with zipfile.ZipFile(
            source,
            mode="r",
        ) as outer_zip:

            outer_names = outer_zip.namelist()

            # CSV exists directly inside this ZIP
            direct_candidates = [
                name
                for name in outer_names
                if name.endswith(csv_suffix)
            ]

            if direct_candidates:
                with outer_zip.open(
                    direct_candidates[0]
                ) as file_handle:
                    return pd.read_csv(
                        file_handle
                    )

            # Outer recovery archive contains a nested final ZIP
            nested_zip_candidates = [
                name
                for name in outer_names
                if name.endswith(
                    "final_refit_and_test.zip"
                )
            ]

            if not nested_zip_candidates:
                raise FileNotFoundError(
                    f"Could not locate {csv_suffix} or a nested "
                    "final_refit_and_test.zip inside:\n"
                    f"{source}"
                )

            nested_zip_bytes = outer_zip.read(
                nested_zip_candidates[0]
            )

        with zipfile.ZipFile(
            BytesIO(nested_zip_bytes),
            mode="r",
        ) as inner_zip:

            inner_candidates = [
                name
                for name in inner_zip.namelist()
                if name.endswith(csv_suffix)
            ]

            if not inner_candidates:
                raise FileNotFoundError(
                    f"Could not locate {csv_suffix} inside "
                    "the nested final_refit_and_test.zip."
                )

            with inner_zip.open(
                inner_candidates[0]
            ) as file_handle:
                return pd.read_csv(
                    file_handle
                )


    # ============================================================
    # Load and reconstruct DYNAMO trial-majority predictions
    # ============================================================

    def load_dynamo_direction_trials(
        result_dir,
    ):
        result_dir = Path(result_dir)

        npz_path = (
            result_dir
            / "test"
            / "fixed_holdout_predictions.npz"
        )

        stored_trial_csv_path = (
            result_dir
            / "test"
            / "trial_direction_predictions.csv"
        )

        if not npz_path.is_file():
            raise FileNotFoundError(
                "DYNAMO direction NPZ file was not found:\n"
                f"{npz_path}"
            )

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
            npz_path,
            allow_pickle=False,
        ) as npz_file:

            missing_keys = required_keys.difference(
                npz_file.files
            )

            if missing_keys:
                raise KeyError(
                    "Missing direction arrays in DYNAMO NPZ:\n"
                    f"{sorted(missing_keys)}"
                )

            arrays = {
                key: npz_file[key].copy()
                for key in required_keys
            }

        n_samples = len(
            arrays["direction_true"]
        )

        if n_samples != 10_800:
            raise ValueError(
                "Expected 10,800 time-resolved DYNAMO "
                f"predictions, but found {n_samples}."
            )

        expected_time_bins = np.arange(
            20,
            60,
            dtype=int,
        )

        observed_time_bins = np.sort(
            np.unique(
                arrays["time_bin"].astype(int)
            )
        )

        np.testing.assert_array_equal(
            observed_time_bins,
            expected_time_bins,
            err_msg=(
                "DYNAMO direction time bins are not "
                "exactly 20 through 59."
            ),
        )

        grouped_predictions = defaultdict(list)
        grouped_true_labels = defaultdict(list)
        grouped_logits = defaultdict(list)
        grouped_time_bins = defaultdict(list)

        for sample_index in range(
            n_samples
        ):

            trial_key = (
                int(
                    arrays["session_id"][
                        sample_index
                    ]
                ),
                int(
                    arrays[
                        "original_trial_index"
                    ][sample_index]
                ),
                int(
                    arrays["mode_true"][
                        sample_index
                    ]
                ),
            )

            grouped_predictions[
                trial_key
            ].append(
                int(
                    arrays["direction_pred"][
                        sample_index
                    ]
                )
            )

            grouped_true_labels[
                trial_key
            ].append(
                int(
                    arrays["direction_true"][
                        sample_index
                    ]
                )
            )

            grouped_logits[
                trial_key
            ].append(
                np.asarray(
                    arrays["direction_logits"][
                        sample_index
                    ],
                    dtype=np.float64,
                )
            )

            grouped_time_bins[
                trial_key
            ].append(
                int(
                    arrays["time_bin"][
                        sample_index
                    ]
                )
            )

        trial_rows = []

        for trial_key in sorted(
            grouped_predictions.keys()
        ):

            (
                session_id,
                original_trial_index,
                mode_value,
            ) = trial_key

            prediction_list = grouped_predictions[
                trial_key
            ]

            true_label_list = grouped_true_labels[
                trial_key
            ]

            logits_list = grouped_logits[
                trial_key
            ]

            time_bin_list = grouped_time_bins[
                trial_key
            ]

            if len(prediction_list) != 40:
                raise ValueError(
                    f"Trial {trial_key} contains "
                    f"{len(prediction_list)} direction "
                    "predictions instead of 40."
                )

            np.testing.assert_array_equal(
                np.sort(
                    np.asarray(
                        time_bin_list,
                        dtype=int,
                    )
                ),
                expected_time_bins,
                err_msg=(
                    "Incorrect time bins in DYNAMO "
                    f"trial {trial_key}."
                ),
            )

            if len(
                set(true_label_list)
            ) != 1:
                raise ValueError(
                    f"Mixed direction labels in trial "
                    f"{trial_key}."
                )

            true_label = int(
                true_label_list[0]
            )

            # ----------------------------------------------------
            # Majority voting
            # ----------------------------------------------------

            vote_counts = Counter(
                prediction_list
            )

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

                # Tie-break:
                # class with largest summed trial logits
                summed_logits = np.sum(
                    np.stack(
                        logits_list,
                        axis=0,
                    ),
                    axis=0,
                )

                tied_scores = np.asarray(
                    [
                        summed_logits[
                            class_id
                        ]
                        for class_id
                        in tied_classes
                    ],
                    dtype=np.float64,
                )

                predicted_label = int(
                    tied_classes[
                        int(
                            np.argmax(
                                tied_scores
                            )
                        )
                    ]
                )

            trial_rows.append(
                {
                    "session_id": session_id,
                    "original_trial_index":
                        original_trial_index,
                    "mode": mode_value,
                    "direction_true":
                        true_label,
                    "DYNAMO":
                        predicted_label,
                }
            )

        trial_df = pd.DataFrame(
            trial_rows
        )

        if len(trial_df) != 270:
            raise ValueError(
                "Expected 270 DYNAMO trial predictions, "
                f"but reconstructed {len(trial_df)}."
            )

        # --------------------------------------------------------
        # Audit against stored DYNAMO trial CSV
        # --------------------------------------------------------

        if stored_trial_csv_path.is_file():

            stored_trial_df = pd.read_csv(
                stored_trial_csv_path
            )

            if len(stored_trial_df) != 270:
                raise ValueError(
                    "Stored DYNAMO trial prediction CSV "
                    "does not contain 270 rows."
                )

            np.testing.assert_array_equal(
                trial_df[
                    "direction_true"
                ].to_numpy(dtype=int),
                stored_trial_df[
                    "direction_true"
                ].to_numpy(dtype=int),
                err_msg=(
                    "Reconstructed DYNAMO true labels "
                    "do not match the stored CSV."
                ),
            )

            np.testing.assert_array_equal(
                trial_df[
                    "DYNAMO"
                ].to_numpy(dtype=int),
                stored_trial_df[
                    "direction_pred"
                ].to_numpy(dtype=int),
                err_msg=(
                    "Reconstructed DYNAMO majority-vote "
                    "predictions do not match the stored CSV."
                ),
            )

        return trial_df


    # ============================================================
    # Prepare logistic baseline table
    # ============================================================

    def prepare_baseline_table(
        raw_dataframe,
        output_column,
    ):
        required_columns = {
            "group_key",
            "session_id",
            "mode",
            "direction_true",
            "direction_pred",
        }

        missing_columns = (
            required_columns.difference(
                raw_dataframe.columns
            )
        )

        if missing_columns:
            raise KeyError(
                "Missing columns in baseline trial "
                "prediction CSV:\n"
                f"{sorted(missing_columns)}"
            )

        parsed_keys = (
            raw_dataframe[
                "group_key"
            ]
            .astype(str)
            .str.extract(
                r"^S(?P<session>\d+)"
                r"_orig(?P<original_trial>\d+)"
                r"_M(?P<mode>\d+)$"
            )
        )

        if parsed_keys.isna().any().any():
            raise ValueError(
                "One or more baseline group_key values "
                "could not be parsed."
            )

        baseline_df = (
            raw_dataframe.copy()
        )

        baseline_df[
            "parsed_session"
        ] = parsed_keys[
            "session"
        ].astype(int)

        baseline_df[
            "original_trial_index"
        ] = parsed_keys[
            "original_trial"
        ].astype(int)

        baseline_df[
            "parsed_mode"
        ] = parsed_keys[
            "mode"
        ].astype(int)

        np.testing.assert_array_equal(
            baseline_df[
                "session_id"
            ].to_numpy(dtype=int),
            baseline_df[
                "parsed_session"
            ].to_numpy(dtype=int),
            err_msg=(
                "Parsed baseline session IDs do not "
                "match the stored session_id column."
            ),
        )

        np.testing.assert_array_equal(
            baseline_df[
                "mode"
            ].to_numpy(dtype=int),
            baseline_df[
                "parsed_mode"
            ].to_numpy(dtype=int),
            err_msg=(
                "Parsed baseline mode values do not "
                "match the stored mode column."
            ),
        )

        baseline_df = baseline_df[
            [
                "session_id",
                "original_trial_index",
                "mode",
                "direction_true",
                "direction_pred",
            ]
        ].copy()

        baseline_df = baseline_df.rename(
            columns={
                "direction_pred":
                    output_column
            }
        )

        return baseline_df


    # ============================================================
    # Load all three direction models
    # ============================================================

    dynamo_df = load_dynamo_direction_trials(
        DYNAMO_DIRECTION_DIR
    )

    mode_informed_raw = (
        read_baseline_trial_predictions(
            PLS_SOURCE,
            family="mode_informed",
        )
    )

    mode_specific_raw = (
        read_baseline_trial_predictions(
            PLS_SOURCE,
            family="mode_specific",
        )
    )

    mode_informed_df = prepare_baseline_table(
        mode_informed_raw,
        output_column=(
            "Mode-informed logistic"
        ),
    )

    mode_specific_df = prepare_baseline_table(
        mode_specific_raw,
        output_column=(
            "Mode-specific logistic"
        ),
    )


    # ============================================================
    # Pair predictions using exact holdout trial identity
    # ============================================================

    merge_keys = [
        "session_id",
        "original_trial_index",
        "mode",
        "direction_true",
    ]

    paired_df = dynamo_df.merge(
        mode_informed_df,
        on=merge_keys,
        how="inner",
        validate="one_to_one",
    )

    paired_df = paired_df.merge(
        mode_specific_df,
        on=merge_keys,
        how="inner",
        validate="one_to_one",
    )

    if len(paired_df) != 270:
        raise ValueError(
            "The three direction models could not be "
            "aligned to exactly 270 holdout trials. "
            f"Aligned rows: {len(paired_df)}."
        )

    if paired_df[
        [
            "session_id",
            "original_trial_index",
            "mode",
        ]
    ].duplicated().any():
        raise ValueError(
            "Duplicate holdout trial identities were "
            "detected after model alignment."
        )


    # ============================================================
    # Build correctness matrix
    # ============================================================

    true_labels = paired_df[
        "direction_true"
    ].to_numpy(dtype=int)

    mode_values = paired_df[
        "mode"
    ].to_numpy(dtype=int)

    correctness_matrix = np.column_stack(
        [
            paired_df[
                model_name
            ].to_numpy(dtype=int)
            == true_labels
            for model_name
            in MODEL_ORDER
        ]
    )

    scope_masks = {
        "Overall": np.ones(
            len(paired_df),
            dtype=bool,
        ),
        "Active": mode_values == 0,
        "Passive": mode_values == 1,
    }

    if int(
        scope_masks["Active"].sum()
    ) != 134:
        raise ValueError(
            "Expected 134 Active holdout trials."
        )

    if int(
        scope_masks["Passive"].sum()
    ) != 136:
        raise ValueError(
            "Expected 136 Passive holdout trials."
        )


    # ============================================================
    # Point estimates
    # ============================================================

    summary_rows = []

    for scope_name in SCOPE_ORDER:

        scope_mask = scope_masks[
            scope_name
        ]

        n_trials = int(
            scope_mask.sum()
        )

        for model_index, model_name in enumerate(
            MODEL_ORDER
        ):

            n_correct = int(
                correctness_matrix[
                    scope_mask,
                    model_index,
                ].sum()
            )

            summary_rows.append(
                {
                    "model": model_name,
                    "scope": scope_name,
                    "n_trials": n_trials,
                    "n_correct": n_correct,
                    "accuracy":
                        n_correct / n_trials,
                }
            )

    summary_df = pd.DataFrame(
        summary_rows
    )


    # ============================================================
    # Stratified trial-level bootstrap CIs
    #
    # Overall:
    #   resample Active and Passive independently, then combine.
    #
    # Active / Passive:
    #   resample only within the corresponding mode.
    #
    # The same resampled trials are used for all three models.
    # ============================================================

    random_generator = (
        np.random.default_rng(
            BOOTSTRAP_SEED
        )
    )

    active_indices = np.flatnonzero(
        scope_masks["Active"]
    )

    passive_indices = np.flatnonzero(
        scope_masks["Passive"]
    )

    bootstrap_accuracy = {
        scope_name: np.empty(
            (
                N_BOOTSTRAP,
                len(MODEL_ORDER),
            ),
            dtype=np.float64,
        )
        for scope_name in SCOPE_ORDER
    }

    for bootstrap_index in range(
        N_BOOTSTRAP
    ):

        sampled_active_indices = (
            random_generator.choice(
                active_indices,
                size=len(active_indices),
                replace=True,
            )
        )

        sampled_passive_indices = (
            random_generator.choice(
                passive_indices,
                size=len(passive_indices),
                replace=True,
            )
        )

        sampled_overall_indices = (
            np.concatenate(
                [
                    sampled_active_indices,
                    sampled_passive_indices,
                ]
            )
        )

        bootstrap_accuracy[
            "Active"
        ][bootstrap_index, :] = (
            correctness_matrix[
                sampled_active_indices,
                :
            ].mean(axis=0)
        )

        bootstrap_accuracy[
            "Passive"
        ][bootstrap_index, :] = (
            correctness_matrix[
                sampled_passive_indices,
                :
            ].mean(axis=0)
        )

        bootstrap_accuracy[
            "Overall"
        ][bootstrap_index, :] = (
            correctness_matrix[
                sampled_overall_indices,
                :
            ].mean(axis=0)
        )


    # Add percentile confidence intervals
    for scope_name in SCOPE_ORDER:

        ci_low, ci_high = np.quantile(
            bootstrap_accuracy[
                scope_name
            ],
            q=[
                0.025,
                0.975,
            ],
            axis=0,
        )

        for model_index, model_name in enumerate(
            MODEL_ORDER
        ):

            row_mask = (
                (
                    summary_df["model"]
                    == model_name
                )
                &
                (
                    summary_df["scope"]
                    == scope_name
                )
            )

            summary_df.loc[
                row_mask,
                "ci95_low",
            ] = ci_low[
                model_index
            ]

            summary_df.loc[
                row_mask,
                "ci95_high",
            ] = ci_high[
                model_index
            ]


    # ============================================================
    # Exact paired McNemar comparisons
    # ============================================================

    mcnemar_rows = []

    dynamo_model_index = (
        MODEL_ORDER.index(
            "DYNAMO"
        )
    )

    for baseline_name in [
        "Mode-informed logistic",
        "Mode-specific logistic",
    ]:

        baseline_model_index = (
            MODEL_ORDER.index(
                baseline_name
            )
        )

        for scope_name in SCOPE_ORDER:

            scope_mask = scope_masks[
                scope_name
            ]

            dynamo_correct = (
                correctness_matrix[
                    scope_mask,
                    dynamo_model_index,
                ]
            )

            baseline_correct = (
                correctness_matrix[
                    scope_mask,
                    baseline_model_index,
                ]
            )

            dynamo_only_correct = int(
                np.sum(
                    dynamo_correct
                    &
                    ~baseline_correct
                )
            )

            baseline_only_correct = int(
                np.sum(
                    ~dynamo_correct
                    &
                    baseline_correct
                )
            )

            exact_p_value = (
                exact_mcnemar_pvalue(
                    dynamo_only_correct,
                    baseline_only_correct,
                )
            )

            mcnemar_rows.append(
                {
                    "comparator":
                        baseline_name,
                    "scope":
                        scope_name,
                    "dynamo_only_correct":
                        dynamo_only_correct,
                    "baseline_only_correct":
                        baseline_only_correct,
                    "discordant_total":
                        (
                            dynamo_only_correct
                            +
                            baseline_only_correct
                        ),
                    "p_exact":
                        exact_p_value,
                }
            )

    mcnemar_df = pd.DataFrame(
        mcnemar_rows
    )


    # ============================================================
    # Locked expected point-estimate audit
    # ============================================================

    expected_results = {
        (
            "Mode-informed logistic",
            "Overall",
        ): (238, 270),

        (
            "Mode-informed logistic",
            "Active",
        ): (125, 134),

        (
            "Mode-informed logistic",
            "Passive",
        ): (113, 136),

        (
            "Mode-specific logistic",
            "Overall",
        ): (258, 270),

        (
            "Mode-specific logistic",
            "Active",
        ): (131, 134),

        (
            "Mode-specific logistic",
            "Passive",
        ): (127, 136),

        (
            "DYNAMO",
            "Overall",
        ): (259, 270),

        (
            "DYNAMO",
            "Active",
        ): (132, 134),

        (
            "DYNAMO",
            "Passive",
        ): (127, 136),
    }

    for (
        model_name,
        scope_name,
    ), (
        expected_correct,
        expected_total,
    ) in expected_results.items():

        result_row = summary_df[
            (
                summary_df["model"]
                == model_name
            )
            &
            (
                summary_df["scope"]
                == scope_name
            )
        ]

        if len(result_row) != 1:
            raise AssertionError(
                "Expected exactly one summary row for "
                f"{model_name}, {scope_name}."
            )

        result_row = result_row.iloc[0]

        observed_correct = int(
            result_row["n_correct"]
        )

        observed_total = int(
            result_row["n_trials"]
        )

        if (
            observed_correct
            != expected_correct
            or
            observed_total
            != expected_total
        ):
            raise AssertionError(
                f"Unexpected result for {model_name}, "
                f"{scope_name}: "
                f"{observed_correct}/{observed_total}; "
                f"expected "
                f"{expected_correct}/{expected_total}."
            )


    # ============================================================
    # Save numerical tables
    # ============================================================

    summary_csv_path = (
        FIG_DIR
        / "direction_model_comparison_accuracy_summary.csv"
    )

    mcnemar_csv_path = (
        FIG_DIR
        / "direction_model_comparison_exact_mcnemar.csv"
    )

    summary_df.to_csv(
        summary_csv_path,
        index=False,
    )

    mcnemar_df.to_csv(
        mcnemar_csv_path,
        index=False,
    )


    # ============================================================
    # Create comparison figure
    # ============================================================

    fig, axes = plt.subplots(
        nrows=1,
        ncols=2,
        figsize=(14.2, 5.8),
        gridspec_kw={
            "width_ratios": [
                1.12,
                1.00,
            ]
        },
    )

    # ============================================================
    # Panel A: accuracy with bootstrap confidence intervals
    # ============================================================

    ax_accuracy = axes[0]

    model_positions = np.arange(
        len(MODEL_ORDER)
    )

    scope_offsets = {
        "Overall": -0.17,
        "Active": 0.00,
        "Passive": 0.17,
    }

    scope_markers = {
        "Overall": "o",
        "Active": "s",
        "Passive": "^",
    }

    scope_colors = {
        "Overall": "#222222",
        "Active": "#2F6B9A",
        "Passive": "#C44E52",
    }

    for scope_name in SCOPE_ORDER:

        scope_summary = (
            summary_df[
                summary_df["scope"]
                == scope_name
            ]
            .set_index("model")
            .loc[MODEL_ORDER]
            .reset_index()
        )

        point_values = scope_summary[
            "accuracy"
        ].to_numpy(dtype=float)

        ci_low = scope_summary[
            "ci95_low"
        ].to_numpy(dtype=float)

        ci_high = scope_summary[
            "ci95_high"
        ].to_numpy(dtype=float)

        x_positions = (
            model_positions
            +
            scope_offsets[
                scope_name
            ]
        )

        lower_errors = (
            point_values
            -
            ci_low
        )

        upper_errors = (
            ci_high
            -
            point_values
        )

        ax_accuracy.errorbar(
            x_positions,
            point_values,
            yerr=np.vstack(
                [
                    lower_errors,
                    upper_errors,
                ]
            ),
            fmt=scope_markers[
                scope_name
            ],
            markersize=7.5,
            markerfacecolor=scope_colors[
                scope_name
            ],
            markeredgecolor=scope_colors[
                scope_name
            ],
            ecolor="black",
            elinewidth=1.1,
            capsize=4,
            capthick=1.1,
            label=scope_name,
            zorder=5,
        )

        for x_position, point_value in zip(
            x_positions,
            point_values,
        ):
            ax_accuracy.text(
                x_position,
                point_value + 0.008,
                f"{100 * point_value:.2f}%",
                ha="center",
                va="bottom",
                fontsize=9.5,
            )

    ax_accuracy.set_xticks(
        model_positions
    )

    ax_accuracy.set_xticklabels(
        [
            "Mode-informed\nlogistic",
            "Mode-specific\nlogistic",
            "DYNAMO",
        ]
    )

    ax_accuracy.set_ylabel(
        "Trial-majority direction accuracy"
    )

    ax_accuracy.set_ylim(
        0.78,
        1.02,
    )

    ax_accuracy.set_yticks(
        np.arange(
            0.80,
            1.01,
            0.05,
        )
    )

    ax_accuracy.grid(
        axis="y",
        linestyle="--",
        linewidth=0.65,
        alpha=0.45,
    )

    ax_accuracy.legend(
        frameon=False,
        ncol=3,
        loc="lower center",
        bbox_to_anchor=(
            0.5,
            -0.27,
        ),
    )

    ax_accuracy.set_title(
        "(A)",
        loc="left",
        fontweight="bold",
    )

    ax_accuracy.spines[
        "top"
    ].set_visible(False)

    ax_accuracy.spines[
        "right"
    ].set_visible(False)


    # ============================================================
    # Panel B: paired disagreement counts
    #
    # Positive side:
    #   trials correct only for DYNAMO
    #
    # Negative side:
    #   trials correct only for the corresponding baseline
    # ============================================================

    ax_paired = axes[1]

    comparison_order = [
        (
            "Mode-informed logistic",
            "Overall",
        ),
        (
            "Mode-informed logistic",
            "Active",
        ),
        (
            "Mode-informed logistic",
            "Passive",
        ),
        (
            "Mode-specific logistic",
            "Overall",
        ),
        (
            "Mode-specific logistic",
            "Active",
        ),
        (
            "Mode-specific logistic",
            "Passive",
        ),
    ]

    y_positions = np.array(
        [
            5.5,
            4.5,
            3.5,
            2.0,
            1.0,
            0.0,
        ]
    )

    y_labels = [
        "Mode-informed — Overall",
        "Mode-informed — Active",
        "Mode-informed — Passive",
        "Mode-specific — Overall",
        "Mode-specific — Active",
        "Mode-specific — Passive",
    ]

    for row_number, (
        y_position,
        comparison_key,
    ) in enumerate(
        zip(
            y_positions,
            comparison_order,
        )
    ):

        (
            baseline_name,
            scope_name,
        ) = comparison_key

        comparison_row = mcnemar_df[
            (
                mcnemar_df[
                    "comparator"
                ]
                == baseline_name
            )
            &
            (
                mcnemar_df[
                    "scope"
                ]
                == scope_name
            )
        ].iloc[0]

        dynamo_only = int(
            comparison_row[
                "dynamo_only_correct"
            ]
        )

        baseline_only = int(
            comparison_row[
                "baseline_only_correct"
            ]
        )

        exact_p = float(
            comparison_row[
                "p_exact"
            ]
        )

        ax_paired.barh(
            y_position,
            dynamo_only,
            height=0.52,
            color="#2F6B9A",
            label=(
                "DYNAMO only correct"
                if row_number == 0
                else None
            ),
        )

        ax_paired.barh(
            y_position,
            -baseline_only,
            height=0.52,
            color="#8A8A8A",
            label=(
                "Baseline only correct"
                if row_number == 0
                else None
            ),
        )

        ax_paired.text(
            dynamo_only + 0.55,
            y_position,
            str(dynamo_only),
            va="center",
            ha="left",
            fontsize=10,
        )

        ax_paired.text(
            -baseline_only - 0.55,
            y_position,
            str(baseline_only),
            va="center",
            ha="right",
            fontsize=10,
        )

        if exact_p < 0.001:
            p_text = "p < 0.001"
        else:
            p_text = (
                f"p = {exact_p:.3f}"
            )

        ax_paired.text(
            37.5,
            y_position,
            p_text,
            va="center",
            ha="right",
            fontsize=9.5,
        )

    ax_paired.axvline(
        0,
        color="black",
        linewidth=0.9,
    )

    ax_paired.set_yticks(
        y_positions
    )

    ax_paired.set_yticklabels(
        y_labels
    )

    ax_paired.set_xlim(
        -10,
        39,
    )

    ax_paired.set_xlabel(
        "Discordant trials in paired comparison"
    )

    ax_paired.grid(
        axis="x",
        linestyle="--",
        linewidth=0.65,
        alpha=0.40,
    )

    ax_paired.legend(
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(
            0.5,
            -0.27,
        ),
        ncol=2,
    )

    ax_paired.set_title(
        "(B)",
        loc="left",
        fontweight="bold",
    )

    ax_paired.spines[
        "top"
    ].set_visible(False)

    ax_paired.spines[
        "right"
    ].set_visible(False)


    # ============================================================
    # Layout and saving
    # ============================================================

    fig.tight_layout(
        w_pad=2.2
    )

    png_path = (
        FIG_DIR
        / "dynamo_direction_model_comparison_fixed_holdout.png"
    )

    pdf_path = (
        FIG_DIR
        / "dynamo_direction_model_comparison_fixed_holdout.pdf"
    )

    svg_path = (
        FIG_DIR
        / "dynamo_direction_model_comparison_fixed_holdout.svg"
    )

    fig.savefig(
        png_path,
        dpi=600,
        bbox_inches="tight",
    )

    fig.savefig(
        pdf_path,
        bbox_inches="tight",
    )

    fig.savefig(
        svg_path,
        bbox_inches="tight",
    )

    plt.show()


    # ============================================================
    # Final audit
    # ============================================================

    print(
        "\n"
        + "=" * 86
    )

    print(
        "FIXED-HOLDOUT DIRECTION MODEL COMPARISON"
    )

    print(
        "=" * 86
    )

    display_summary = (
        summary_df.copy()
    )

    display_summary[
        "accuracy_percent"
    ] = (
        100
        *
        display_summary[
            "accuracy"
        ]
    )

    display_summary[
        "ci95_low_percent"
    ] = (
        100
        *
        display_summary[
            "ci95_low"
        ]
    )

    display_summary[
        "ci95_high_percent"
    ] = (
        100
        *
        display_summary[
            "ci95_high"
        ]
    )

    print(
        "\nAccuracy summary:\n"
    )

    print(
        display_summary[
            [
                "model",
                "scope",
                "n_correct",
                "n_trials",
                "accuracy_percent",
                "ci95_low_percent",
                "ci95_high_percent",
            ]
        ].to_string(
            index=False,
            float_format=lambda value: (
                f"{value:.3f}"
            ),
        )
    )

    print(
        "\nExact paired McNemar comparisons:\n"
    )

    print(
        mcnemar_df.to_string(
            index=False,
            float_format=lambda value: (
                f"{value:.6f}"
            ),
        )
    )

    print(
        "\nRegression data from result2: "
        "not loaded and not used."
    )

    print(
        "\nDYNAMO direction source:\n"
        f"{DYNAMO_DIRECTION_DIR}"
    )

    print(
        "\nPLS direction baseline source:\n"
        f"{PLS_SOURCE}"
    )

    print(
        f"\nSaved PNG:\n{png_path}"
    )

    print(
        f"\nSaved PDF:\n{pdf_path}"
    )

    print(
        f"\nSaved SVG:\n{svg_path}"
    )

    print(
        f"\nSaved accuracy CSV:\n"
        f"{summary_csv_path}"
    )

    print(
        f"\nSaved McNemar CSV:\n"
        f"{mcnemar_csv_path}"
    )
