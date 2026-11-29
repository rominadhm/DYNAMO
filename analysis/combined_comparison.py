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


def plot(regression_source, direction_source, pls_source, out):

    # ============================================================
    # FINAL FOUR-PANEL FIGURE
    #
    # (A) Active regression R²
    # (B) Passive regression R²
    # (C) Active direction accuracy
    # (D) Passive direction accuracy
    #
    # Regression source:
    #     Original F4 results only
    #
    # Direction source:
    #     D025-PW100 result2 only
    # ============================================================

    from pathlib import Path
    from collections import Counter, defaultdict
    from io import BytesIO
    import zipfile

    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt


    # ============================================================
    # PATHS — CHECK ONLY THESE FOUR
    # ============================================================

    F4_SOURCE = Path(regression_source)

    PLS_SOURCE = Path(pls_source)

    DIRECTION_SOURCE = Path(direction_source)

    FIG_DIR = Path(out)

    FIG_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )


    # ============================================================
    # BOOTSTRAP SETTINGS
    # ============================================================

    N_BOOT_REGRESSION = 2_000
    N_BOOT_DIRECTION = 10_000

    REGRESSION_BOOTSTRAP_SEED = 20_260_807
    DIRECTION_BOOTSTRAP_SEED = 20_260_808


    # ============================================================
    # GLOBAL PLOT STYLE
    # ============================================================

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": [
                "Times New Roman",
                "DejaVu Serif",
            ],
            "font.size": 11,
            "axes.labelsize": 13,
            "axes.titlesize": 14,
            "xtick.labelsize": 10.5,
            "ytick.labelsize": 11,
            "legend.fontsize": 10,
            "axes.linewidth": 1.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


    # ============================================================
    # GENERIC FILE READERS
    # ============================================================

    def normalize_path(value):
        return str(value).replace("\\", "/")


    def read_direct_member(source, suffix):
        """
        Read a file directly from:
          1) an extracted directory
          2) a ZIP archive

        Returns:
            (file_bytes, location_string)

        Returns None when the requested member is not directly
        available in the source.
        """

        source = Path(source)

        suffix = normalize_path(
            suffix
        ).lstrip("/")

        # --------------------------------------------------------
        # Extracted directory
        # --------------------------------------------------------

        if source.is_dir():

            filename = Path(
                suffix
            ).name

            matches = [
                path
                for path in source.rglob(filename)
                if normalize_path(path).endswith(suffix)
            ]

            if len(matches) == 1:
                return (
                    matches[0].read_bytes(),
                    str(matches[0]),
                )

            if len(matches) > 1:
                raise RuntimeError(
                    "Multiple matching files were found:\n"
                    + "\n".join(
                        str(path)
                        for path in matches
                    )
                )

            return None

        # --------------------------------------------------------
        # ZIP archive
        # --------------------------------------------------------

        if (
            source.is_file()
            and source.suffix.lower() == ".zip"
        ):

            with zipfile.ZipFile(
                source,
                mode="r",
            ) as archive:

                matches = [
                    name
                    for name in archive.namelist()
                    if normalize_path(name).endswith(suffix)
                ]

                if len(matches) == 1:
                    return (
                        archive.read(
                            matches[0]
                        ),
                        (
                            f"{source}\n"
                            f"  -> {matches[0]}"
                        ),
                    )

                if len(matches) > 1:
                    raise RuntimeError(
                        "Multiple matching files were found "
                        "inside the ZIP:\n"
                        + "\n".join(matches)
                    )

            return None

        raise FileNotFoundError(
            "Source does not exist or is unsupported:\n"
            f"{source}"
        )


    def read_member(source, suffix):
        result = read_direct_member(
            source,
            suffix,
        )

        if result is None:
            raise FileNotFoundError(
                f"Could not locate:\n{suffix}\n\n"
                f"inside:\n{source}"
            )

        return result


    def read_pls_member(
        source,
        family,
        filename,
    ):
        """
        Read PLS baseline files from:

          1) extracted final_refit_and_test folder
          2) final_refit_and_test.zip directly
          3) extracted recovery folder
          4) outer recovery ZIP containing final_refit_and_test.zip
        """

        if family not in {
            "mode_specific",
            "mode_informed",
        }:
            raise ValueError(
                "family must be 'mode_specific' "
                "or 'mode_informed'."
            )

        suffix = (
            f"{family}/{filename}"
        )

        # --------------------------------------------------------
        # Requested file may already be directly available
        # --------------------------------------------------------

        direct_result = read_direct_member(
            source,
            suffix,
        )

        if direct_result is not None:
            return direct_result

        source = Path(source)

        # --------------------------------------------------------
        # Locate nested final_refit_and_test.zip
        # --------------------------------------------------------

        if source.is_dir():

            nested_zip_paths = sorted(
                source.rglob(
                    "final_refit_and_test.zip"
                )
            )

            if len(nested_zip_paths) != 1:
                raise FileNotFoundError(
                    "Could not uniquely locate "
                    "final_refit_and_test.zip under:\n"
                    f"{source}"
                )

            nested_zip_bytes = (
                nested_zip_paths[0].read_bytes()
            )

            nested_label = str(
                nested_zip_paths[0]
            )

        elif (
            source.is_file()
            and source.suffix.lower() == ".zip"
        ):

            with zipfile.ZipFile(
                source,
                mode="r",
            ) as outer_archive:

                nested_names = [
                    name
                    for name in outer_archive.namelist()
                    if normalize_path(name).endswith(
                        "final_refit_and_test.zip"
                    )
                ]

                if len(nested_names) != 1:
                    raise FileNotFoundError(
                        "Could not uniquely locate "
                        "final_refit_and_test.zip inside:\n"
                        f"{source}"
                    )

                nested_zip_bytes = (
                    outer_archive.read(
                        nested_names[0]
                    )
                )

                nested_label = (
                    f"{source}\n"
                    f"  -> {nested_names[0]}"
                )

        else:
            raise FileNotFoundError(
                "PLS source was not found:\n"
                f"{source}"
            )

        # --------------------------------------------------------
        # Read requested file from nested ZIP
        # --------------------------------------------------------

        with zipfile.ZipFile(
            BytesIO(
                nested_zip_bytes
            ),
            mode="r",
        ) as inner_archive:

            matches = [
                name
                for name in inner_archive.namelist()
                if normalize_path(name).endswith(suffix)
            ]

            if len(matches) != 1:
                raise FileNotFoundError(
                    f"Could not uniquely locate:\n{suffix}\n"
                    "inside final_refit_and_test.zip."
                )

            return (
                inner_archive.read(
                    matches[0]
                ),
                (
                    f"{nested_label}\n"
                    f"  -> {matches[0]}"
                ),
            )


    def dataframe_from_bytes(byte_result):
        file_bytes, location = byte_result

        dataframe = pd.read_csv(
            BytesIO(
                file_bytes
            )
        )

        return dataframe, location


    def npz_from_bytes(byte_result):
        file_bytes, location = byte_result

        with np.load(
            BytesIO(
                file_bytes
            ),
            allow_pickle=False,
        ) as npz_file:

            arrays = {
                key: npz_file[key].copy()
                for key in npz_file.files
            }

        return arrays, location


    # ============================================================
    # MODEL AND GROUP DEFINITIONS
    # ============================================================

    MODEL_ORDER = [
        "DYNAMO",
        "Mode-specific PLS/logistic",
        "Mode-informed PLS/logistic",
    ]

    GROUP_NAMES = [
        "Overall",
        "Position",
        "Joint angle",
        "Force/moment",
        "Velocity",
    ]


    # ============================================================
    # LOAD ORIGINAL F4 REGRESSION
    # ============================================================

    f4_summary_df, f4_summary_location = (
        dataframe_from_bytes(
            read_member(
                F4_SOURCE,
                "test/test_summary.csv",
            )
        )
    )

    f4_regression_npz, f4_npz_location = (
        npz_from_bytes(
            read_member(
                F4_SOURCE,
                "test/fixed_holdout_predictions.npz",
            )
        )
    )

    if len(f4_summary_df) != 1:
        raise ValueError(
            "Original F4 test_summary.csv must contain "
            f"exactly one row; found {len(f4_summary_df)}."
        )


    # ============================================================
    # LOAD PLS REGRESSION BASELINES
    # ============================================================

    regression_summaries = {
        "DYNAMO": f4_summary_df,
    }

    regression_predictions = {
        "DYNAMO": f4_regression_npz,
    }

    for baseline_family, model_name in [
        (
            "mode_specific",
            "Mode-specific PLS/logistic",
        ),
        (
            "mode_informed",
            "Mode-informed PLS/logistic",
        ),
    ]:

        baseline_summary_df, _ = (
            dataframe_from_bytes(
                read_pls_member(
                    PLS_SOURCE,
                    baseline_family,
                    "test_summary.csv",
                )
            )
        )

        baseline_prediction_npz, _ = (
            npz_from_bytes(
                read_pls_member(
                    PLS_SOURCE,
                    baseline_family,
                    "fixed_holdout_predictions.npz",
                )
            )
        )

        if len(baseline_summary_df) != 1:
            raise ValueError(
                f"{baseline_family}/test_summary.csv "
                "must contain exactly one row."
            )

        regression_summaries[
            model_name
        ] = baseline_summary_df

        regression_predictions[
            model_name
        ] = baseline_prediction_npz


    # ============================================================
    # EXTRACT REGRESSION POINT ESTIMATES
    # ============================================================

    def extract_regression_points(
        model_name,
        summary_dataframe,
    ):

        row = summary_dataframe.iloc[0]

        if model_name == "DYNAMO":

            active_force_column = (
                "active_force_moment_r2"
            )

            passive_force_column = (
                "passive_force_moment_r2"
            )

        else:

            active_force_column = (
                "active_force_r2"
            )

            passive_force_column = (
                "passive_force_r2"
            )

        required_columns = {
            "active_overall_r2",
            "active_pos_r2",
            "active_joint_ang_r2",
            active_force_column,
            "active_vel_r2",
            "passive_overall_r2",
            "passive_pos_r2",
            "passive_joint_ang_r2",
            passive_force_column,
            "passive_vel_r2",
        }

        missing_columns = (
            required_columns.difference(
                summary_dataframe.columns
            )
        )

        if missing_columns:
            raise KeyError(
                f"Missing regression columns for "
                f"{model_name}:\n"
                f"{sorted(missing_columns)}"
            )

        return {
            "Active": np.asarray(
                [
                    row["active_overall_r2"],
                    row["active_pos_r2"],
                    row["active_joint_ang_r2"],
                    row[active_force_column],
                    row["active_vel_r2"],
                ],
                dtype=float,
            ),

            "Passive": np.asarray(
                [
                    row["passive_overall_r2"],
                    row["passive_pos_r2"],
                    row["passive_joint_ang_r2"],
                    row[passive_force_column],
                    row["passive_vel_r2"],
                ],
                dtype=float,
            ),
        }


    regression_points = {
        model_name: extract_regression_points(
            model_name,
            regression_summaries[
                model_name
            ],
        )
        for model_name in MODEL_ORDER
    }


    # ============================================================
    # LOCKED REGRESSION AUDIT
    # ============================================================

    expected_regression_points = {

        "DYNAMO": {
            "Active": [
                0.875979,
                0.958787,
                0.877838,
                0.854767,
                0.850298,
            ],
            "Passive": [
                0.716512,
                0.789582,
                0.780418,
                0.605954,
                0.751441,
            ],
        },

        "Mode-specific PLS/logistic": {
            "Active": [
                0.740238,
                0.750052,
                0.758243,
                0.747053,
                0.646960,
            ],
            "Passive": [
                0.634860,
                0.669897,
                0.757577,
                0.488782,
                0.608552,
            ],
        },

        "Mode-informed PLS/logistic": {
            "Active": [
                0.722274,
                0.719167,
                0.738096,
                0.745958,
                0.598955,
            ],
            "Passive": [
                -0.101920,
                -0.954073,
                0.182476,
                -0.188549,
                0.014730,
            ],
        },
    }

    for model_name in MODEL_ORDER:

        for scope_name in [
            "Active",
            "Passive",
        ]:

            np.testing.assert_allclose(
                regression_points[
                    model_name
                ][scope_name],

                np.asarray(
                    expected_regression_points[
                        model_name
                    ][scope_name],
                    dtype=float,
                ),

                rtol=0,
                atol=5e-6,

                err_msg=(
                    "Unexpected regression values for "
                    f"{model_name}, {scope_name}."
                ),
            )


    # ============================================================
    # REGRESSION BOOTSTRAP HELPERS
    # ============================================================

    def canonicalize_regression_arrays(
        prediction_arrays,
    ):

        required_keys = {
            "Y_true",
            "Y_pred",
            "mode_true",
            "session_id",
            "original_trial_index",
            "time_bin",
        }

        missing_keys = required_keys.difference(
            prediction_arrays.keys()
        )

        if missing_keys:
            raise KeyError(
                "Missing regression arrays:\n"
                f"{sorted(missing_keys)}"
            )

        sample_keys = np.column_stack(
            [
                prediction_arrays[
                    "session_id"
                ].astype(np.int64),

                prediction_arrays[
                    "original_trial_index"
                ].astype(np.int64),

                prediction_arrays[
                    "mode_true"
                ].astype(np.int64),

                prediction_arrays[
                    "time_bin"
                ].astype(np.int64),
            ]
        )

        sort_order = np.lexsort(
            (
                sample_keys[:, 3],
                sample_keys[:, 2],
                sample_keys[:, 1],
                sample_keys[:, 0],
            )
        )

        return (
            sample_keys[
                sort_order
            ],

            np.asarray(
                prediction_arrays[
                    "Y_true"
                ],
                dtype=float,
            )[sort_order],

            np.asarray(
                prediction_arrays[
                    "Y_pred"
                ],
                dtype=float,
            )[sort_order],
        )


    def build_trial_regression_statistics(
        sample_keys,
        y_true,
        y_pred,
    ):

        trial_sample_keys = (
            sample_keys[:, :3]
        )

        unique_trial_keys, inverse_indices = (
            np.unique(
                trial_sample_keys,
                axis=0,
                return_inverse=True,
            )
        )

        n_trials = len(
            unique_trial_keys
        )

        n_outputs = y_true.shape[1]

        trial_counts = np.bincount(
            inverse_indices,
            minlength=n_trials,
        ).astype(float)

        if not np.all(
            trial_counts == 40
        ):
            raise ValueError(
                "Each trial must contain exactly "
                "40 prediction times."
            )

        trial_sum_y = np.zeros(
            (
                n_trials,
                n_outputs,
            ),
            dtype=float,
        )

        trial_sum_y_squared = np.zeros_like(
            trial_sum_y
        )

        trial_sse = np.zeros_like(
            trial_sum_y
        )

        np.add.at(
            trial_sum_y,
            inverse_indices,
            y_true,
        )

        np.add.at(
            trial_sum_y_squared,
            inverse_indices,
            y_true ** 2,
        )

        np.add.at(
            trial_sse,
            inverse_indices,
            (
                y_true
                -
                y_pred
            ) ** 2,
        )

        return {
            "trial_keys":
                unique_trial_keys,

            "mode":
                unique_trial_keys[
                    :,
                    2
                ].astype(int),

            "count":
                trial_counts,

            "sum_y":
                trial_sum_y,

            "sum_y_squared":
                trial_sum_y_squared,

            "sse":
                trial_sse,
        }


    def regression_metrics_from_trials(
        trial_statistics,
        sampled_trial_indices,
    ):

        total_n = (
            trial_statistics[
                "count"
            ][sampled_trial_indices].sum()
        )

        sum_y = (
            trial_statistics[
                "sum_y"
            ][sampled_trial_indices].sum(
                axis=0
            )
        )

        sum_y_squared = (
            trial_statistics[
                "sum_y_squared"
            ][sampled_trial_indices].sum(
                axis=0
            )
        )

        sse = (
            trial_statistics[
                "sse"
            ][sampled_trial_indices].sum(
                axis=0
            )
        )

        tss = (
            sum_y_squared
            -
            (
                sum_y ** 2
            )
            /
            total_n
        )

        output_r2 = np.full_like(
            tss,
            np.nan,
            dtype=float,
        )

        valid_outputs = (
            tss > 0
        )

        output_r2[
            valid_outputs
        ] = (
            1.0
            -
            sse[
                valid_outputs
            ]
            /
            tss[
                valid_outputs
            ]
        )

        return np.asarray(
            [
                np.nanmean(
                    output_r2
                ),

                np.nanmean(
                    output_r2[
                        0:2
                    ]
                ),

                np.nanmean(
                    output_r2[
                        2:9
                    ]
                ),

                np.nanmean(
                    output_r2[
                        9:15
                    ]
                ),

                np.nanmean(
                    output_r2[
                        15:17
                    ]
                ),
            ],
            dtype=float,
        )


    # ============================================================
    # ALIGN REGRESSION PREDICTIONS
    # ============================================================

    regression_trial_statistics = {}

    reference_sample_keys = None
    reference_y_true = None

    for model_name in MODEL_ORDER:

        (
            sample_keys,
            y_true,
            y_pred,
        ) = canonicalize_regression_arrays(
            regression_predictions[
                model_name
            ]
        )

        if reference_sample_keys is None:

            reference_sample_keys = (
                sample_keys
            )

            reference_y_true = (
                y_true
            )

        else:

            np.testing.assert_array_equal(
                sample_keys,
                reference_sample_keys,

                err_msg=(
                    "Regression prediction rows are not "
                    "aligned across models."
                ),
            )

            np.testing.assert_allclose(
                y_true,
                reference_y_true,

                rtol=0,
                atol=1e-5,

                err_msg=(
                    "Regression targets differ across models."
                ),
            )

        regression_trial_statistics[
            model_name
        ] = build_trial_regression_statistics(
            sample_keys,
            y_true,
            y_pred,
        )


    reference_trial_keys = (
        regression_trial_statistics[
            "DYNAMO"
        ][
            "trial_keys"
        ]
    )

    for model_name in MODEL_ORDER[1:]:

        np.testing.assert_array_equal(
            regression_trial_statistics[
                model_name
            ][
                "trial_keys"
            ],
            reference_trial_keys,

            err_msg=(
                "Regression trial identities differ "
                "across models."
            ),
        )


    # ============================================================
    # REGRESSION BOOTSTRAP CIs
    # ============================================================

    regression_ci = {
        scope_name: {
            model_name: None
            for model_name
            in MODEL_ORDER
        }
        for scope_name in [
            "Active",
            "Passive",
        ]
    }

    regression_rng = np.random.default_rng(
        REGRESSION_BOOTSTRAP_SEED
    )

    for scope_name, mode_value in [
        (
            "Active",
            0,
        ),
        (
            "Passive",
            1,
        ),
    ]:

        available_trial_indices = np.flatnonzero(
            regression_trial_statistics[
                "DYNAMO"
            ][
                "mode"
            ]
            == mode_value
        )

        bootstrap_values = {
            model_name: np.empty(
                (
                    N_BOOT_REGRESSION,
                    5,
                ),
                dtype=float,
            )
            for model_name in MODEL_ORDER
        }

        for bootstrap_index in range(
            N_BOOT_REGRESSION
        ):

            sampled_trial_indices = (
                regression_rng.choice(
                    available_trial_indices,
                    size=len(
                        available_trial_indices
                    ),
                    replace=True,
                )
            )

            for model_name in MODEL_ORDER:

                bootstrap_values[
                    model_name
                ][
                    bootstrap_index,
                    :
                ] = regression_metrics_from_trials(
                    regression_trial_statistics[
                        model_name
                    ],
                    sampled_trial_indices,
                )

        for model_name in MODEL_ORDER:

            regression_ci[
                scope_name
            ][
                model_name
            ] = np.quantile(
                bootstrap_values[
                    model_name
                ],
                q=[
                    0.025,
                    0.975,
                ],
                axis=0,
            )


    # ============================================================
    # LOAD NEW DYNAMO DIRECTION RESULTS
    # ============================================================

    def load_dynamo_direction_trials(
        source,
    ):

        direction_npz, npz_location = (
            npz_from_bytes(
                read_member(
                    source,
                    "test/fixed_holdout_predictions.npz",
                )
            )
        )

        stored_trial_df, _ = (
            dataframe_from_bytes(
                read_member(
                    source,
                    "test/trial_direction_predictions.csv",
                )
            )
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

        missing_keys = required_keys.difference(
            direction_npz.keys()
        )

        if missing_keys:
            raise KeyError(
                "Missing direction arrays in result2:\n"
                f"{sorted(missing_keys)}"
            )

        n_samples = len(
            direction_npz[
                "direction_true"
            ]
        )

        if n_samples != 10_800:
            raise ValueError(
                "Expected 10,800 time-resolved "
                f"direction predictions; found {n_samples}."
            )

        grouped_trials = defaultdict(
            lambda: {
                "predictions": [],
                "true_labels": [],
                "logits": [],
                "time_bins": [],
            }
        )

        for sample_index in range(
            n_samples
        ):

            trial_key = (
                int(
                    direction_npz[
                        "session_id"
                    ][sample_index]
                ),

                int(
                    direction_npz[
                        "original_trial_index"
                    ][sample_index]
                ),

                int(
                    direction_npz[
                        "mode_true"
                    ][sample_index]
                ),
            )

            grouped_trials[
                trial_key
            ][
                "predictions"
            ].append(
                int(
                    direction_npz[
                        "direction_pred"
                    ][sample_index]
                )
            )

            grouped_trials[
                trial_key
            ][
                "true_labels"
            ].append(
                int(
                    direction_npz[
                        "direction_true"
                    ][sample_index]
                )
            )

            grouped_trials[
                trial_key
            ][
                "logits"
            ].append(
                np.asarray(
                    direction_npz[
                        "direction_logits"
                    ][sample_index],
                    dtype=float,
                )
            )

            grouped_trials[
                trial_key
            ][
                "time_bins"
            ].append(
                int(
                    direction_npz[
                        "time_bin"
                    ][sample_index]
                )
            )

        expected_time_bins = np.arange(
            20,
            60,
            dtype=int,
        )

        trial_rows = []

        for trial_key in sorted(
            grouped_trials.keys()
        ):

            trial_data = (
                grouped_trials[
                    trial_key
                ]
            )

            prediction_list = (
                trial_data[
                    "predictions"
                ]
            )

            true_label_list = (
                trial_data[
                    "true_labels"
                ]
            )

            logits_list = (
                trial_data[
                    "logits"
                ]
            )

            time_bin_list = (
                trial_data[
                    "time_bins"
                ]
            )

            if len(
                prediction_list
            ) != 40:
                raise ValueError(
                    f"Trial {trial_key} contains "
                    f"{len(prediction_list)} predictions; "
                    "expected 40."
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
                    f"Incorrect time bins in trial "
                    f"{trial_key}."
                ),
            )

            if len(
                set(
                    true_label_list
                )
            ) != 1:
                raise ValueError(
                    f"Mixed direction labels in "
                    f"trial {trial_key}."
                )

            true_label = int(
                true_label_list[0]
            )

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

            if len(
                tied_classes
            ) == 1:

                predicted_label = int(
                    tied_classes[0]
                )

            else:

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
                    dtype=float,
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
                    "session_id":
                        trial_key[0],

                    "original_trial_index":
                        trial_key[1],

                    "mode":
                        trial_key[2],

                    "direction_true":
                        true_label,

                    "DYNAMO":
                        predicted_label,
                }
            )

        trial_dataframe = pd.DataFrame(
            trial_rows
        )

        if len(
            trial_dataframe
        ) != 270:
            raise ValueError(
                "Expected 270 DYNAMO trial predictions; "
                f"found {len(trial_dataframe)}."
            )

        if len(
            stored_trial_df
        ) != 270:
            raise ValueError(
                "Stored result2 trial CSV must contain "
                "exactly 270 rows."
            )

        np.testing.assert_array_equal(
            trial_dataframe[
                "direction_true"
            ].to_numpy(dtype=int),

            stored_trial_df[
                "direction_true"
            ].to_numpy(dtype=int),

            err_msg=(
                "Reconstructed true labels do not match "
                "the stored result2 CSV."
            ),
        )

        np.testing.assert_array_equal(
            trial_dataframe[
                "DYNAMO"
            ].to_numpy(dtype=int),

            stored_trial_df[
                "direction_pred"
            ].to_numpy(dtype=int),

            err_msg=(
                "Reconstructed predictions do not match "
                "the stored result2 CSV."
            ),
        )

        return trial_dataframe, npz_location


    # ============================================================
    # PREPARE BASELINE DIRECTION TABLES
    # ============================================================

    def prepare_baseline_direction_table(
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

        missing_columns = required_columns.difference(
            raw_dataframe.columns
        )

        if missing_columns:
            raise KeyError(
                "Missing baseline direction columns:\n"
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

        prepared_dataframe = pd.DataFrame(
            {
                "session_id":
                    parsed_keys[
                        "session"
                    ].astype(int),

                "original_trial_index":
                    parsed_keys[
                        "original_trial"
                    ].astype(int),

                "mode":
                    parsed_keys[
                        "mode"
                    ].astype(int),

                "direction_true":
                    raw_dataframe[
                        "direction_true"
                    ].astype(int),

                output_column:
                    raw_dataframe[
                        "direction_pred"
                    ].astype(int),
            }
        )

        np.testing.assert_array_equal(
            prepared_dataframe[
                "session_id"
            ].to_numpy(dtype=int),

            raw_dataframe[
                "session_id"
            ].to_numpy(dtype=int),

            err_msg=(
                "Parsed session IDs do not match "
                "the baseline CSV."
            ),
        )

        np.testing.assert_array_equal(
            prepared_dataframe[
                "mode"
            ].to_numpy(dtype=int),

            raw_dataframe[
                "mode"
            ].to_numpy(dtype=int),

            err_msg=(
                "Parsed mode values do not match "
                "the baseline CSV."
            ),
        )

        return prepared_dataframe


    # ============================================================
    # LOAD AND ALIGN DIRECTION PREDICTIONS
    # ============================================================

    (
        dynamo_direction_df,
        dynamo_direction_location,
    ) = load_dynamo_direction_trials(
        DIRECTION_SOURCE
    )

    mode_specific_direction_raw, _ = (
        dataframe_from_bytes(
            read_pls_member(
                PLS_SOURCE,
                "mode_specific",
                "trial_direction_predictions.csv",
            )
        )
    )

    mode_informed_direction_raw, _ = (
        dataframe_from_bytes(
            read_pls_member(
                PLS_SOURCE,
                "mode_informed",
                "trial_direction_predictions.csv",
            )
        )
    )

    mode_specific_direction_df = (
        prepare_baseline_direction_table(
            mode_specific_direction_raw,
            "Mode-specific PLS/logistic",
        )
    )

    mode_informed_direction_df = (
        prepare_baseline_direction_table(
            mode_informed_direction_raw,
            "Mode-informed PLS/logistic",
        )
    )

    merge_keys = [
        "session_id",
        "original_trial_index",
        "mode",
        "direction_true",
    ]

    paired_direction_df = (
        dynamo_direction_df
        .merge(
            mode_specific_direction_df,
            on=merge_keys,
            how="inner",
            validate="one_to_one",
        )
        .merge(
            mode_informed_direction_df,
            on=merge_keys,
            how="inner",
            validate="one_to_one",
        )
    )

    if len(
        paired_direction_df
    ) != 270:
        raise ValueError(
            "The direction models did not align to "
            "exactly 270 trials.\n"
            f"Aligned rows: {len(paired_direction_df)}"
        )


    # ============================================================
    # DIRECTION POINT ESTIMATES AND BOOTSTRAP CIs
    # ============================================================

    direction_points = {}
    direction_ci = {}

    direction_rng = np.random.default_rng(
        DIRECTION_BOOTSTRAP_SEED
    )

    for scope_name, mode_value in [
        (
            "Active",
            0,
        ),
        (
            "Passive",
            1,
        ),
    ]:

        scope_dataframe = (
            paired_direction_df[
                paired_direction_df[
                    "mode"
                ]
                == mode_value
            ]
            .reset_index(
                drop=True
            )
        )

        true_labels = (
            scope_dataframe[
                "direction_true"
            ].to_numpy(dtype=int)
        )

        correctness_matrix = np.column_stack(
            [
                scope_dataframe[
                    model_name
                ].to_numpy(dtype=int)
                == true_labels

                for model_name in MODEL_ORDER
            ]
        )

        direction_points[
            scope_name
        ] = correctness_matrix.mean(
            axis=0
        )

        bootstrap_indices = (
            direction_rng.integers(
                low=0,
                high=len(
                    scope_dataframe
                ),
                size=(
                    N_BOOT_DIRECTION,
                    len(
                        scope_dataframe
                    ),
                ),
            )
        )

        bootstrap_accuracy = (
            correctness_matrix[
                bootstrap_indices
            ].mean(
                axis=1
            )
        )

        direction_ci[
            scope_name
        ] = np.quantile(
            bootstrap_accuracy,
            q=[
                0.025,
                0.975,
            ],
            axis=0,
        )


    # ============================================================
    # LOCKED DIRECTION AUDIT
    # ============================================================

    expected_direction_correct = {
        "Active": [
            132,
            131,
            125,
        ],
        "Passive": [
            127,
            127,
            113,
        ],
    }

    expected_direction_total = {
        "Active": 134,
        "Passive": 136,
    }

    for scope_name in [
        "Active",
        "Passive",
    ]:

        observed_correct = np.rint(
            direction_points[
                scope_name
            ]
            *
            expected_direction_total[
                scope_name
            ]
        ).astype(int)

        np.testing.assert_array_equal(
            observed_correct,

            np.asarray(
                expected_direction_correct[
                    scope_name
                ],
                dtype=int,
            ),

            err_msg=(
                f"Unexpected direction results for "
                f"{scope_name}."
            ),
        )


    # ============================================================
    # CREATE FIGURE
    # ============================================================

    fig, axes = plt.subplots(
        nrows=2,
        ncols=2,
        figsize=(
            14.2,
            9.6,
        ),
    )

    ax_active_regression = axes[0, 0]
    ax_passive_regression = axes[0, 1]
    ax_active_direction = axes[1, 0]
    ax_passive_direction = axes[1, 1]


    # ============================================================
    # PANELS A/B — REGRESSION
    # ============================================================

    bar_colors = {
        "DYNAMO":
            "#0B2E6D",

        "Mode-specific PLS/logistic":
            "#2E6FBB",

        "Mode-informed PLS/logistic":
            "#C9D6E8",
    }

    bar_width = 0.24

    group_positions = np.arange(
        len(
            GROUP_NAMES
        )
    )

    bar_offsets = [
        -bar_width,
        0.0,
        bar_width,
    ]

    for axis, scope_name, panel_label in [
        (
            ax_active_regression,
            "Active",
            "(A)",
        ),
        (
            ax_passive_regression,
            "Passive",
            "(B)",
        ),
    ]:

        for model_name, bar_offset in zip(
            MODEL_ORDER,
            bar_offsets,
        ):

            point_values = (
                regression_points[
                    model_name
                ][scope_name]
            )

            ci_values = (
                regression_ci[
                    scope_name
                ][model_name]
            )

            lower_errors = np.maximum(
                0.0,
                point_values
                -
                ci_values[0],
            )

            upper_errors = np.maximum(
                0.0,
                ci_values[1]
                -
                point_values,
            )

            axis.bar(
                group_positions
                +
                bar_offset,

                point_values,

                width=bar_width,

                color=bar_colors[
                    model_name
                ],

                edgecolor="#4A6A8A",
                linewidth=0.7,

                label=model_name,

                zorder=3,

                yerr=np.vstack(
                    [
                        lower_errors,
                        upper_errors,
                    ]
                ),

                error_kw={
                    "ecolor": "black",
                    "elinewidth": 1.1,
                    "capsize": 3.5,
                    "capthick": 1.1,
                },
            )

        axis.set_xticks(
            group_positions
        )

        axis.set_xticklabels(
            GROUP_NAMES,
            rotation=18,
            ha="right",
        )

        axis.set_ylabel(
            r"Fixed hold-out $R^2$"
        )

        axis.axhline(
            0,
            color="#4A6A8A",
            linewidth=0.9,
            zorder=2,
        )

        axis.grid(
            axis="y",
            linestyle="--",
            linewidth=0.55,
            alpha=0.35,
            zorder=0,
        )

        axis.set_title(
            panel_label,
            loc="left",
            fontweight="bold",
            pad=8,
        )

        axis.spines[
            "top"
        ].set_visible(
            False
        )

        axis.spines[
            "right"
        ].set_visible(
            False
        )


    # Active panel limits
    ax_active_regression.set_ylim(
        0.0,
        1.03,
    )


    # ------------------------------------------------------------
    # Passive panel:
    # include the complete lowest confidence interval
    # ------------------------------------------------------------

    lowest_passive_ci = min(
        regression_ci[
            "Passive"
        ][model_name][0].min()

        for model_name in MODEL_ORDER
    )

    passive_y_min = min(
        -1.25,

        np.floor(
            (
                lowest_passive_ci
                -
                0.03
            )
            *
            20
        )
        /
        20,
    )

    ax_passive_regression.set_ylim(
        passive_y_min,
        0.87,
    )

    passive_tick_min = min(
        -1.25,

        np.floor(
            passive_y_min
            /
            0.25
        )
        *
        0.25,
    )

    ax_passive_regression.set_yticks(
        np.arange(
            passive_tick_min,
            0.76,
            0.25,
        )
    )


    # Shared regression legend
    regression_handles, regression_labels = (
        ax_active_regression
        .get_legend_handles_labels()
    )

    fig.legend(
        regression_handles,
        regression_labels,
        loc="upper center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(
            0.5,
            0.995,
        ),
    )


    # ============================================================
    # PANELS C/D — DIRECTION
    # ============================================================

    direction_colors = {
        "DYNAMO":
            "#1F4C96",

        "Mode-specific PLS/logistic":
            "#D83B36",

        "Mode-informed PLS/logistic":
            "#E0B31B",
    }

    direction_markers = {
        "DYNAMO":
            "o",

        "Mode-specific PLS/logistic":
            "s",

        "Mode-informed PLS/logistic":
            "D",
    }

    direction_positions = np.arange(
        len(
            MODEL_ORDER
        )
    )

    direction_tick_labels = [
        "DYNAMO",
        "Mode-specific\nlogistic",
        "Mode-informed\nlogistic",
    ]

    for axis, scope_name, panel_label in [
        (
            ax_active_direction,
            "Active",
            "(C)",
        ),
        (
            ax_passive_direction,
            "Passive",
            "(D)",
        ),
    ]:

        point_percentages = (
            100.0
            *
            direction_points[
                scope_name
            ]
        )

        ci_percentages = (
            100.0
            *
            direction_ci[
                scope_name
            ]
        )

        # Light connecting line
        axis.plot(
            direction_positions,
            point_percentages,
            color="#B4B4B4",
            linewidth=1.8,
            zorder=1,
        )

        for model_index, model_name in enumerate(
            MODEL_ORDER
        ):

            lower_error = (
                point_percentages[
                    model_index
                ]
                -
                ci_percentages[
                    0,
                    model_index
                ]
            )

            upper_error = (
                ci_percentages[
                    1,
                    model_index
                ]
                -
                point_percentages[
                    model_index
                ]
            )

            axis.errorbar(
                direction_positions[
                    model_index
                ],

                point_percentages[
                    model_index
                ],

                yerr=[
                    [
                        lower_error
                    ],
                    [
                        upper_error
                    ],
                ],

                fmt=direction_markers[
                    model_name
                ],

                markersize=12,

                markerfacecolor=direction_colors[
                    model_name
                ],

                markeredgecolor="black",
                markeredgewidth=1.2,

                ecolor=direction_colors[
                    model_name
                ],

                elinewidth=2.0,
                capsize=6,
                capthick=1.8,

                zorder=4,
            )

            # ----------------------------------------------------
            # Percentage labels beside markers
            #
            # All labels are shifted to the right.
            # The yellow label receives a larger horizontal offset.
            # ----------------------------------------------------

            if model_index == 0:

                text_offset = (
                    10,
                    8,
                )

            elif model_index == 1:

                text_offset = (
                    10,
                    8,
                )

            else:

                text_offset = (
                    14,
                    7,
                )

            axis.annotate(
                (
                    f"{point_percentages[model_index]:.1f}%"
                ),

                xy=(
                    direction_positions[
                        model_index
                    ],
                    point_percentages[
                        model_index
                    ],
                ),

                xytext=text_offset,

                textcoords="offset points",

                ha="left",
                va="bottom",

                fontsize=10.5,

                zorder=6,

                clip_on=False,
                annotation_clip=False,
            )

        axis.set_xticks(
            direction_positions
        )

        axis.set_xticklabels(
            direction_tick_labels
        )

        # Extra horizontal space for the right-side yellow label
        axis.set_xlim(
            -0.12,
            2.35,
        )

        axis.set_xlabel(
            "Decoder"
        )

        axis.set_ylabel(
            "Trial-level direction accuracy (%)"
        )

        axis.set_ylim(
            74.0,
            101.8,
        )

        axis.set_yticks(
            np.arange(
                75,
                101,
                5,
            )
        )

        axis.grid(
            axis="y",
            linestyle="--",
            linewidth=0.75,
            alpha=0.45,
        )

        axis.set_title(
            panel_label,
            loc="left",
            fontweight="bold",
            pad=8,
        )

        axis.spines[
            "top"
        ].set_visible(
            False
        )

        axis.spines[
            "right"
        ].set_visible(
            False
        )


    # Shared direction legend
    direction_legend_handles = [
        plt.Line2D(
            [0],
            [0],

            marker=direction_markers[
                model_name
            ],

            linestyle="None",
            markersize=9,

            markerfacecolor=direction_colors[
                model_name
            ],

            markeredgecolor="black",
        )

        for model_name in MODEL_ORDER
    ]

    fig.legend(
        direction_legend_handles,

        [
            "DYNAMO",
            "Mode-specific logistic",
            "Mode-informed logistic",
        ],

        loc="lower center",
        ncol=3,
        frameon=False,

        bbox_to_anchor=(
            0.5,
            0.005,
        ),
    )


    # ============================================================
    # LAYOUT
    # ============================================================

    fig.subplots_adjust(
        left=0.075,
        right=0.975,
        top=0.92,
        bottom=0.12,
        hspace=0.42,
        wspace=0.28,
    )


    # ============================================================
    # SAVE
    # ============================================================

    output_png = (
        FIG_DIR
        / "combined_regression_direction_4panel_final.png"
    )

    output_pdf = (
        FIG_DIR
        / "combined_regression_direction_4panel_final.pdf"
    )

    output_svg = (
        FIG_DIR
        / "combined_regression_direction_4panel_final.svg"
    )

    fig.savefig(
        output_png,
        dpi=600,
        bbox_inches="tight",
        pad_inches=0.03,
    )

    fig.savefig(
        output_pdf,
        bbox_inches="tight",
        pad_inches=0.03,
    )

    fig.savefig(
        output_svg,
        bbox_inches="tight",
        pad_inches=0.03,
    )

    plt.show()


    # ============================================================
    # FINAL AUDIT
    # ============================================================

    print(
        "\n"
        +
        "=" * 88
    )

    print(
        "FOUR-PANEL FIGURE AUDIT"
    )

    print(
        "=" * 88
    )

    print(
        "\nOriginal F4 regression source:"
    )

    print(
        f4_summary_location
    )

    print(
        "\nNew DYNAMO direction source:"
    )

    print(
        dynamo_direction_location
    )

    print(
        "\nPanel B lowest passive bootstrap CI:"
    )

    print(
        f"{lowest_passive_ci:.6f}"
    )

    print(
        "\nPanel B displayed y-axis minimum:"
    )

    print(
        f"{passive_y_min:.2f}"
    )

    print(
        "\nDirection results:"
    )

    for scope_name in [
        "Active",
        "Passive",
    ]:

        total_trials = (
            expected_direction_total[
                scope_name
            ]
        )

        print(
            f"\n{scope_name}:"
        )

        for model_index, model_name in enumerate(
            MODEL_ORDER
        ):

            correct_trials = int(
                round(
                    direction_points[
                        scope_name
                    ][model_index]
                    *
                    total_trials
                )
            )

            print(
                f"  {model_name}: "
                f"{correct_trials}/{total_trials}"
                f" = "
                f"{correct_trials / total_trials:.6f}"
            )

    print(
        "\nSaved PNG:"
    )

    print(
        output_png
    )

    print(
        "\nSaved PDF:"
    )

    print(
        output_pdf
    )

    print(
        "\nSaved SVG:"
    )

    print(
        output_svg
    )
