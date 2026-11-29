"""PLS regression and logistic direction baselines."""

if __name__ == "__main__":
    import argparse as _argparse
    import os as _os
    _cli = _argparse.ArgumentParser(description=__doc__)
    _cli.add_argument("--data", required=True)
    _cli.add_argument("--out", required=True)
    _args = _cli.parse_args()
    _os.environ["DYNAMO_MAT_PATH"] = _args.data
    _os.environ["DYNAMO_PLS_OUTPUT_ROOT"] = _args.out

    # Auto-extracted from the validated Jupyter notebook.
    # Cell boundaries are preserved below.


    # %% [code cell 2]
    # ============================================================
    # Imports and environment
    # ============================================================

    from pathlib import Path
    from datetime import datetime, timezone
    from collections import defaultdict, Counter
    import os
    import sys
    import glob
    import json
    import pickle
    import hashlib
    import platform
    import warnings

    import numpy as np
    import pandas as pd
    import scipy.io as sio
    import sklearn

    from sklearn.model_selection import (
        StratifiedShuffleSplit,
        GroupShuffleSplit,
        StratifiedGroupKFold,
    )
    from sklearn.preprocessing import StandardScaler
    from sklearn.cross_decomposition import PLSRegression
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (
        r2_score,
        mean_squared_error,
        mean_absolute_error,
        accuracy_score,
        balanced_accuracy_score,
        confusion_matrix,
    )
    from sklearn.exceptions import ConvergenceWarning

    warnings.filterwarnings("default", category=ConvergenceWarning)

    print("Python:", sys.version)
    print("NumPy:", np.__version__)
    print("pandas:", pd.__version__)
    print("scikit-learn:", sklearn.__version__)

    # %% [code cell 3]
    # ============================================================
    # MATLAB loading utilities
    # ============================================================

    def _todict(matobj):
        """
        Convert a MATLAB struct object to a Python dictionary.
        """
        out = {}

        for field in matobj._fieldnames:
            out[field] = _convert(getattr(matobj, field))

        return out


    def _convert(obj):
        """
        Recursively convert MATLAB objects to Python objects.

        Converts:
            MATLAB struct  -> dict
            MATLAB cell    -> list
            numeric array  -> numpy array
        """

        # MATLAB struct
        if hasattr(obj, "_fieldnames"):
            return _todict(obj)

        # MATLAB cell or numeric array
        if isinstance(obj, np.ndarray):

            # MATLAB cell arrays are usually loaded as dtype=object
            if obj.dtype == object:
                return [_convert(x) for x in obj.ravel()]

            # Numeric arrays stay as numpy arrays
            return obj

        # scalar / string / other objects
        return obj


    def load_mat_file(mat_path):
        """
        Read one .mat file.

        Supported structures:
            1) file contains trial_data_cell
            2) file contains session_data
            3) file contains other MATLAB variables
        """

        if not os.path.isfile(mat_path):
            raise FileNotFoundError(f"MAT file not found: {mat_path}")

        mat = sio.loadmat(
            mat_path,
            struct_as_record=False,
            squeeze_me=True
        )

        # Remove MATLAB internal keys such as:
        # __header__, __version__, __globals__
        mat = {
            k: v
            for k, v in mat.items()
            if not k.startswith("__")
        }

        if "trial_data_cell" in mat:
            return _convert(mat["trial_data_cell"])

        if "session_data" in mat:
            return _convert(mat["session_data"])

        return _convert(mat)


    # ============================================================
    # Helpers for robust session normalization
    # ============================================================

    def _looks_like_trial(obj):
        """
        Check whether an object looks like one trial dictionary.
        """

        if not isinstance(obj, dict):
            return False

        trial_keys = {
            "S1_spikes",
            "trialID",
            "idx_movement_on",
            "bin_size"
        }

        return any(k in obj for k in trial_keys)


    def _looks_like_session(obj):
        """
        Check whether an object looks like one session:
            list of trial dictionaries
        """

        if not isinstance(obj, list):
            return False

        if len(obj) == 0:
            return False

        return _looks_like_trial(obj[0])


    def _normalize_loaded_to_sessions(data):
        """
        Normalize loaded MATLAB data into:

            sessions = [session_1, session_2, ...]

        where each session is:
            session = [trial_1, trial_2, ...]

        This prevents nested-session bugs when:
            - a file contains trial_data_cell with multiple sessions
            - a folder contains one .mat file that itself contains multiple sessions
            - a folder contains separate session_*.mat files
        """

        # Case: one session = list of trials
        if _looks_like_session(data):
            return [data]

        # Case: multiple sessions = list of list-of-trials
        if isinstance(data, list):
            sessions = []

            for item in data:
                if _looks_like_session(item):
                    sessions.append(item)
                else:
                    # Fallback:
                    # If item is not a list of trials, keep it as one session.
                    sessions.append(item)

            return sessions

        # Case: one dict/session object
        return [data]


    def load_all_sessions(data_path):
        """
        Load all sessions from either:

        Case 1:
            data_path is a .mat file containing trial_data_cell

        Case 2:
            data_path is a folder containing:
                - one .mat file with trial_data_cell
                - or multiple session_*.mat files
        """

        # ------------------------------------------------------------
        # Case 1: one .mat file
        # ------------------------------------------------------------
        if os.path.isfile(data_path):
            data = load_mat_file(data_path)
            return _normalize_loaded_to_sessions(data)

        # ------------------------------------------------------------
        # Case 2: folder of .mat files
        # ------------------------------------------------------------
        if os.path.isdir(data_path):
            mat_files = sorted(
                glob.glob(os.path.join(data_path, "*.mat"))
            )

            if len(mat_files) == 0:
                raise FileNotFoundError(
                    f"No .mat files found in folder: {data_path}"
                )

            sessions = []

            for mat_file in mat_files:
                data = load_mat_file(mat_file)
                file_sessions = _normalize_loaded_to_sessions(data)

                # Important:
                # use extend, not append, to avoid nested sessions
                sessions.extend(file_sessions)

            return sessions

        raise FileNotFoundError(f"Path not found: {data_path}")

    # %% [code cell 4]
    # ============================================================
    # Loaded session validation utilities
    # ============================================================

    def validate_loaded_sessions(sessions, min_trials_per_session=1):
        """
        Validate that loaded data has the expected structure:

            sessions = [session_1, session_2, ...]
            session_i = [trial_1, trial_2, ...]
            trial_j = dict-like object with neural/behavioral fields
        """

        if not isinstance(sessions, list):
            raise TypeError(
                f"sessions must be a list, got {type(sessions)}"
            )

        if len(sessions) == 0:
            raise ValueError("No sessions loaded.")

        print("Loaded sessions:", len(sessions))
        print("=" * 80)

        for s_id, session in enumerate(sessions):
            if not isinstance(session, list):
                raise TypeError(
                    f"Session {s_id + 1} is not a list. "
                    f"Got type: {type(session)}"
                )

            if len(session) < min_trials_per_session:
                raise ValueError(
                    f"Session {s_id + 1} has too few trials: {len(session)}"
                )

            first_trial = session[0]

            if not isinstance(first_trial, dict):
                raise TypeError(
                    f"First trial of session {s_id + 1} is not a dict. "
                    f"Got type: {type(first_trial)}"
                )

            print(f"Session {s_id + 1}: {len(session)} trials")
            print("  First trial keys:", list(first_trial.keys())[:20])

            expected_any_keys = [
                "S1_spikes",
                "trialID",
                "idx_movement_on",
                "bin_size"
            ]

            found = [k for k in expected_any_keys if k in first_trial]

            if len(found) == 0:
                print(
                    "  WARNING: none of the expected trial keys were found "
                    f"among {expected_any_keys}"
                )
            else:
                print("  Found expected keys:", found)

        print("=" * 80)
        print("Session structure validation completed.")

    # %% [code cell 5]
    # ============================================================
    # Frozen baseline protocol
    # ============================================================

    EXPERIMENT_NAME = "pls_baselines_5x5_globalcv_fullrefit_v1"

    # -----------------------------
    # Dataset fields
    # -----------------------------
    SPIKE_FIELD = "S1_spikes"

    REG_FIELDS = [
        "pos",
        "joint_ang",
        "force",
        "vel",
    ]

    MODE_FIELD = "ctrHoldBump"
    ACTIVE_DIR_FIELD = "tgtDir"
    PASSIVE_DIR_FIELD = "bumpDir"

    ONSET_FIELD = "idx_movement_on"
    BIN_SIZE_FIELD = "bin_size"
    TRIAL_ID_FIELD = "trialID"
    ORIGINAL_TRIAL_INDEX_FIELD = "original_trial_index"

    # -----------------------------
    # Exact DYNAMO-V2-compatible split protocol
    # -----------------------------
    HOLDOUT_TEST_SIZE = 0.10
    N_SPLITS = 5
    REPEAT_IDS = (3, 4, 5, 6, 7)
    N_REPEATS_TO_RUN = len(REPEAT_IDS)
    N_FOLDS_TO_RUN = N_SPLITS * N_REPEATS_TO_RUN

    KFOLD_BASE_RANDOM_STATE = 42
    TARGET_SPLIT_SEEDS = {
        repeat_id: KFOLD_BASE_RANDOM_STATE + repeat_id * 1000
        for repeat_id in REPEAT_IDS
    }

    EXPECTED_DEVELOPMENT_HASH = (
        "9eff04211fd02b290328b94cbadd24156c8c3394ac94a372dce616117ff12105"
    )
    EXPECTED_HOLDOUT_HASH = (
        "31507ca65b688350a48200c3f763edd906091f64552d4b0438bf7df65d1be05d"
    )

    # Compatibility fields used by inherited preprocessing helpers.
    EVALUATE_HOLDOUT_TEST = False
    EVALUATE_FINAL_HOLDOUT_AFTER_CV = True
    SELECT_BEST_FOLD_BY = None

    # -----------------------------
    # Direction and timing
    # -----------------------------
    KEEP_DIRECTIONS = [0.0, 90.0, 180.0, 270.0]
    DIRECTION_TOL = 1e-6

    WINDOW_START_MS = 0.0
    WINDOW_END_MS = 600.0

    USE_SQRT_SPIKES = True
    SCALE_Y_REG = True

    LAG_BINS = list(range(0, 21))
    EXPECTED_SAMPLES_PER_TRIAL = 40

    # -----------------------------
    # Baseline definitions extracted from the original notebook
    # -----------------------------
    BASELINE_FAMILIES = (
        "mode_informed",
        "mode_specific",
    )

    PLS_N_COMPONENTS_GRID = (2, 4, 6, 8, 10, 12, 16, 20, 32)
    LOGISTIC_C_GRID = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0)

    PLS_SELECTION_METRIC = "mode_balanced_overall_r2"
    LOGISTIC_SELECTION_METRIC = "trial_direction_accuracy"

    PLS_INTERNAL_SCALE = False
    N_DIRECTION_CLASSES = 4

    # Tie-breaking:
    # PLS: higher mean repeat-level pooled OOF primary score,
    # then higher mean pooled overall R2, then fewer components.
    # Logistic: higher mean repeat-level trial accuracy,
    # then higher balanced accuracy, then smaller C.
    SELECTION_TOLERANCE = 1e-12

    # Final test uncertainty.
    N_BOOTSTRAP = 2000
    BOOTSTRAP_SEED = 28043

    # Use one configurable directory for CV, selection, and final evaluation.
    OUTPUT_ROOT = Path(os.environ.get(
        "DYNAMO_PLS_OUTPUT_ROOT", str(Path("outputs") / EXPERIMENT_NAME)
    )).expanduser().resolve()
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    assert REPEAT_IDS == (3, 4, 5, 6, 7)
    assert N_FOLDS_TO_RUN == 25
    assert EVALUATE_HOLDOUT_TEST is False
    assert len(PLS_N_COMPONENTS_GRID) == 9
    assert len(LOGISTIC_C_GRID) == 7
    assert PLS_SELECTION_METRIC == "mode_balanced_overall_r2"
    assert LOGISTIC_SELECTION_METRIC == "trial_direction_accuracy"

    print("Experiment:", EXPERIMENT_NAME)
    print("Output root:", OUTPUT_ROOT)
    print("Repeat IDs:", REPEAT_IDS)
    print("CV folds:", N_FOLDS_TO_RUN)
    print("PLS grid:", PLS_N_COMPONENTS_GRID)
    print("Logistic C grid:", LOGISTIC_C_GRID)
    print("Hold-out during CV:", EVALUATE_HOLDOUT_TEST)

    # %% [code cell 6]
    # ============================================================
    # Load the complete four-session MATLAB dataset
    # ============================================================

    mat_path = os.environ.get("DYNAMO_MAT_PATH", "").strip()
    if not mat_path:
        raise RuntimeError("Set DYNAMO_MAT_PATH to the complete four-session MATLAB dataset.")
    mat_path = Path(mat_path).expanduser()

    sessions = load_all_sessions(mat_path)
    validate_loaded_sessions(sessions)

    print("Number of sessions:", len(sessions))
    for session_id, session in enumerate(sessions, start=1):
        print(f"Session {session_id}: {len(session)} trial entries")

    if len(sessions) != 4:
        raise ValueError(
            "The baseline rerun must use the same four recording sessions "
            f"as the final DYNAMO V2 experiment; loaded {len(sessions)}."
        )

    # %% [code cell 7]
    # ============================================================
    # Scalar and MATLAB-index helpers
    # ============================================================

    def local_scalar(x, default=np.nan):
        """
        Convert MATLAB-loaded scalar-like object to Python float.

        Handles:
            scalar
            1-element array
            empty array
            malformed values
        """

        arr = np.asarray(x).squeeze()

        if arr.size == 0:
            return default

        try:
            value = float(arr.flat[0])
        except Exception:
            return default

        return value


    def local_index_0based(trial, field, default=None):
        """
        Read a MATLAB 1-based index field from a trial dictionary
        and convert it to Python 0-based index.

        Returns:
            int index if valid
            default if field is missing or invalid

        Example:
            MATLAB idx = 1  -> Python idx = 0
            MATLAB idx = 10 -> Python idx = 9
        """

        if field not in trial:
            return default

        idx = local_scalar(trial[field], default=np.nan)

        if not np.isfinite(idx):
            return default

        # MATLAB indices should be integer-like.
        idx_rounded = int(round(idx))

        # Reject invalid MATLAB indices such as 0 or negative.
        if idx_rounded < 1:
            return default

        return idx_rounded - 1

    # ============================================================
    # Quick sanity check
    # ============================================================

    assert local_index_0based({"idx": 1}, "idx") == 0
    assert local_index_0based({"idx": 10}, "idx") == 9
    assert local_index_0based({"idx": np.array([[5]])}, "idx") == 4
    assert local_index_0based({"idx": np.nan}, "idx") is None
    assert local_index_0based({}, "idx") is None

    print("Index helper sanity checks passed.")

    # %% [code cell 8]
    # ============================================================
    # General helper functions
    # ============================================================

    def scalar(x, default=np.nan):
        """
        Convert MATLAB scalar-like object to Python float.

        Handles:
            scalar
            array([[value]])
            array(value)
            empty / malformed values
        """

        arr = np.asarray(x).squeeze()

        if arr.size == 0:
            return default

        try:
            return float(arr.flat[0])
        except Exception:
            return default


    def get_index_0based(trial, field, default=None):
        """
        Convert MATLAB 1-based index to Python 0-based index.

        Returns:
            int index if valid
            default if missing / invalid

        Example:
            MATLAB index 1  -> Python index 0
            MATLAB index 10 -> Python index 9
        """

        if field not in trial:
            return default

        idx = scalar(trial[field], default=np.nan)

        if not np.isfinite(idx):
            return default

        idx_int = int(round(idx))

        # MATLAB valid indices start at 1.
        if idx_int < 1:
            return default

        return idx_int - 1


    def get_mode(trial):
        """
        Return trial mode.

        ctrHoldBump:
            0 = active
            1 = passive
        """

        if MODE_FIELD not in trial:
            return None

        mode = scalar(trial[MODE_FIELD])

        if not np.isfinite(mode):
            return None

        mode = int(round(mode))

        if mode not in [0, 1]:
            return None

        return mode


    def get_direction_value(trial):
        """
        Return raw direction value based on active/passive mode.

        active:
            direction = tgtDir

        passive:
            direction = bumpDir
        """

        mode = get_mode(trial)

        if mode is None:
            return np.nan

        if mode == 0:
            return scalar(trial.get(ACTIVE_DIR_FIELD, np.nan))

        if mode == 1:
            return scalar(trial.get(PASSIVE_DIR_FIELD, np.nan))

        return np.nan


    def canonical_direction(d):
        """
        Map a raw direction value to one of KEEP_DIRECTIONS.

        Example:
            90.00000001 -> 90.0
        """

        if not np.isfinite(d):
            return None

        d = float(d)

        # Normalize if a dataset has 360 instead of 0.
        d = d % 360.0

        for allowed in KEEP_DIRECTIONS:
            allowed_norm = float(allowed) % 360.0

            if abs(d - allowed_norm) <= DIRECTION_TOL:
                return float(allowed)

        return None


    def make_direction_map():
        """
        Direction class map:
            0   deg -> 0
            90  deg -> 1
            180 deg -> 2
            270 deg -> 3
        """

        return {
            float(direction_value): class_id
            for class_id, direction_value in enumerate(KEEP_DIRECTIONS)
        }


    def direction_to_class(d, direction_map):
        """
        Convert raw direction value to class index.

        Returns:
            class index in {0, 1, 2, 3}
            or -1 if direction is invalid / not in KEEP_DIRECTIONS
        """

        d_canon = canonical_direction(d)

        if d_canon is None:
            return -1

        return int(direction_map[d_canon])


    def make_reg_slices(example_trial):
        """
        Define which columns of y_reg belong to each output group.

        Expected for current data:
            pos       -> 2 columns
            joint_ang -> 7 columns
            force     -> 6 columns
            vel       -> 2 columns

        Output example:
            {
                "pos": (0, 2),
                "joint_ang": (2, 9),
                "force": (9, 15),
                "vel": (15, 17)
            }
        """

        reg_slices = {}
        start = 0

        for field in REG_FIELDS:
            if field not in example_trial:
                raise KeyError(f"Missing regression field in example trial: {field}")

            arr = np.asarray(example_trial[field])

            if arr.ndim == 0:
                raise ValueError(f"Regression field {field} is scalar, expected time-series array.")

            if arr.ndim == 1:
                dim = 1
            else:
                # Expected layout: time × feature_dim
                dim = arr.shape[1]

            reg_slices[field] = (start, start + dim)
            start += dim

        return reg_slices


    def get_y_reg_window(trial, start, end):
        """
        Build regression target matrix for a fixed time window.

        Input:
            trial
            start, end:
                Python 0-based time indices
                end is exclusive

        Output:
            y_reg_window:
                time × total_reg_dim

            or None if the requested window is not valid.
        """

        arrays = []

        for field in REG_FIELDS:
            if field not in trial:
                return None

            arr = np.asarray(trial[field], dtype=np.float32)

            if arr.ndim == 0:
                return None

            if arr.ndim == 1:
                arr = arr[:, None]

            arrays.append(arr)

        T_min = min(arr.shape[0] for arr in arrays)

        if start < 0:
            return None

        if end > T_min:
            return None

        if end <= start:
            return None

        windowed_arrays = [
            arr[start:end]
            for arr in arrays
        ]

        return np.concatenate(windowed_arrays, axis=1)


    def get_trial_group_id(trial, fallback_index=None):
        """
        Return a stable trial identifier for leakage-safe splitting.

        Priority:
            1. original_trial_index if available
            2. trialID if available
            3. fallback_index

        This is useful later for K-fold grouping.
        """

        if "original_trial_index" in trial:
            value = scalar(trial["original_trial_index"])
            if np.isfinite(value):
                return int(round(value))

        if TRIAL_ID_FIELD in trial:
            value = scalar(trial[TRIAL_ID_FIELD])
            if np.isfinite(value):
                return int(round(value))

        if fallback_index is not None:
            return int(fallback_index)

        return None

    # ============================================================
    # Helper sanity checks
    # ============================================================

    assert get_index_0based({"idx": 1}, "idx") == 0
    assert get_index_0based({"idx": 10}, "idx") == 9
    assert get_index_0based({"idx": np.array([[5]])}, "idx") == 4
    assert get_index_0based({"idx": 0}, "idx") is None
    assert get_index_0based({"idx": np.nan}, "idx") is None
    assert get_index_0based({}, "idx") is None

    direction_map = make_direction_map()
    assert direction_to_class(0.0, direction_map) == 0
    assert direction_to_class(90.0, direction_map) == 1
    assert direction_to_class(180.0, direction_map) == 2
    assert direction_to_class(270.0, direction_map) == 3
    assert direction_to_class(360.0, direction_map) == 0

    print("General helper sanity checks passed.")

    # %% [code cell 9]
    # ============================================================
    # Fixed-window extraction around movement onset
    # ============================================================

    def crop_trial_to_fixed_window(trial, direction_map, original_trial_index=None):
        """
        Extract a fixed time window relative to movement onset.

        The window is defined by:
            WINDOW_START_MS to WINDOW_END_MS

        relative to:
            trial[ONSET_FIELD]

        Returns:
            item dictionary with:
                X_raw:      time × n_neurons
                y_reg_raw:  time × total_reg_dim
                direction:  class label in {0, 1, 2, 3}
                mode:       0 = active, 1 = passive
                trial_id
                original_trial_index
                bin_size

            or:
                None if the trial is invalid.

        Important:
            X_raw remains raw spike counts here.
            Spike transforms such as sqrt are applied later in preprocessing/scaling.
        """

        # ------------------------------------------------------------
        # Mode
        # ------------------------------------------------------------
        mode = get_mode(trial)

        if mode is None:
            return None

        # ------------------------------------------------------------
        # Direction label
        # ------------------------------------------------------------
        d_raw = get_direction_value(trial)
        d_class = direction_to_class(d_raw, direction_map)

        if d_class < 0:
            return None

        d_canon = canonical_direction(d_raw)

        if d_canon is None:
            return None

        # ------------------------------------------------------------
        # Bin size and movement onset
        # ------------------------------------------------------------
        if BIN_SIZE_FIELD not in trial:
            return None

        bin_size = scalar(trial[BIN_SIZE_FIELD])

        if not np.isfinite(bin_size) or bin_size <= 0:
            return None

        onset = get_index_0based(trial, ONSET_FIELD)

        if onset is None:
            return None

        # ------------------------------------------------------------
        # Convert window from ms to bins
        # ------------------------------------------------------------
        start_offset_bins = int(
            round((WINDOW_START_MS / 1000.0) / bin_size)
        )

        end_offset_bins = int(
            round((WINDOW_END_MS / 1000.0) / bin_size)
        )

        expected_T = end_offset_bins - start_offset_bins

        if expected_T <= 0:
            return None

        start = onset + start_offset_bins
        end = onset + end_offset_bins

        # ------------------------------------------------------------
        # Neural data
        # ------------------------------------------------------------
        if SPIKE_FIELD not in trial:
            return None

        X = np.asarray(trial[SPIKE_FIELD], dtype=np.float32)

        if X.ndim != 2:
            return None

        if start < 0 or end > X.shape[0]:
            return None

        X_win = X[start:end]

        if X_win.shape[0] != expected_T:
            return None

        # ------------------------------------------------------------
        # Regression targets
        # ------------------------------------------------------------
        y_win = get_y_reg_window(
            trial=trial,
            start=start,
            end=end
        )

        if y_win is None:
            return None

        if y_win.shape[0] != expected_T:
            return None

        # ------------------------------------------------------------
        # Trial ID
        # ------------------------------------------------------------
        if TRIAL_ID_FIELD not in trial:
            return None

        trial_id_value = scalar(trial[TRIAL_ID_FIELD])

        if not np.isfinite(trial_id_value):
            return None

        trial_id = int(round(trial_id_value))

        # ------------------------------------------------------------
        # Original trial index
        # ------------------------------------------------------------
        # In crop_all_sessions, this is passed explicitly as original_idx.
        # This is the safest trial-entry identifier within each session.
        if original_trial_index is None:
            original_trial_index = get_trial_group_id(
                trial,
                fallback_index=trial_id
            )

        if original_trial_index is None:
            return None

        return {
            "X_raw": X_win.astype(np.float32),
            "y_reg_raw": y_win.astype(np.float32),

            "direction": int(d_class),
            "direction_value": float(d_canon),

            "mode": int(mode),

            "trial_id": int(trial_id),
            "original_trial_index": int(original_trial_index),

            "bin_size": float(bin_size),
            "window_start_ms": float(WINDOW_START_MS),
            "window_end_ms": float(WINDOW_END_MS),
            "window_start_bin": int(start),
            "window_end_bin": int(end),
            "movement_onset_bin": int(onset),
        }


    def crop_all_sessions(sessions, direction_map, print_summary=True):
        """
        Convert all sessions to fixed-window trial items.

        Each valid item is one trial-entry cropped to:
            WINDOW_START_MS to WINDOW_END_MS relative to movement onset.

        Returns:
            cropped_sessions:
                list of sessions
                each session is a list of cropped trial items
        """

        cropped_sessions = []

        for s_id, sess in enumerate(sessions):
            cropped = []

            for original_idx, trial in enumerate(sess):
                item = crop_trial_to_fixed_window(
                    trial=trial,
                    direction_map=direction_map,
                    original_trial_index=original_idx
                )

                if item is None:
                    continue

                item["session_id"] = int(s_id)

                cropped.append(item)

            cropped_sessions.append(cropped)

            if print_summary:
                print("\n" + "=" * 80)
                print(f"Session {s_id + 1}")
                print("=" * 80)
                print("Original entries:", len(sess))
                print("Valid cropped entries:", len(cropped))
                print("Removed entries:", len(sess) - len(cropped))

                if len(cropped) > 0:
                    print("X example shape:", cropped[0]["X_raw"].shape)
                    print("y_reg example shape:", cropped[0]["y_reg_raw"].shape)

                    mode_counts = Counter(
                        item["mode"]
                        for item in cropped
                    )

                    direction_counts = np.bincount(
                        np.asarray(
                            [item["direction"] for item in cropped],
                            dtype=np.int64
                        ),
                        minlength=len(KEEP_DIRECTIONS)
                    )

                    trial_keys = [
                        (
                            item["session_id"],
                            item["original_trial_index"],
                            item["mode"]
                        )
                        for item in cropped
                    ]

                    n_unique_trial_keys = len(set(trial_keys))

                    print("mode counts:", dict(sorted(mode_counts.items())))
                    print("direction counts:", direction_counts)
                    print("unique trial-entry keys:", n_unique_trial_keys)

                    if n_unique_trial_keys != len(cropped):
                        print(
                            "WARNING: duplicate trial-entry keys detected in this session."
                        )

        return cropped_sessions

    # %% [code cell 10]
    # ============================================================
    # Normalization and array conversion
    # ============================================================

    def preprocess_spikes_for_scaler(X):
        """
        Preprocess spike counts before z-scoring.

        Current preprocessing:
            sqrt transform on spike counts if USE_SQRT_SPIKES=True

        Important:
            sqrt transform must be applied only here.
            Do not also apply sqrt inside crop_trial_to_fixed_window.
        """

        X = np.asarray(X, dtype=np.float32)

        if USE_SQRT_SPIKES:
            X = np.sqrt(np.maximum(X, 0.0))

        return X.astype(np.float32)


    def fit_x_scaler_for_session(items, train_indices):
        """
        Fit neural scaler for one session using only train items.

        Important:
            X scaler is session-specific because sessions have different neurons.
        """

        if len(train_indices) == 0:
            raise ValueError("No train indices provided for X scaler fitting.")

        X_list = []

        for idx in train_indices:
            X_raw = items[int(idx)]["X_raw"]
            X_pre = preprocess_spikes_for_scaler(X_raw)
            X_list.append(X_pre)

        X_cat = np.concatenate(X_list, axis=0)

        scaler = StandardScaler()
        scaler.fit(X_cat)

        return scaler


    def apply_x_scaler_to_items(items, x_scaler):
        """
        Apply session-specific neural scaler to all items in one session.

        Adds:
            item["X"]
        """

        scaled_items = []

        for item in items:
            X_pre = preprocess_spikes_for_scaler(item["X_raw"])
            X_scaled = x_scaler.transform(X_pre).astype(np.float32)

            new_item = dict(item)
            new_item["X"] = X_scaled

            scaled_items.append(new_item)

        return scaled_items


    def fit_y_scaler_from_train(all_train_items):
        """
        Fit behavioral output scaler using train items from all sessions.

        Important:
            y scaler is shared across sessions because y_reg has the same output
            dimensions for all sessions:
                pos + joint_ang + force + vel
        """

        if len(all_train_items) == 0:
            raise ValueError("No train items provided for y scaler fitting.")

        y_list = [
            np.asarray(item["y_reg_raw"], dtype=np.float32)
            for item in all_train_items
        ]

        y_cat = np.concatenate(y_list, axis=0)

        scaler = StandardScaler()
        scaler.fit(y_cat)

        return scaler


    def apply_y_scaler_to_items(items, y_scaler):
        """
        Apply y scaler to behavioral outputs.

        Adds:
            item["y_reg"]

        If SCALE_Y_REG=False:
            y_reg is copied without scaling.
        """

        scaled_items = []

        for item in items:
            y_raw = np.asarray(item["y_reg_raw"], dtype=np.float32)

            if SCALE_Y_REG:
                if y_scaler is None:
                    raise ValueError("SCALE_Y_REG=True but y_scaler is None.")

                y_scaled = y_scaler.transform(y_raw).astype(np.float32)
            else:
                y_scaled = y_raw.astype(np.float32)

            new_item = dict(item)
            new_item["y_reg"] = y_scaled

            scaled_items.append(new_item)

        return scaled_items


    def items_to_arrays(items):
        """
        Convert a list of processed items to numpy arrays.

        Because fixed-length windows are used:
            no padding is needed here.
            mask = all True.
            lengths = fixed window length for all trials.
        """

        if len(items) == 0:
            raise ValueError("No items to convert.")

        X = np.stack(
            [item["X"] for item in items],
            axis=0
        ).astype(np.float32)

        y_reg = np.stack(
            [item["y_reg"] for item in items],
            axis=0
        ).astype(np.float32)

        n_trials, T, _ = X.shape

        mask = np.ones(
            (n_trials, T),
            dtype=bool
        )

        lengths = np.full(
            n_trials,
            T,
            dtype=np.int64
        )

        direction = np.asarray(
            [item["direction"] for item in items],
            dtype=np.int64
        )

        direction_value = np.asarray(
            [item["direction_value"] for item in items],
            dtype=np.float32
        )

        mode = np.asarray(
            [item["mode"] for item in items],
            dtype=np.int64
        )

        session_id = np.asarray(
            [item["session_id"] for item in items],
            dtype=np.int64
        )

        trial_id = np.asarray(
            [item["trial_id"] for item in items],
            dtype=np.int64
        )

        original_trial_index = np.asarray(
            [item["original_trial_index"] for item in items],
            dtype=np.int64
        )

        group_key = np.asarray(
            [make_item_group_key(item) for item in items],
            dtype=object
        )

        bin_size = np.asarray(
            [item.get("bin_size", np.nan) for item in items],
            dtype=np.float32
        )

        window_start_ms = np.asarray(
            [item.get("window_start_ms", WINDOW_START_MS) for item in items],
            dtype=np.float32
        )

        window_end_ms = np.asarray(
            [item.get("window_end_ms", WINDOW_END_MS) for item in items],
            dtype=np.float32
        )

        return {
            "X": X,
            "y_reg": y_reg,
            "mask": mask,
            "lengths": lengths,

            "direction": direction,
            "direction_value": direction_value,
            "mode": mode,

            "session_id": session_id,
            "trial_id": trial_id,
            "original_trial_index": original_trial_index,
            "group_key": group_key,

            "bin_size": bin_size,
            "window_start_ms": window_start_ms,
            "window_end_ms": window_end_ms,
        }

    # %% [code cell 11]
    # ============================================================
    # Build windowed dataset from cropped trial-entries and predefined splits
    # ============================================================

    def find_example_trial_for_reg_slices(sessions):
        """
        Find first trial that contains all regression fields.
        """

        for sess in sessions:
            for trial in sess:
                if all(field in trial for field in REG_FIELDS):
                    return trial

        raise ValueError("No trial found containing all REG_FIELDS.")


    def build_cropped_projection_base(
        sessions,
        print_summary=True
    ):
        """
        Build the base cropped dataset without train/val/test splitting.

        This function does NOT create train/val/test splits.
        It only creates:
            - direction_map
            - reg_slices
            - cropped_sessions

        This is the correct base for:
            fixed hold-out test
            development train/validation K-fold
        """

        direction_map = make_direction_map()

        example_trial = find_example_trial_for_reg_slices(sessions)
        reg_slices = make_reg_slices(example_trial)

        if print_summary:
            print("Direction map:", direction_map)
            print("Regression slices:", reg_slices)
            print("Window:", WINDOW_START_MS, "to", WINDOW_END_MS, "ms")
            print("Split protocol:")
            print("  Fixed hold-out test:", HOLDOUT_TEST_SIZE)
            print("  Development K-fold:", N_SPLITS, "folds")
            print("  Folds to run now:", N_FOLDS_TO_RUN)

        cropped_sessions = crop_all_sessions(
            sessions=sessions,
            direction_map=direction_map,
            print_summary=print_summary
        )

        processed_base = {
            "direction_map": direction_map,
            "keep_directions": KEEP_DIRECTIONS,
            "reg_slices": reg_slices,

            "window_start_ms": float(WINDOW_START_MS),
            "window_end_ms": float(WINDOW_END_MS),

            "holdout_test_size": float(HOLDOUT_TEST_SIZE),
            "n_splits": int(N_SPLITS),
            "n_repeats": int(N_REPEATS_TO_RUN),
            "kfold_base_random_state": int(KFOLD_BASE_RANDOM_STATE),

            "use_sqrt_spikes": USE_SQRT_SPIKES,
            "scale_y_reg": SCALE_Y_REG,

            "cropped_sessions": cropped_sessions,
        }

        return processed_base


    def build_dataset_from_cropped_splits(
        cropped_sessions,
        splits_by_session,
        reg_slices,
        direction_map,
        print_summary=True,
        split_names=("train", "val"),
    ):
        """
        Build processed arrays from already-cropped trial entries and predefined splits.

        For this baseline development notebook, split_names must be ("train", "val").
        The fixed hold-out indices are retained in the fold metadata only to reproduce
        the original development folds; hold-out samples are not transformed, loaded,
        or passed through the model.

        Leakage rules:
            X scalers are fitted only on TRAIN items of each session.
            The shared Y scaler is fitted only on TRAIN items across all sessions.
        """

        split_names = tuple(split_names)
        if split_names != ("train", "val"):
            raise ValueError(
                "This baseline development notebook permits only split_names=('train', 'val')."
            )

        processed = {
            "direction_map": direction_map,
            "keep_directions": KEEP_DIRECTIONS,
            "reg_slices": reg_slices,
            "window_start_ms": float(WINDOW_START_MS),
            "window_end_ms": float(WINDOW_END_MS),
            "holdout_test_size": float(HOLDOUT_TEST_SIZE),
            "n_splits": int(N_SPLITS),
            "n_repeats": int(N_REPEATS_TO_RUN),
            "kfold_base_random_state": int(KFOLD_BASE_RANDOM_STATE),
            "use_sqrt_spikes": USE_SQRT_SPIKES,
            "scale_y_reg": SCALE_Y_REG,
            "processed_split_names": list(split_names),
            "sessions": [],
            "y_scaler": None,
        }

        data_items_by_session = {name: [] for name in split_names}
        all_train_items_for_y_scaler = []

        for s_id, items_raw in enumerate(cropped_sessions):
            if len(items_raw) == 0:
                raise ValueError(f"No cropped items found for Session {s_id + 1}.")

            splits = splits_by_session[s_id]
            for split_name in split_names:
                if split_name not in splits:
                    raise KeyError(
                        f"Missing split '{split_name}' for Session {s_id + 1}."
                    )

            if len(splits["train"]) == 0:
                raise ValueError(
                    f"No train items for Session {s_id + 1}. Cannot fit X scaler."
                )

            x_scaler = fit_x_scaler_for_session(
                items=items_raw,
                train_indices=splits["train"],
            )

            split_counts = {}
            for split_name in split_names:
                selected_raw_items = [
                    items_raw[int(i)]
                    for i in splits[split_name]
                ]
                selected_scaled_items = apply_x_scaler_to_items(
                    items=selected_raw_items,
                    x_scaler=x_scaler,
                )
                data_items_by_session[split_name].append(selected_scaled_items)
                split_counts[split_name] = int(len(selected_scaled_items))

            all_train_items_for_y_scaler.extend(
                data_items_by_session["train"][-1]
            )

            session_info = {
                "session_id": int(s_id),
                "splits": {
                    name: np.asarray(splits[name], dtype=np.int64)
                    for name in split_names
                },
                "x_scaler": x_scaler,
                "n_entries_cropped": int(len(items_raw)),
                "n_neurons": int(items_raw[0]["X_raw"].shape[1]),
                "window_bins": int(items_raw[0]["X_raw"].shape[0]),
                "split_method": splits.get("method", "predefined"),
                **{f"n_{name}": count for name, count in split_counts.items()},
            }
            processed["sessions"].append(session_info)

            if print_summary:
                print(f"\nSession {s_id + 1} processed")
                print("n_neurons:", session_info["n_neurons"])
                print("window_bins:", session_info["window_bins"])
                print("processed splits:", split_counts)

        if SCALE_Y_REG:
            y_scaler = fit_y_scaler_from_train(
                all_train_items=all_train_items_for_y_scaler
            )
        else:
            y_scaler = None
        processed["y_scaler"] = y_scaler

        data_by_session = {name: [] for name in split_names}
        for split_name in split_names:
            for s_id in range(len(cropped_sessions)):
                items = data_items_by_session[split_name][s_id]
                if len(items) == 0:
                    raise ValueError(
                        f"Empty {split_name} split for Session {s_id + 1}."
                    )
                items = apply_y_scaler_to_items(
                    items=items,
                    y_scaler=y_scaler,
                )
                data_by_session[split_name].append(items_to_arrays(items))

        if set(data_by_session) != {"train", "val"}:
            raise RuntimeError("Hold-out data entered the development preprocessing path.")

        return processed, data_by_session

    # %% [code cell 12]
    # ============================================================
    # Build cropped base dataset only
    # No train/val/test split is created here
    # ============================================================

    processed_base = build_cropped_projection_base(
        sessions=sessions,
        print_summary=True
    )

    cropped_sessions = processed_base["cropped_sessions"]
    direction_map = processed_base["direction_map"]
    reg_slices = processed_base["reg_slices"]

    REG_SLICES = reg_slices

    print("REG_SLICES:", REG_SLICES)
    print("Cropped sessions:", [len(sess) for sess in cropped_sessions])

    # %% [code cell 13]
    # ============================================================
    # Fixed hold-out + fresh repeated five-fold development splits
    # Protocol:
    #   10% fixed hold-out test
    #   90% development
    #   Build one complete five-fold split for each requested fresh repeat
    # ============================================================

    from sklearn.model_selection import (
        StratifiedShuffleSplit,
        GroupShuffleSplit,
        StratifiedGroupKFold,
    )

    # ------------------------------------------------------------
    # Trial-entry catalog
    # ------------------------------------------------------------

    def make_item_group_key(item):
        """
        Leakage-safe group key for one cropped trial-entry.

        All expanded lagged time-bin samples from this trial-entry
        must remain in the same split.
        """

        session_id = int(item["session_id"])
        mode = int(item["mode"])

        if "original_trial_index" in item:
            trial_key = int(item["original_trial_index"])
            key_type = "orig"
        else:
            trial_key = int(item["trial_id"])
            key_type = "trialID"

        return f"S{session_id}_{key_type}{trial_key}_M{mode}"


    def make_item_strat_label(item):
        """Stratification label: session × mode × direction."""

        session_id = int(item["session_id"])
        mode = int(item["mode"])
        direction = int(item["direction"])

        return f"S{session_id}_M{mode}_D{direction}"


    def build_cv_catalog_from_cropped_sessions(cropped_sessions):
        """Build one catalog row per cropped trial-entry."""

        rows = []

        for s_id, items in enumerate(cropped_sessions):
            for item_idx, item in enumerate(items):
                rows.append({
                    "catalog_idx": len(rows),
                    "session_id": int(s_id),
                    "item_idx": int(item_idx),
                    "group_key": make_item_group_key(item),
                    "strat_label": make_item_strat_label(item),
                    "mode": int(item["mode"]),
                    "direction": int(item["direction"]),
                    "trial_id": int(item["trial_id"]),
                    "original_trial_index": int(item["original_trial_index"]),
                })

        catalog = pd.DataFrame(rows)

        if len(catalog) == 0:
            raise ValueError("Empty catalog. No cropped trial-entries found.")

        print("\nCV CATALOG")
        print("=" * 80)
        print("Total trial-entries:", len(catalog))
        print("Unique group keys:", catalog["group_key"].nunique())

        if catalog["group_key"].nunique() != len(catalog):
            print(
                "WARNING: repeated group keys found. "
                "Group-safe splitting will keep them together."
            )

        return catalog


    def catalog_indices_to_splits_by_session(
        catalog,
        train_idx,
        val_idx,
        test_idx,
        n_sessions,
    ):
        """Convert flat catalog indices into per-session item indices."""

        split_indices = {
            "train": np.asarray(train_idx, dtype=np.int64),
            "val": np.asarray(val_idx, dtype=np.int64),
            "test": np.asarray(test_idx, dtype=np.int64),
        }

        splits_by_session = []

        for s_id in range(n_sessions):
            session_splits = {}

            for split_name, idx in split_indices.items():
                split_df = catalog.iloc[idx]
                local_idx = split_df.loc[
                    split_df["session_id"] == s_id,
                    "item_idx",
                ].to_numpy(dtype=np.int64)
                session_splits[split_name] = np.sort(local_idx)

            session_splits["method"] = (
                "fixed_holdout_repeated_development_kfold"
            )
            splits_by_session.append(session_splits)

        return splits_by_session


    # ------------------------------------------------------------
    # Fixed 10% hold-out split
    # ------------------------------------------------------------

    def build_fixed_holdout_split(
        cropped_sessions,
        holdout_size=0.10,
        random_state=42,
    ):
        """
        Split all trial-entries into:
            development = 90%
            fixed hold-out test = 10%

        Hold-out is separated before any train/validation CV.
        """

        catalog = build_cv_catalog_from_cropped_sessions(cropped_sessions)

        group_table = (
            catalog
            .groupby("group_key")
            .agg(strat_label=("strat_label", "first"))
            .reset_index()
        )

        group_keys = group_table["group_key"].to_numpy()
        strat_labels = group_table["strat_label"].to_numpy()

        try:
            splitter = StratifiedShuffleSplit(
                n_splits=1,
                test_size=holdout_size,
                random_state=random_state,
            )
            dev_group_pos, holdout_group_pos = next(
                splitter.split(
                    np.zeros(len(group_table)),
                    strat_labels,
                )
            )
            split_method = "stratified_holdout"

        except Exception as exc:
            print("WARNING: Stratified hold-out split failed.")
            print("Reason:", exc)
            print("Using GroupShuffleSplit instead.")

            splitter = GroupShuffleSplit(
                n_splits=1,
                test_size=holdout_size,
                random_state=random_state,
            )
            dev_group_pos, holdout_group_pos = next(
                splitter.split(
                    np.zeros(len(group_table)),
                    groups=group_keys,
                )
            )
            split_method = "group_holdout"

        dev_groups = set(group_keys[dev_group_pos])
        holdout_groups = set(group_keys[holdout_group_pos])

        assert dev_groups.isdisjoint(holdout_groups)

        dev_idx = catalog.index[
            catalog["group_key"].isin(dev_groups)
        ].to_numpy(dtype=np.int64)

        holdout_idx = catalog.index[
            catalog["group_key"].isin(holdout_groups)
        ].to_numpy(dtype=np.int64)

        print("\nFIXED HOLD-OUT SPLIT")
        print("=" * 80)
        print("Method:", split_method)
        print("Total trial-entries:", len(catalog))
        print("Development trial-entries:", len(dev_idx))
        print("Fixed hold-out trial-entries:", len(holdout_idx))
        print("Hold-out ratio:", len(holdout_idx) / len(catalog))

        return catalog, dev_idx, holdout_idx


    # ------------------------------------------------------------
    # One repeated five-fold split inside development
    # ------------------------------------------------------------

    def build_dev_train_val_folds_for_repeat(
        cropped_sessions,
        catalog,
        dev_idx,
        holdout_idx,
        repeat_id,
        n_splits=5,
        random_state=42,
    ):
        """
        Build all five train/validation folds for one repeat.

        For every fold:
            train = 4/5 of development
            val   = 1/5 of development
            test  = fixed hold-out indices, stored but never evaluated here
        """

        repeat_id = int(repeat_id)
        if repeat_id < 1:
            raise ValueError("repeat_id must be positive.")

        dev_idx = np.asarray(dev_idx, dtype=np.int64)
        holdout_idx = np.asarray(holdout_idx, dtype=np.int64)

        dev_catalog = catalog.iloc[dev_idx].copy()
        y = dev_catalog["strat_label"].to_numpy()
        groups = dev_catalog["group_key"].to_numpy()
        X_dummy = np.zeros(len(dev_catalog))

        split_seed = int(random_state + repeat_id * 1000)
        splitter = StratifiedGroupKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=split_seed,
        )

        n_sessions = len(cropped_sessions)
        cv_folds = []

        for fold_id, (train_pos, val_pos) in enumerate(
            splitter.split(X_dummy, y, groups),
            start=1,
        ):
            train_idx = dev_idx[train_pos]
            val_idx = dev_idx[val_pos]
            test_idx = holdout_idx

            splits_by_session = catalog_indices_to_splits_by_session(
                catalog=catalog,
                train_idx=train_idx,
                val_idx=val_idx,
                test_idx=test_idx,
                n_sessions=n_sessions,
            )

            training_seed = int(
                random_state + repeat_id * 1000 + fold_id
            )

            cv_folds.append({
                "repeat_id": repeat_id,
                "fold_id": int(fold_id),
                "global_run_id": int(repeat_id * 100 + fold_id),
                "split_seed": split_seed,
                "seed": training_seed,
                "split_type": "development_repeated_cv",
                "catalog": catalog,
                "train_idx": np.asarray(train_idx, dtype=np.int64),
                "val_idx": np.asarray(val_idx, dtype=np.int64),
                "test_idx": np.asarray(test_idx, dtype=np.int64),
                "dev_idx": dev_idx,
                "holdout_idx": holdout_idx,
                "splits_by_session": splits_by_session,
            })

        assert len(cv_folds) == n_splits
        return cv_folds


    # ------------------------------------------------------------
    # Leakage checks
    # ------------------------------------------------------------

    def check_cv_fold_leakage(fold):
        """Check no trial-entry group overlap across train/val/test."""

        catalog = fold["catalog"]

        train_groups = set(catalog.iloc[fold["train_idx"]]["group_key"])
        val_groups = set(catalog.iloc[fold["val_idx"]]["group_key"])
        test_groups = set(catalog.iloc[fold["test_idx"]]["group_key"])

        return {
            "train_val_overlap": len(train_groups & val_groups),
            "train_test_overlap": len(train_groups & test_groups),
            "val_test_overlap": len(val_groups & test_groups),
            "n_train_groups": len(train_groups),
            "n_val_groups": len(val_groups),
            "n_test_groups": len(test_groups),
        }


    def audit_single_repeat_cv_with_fixed_holdout(
        catalog,
        dev_idx,
        holdout_idx,
        cv_folds,
        n_splits,
        repeat_id,
    ):
        """Audit one complete five-fold repeat with a fixed hold-out."""

        dev_groups = set(catalog.iloc[dev_idx]["group_key"])
        holdout_groups = set(catalog.iloc[holdout_idx]["group_key"])

        assert dev_groups.isdisjoint(holdout_groups)
        assert len(cv_folds) == n_splits
        assert {int(fold["fold_id"]) for fold in cv_folds} == set(
            range(1, n_splits + 1)
        )
        assert {int(fold["repeat_id"]) for fold in cv_folds} == {
            int(repeat_id)
        }

        validation_group_counts = Counter()

        print("\nAUDIT: FIXED HOLD-OUT + ONE COMPLETE FRESH DEVELOPMENT REPEAT")
        print("=" * 110)
        print("Total trial-entries:", len(catalog))
        print("Development trial-entries:", len(dev_idx))
        print("Hold-out trial-entries:", len(holdout_idx))
        print("Repeat:", repeat_id)
        print("n_splits:", n_splits)

        for fold in cv_folds:
            leak = check_cv_fold_leakage(fold)
            assert leak["train_val_overlap"] == 0
            assert leak["train_test_overlap"] == 0
            assert leak["val_test_overlap"] == 0

            fold_holdout_groups = set(
                catalog.iloc[fold["test_idx"]]["group_key"]
            )
            assert fold_holdout_groups == holdout_groups

            fold_train_groups = set(
                catalog.iloc[fold["train_idx"]]["group_key"]
            )
            fold_val_groups = set(
                catalog.iloc[fold["val_idx"]]["group_key"]
            )
            assert fold_train_groups | fold_val_groups == dev_groups

            validation_group_counts.update(fold_val_groups)

            print(
                f"Repeat {fold['repeat_id']} | Fold {fold['fold_id']} | "
                f"train={len(fold['train_idx'])} | "
                f"val={len(fold['val_idx'])} | "
                f"seed={fold['seed']} | leakage=0"
            )

        # In one complete K-fold repeat, every development group must appear
        # in validation exactly once.
        assert set(validation_group_counts) == dev_groups
        assert set(validation_group_counts.values()) == {1}

        print("OK: all development groups appear in validation exactly once.")
        print("OK: fixed hold-out remains isolated and identical across folds.")

    # %% [code cell 14]
    # ============================================================
    # Build the exact fixed hold-out and 5×5 Development folds
    # ============================================================

    catalog_all, dev_idx, holdout_idx = build_fixed_holdout_split(
        cropped_sessions=cropped_sessions,
        holdout_size=HOLDOUT_TEST_SIZE,
        random_state=KFOLD_BASE_RANDOM_STATE,
    )

    cv_folds = []

    for repeat_id in REPEAT_IDS:
        repeat_folds = build_dev_train_val_folds_for_repeat(
            cropped_sessions=cropped_sessions,
            catalog=catalog_all,
            dev_idx=dev_idx,
            holdout_idx=holdout_idx,
            repeat_id=repeat_id,
            n_splits=N_SPLITS,
            random_state=KFOLD_BASE_RANDOM_STATE,
        )

        audit_single_repeat_cv_with_fixed_holdout(
            catalog=catalog_all,
            dev_idx=dev_idx,
            holdout_idx=holdout_idx,
            cv_folds=repeat_folds,
            n_splits=N_SPLITS,
            repeat_id=repeat_id,
        )

        cv_folds.extend(repeat_folds)

    assert len(cv_folds) == 25
    assert len(dev_idx) == 2422
    assert len(holdout_idx) == 270

    REG_SLICES = reg_slices
    Y_SCALER = None

    print("REG_SLICES:", REG_SLICES)
    print("LAG_BINS:", LAG_BINS)
    print("Development entries:", len(dev_idx))
    print("Fixed hold-out entries:", len(holdout_idx))

    # %% [code cell 15]
    # ============================================================
    # Artifact, hashing, and split-membership helpers
    # ============================================================

    def json_safe(value):
        if isinstance(value, dict):
            return {
                str(key): json_safe(item)
                for key, item in value.items()
            }
        if isinstance(value, (list, tuple)):
            return [json_safe(item) for item in value]
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, Path):
            return str(value)
        return value


    def stable_json_hash(payload):
        text = json.dumps(
            json_safe(payload),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        return hashlib.sha256(text.encode("utf-8")).hexdigest()


    def sha256_file(path, chunk_size=1024 * 1024):
        digest = hashlib.sha256()
        with Path(path).open("rb") as file:
            for chunk in iter(lambda: file.read(chunk_size), b""):
                digest.update(chunk)
        return digest.hexdigest()


    def hash_group_keys(keys):
        return hashlib.sha256(
            "\n".join(sorted(map(str, keys))).encode("utf-8")
        ).hexdigest()


    def atomic_json_dump(payload, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(
                json_safe(payload),
                indent=2,
                sort_keys=True,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        temporary.replace(path)


    def atomic_csv_dump(frame, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        frame.to_csv(temporary, index=False)
        temporary.replace(path)


    def atomic_npz_dump(path, **arrays):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".tmp.npz")
        np.savez_compressed(temporary, **arrays)
        temporary.replace(path)


    def atomic_pickle_dump(payload, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        with temporary.open("wb") as file:
            pickle.dump(payload, file, protocol=pickle.HIGHEST_PROTOCOL)
        temporary.replace(path)


    dev_keys = set(catalog_all.iloc[dev_idx]["group_key"].astype(str))
    holdout_keys = set(catalog_all.iloc[holdout_idx]["group_key"].astype(str))

    DEVELOPMENT_HASH = hash_group_keys(dev_keys)
    HOLDOUT_HASH = hash_group_keys(holdout_keys)

    assert DEVELOPMENT_HASH == EXPECTED_DEVELOPMENT_HASH, (
        "Development split does not match the final DYNAMO V2 split."
    )
    assert HOLDOUT_HASH == EXPECTED_HOLDOUT_HASH, (
        "Fixed hold-out does not match the final DYNAMO V2 split."
    )
    assert dev_keys.isdisjoint(holdout_keys)

    split_catalog = catalog_all.copy()
    split_catalog["final_split"] = "unused"
    split_catalog.loc[dev_idx, "final_split"] = "development"
    split_catalog.loc[holdout_idx, "final_split"] = "fixed_holdout"

    membership_rows = []
    split_hash_rows = []

    for fold in cv_folds:
        repeat_id = int(fold["repeat_id"])
        fold_id = int(fold["fold_id"])

        train_keys = set(
            catalog_all.iloc[fold["train_idx"]]["group_key"].astype(str)
        )
        val_keys = set(
            catalog_all.iloc[fold["val_idx"]]["group_key"].astype(str)
        )
        test_keys = set(
            catalog_all.iloc[fold["test_idx"]]["group_key"].astype(str)
        )

        assert train_keys.isdisjoint(val_keys)
        assert train_keys.isdisjoint(test_keys)
        assert val_keys.isdisjoint(test_keys)
        assert train_keys | val_keys == dev_keys
        assert test_keys == holdout_keys

        split_hash_rows.append({
            "repeat_id": repeat_id,
            "fold_id": fold_id,
            "train_hash": hash_group_keys(train_keys),
            "val_hash": hash_group_keys(val_keys),
            "holdout_hash": hash_group_keys(test_keys),
            "n_train": len(train_keys),
            "n_val": len(val_keys),
            "n_holdout": len(test_keys),
        })

        for split_name, indices in (
            ("train", fold["train_idx"]),
            ("val", fold["val_idx"]),
        ):
            selected = catalog_all.iloc[np.asarray(indices, dtype=np.int64)]
            for row in selected.itertuples(index=False):
                membership_rows.append({
                    "repeat_id": repeat_id,
                    "fold_id": fold_id,
                    "split": split_name,
                    "group_key": str(row.group_key),
                    "session_id": int(row.session_id),
                    "item_idx": int(row.item_idx),
                    "mode": int(row.mode),
                    "direction": int(row.direction),
                    "original_trial_index": int(row.original_trial_index),
                })

    SPLIT_ROOT = OUTPUT_ROOT / "splits"
    SPLIT_ROOT.mkdir(parents=True, exist_ok=True)

    atomic_csv_dump(split_catalog, SPLIT_ROOT / "trial_entry_catalog.csv")
    atomic_csv_dump(
        pd.DataFrame(membership_rows),
        SPLIT_ROOT / "cv_split_membership.csv",
    )
    atomic_csv_dump(
        pd.DataFrame(split_hash_rows),
        SPLIT_ROOT / "cv_split_hashes.csv",
    )

    print("Development SHA-256:", DEVELOPMENT_HASH)
    print("Hold-out SHA-256:", HOLDOUT_HASH)
    print("Exact DYNAMO-V2 split compatibility: PASSED")

    # %% [code cell 16]
    # ============================================================
    # Flattened lagged features and evaluation helpers
    # Extracted from the original baseline implementation, with
    # deterministic probability-based tie resolution added.
    # ============================================================

    OUTPUT_NAMES = [
        "pos_1",
        "pos_2",
        "joint_ang_1",
        "joint_ang_2",
        "joint_ang_3",
        "joint_ang_4",
        "joint_ang_5",
        "joint_ang_6",
        "joint_ang_7",
        "force_1",
        "force_2",
        "force_3",
        "moment_1",
        "moment_2",
        "moment_3",
        "vel_1",
        "vel_2",
    ]


    def build_lagged_arrays_for_session(
        session_data,
        lag_bins,
        include_mode_onehot,
        n_modes=2,
    ):
        X = np.asarray(session_data["X"], dtype=np.float32)
        Y = np.asarray(session_data["y_reg"], dtype=np.float32)
        mask = np.asarray(session_data["mask"], dtype=bool)

        direction = np.asarray(session_data["direction"], dtype=np.int64)
        mode = np.asarray(session_data["mode"], dtype=np.int64)
        trial_id = np.asarray(session_data["trial_id"], dtype=np.int64)
        original_trial_index = np.asarray(
            session_data["original_trial_index"],
            dtype=np.int64,
        )
        group_key = np.asarray(session_data["group_key"]).astype(str)

        lag_order = sorted(lag_bins, reverse=True)
        max_lag = max(lag_bins)

        X_list = []
        Y_list = []
        direction_list = []
        mode_list = []
        trial_id_list = []
        original_trial_index_list = []
        group_key_list = []
        time_bin_list = []

        n_trials, n_time_bins, _ = X.shape

        for trial_index in range(n_trials):
            for target_bin in range(max_lag, n_time_bins):
                if not mask[trial_index, target_bin]:
                    continue

                lagged_bins = []
                valid = True

                for lag in lag_order:
                    source_bin = target_bin - lag
                    if (
                        source_bin < 0
                        or not mask[trial_index, source_bin]
                    ):
                        valid = False
                        break
                    lagged_bins.append(X[trial_index, source_bin])

                if not valid:
                    continue

                feature_vector = (
                    np.stack(lagged_bins, axis=0)
                    .reshape(-1)
                    .astype(np.float32)
                )

                if include_mode_onehot:
                    mode_onehot = np.zeros(n_modes, dtype=np.float32)
                    mode_onehot[int(mode[trial_index])] = 1.0
                    feature_vector = np.concatenate(
                        [feature_vector, mode_onehot],
                        axis=0,
                    )

                X_list.append(feature_vector)
                Y_list.append(Y[trial_index, target_bin].astype(np.float32))
                direction_list.append(int(direction[trial_index]))
                mode_list.append(int(mode[trial_index]))
                trial_id_list.append(int(trial_id[trial_index]))
                original_trial_index_list.append(
                    int(original_trial_index[trial_index])
                )
                group_key_list.append(str(group_key[trial_index]))
                time_bin_list.append(int(target_bin))

        output = {
            "X_feat": np.asarray(X_list, dtype=np.float32),
            "Y": np.asarray(Y_list, dtype=np.float32),
            "direction": np.asarray(direction_list, dtype=np.int64),
            "mode": np.asarray(mode_list, dtype=np.int64),
            "trial_id": np.asarray(trial_id_list, dtype=np.int64),
            "original_trial_index": np.asarray(
                original_trial_index_list,
                dtype=np.int64,
            ),
            "group_key": np.asarray(group_key_list).astype(str),
            "time_bin": np.asarray(time_bin_list, dtype=np.int64),
        }

        if len(output["X_feat"]) == 0:
            raise ValueError("No lagged samples were generated.")

        return output


    def build_lagged_arrays_all_sessions(
        reg_data_by_session,
        split_name,
        lag_bins,
        include_mode_onehot,
    ):
        arrays = []

        for session_id, session_data in enumerate(
            reg_data_by_session[split_name]
        ):
            array = build_lagged_arrays_for_session(
                session_data=session_data,
                lag_bins=lag_bins,
                include_mode_onehot=include_mode_onehot,
                n_modes=2,
            )
            array["session_id"] = np.full(
                len(array["direction"]),
                session_id,
                dtype=np.int64,
            )
            arrays.append(array)

        return arrays


    def concat_dicts(dicts):
        if not dicts:
            raise ValueError("Cannot concatenate an empty list.")
        keys = dicts[0].keys()
        return {
            key: np.concatenate([item[key] for item in dicts], axis=0)
            for key in keys
        }


    def inverse_y(Y_scaled, y_scaler):
        return y_scaler.inverse_transform(np.asarray(Y_scaled))


    def pearson_r_1d(y_true, y_pred):
        y_true = np.asarray(y_true, dtype=np.float64)
        y_pred = np.asarray(y_pred, dtype=np.float64)
        if (
            len(y_true) < 2
            or np.std(y_true) == 0
            or np.std(y_pred) == 0
        ):
            return np.nan
        return float(np.corrcoef(y_true, y_pred)[0, 1])


    def regression_metrics(Y_true, Y_pred, reg_slices):
        Y_true = np.asarray(Y_true, dtype=np.float64)
        Y_pred = np.asarray(Y_pred, dtype=np.float64)

        metrics = {}

        for group_name, (start, end) in reg_slices.items():
            metrics[group_name] = {
                "r2": float(
                    r2_score(
                        Y_true[:, start:end],
                        Y_pred[:, start:end],
                        multioutput="uniform_average",
                    )
                ),
                "rmse": float(
                    np.sqrt(
                        mean_squared_error(
                            Y_true[:, start:end],
                            Y_pred[:, start:end],
                        )
                    )
                ),
                "mae": float(
                    mean_absolute_error(
                        Y_true[:, start:end],
                        Y_pred[:, start:end],
                    )
                ),
            }

        metrics["overall"] = {
            "r2": float(
                r2_score(
                    Y_true,
                    Y_pred,
                    multioutput="uniform_average",
                )
            ),
            "rmse": float(
                np.sqrt(mean_squared_error(Y_true, Y_pred))
            ),
            "mae": float(mean_absolute_error(Y_true, Y_pred)),
        }

        return metrics


    def regression_summary(Y_true, Y_pred, mode_true, reg_slices):
        Y_true = np.asarray(Y_true)
        Y_pred = np.asarray(Y_pred)
        mode_true = np.asarray(mode_true, dtype=np.int64)

        summary = {}
        overall_metrics = regression_metrics(
            Y_true,
            Y_pred,
            reg_slices,
        )

        for group_name, values in overall_metrics.items():
            summary[f"{group_name}_r2"] = values["r2"]
            summary[f"{group_name}_rmse"] = values["rmse"]
            summary[f"{group_name}_mae"] = values["mae"]

        for mode_value, mode_name in ((0, "active"), (1, "passive")):
            indices = np.where(mode_true == mode_value)[0]
            if len(indices) == 0:
                raise ValueError(f"No {mode_name} samples.")
            mode_metrics = regression_metrics(
                Y_true[indices],
                Y_pred[indices],
                reg_slices,
            )
            for group_name, values in mode_metrics.items():
                summary[f"{mode_name}_{group_name}_r2"] = values["r2"]
                summary[f"{mode_name}_{group_name}_rmse"] = values["rmse"]
                summary[f"{mode_name}_{group_name}_mae"] = values["mae"]

        summary["mode_balanced_overall_r2"] = 0.5 * (
            summary["active_overall_r2"]
            + summary["passive_overall_r2"]
        )
        return summary


    def validate_trial_groups(metadata, expected_samples_per_trial=40):
        frame = pd.DataFrame({
            "group_key": np.asarray(metadata["group_key"]).astype(str),
            "direction": np.asarray(metadata["direction_true"], dtype=np.int64),
            "mode": np.asarray(metadata["mode_true"], dtype=np.int64),
            "time_bin": np.asarray(metadata["time_bin"], dtype=np.int64),
        })

        size = frame.groupby("group_key").size()
        label_counts = frame.groupby("group_key")["direction"].nunique()
        mode_counts = frame.groupby("group_key")["mode"].nunique()
        time_lists = frame.groupby("group_key")["time_bin"].apply(
            lambda values: tuple(sorted(map(int, values)))
        )

        expected_bins = tuple(range(20, 60))

        assert set(size.unique()) == {expected_samples_per_trial}
        assert set(label_counts.unique()) == {1}
        assert set(mode_counts.unique()) == {1}
        assert all(value == expected_bins for value in time_lists)

        return {
            "n_trials": int(len(size)),
            "samples_per_trial": int(expected_samples_per_trial),
        }


    def aggregate_trial_direction(
        direction_true,
        direction_proba,
        group_key,
        mode_true,
        session_id,
        expected_samples_per_trial=40,
        n_classes=4,
    ):
        direction_true = np.asarray(direction_true, dtype=np.int64)
        direction_proba = np.asarray(direction_proba, dtype=np.float64)
        group_key = np.asarray(group_key).astype(str)
        mode_true = np.asarray(mode_true, dtype=np.int64)
        session_id = np.asarray(session_id, dtype=np.int64)

        if direction_proba.shape != (len(direction_true), n_classes):
            raise ValueError("Direction probability shape mismatch.")

        sample_pred = np.argmax(direction_proba, axis=1).astype(np.int64)

        rows = []
        tie_count = 0

        for key in sorted(np.unique(group_key)):
            indices = np.where(group_key == key)[0]

            if len(indices) != expected_samples_per_trial:
                raise RuntimeError(
                    f"{key}: expected {expected_samples_per_trial} samples, "
                    f"found {len(indices)}."
                )

            true_values = np.unique(direction_true[indices])
            mode_values = np.unique(mode_true[indices])
            session_values = np.unique(session_id[indices])

            if len(true_values) != 1:
                raise RuntimeError(f"{key}: mixed direction labels.")
            if len(mode_values) != 1:
                raise RuntimeError(f"{key}: mixed mode labels.")
            if len(session_values) != 1:
                raise RuntimeError(f"{key}: mixed session identifiers.")

            vote_counts = np.bincount(
                sample_pred[indices],
                minlength=n_classes,
            )
            winning_count = vote_counts.max()
            tied_classes = np.flatnonzero(vote_counts == winning_count)

            if len(tied_classes) == 1:
                predicted_class = int(tied_classes[0])
                tie_resolved = False
            else:
                tie_count += 1
                tied_probability_sums = direction_proba[
                    indices
                ][:, tied_classes].sum(axis=0)
                best_probability = tied_probability_sums.max()
                probability_ties = tied_classes[
                    np.isclose(
                        tied_probability_sums,
                        best_probability,
                        rtol=0.0,
                        atol=1e-12,
                    )
                ]
                predicted_class = int(np.min(probability_ties))
                tie_resolved = True

            rows.append({
                "group_key": str(key),
                "session_id": int(session_values[0]),
                "mode": int(mode_values[0]),
                "direction_true": int(true_values[0]),
                "direction_pred": predicted_class,
                "tie_resolved": bool(tie_resolved),
            })

        trial_frame = pd.DataFrame(rows)
        accuracy = float(
            accuracy_score(
                trial_frame["direction_true"],
                trial_frame["direction_pred"],
            )
        )
        balanced_accuracy = float(
            balanced_accuracy_score(
                trial_frame["direction_true"],
                trial_frame["direction_pred"],
            )
        )

        return {
            "trial_frame": trial_frame,
            "accuracy": accuracy,
            "balanced_accuracy": balanced_accuracy,
            "tie_count": int(tie_count),
            "sample_accuracy": float(
                accuracy_score(direction_true, sample_pred)
            ),
        }

    # %% [code cell 17]
    # ============================================================
    # The two extracted PLS/logistic baseline families
    # ============================================================

    class ConstantClassifier:
        def __init__(self, constant_class, n_classes=4):
            self.constant_class = int(constant_class)
            self.classes_ = np.asarray([self.constant_class], dtype=np.int64)
            self.n_classes = int(n_classes)

        def predict(self, X):
            return np.full(
                len(X),
                self.constant_class,
                dtype=np.int64,
            )

        def predict_proba(self, X):
            probability = np.zeros(
                (len(X), 1),
                dtype=np.float64,
            )
            probability[:, 0] = 1.0
            return probability


    def family_uses_mode_onehot(family):
        if family == "mode_informed":
            return True
        if family == "mode_specific":
            return False
        raise ValueError(f"Unknown baseline family: {family}")


    def valid_pls_grid(train_arrays, family, grid):
        valid = []

        for n_components in grid:
            candidate_valid = True

            for array in train_arrays:
                X = array["X_feat"]

                if family == "mode_informed":
                    subsets = [np.arange(len(X))]
                elif family == "mode_specific":
                    subsets = [
                        np.where(array["mode"] == mode_value)[0]
                        for mode_value in (0, 1)
                    ]
                else:
                    raise ValueError(f"Unknown family: {family}")

                for indices in subsets:
                    if len(indices) < 2:
                        candidate_valid = False
                        break

                    maximum = min(
                        len(indices) - 1,
                        X.shape[1],
                    )
                    if int(n_components) > maximum:
                        candidate_valid = False
                        break

                if not candidate_valid:
                    break

            if candidate_valid:
                valid.append(int(n_components))

        return valid


    def fit_pls_models(
        train_arrays,
        family,
        n_components,
        scale=False,
    ):
        session_models = []

        for session_id, array in enumerate(train_arrays):
            X = array["X_feat"]
            Y = array["Y"]
            mode = array["mode"]

            if family == "mode_informed":
                model = PLSRegression(
                    n_components=int(n_components),
                    scale=bool(scale),
                )
                model.fit(X, Y)
                session_models.append(model)

            elif family == "mode_specific":
                models_by_mode = {}
                for mode_value in (0, 1):
                    indices = np.where(mode == mode_value)[0]
                    if len(indices) < 2:
                        raise ValueError(
                            f"Session {session_id + 1}, mode {mode_value}: "
                            "insufficient samples."
                        )
                    model = PLSRegression(
                        n_components=int(n_components),
                        scale=bool(scale),
                    )
                    model.fit(X[indices], Y[indices])
                    models_by_mode[mode_value] = model
                session_models.append(models_by_mode)

            else:
                raise ValueError(f"Unknown family: {family}")

        return session_models


    def predict_pls_models(
        models,
        arrays,
        family,
        y_scaler,
    ):
        prediction_dicts = []

        for session_id, array in enumerate(arrays):
            X = array["X_feat"]
            Y_true_scaled = array["Y"]
            mode = array["mode"]

            if family == "mode_informed":
                Y_pred_scaled = models[session_id].predict(X)

            elif family == "mode_specific":
                Y_pred_scaled = np.zeros_like(
                    Y_true_scaled,
                    dtype=np.float64,
                )
                for mode_value in (0, 1):
                    indices = np.where(mode == mode_value)[0]
                    if len(indices) == 0:
                        continue
                    Y_pred_scaled[indices] = models[
                        session_id
                    ][mode_value].predict(X[indices])

            else:
                raise ValueError(f"Unknown family: {family}")

            prediction_dicts.append({
                "Y_true_scaled": np.asarray(
                    Y_true_scaled,
                    dtype=np.float32,
                ),
                "Y_pred_scaled": np.asarray(
                    Y_pred_scaled,
                    dtype=np.float32,
                ),
                "Y_true": np.asarray(
                    inverse_y(Y_true_scaled, y_scaler),
                    dtype=np.float32,
                ),
                "Y_pred": np.asarray(
                    inverse_y(Y_pred_scaled, y_scaler),
                    dtype=np.float32,
                ),
                "direction_true": array["direction"],
                "mode_true": array["mode"],
                "session_id": array["session_id"],
                "trial_id": array["trial_id"],
                "original_trial_index": array[
                    "original_trial_index"
                ],
                "group_key": array["group_key"],
                "time_bin": array["time_bin"],
            })

        return concat_dicts(prediction_dicts)


    def make_logistic_model(C):
        # Omitting an explicit `penalty` keeps this compatible with both
        # older and newer scikit-learn releases while retaining L2 behavior
        # with the lbfgs solver.
        return LogisticRegression(
            C=float(C),
            solver="lbfgs",
            max_iter=2000,
            fit_intercept=True,
        )


    def fit_logistic_models(
        train_arrays,
        family,
        C,
        n_classes=4,
    ):
        session_models = []

        for session_id, array in enumerate(train_arrays):
            X = array["X_feat"]
            y = array["direction"]
            mode = array["mode"]

            if family == "mode_informed":
                unique_classes = np.unique(y)
                if len(unique_classes) < 2:
                    model = ConstantClassifier(
                        unique_classes[0],
                        n_classes=n_classes,
                    )
                else:
                    model = make_logistic_model(C)
                    model.fit(X, y)
                session_models.append(model)

            elif family == "mode_specific":
                models_by_mode = {}
                for mode_value in (0, 1):
                    indices = np.where(mode == mode_value)[0]
                    if len(indices) == 0:
                        raise ValueError(
                            f"Session {session_id + 1}, mode {mode_value}: "
                            "no samples."
                        )

                    unique_classes = np.unique(y[indices])
                    if len(unique_classes) < 2:
                        model = ConstantClassifier(
                            unique_classes[0],
                            n_classes=n_classes,
                        )
                    else:
                        model = make_logistic_model(C)
                        model.fit(X[indices], y[indices])
                    models_by_mode[mode_value] = model

                session_models.append(models_by_mode)

            else:
                raise ValueError(f"Unknown family: {family}")

        return session_models


    def aligned_predict_proba(model, X, n_classes=4):
        raw = np.asarray(model.predict_proba(X), dtype=np.float64)
        classes = np.asarray(model.classes_, dtype=np.int64)

        full = np.zeros((len(X), n_classes), dtype=np.float64)
        full[:, classes] = raw

        row_sum = full.sum(axis=1, keepdims=True)
        if np.any(row_sum <= 0):
            raise RuntimeError("Invalid probability row.")
        full /= row_sum
        return full


    def predict_logistic_models(
        models,
        arrays,
        family,
        n_classes=4,
    ):
        prediction_dicts = []

        for session_id, array in enumerate(arrays):
            X = array["X_feat"]
            mode = array["mode"]

            if family == "mode_informed":
                probability = aligned_predict_proba(
                    models[session_id],
                    X,
                    n_classes=n_classes,
                )

            elif family == "mode_specific":
                probability = np.zeros(
                    (len(X), n_classes),
                    dtype=np.float64,
                )
                for mode_value in (0, 1):
                    indices = np.where(mode == mode_value)[0]
                    if len(indices) == 0:
                        continue
                    probability[indices] = aligned_predict_proba(
                        models[session_id][mode_value],
                        X[indices],
                        n_classes=n_classes,
                    )

            else:
                raise ValueError(f"Unknown family: {family}")

            prediction_dicts.append({
                "direction_true": array["direction"],
                "direction_proba": probability.astype(np.float32),
                "direction_pred": np.argmax(
                    probability,
                    axis=1,
                ).astype(np.int64),
                "mode_true": array["mode"],
                "session_id": array["session_id"],
                "trial_id": array["trial_id"],
                "original_trial_index": array[
                    "original_trial_index"
                ],
                "group_key": array["group_key"],
                "time_bin": array["time_bin"],
            })

        return concat_dicts(prediction_dicts)

    # %% [code cell 18]
    # ============================================================
    # Lightweight synthetic audit before the expensive 25-fold run
    # ============================================================

    def run_synthetic_baseline_audit():
        rng = np.random.default_rng(12043)
        reg_slices = {
            "pos": (0, 2),
            "joint_ang": (2, 9),
            "force": (9, 15),
            "vel": (15, 17),
        }

        train_arrays = []
        validation_arrays = []

        for session_id in range(4):
            session_train = {}
            session_validation = {}

            for target, n_samples in (
                (session_train, 160),
                (session_validation, 80),
            ):
                X = rng.normal(size=(n_samples, 12)).astype(np.float32)
                mode = np.tile([0, 1], n_samples // 2).astype(np.int64)
                direction = np.tile(
                    np.arange(4, dtype=np.int64),
                    n_samples // 4,
                )

                Y_original = np.zeros(
                    (n_samples, 17),
                    dtype=np.float32,
                )
                for output_index in range(17):
                    Y_original[:, output_index] = (
                        (0.15 + 0.01 * output_index)
                        * X[:, output_index % X.shape[1]]
                        + 0.10 * mode
                        + rng.normal(0.0, 0.05, size=n_samples)
                    )

                target.update({
                    "X_feat": X,
                    "Y_original": Y_original,
                    "direction": direction,
                    "mode": mode,
                    "trial_id": np.arange(n_samples, dtype=np.int64),
                    "original_trial_index": np.arange(
                        n_samples,
                        dtype=np.int64,
                    ),
                    "group_key": np.asarray([
                        f"S{session_id}_G{index}"
                        for index in range(n_samples)
                    ]),
                    "time_bin": np.full(
                        n_samples,
                        20,
                        dtype=np.int64,
                    ),
                    "session_id": np.full(
                        n_samples,
                        session_id,
                        dtype=np.int64,
                    ),
                })

            train_arrays.append(session_train)
            validation_arrays.append(session_validation)

        y_scaler = StandardScaler().fit(
            np.concatenate(
                [
                    array["Y_original"]
                    for array in train_arrays
                ],
                axis=0,
            )
        )

        for array in train_arrays + validation_arrays:
            array["Y"] = y_scaler.transform(
                array.pop("Y_original")
            ).astype(np.float32)

        for family in BASELINE_FAMILIES:
            pls_models = fit_pls_models(
                train_arrays=train_arrays,
                family=family,
                n_components=2,
                scale=False,
            )
            regression_prediction = predict_pls_models(
                models=pls_models,
                arrays=validation_arrays,
                family=family,
                y_scaler=y_scaler,
            )
            assert regression_prediction["Y_pred"].shape == (
                320,
                17,
            )

            logistic_models = fit_logistic_models(
                train_arrays=train_arrays,
                family=family,
                C=1.0,
                n_classes=4,
            )
            direction_prediction = predict_logistic_models(
                models=logistic_models,
                arrays=validation_arrays,
                family=family,
                n_classes=4,
            )
            assert direction_prediction["direction_proba"].shape == (
                320,
                4,
            )
            assert np.allclose(
                direction_prediction["direction_proba"].sum(axis=1),
                1.0,
                atol=1e-6,
            )

        # Deterministic tied-vote audit.
        probability = np.zeros((40, 4), dtype=np.float64)
        probability[:20, 1] = 0.51
        probability[:20, 2] = 0.49
        probability[20:, 1] = 0.40
        probability[20:, 2] = 0.60

        tied = aggregate_trial_direction(
            direction_true=np.zeros(40, dtype=np.int64),
            direction_proba=probability,
            group_key=np.asarray(["AUDIT"] * 40),
            mode_true=np.zeros(40, dtype=np.int64),
            session_id=np.zeros(40, dtype=np.int64),
            expected_samples_per_trial=40,
            n_classes=4,
        )
        assert tied["tie_count"] == 1
        assert int(
            tied["trial_frame"].iloc[0]["direction_pred"]
        ) == 2

        return {
            "families_tested": list(BASELINE_FAMILIES),
            "pls_forward_shape": [320, 17],
            "direction_probability_shape": [320, 4],
            "probability_rows_normalized": True,
            "deterministic_tie_resolution": True,
        }


    SYNTHETIC_AUDIT = run_synthetic_baseline_audit()
    print("Synthetic baseline audit: PASSED")
    print(json.dumps(SYNTHETIC_AUDIT, indent=2))

    # %% [code cell 19]
    # ============================================================
    # Run the complete candidate grid on all 25 Development folds
    # No hold-out data are transformed or predicted in this cell.
    # ============================================================

    CV_ROOT = OUTPUT_ROOT / "cv"
    CV_ROOT.mkdir(parents=True, exist_ok=True)

    CV_PROTOCOL = {
        "experiment_name": EXPERIMENT_NAME,
        "baseline_families": BASELINE_FAMILIES,
        "repeat_ids": REPEAT_IDS,
        "folds_per_repeat": N_SPLITS,
        "n_cv_folds": N_FOLDS_TO_RUN,
        "pls_grid": PLS_N_COMPONENTS_GRID,
        "logistic_C_grid": LOGISTIC_C_GRID,
        "pls_selection_metric": PLS_SELECTION_METRIC,
        "logistic_selection_metric": LOGISTIC_SELECTION_METRIC,
        "development_hash": DEVELOPMENT_HASH,
        "holdout_hash": HOLDOUT_HASH,
        "holdout_transformed_during_cv": False,
        "holdout_evaluated_during_cv": False,
    }
    CV_PROTOCOL_SHA256 = stable_json_hash(CV_PROTOCOL)
    CV_PROTOCOL["protocol_sha256"] = CV_PROTOCOL_SHA256
    atomic_json_dump(CV_PROTOCOL, OUTPUT_ROOT / "cv_protocol.json")


    def C_file_token(C):
        return f"{float(C):.0e}".replace("+", "").replace("-", "m")


    def metadata_from_prediction(prediction):
        return {
            "Y_true": np.asarray(prediction["Y_true"], dtype=np.float32),
            "direction_true": np.asarray(
                prediction["direction_true"],
                dtype=np.int64,
            ),
            "mode_true": np.asarray(
                prediction["mode_true"],
                dtype=np.int64,
            ),
            "session_id": np.asarray(
                prediction["session_id"],
                dtype=np.int64,
            ),
            "trial_id": np.asarray(
                prediction["trial_id"],
                dtype=np.int64,
            ),
            "original_trial_index": np.asarray(
                prediction["original_trial_index"],
                dtype=np.int64,
            ),
            "group_key": np.asarray(
                prediction["group_key"]
            ).astype(str),
            "time_bin": np.asarray(
                prediction["time_bin"],
                dtype=np.int64,
            ),
        }


    def run_cv_grid():
        all_pls_rows = []
        all_logistic_rows = []

        for fold_index, fold in enumerate(cv_folds, start=1):
            repeat_id = int(fold["repeat_id"])
            fold_id = int(fold["fold_id"])

            leakage = check_cv_fold_leakage(fold)
            assert leakage["train_val_overlap"] == 0
            assert leakage["train_test_overlap"] == 0
            assert leakage["val_test_overlap"] == 0

            processed_fold, fold_data = build_dataset_from_cropped_splits(
                cropped_sessions=cropped_sessions,
                splits_by_session=fold["splits_by_session"],
                reg_slices=REG_SLICES,
                direction_map=direction_map,
                print_summary=False,
                split_names=("train", "val"),
            )

            assert set(fold_data) == {"train", "val"}
            assert "test" not in fold_data

            for family in BASELINE_FAMILIES:
                include_mode_onehot = family_uses_mode_onehot(family)
                fold_pls_rows = []
                fold_logistic_rows = []

                train_arrays = build_lagged_arrays_all_sessions(
                    reg_data_by_session=fold_data,
                    split_name="train",
                    lag_bins=LAG_BINS,
                    include_mode_onehot=include_mode_onehot,
                )
                val_arrays = build_lagged_arrays_all_sessions(
                    reg_data_by_session=fold_data,
                    split_name="val",
                    lag_bins=LAG_BINS,
                    include_mode_onehot=include_mode_onehot,
                )

                n_train_samples = sum(
                    len(array["direction"])
                    for array in train_arrays
                )
                n_val_samples = sum(
                    len(array["direction"])
                    for array in val_arrays
                )

                assert n_train_samples == len(fold["train_idx"]) * 40
                assert n_val_samples == len(fold["val_idx"]) * 40

                valid_grid = valid_pls_grid(
                    train_arrays=train_arrays,
                    family=family,
                    grid=PLS_N_COMPONENTS_GRID,
                )
                if tuple(valid_grid) != PLS_N_COMPONENTS_GRID:
                    raise RuntimeError(
                        f"{family}, repeat {repeat_id}, fold {fold_id}: "
                        f"invalid PLS grid {valid_grid}."
                    )

                family_fold_root = (
                    CV_ROOT
                    / family
                    / f"repeat_{repeat_id:02d}"
                    / f"fold_{fold_id:02d}"
                )
                family_fold_root.mkdir(parents=True, exist_ok=True)

                complete_path = family_fold_root / "complete.json"
                if complete_path.exists():
                    complete = json.loads(
                        complete_path.read_text(encoding="utf-8")
                    )
                    if complete.get("protocol_sha256") != CV_PROTOCOL_SHA256:
                        raise RuntimeError(
                            f"Protocol mismatch in {family_fold_root}."
                        )
                    print(
                        f"[{fold_index:02d}/25] {family} "
                        f"repeat {repeat_id}, fold {fold_id}: already complete"
                    )
                    continue

                # Metadata are saved once and reused for all candidates.
                reference_pls = fit_pls_models(
                    train_arrays=train_arrays,
                    family=family,
                    n_components=valid_grid[0],
                    scale=PLS_INTERNAL_SCALE,
                )
                reference_prediction = predict_pls_models(
                    models=reference_pls,
                    arrays=val_arrays,
                    family=family,
                    y_scaler=processed_fold["y_scaler"],
                )
                metadata = metadata_from_prediction(reference_prediction)

                grouping = validate_trial_groups(
                    metadata,
                    expected_samples_per_trial=40,
                )
                assert grouping["n_trials"] == len(fold["val_idx"])

                atomic_npz_dump(
                    family_fold_root / "metadata.npz",
                    **metadata,
                )

                # Fit and evaluate every PLS candidate.
                for n_components in valid_grid:
                    if n_components == valid_grid[0]:
                        models = reference_pls
                        prediction = reference_prediction
                    else:
                        models = fit_pls_models(
                            train_arrays=train_arrays,
                            family=family,
                            n_components=n_components,
                            scale=PLS_INTERNAL_SCALE,
                        )
                        prediction = predict_pls_models(
                            models=models,
                            arrays=val_arrays,
                            family=family,
                            y_scaler=processed_fold["y_scaler"],
                        )

                    if not np.array_equal(
                        prediction["group_key"],
                        metadata["group_key"],
                    ):
                        raise RuntimeError("PLS prediction order mismatch.")

                    summary = regression_summary(
                        Y_true=metadata["Y_true"],
                        Y_pred=prediction["Y_pred"],
                        mode_true=metadata["mode_true"],
                        reg_slices=REG_SLICES,
                    )

                    row = {
                        "family": family,
                        "repeat_id": repeat_id,
                        "fold_id": fold_id,
                        "split_seed": int(fold["split_seed"]),
                        "n_components": int(n_components),
                        "n_train_trial_entries": int(len(fold["train_idx"])),
                        "n_val_trial_entries": int(len(fold["val_idx"])),
                        "n_train_samples": int(n_train_samples),
                        "n_val_samples": int(n_val_samples),
                        **summary,
                    }
                    all_pls_rows.append(row)
                    fold_pls_rows.append(row)

                    atomic_npz_dump(
                        family_fold_root
                        / f"pls_k_{int(n_components):03d}.npz",
                        Y_pred=np.asarray(
                            prediction["Y_pred"],
                            dtype=np.float32,
                        ),
                    )

                # Fit and evaluate every logistic candidate.
                for C in LOGISTIC_C_GRID:
                    models = fit_logistic_models(
                        train_arrays=train_arrays,
                        family=family,
                        C=C,
                        n_classes=N_DIRECTION_CLASSES,
                    )
                    prediction = predict_logistic_models(
                        models=models,
                        arrays=val_arrays,
                        family=family,
                        n_classes=N_DIRECTION_CLASSES,
                    )

                    if not np.array_equal(
                        prediction["group_key"],
                        metadata["group_key"],
                    ):
                        raise RuntimeError(
                            "Logistic prediction order mismatch."
                        )

                    trial = aggregate_trial_direction(
                        direction_true=metadata["direction_true"],
                        direction_proba=prediction["direction_proba"],
                        group_key=metadata["group_key"],
                        mode_true=metadata["mode_true"],
                        session_id=metadata["session_id"],
                        expected_samples_per_trial=40,
                        n_classes=N_DIRECTION_CLASSES,
                    )

                    logistic_row = {
                        "family": family,
                        "repeat_id": repeat_id,
                        "fold_id": fold_id,
                        "split_seed": int(fold["split_seed"]),
                        "C": float(C),
                        "n_train_trial_entries": int(len(fold["train_idx"])),
                        "n_val_trial_entries": int(len(fold["val_idx"])),
                        "sample_direction_accuracy": trial[
                            "sample_accuracy"
                        ],
                        "trial_direction_accuracy": trial["accuracy"],
                        "trial_direction_balanced_accuracy": trial[
                            "balanced_accuracy"
                        ],
                        "trial_tie_count": trial["tie_count"],
                    }
                    all_logistic_rows.append(logistic_row)
                    fold_logistic_rows.append(logistic_row)

                    atomic_npz_dump(
                        family_fold_root
                        / f"logistic_C_{C_file_token(C)}.npz",
                        direction_proba=np.asarray(
                            prediction["direction_proba"],
                            dtype=np.float32,
                        ),
                    )

                atomic_csv_dump(
                    pd.DataFrame(fold_pls_rows),
                    family_fold_root / "pls_candidate_metrics.csv",
                )
                atomic_csv_dump(
                    pd.DataFrame(fold_logistic_rows),
                    family_fold_root / "logistic_candidate_metrics.csv",
                )

                scaler_state = {
                    "x_scalers": [
                        {
                            "mean": session["x_scaler"].mean_.tolist(),
                            "scale": session["x_scaler"].scale_.tolist(),
                            "n_features": int(
                                session["x_scaler"].n_features_in_
                            ),
                        }
                        for session in processed_fold["sessions"]
                    ],
                    "y_scaler": {
                        "mean": processed_fold["y_scaler"].mean_.tolist(),
                        "scale": processed_fold["y_scaler"].scale_.tolist(),
                        "n_features": int(
                            processed_fold["y_scaler"].n_features_in_
                        ),
                    },
                    "fit_scope": "fold_training_entries_only",
                }
                atomic_json_dump(
                    scaler_state,
                    family_fold_root / "scalers.json",
                )
                atomic_json_dump(
                    {
                        "protocol_sha256": CV_PROTOCOL_SHA256,
                        "family": family,
                        "repeat_id": repeat_id,
                        "fold_id": fold_id,
                        "holdout_transformed": False,
                        "holdout_evaluated": False,
                        "completed_utc": datetime.now(
                            timezone.utc
                        ).isoformat(),
                    },
                    complete_path,
                )

                print(
                    f"[{fold_index:02d}/25] {family} "
                    f"repeat {repeat_id}, fold {fold_id}: complete"
                )

        # Merge newly computed rows with existing fold artifacts.
        return all_pls_rows, all_logistic_rows


    new_pls_rows, new_logistic_rows = run_cv_grid()
    print("New PLS candidate rows:", len(new_pls_rows))
    print("New logistic candidate rows:", len(new_logistic_rows))
    print("Hold-out transformed/evaluated during CV: NO")

    # %% [code cell 21]
    # ============================================================
    # Reconstruct pooled OOF predictions for every repeat/candidate
    # and select one global hyperparameter set per family.
    # ============================================================

    SELECTION_ROOT = OUTPUT_ROOT / "selection"
    SELECTION_ROOT.mkdir(parents=True, exist_ok=True)


    def load_npz_dict(path):
        with np.load(path, allow_pickle=False) as archive:
            return {
                key: archive[key]
                for key in archive.files
            }


    def fold_root(family, repeat_id, fold_id):
        return (
            CV_ROOT
            / family
            / f"repeat_{repeat_id:02d}"
            / f"fold_{fold_id:02d}"
        )


    def concatenate_repeat_metadata(family, repeat_id):
        pieces = []
        for fold_id in range(1, N_SPLITS + 1):
            root = fold_root(family, repeat_id, fold_id)
            complete = root / "complete.json"
            if not complete.exists():
                raise RuntimeError(f"Incomplete CV fold: {root}")
            pieces.append(load_npz_dict(root / "metadata.npz"))

        metadata = {
            key: np.concatenate(
                [piece[key] for piece in pieces],
                axis=0,
            )
            for key in pieces[0]
        }

        grouping = validate_trial_groups(
            metadata,
            expected_samples_per_trial=40,
        )
        assert grouping["n_trials"] == 2422
        assert set(metadata["group_key"].astype(str)) == dev_keys

        unique_sample_keys = np.asarray([
            f"{group}__T{int(time_bin)}"
            for group, time_bin in zip(
                metadata["group_key"],
                metadata["time_bin"],
            )
        ])
        assert len(np.unique(unique_sample_keys)) == 2422 * 40

        return metadata


    repeat_pls_rows = []
    repeat_logistic_rows = []

    for family in BASELINE_FAMILIES:
        for repeat_id in REPEAT_IDS:
            metadata = concatenate_repeat_metadata(
                family,
                repeat_id,
            )

            for n_components in PLS_N_COMPONENTS_GRID:
                prediction_pieces = []
                for fold_id in range(1, N_SPLITS + 1):
                    prediction_pieces.append(
                        load_npz_dict(
                            fold_root(
                                family,
                                repeat_id,
                                fold_id,
                            )
                            / f"pls_k_{int(n_components):03d}.npz"
                        )["Y_pred"]
                    )

                Y_pred = np.concatenate(prediction_pieces, axis=0)

                summary = regression_summary(
                    Y_true=metadata["Y_true"],
                    Y_pred=Y_pred,
                    mode_true=metadata["mode_true"],
                    reg_slices=REG_SLICES,
                )

                repeat_pls_rows.append({
                    "family": family,
                    "repeat_id": int(repeat_id),
                    "n_components": int(n_components),
                    "n_samples": int(len(Y_pred)),
                    "n_trial_entries": 2422,
                    **summary,
                })

            for C in LOGISTIC_C_GRID:
                probability_pieces = []
                for fold_id in range(1, N_SPLITS + 1):
                    probability_pieces.append(
                        load_npz_dict(
                            fold_root(
                                family,
                                repeat_id,
                                fold_id,
                            )
                            / f"logistic_C_{C_file_token(C)}.npz"
                        )["direction_proba"]
                    )

                probability = np.concatenate(
                    probability_pieces,
                    axis=0,
                )

                trial = aggregate_trial_direction(
                    direction_true=metadata["direction_true"],
                    direction_proba=probability,
                    group_key=metadata["group_key"],
                    mode_true=metadata["mode_true"],
                    session_id=metadata["session_id"],
                    expected_samples_per_trial=40,
                    n_classes=N_DIRECTION_CLASSES,
                )

                repeat_logistic_rows.append({
                    "family": family,
                    "repeat_id": int(repeat_id),
                    "C": float(C),
                    "n_samples": int(len(probability)),
                    "n_trial_entries": 2422,
                    "sample_direction_accuracy": trial[
                        "sample_accuracy"
                    ],
                    "trial_direction_accuracy": trial["accuracy"],
                    "trial_direction_balanced_accuracy": trial[
                        "balanced_accuracy"
                    ],
                    "trial_tie_count": trial["tie_count"],
                })

    repeat_pls_df = pd.DataFrame(repeat_pls_rows)
    repeat_logistic_df = pd.DataFrame(repeat_logistic_rows)

    atomic_csv_dump(
        repeat_pls_df,
        SELECTION_ROOT / "repeat_pooled_oof_pls_grid.csv",
    )
    atomic_csv_dump(
        repeat_logistic_df,
        SELECTION_ROOT / "repeat_pooled_oof_logistic_grid.csv",
    )

    pls_selection_rows = []
    logistic_selection_rows = []
    selected_hyperparameters = {}

    for family in BASELINE_FAMILIES:
        family_pls = repeat_pls_df[
            repeat_pls_df["family"] == family
        ]
        pls_table = (
            family_pls
            .groupby("n_components", as_index=False)
            .agg(
                mean_mode_balanced_overall_r2=(
                    "mode_balanced_overall_r2",
                    "mean",
                ),
                std_mode_balanced_overall_r2=(
                    "mode_balanced_overall_r2",
                    "std",
                ),
                mean_overall_r2=("overall_r2", "mean"),
                std_overall_r2=("overall_r2", "std"),
                mean_active_overall_r2=(
                    "active_overall_r2",
                    "mean",
                ),
                mean_passive_overall_r2=(
                    "passive_overall_r2",
                    "mean",
                ),
            )
            .sort_values(
                [
                    "mean_mode_balanced_overall_r2",
                    "mean_overall_r2",
                    "n_components",
                ],
                ascending=[False, False, True],
                kind="mergesort",
            )
            .reset_index(drop=True)
        )
        pls_table.insert(0, "family", family)
        pls_selection_rows.append(pls_table)

        selected_k = int(pls_table.iloc[0]["n_components"])

        family_logistic = repeat_logistic_df[
            repeat_logistic_df["family"] == family
        ]
        logistic_table = (
            family_logistic
            .groupby("C", as_index=False)
            .agg(
                mean_trial_direction_accuracy=(
                    "trial_direction_accuracy",
                    "mean",
                ),
                std_trial_direction_accuracy=(
                    "trial_direction_accuracy",
                    "std",
                ),
                mean_trial_direction_balanced_accuracy=(
                    "trial_direction_balanced_accuracy",
                    "mean",
                ),
                mean_sample_direction_accuracy=(
                    "sample_direction_accuracy",
                    "mean",
                ),
                total_tie_count=("trial_tie_count", "sum"),
            )
            .sort_values(
                [
                    "mean_trial_direction_accuracy",
                    "mean_trial_direction_balanced_accuracy",
                    "C",
                ],
                ascending=[False, False, True],
                kind="mergesort",
            )
            .reset_index(drop=True)
        )
        logistic_table.insert(0, "family", family)
        logistic_selection_rows.append(logistic_table)

        selected_C = float(logistic_table.iloc[0]["C"])

        selected_hyperparameters[family] = {
            "n_components": selected_k,
            "C": selected_C,
            "pls_selection_metric": PLS_SELECTION_METRIC,
            "logistic_selection_metric": LOGISTIC_SELECTION_METRIC,
            "pls_selection_unit": (
                "mean_across_five_repeat_level_pooled_oof_scores"
            ),
            "logistic_selection_unit": (
                "mean_across_five_repeat_level_pooled_trial_accuracies"
            ),
        }

    pls_selection_df = pd.concat(
        pls_selection_rows,
        ignore_index=True,
    )
    logistic_selection_df = pd.concat(
        logistic_selection_rows,
        ignore_index=True,
    )

    atomic_csv_dump(
        pls_selection_df,
        SELECTION_ROOT / "global_pls_selection_table.csv",
    )
    atomic_csv_dump(
        logistic_selection_df,
        SELECTION_ROOT / "global_logistic_selection_table.csv",
    )
    atomic_json_dump(
        selected_hyperparameters,
        SELECTION_ROOT / "selected_hyperparameters.json",
    )

    # Save selected OOF predictions and summaries.
    selected_oof_rows = []

    for family in BASELINE_FAMILIES:
        selected_k = selected_hyperparameters[family][
            "n_components"
        ]
        selected_C = selected_hyperparameters[family]["C"]

        for repeat_id in REPEAT_IDS:
            metadata = concatenate_repeat_metadata(
                family,
                repeat_id,
            )

            Y_pred = np.concatenate([
                load_npz_dict(
                    fold_root(family, repeat_id, fold_id)
                    / f"pls_k_{selected_k:03d}.npz"
                )["Y_pred"]
                for fold_id in range(1, N_SPLITS + 1)
            ])

            direction_proba = np.concatenate([
                load_npz_dict(
                    fold_root(family, repeat_id, fold_id)
                    / f"logistic_C_{C_file_token(selected_C)}.npz"
                )["direction_proba"]
                for fold_id in range(1, N_SPLITS + 1)
            ])

            reg = regression_summary(
                Y_true=metadata["Y_true"],
                Y_pred=Y_pred,
                mode_true=metadata["mode_true"],
                reg_slices=REG_SLICES,
            )
            trial = aggregate_trial_direction(
                direction_true=metadata["direction_true"],
                direction_proba=direction_proba,
                group_key=metadata["group_key"],
                mode_true=metadata["mode_true"],
                session_id=metadata["session_id"],
                expected_samples_per_trial=40,
                n_classes=N_DIRECTION_CLASSES,
            )

            selected_oof_rows.append({
                "family": family,
                "repeat_id": int(repeat_id),
                "selected_n_components": int(selected_k),
                "selected_C": float(selected_C),
                **reg,
                "sample_direction_accuracy": trial[
                    "sample_accuracy"
                ],
                "trial_direction_accuracy": trial["accuracy"],
                "trial_direction_balanced_accuracy": trial[
                    "balanced_accuracy"
                ],
                "trial_tie_count": trial["tie_count"],
            })

            repeat_root = (
                SELECTION_ROOT
                / family
                / f"repeat_{repeat_id:02d}"
            )
            atomic_npz_dump(
                repeat_root / "selected_pooled_oof_predictions.npz",
                Y_true=np.asarray(metadata["Y_true"], dtype=np.float32),
                Y_pred=np.asarray(Y_pred, dtype=np.float32),
                direction_true=np.asarray(
                    metadata["direction_true"],
                    dtype=np.int64,
                ),
                direction_proba=np.asarray(
                    direction_proba,
                    dtype=np.float32,
                ),
                direction_pred=np.argmax(
                    direction_proba,
                    axis=1,
                ).astype(np.int64),
                mode_true=np.asarray(
                    metadata["mode_true"],
                    dtype=np.int64,
                ),
                session_id=np.asarray(
                    metadata["session_id"],
                    dtype=np.int64,
                ),
                original_trial_index=np.asarray(
                    metadata["original_trial_index"],
                    dtype=np.int64,
                ),
                group_key=np.asarray(
                    metadata["group_key"]
                ).astype(str),
                time_bin=np.asarray(
                    metadata["time_bin"],
                    dtype=np.int64,
                ),
            )

    selected_oof_df = pd.DataFrame(selected_oof_rows)
    atomic_csv_dump(
        selected_oof_df,
        SELECTION_ROOT / "selected_repeat_pooled_oof_summary.csv",
    )

    print("GLOBAL DEVELOPMENT-ONLY HYPERPARAMETER SELECTION COMPLETE")
    print("=" * 90)
    print(json.dumps(selected_hyperparameters, indent=2))
    print("Fixed hold-out evaluated so far: NO")

    # %% [code cell 22]
    # ============================================================
    # Full-Development preprocessing and final-refit helpers
    # ============================================================

    def catalog_indices_by_session(
        catalog,
        indices,
        n_sessions,
    ):
        selected = catalog.iloc[
            np.asarray(indices, dtype=np.int64)
        ]
        return [
            np.sort(
                selected.loc[
                    selected["session_id"] == session_id,
                    "item_idx",
                ].to_numpy(dtype=np.int64)
            )
            for session_id in range(n_sessions)
        ]


    def build_full_development_train_data(
        cropped_sessions,
        catalog,
        dev_idx,
    ):
        n_sessions = len(cropped_sessions)
        train_indices_by_session = catalog_indices_by_session(
            catalog,
            dev_idx,
            n_sessions,
        )

        scaled_x_items = []
        all_train_items_for_y = []
        session_info = []

        for session_id, raw_items in enumerate(cropped_sessions):
            train_indices = train_indices_by_session[session_id]
            if len(train_indices) == 0:
                raise ValueError(
                    f"Session {session_id + 1} has no Development entries."
                )

            x_scaler = fit_x_scaler_for_session(
                raw_items,
                train_indices,
            )
            train_items = [
                raw_items[int(index)]
                for index in train_indices
            ]
            train_items = apply_x_scaler_to_items(
                train_items,
                x_scaler,
            )

            scaled_x_items.append(train_items)
            all_train_items_for_y.extend(train_items)
            session_info.append({
                "session_id": int(session_id),
                "n_neurons": int(
                    raw_items[0]["X_raw"].shape[1]
                ),
                "n_train": int(len(train_items)),
                "train_item_indices": train_indices,
                "x_scaler": x_scaler,
            })

        y_scaler = fit_y_scaler_from_train(
            all_train_items_for_y
        )

        train_data = []
        for session_id in range(n_sessions):
            items = apply_y_scaler_to_items(
                scaled_x_items[session_id],
                y_scaler,
            )
            train_data.append(items_to_arrays(items))

        processed = {
            "sessions": session_info,
            "y_scaler": y_scaler,
            "reg_slices": REG_SLICES,
        }
        return processed, {"train": train_data}


    def transform_fixed_holdout(
        cropped_sessions,
        catalog,
        holdout_idx,
        processed_final_train,
    ):
        test_indices_by_session = catalog_indices_by_session(
            catalog,
            holdout_idx,
            len(cropped_sessions),
        )

        test_data = []

        for session_id, raw_items in enumerate(cropped_sessions):
            test_indices = test_indices_by_session[session_id]
            if len(test_indices) == 0:
                raise ValueError(
                    f"Session {session_id + 1} has no hold-out entries."
                )

            test_items = [
                raw_items[int(index)]
                for index in test_indices
            ]
            test_items = apply_x_scaler_to_items(
                test_items,
                processed_final_train[
                    "sessions"
                ][session_id]["x_scaler"],
            )
            test_items = apply_y_scaler_to_items(
                test_items,
                processed_final_train["y_scaler"],
            )
            test_data.append(items_to_arrays(test_items))

        assert sum(
            session["X"].shape[0]
            for session in test_data
        ) == 270

        return {"test": test_data}


    def scaler_state(processed):
        return {
            "x_scalers": [
                {
                    "mean": session["x_scaler"].mean_.tolist(),
                    "scale": session["x_scaler"].scale_.tolist(),
                    "n_features": int(
                        session["x_scaler"].n_features_in_
                    ),
                }
                for session in processed["sessions"]
            ],
            "y_scaler": {
                "mean": processed["y_scaler"].mean_.tolist(),
                "scale": processed["y_scaler"].scale_.tolist(),
                "n_features": int(
                    processed["y_scaler"].n_features_in_
                ),
            },
            "fit_scope": "complete_development_only",
            "development_hash": DEVELOPMENT_HASH,
            "holdout_hash": HOLDOUT_HASH,
        }

    # %% [code cell 23]
    # ============================================================
    # Refit both baseline families on all Development entries.
    # The fixed hold-out is not transformed until both families are fitted.
    # ============================================================

    FINAL_ROOT = OUTPUT_ROOT / "final_refit_and_test"
    FINAL_ROOT.mkdir(parents=True, exist_ok=True)
    FINAL_COMPLETE_PATH = FINAL_ROOT / "complete.json"

    if FINAL_COMPLETE_PATH.exists():
        raise RuntimeError(
            "Final baseline evaluation is already complete in this output "
            "directory. Use the saved results, or choose a new OUTPUT_ROOT "
            "to perform a genuinely fresh rerun."
        )

    processed_final, final_train_data = (
        build_full_development_train_data(
            cropped_sessions=cropped_sessions,
            catalog=catalog_all,
            dev_idx=dev_idx,
        )
    )

    assert sum(
        session["X"].shape[0]
        for session in final_train_data["train"]
    ) == 2422

    atomic_json_dump(
        scaler_state(processed_final),
        FINAL_ROOT / "full_development_scalers.json",
    )

    final_models = {}
    final_train_arrays = {}

    for family in BASELINE_FAMILIES:
        include_mode_onehot = family_uses_mode_onehot(family)

        train_arrays = build_lagged_arrays_all_sessions(
            reg_data_by_session=final_train_data,
            split_name="train",
            lag_bins=LAG_BINS,
            include_mode_onehot=include_mode_onehot,
        )
        final_train_arrays[family] = train_arrays

        assert sum(
            len(array["direction"])
            for array in train_arrays
        ) == 2422 * 40

        selected = selected_hyperparameters[family]

        pls_models = fit_pls_models(
            train_arrays=train_arrays,
            family=family,
            n_components=selected["n_components"],
            scale=PLS_INTERNAL_SCALE,
        )
        logistic_models = fit_logistic_models(
            train_arrays=train_arrays,
            family=family,
            C=selected["C"],
            n_classes=N_DIRECTION_CLASSES,
        )

        final_models[family] = {
            "pls_models": pls_models,
            "logistic_models": logistic_models,
            "selected_hyperparameters": selected,
        }

        family_root = FINAL_ROOT / family
        atomic_pickle_dump(
            final_models[family],
            family_root / "final_models.pkl",
        )

    print("Both final baseline families fitted on all Development entries.")
    print("Fold models transferred: NO")
    print("Fixed hold-out transformed/evaluated so far: NO")

    # Only now is the hold-out transformed.
    final_test_data = transform_fixed_holdout(
        cropped_sessions=cropped_sessions,
        catalog=catalog_all,
        holdout_idx=holdout_idx,
        processed_final_train=processed_final,
    )

    assert sum(
        session["X"].shape[0]
        for session in final_test_data["test"]
    ) == 270

    print("Fixed hold-out transformed after both final refits.")

    # %% [code cell 24]
    # ============================================================
    # One final fixed-holdout evaluation per baseline family
    # ============================================================

    test_summary_rows = []
    all_final_predictions = {}

    for family in BASELINE_FAMILIES:
        include_mode_onehot = family_uses_mode_onehot(family)

        test_arrays = build_lagged_arrays_all_sessions(
            reg_data_by_session=final_test_data,
            split_name="test",
            lag_bins=LAG_BINS,
            include_mode_onehot=include_mode_onehot,
        )

        assert sum(
            len(array["direction"])
            for array in test_arrays
        ) == 270 * 40

        regression_prediction = predict_pls_models(
            models=final_models[family]["pls_models"],
            arrays=test_arrays,
            family=family,
            y_scaler=processed_final["y_scaler"],
        )
        direction_prediction = predict_logistic_models(
            models=final_models[family]["logistic_models"],
            arrays=test_arrays,
            family=family,
            n_classes=N_DIRECTION_CLASSES,
        )

        for key in (
            "direction_true",
            "mode_true",
            "session_id",
            "trial_id",
            "original_trial_index",
            "group_key",
            "time_bin",
        ):
            left = (
                regression_prediction["direction_true"]
                if key == "direction_true"
                else regression_prediction[key]
            )
            right = direction_prediction[key]
            if not np.array_equal(left, right):
                raise RuntimeError(
                    f"{family}: regression/direction metadata mismatch: {key}"
                )

        prediction = {
            **regression_prediction,
            "direction_proba": direction_prediction[
                "direction_proba"
            ],
            "direction_pred": direction_prediction[
                "direction_pred"
            ],
        }

        grouping = validate_trial_groups(
            prediction,
            expected_samples_per_trial=40,
        )
        assert grouping["n_trials"] == 270
        assert set(prediction["group_key"].astype(str)) == holdout_keys

        regression_result = regression_summary(
            Y_true=prediction["Y_true"],
            Y_pred=prediction["Y_pred"],
            mode_true=prediction["mode_true"],
            reg_slices=REG_SLICES,
        )
        trial_result = aggregate_trial_direction(
            direction_true=prediction["direction_true"],
            direction_proba=prediction["direction_proba"],
            group_key=prediction["group_key"],
            mode_true=prediction["mode_true"],
            session_id=prediction["session_id"],
            expected_samples_per_trial=40,
            n_classes=N_DIRECTION_CLASSES,
        )

        selected = selected_hyperparameters[family]

        summary = {
            "family": family,
            "split": "fixed_holdout_test",
            "n_trial_entries": 270,
            "n_samples": 10800,
            "selected_n_components": int(
                selected["n_components"]
            ),
            "selected_C": float(selected["C"]),
            "development_trial_entries": 2422,
            "development_hash": DEVELOPMENT_HASH,
            "holdout_hash": HOLDOUT_HASH,
            "fold_models_transferred": False,
            "full_development_refit": True,
            "test_evaluations_for_this_family": 1,
            "target_interval_ms": "[200,600)",
            **regression_result,
            "sample_direction_accuracy": trial_result[
                "sample_accuracy"
            ],
            "trial_direction_accuracy": trial_result[
                "accuracy"
            ],
            "trial_direction_balanced_accuracy": trial_result[
                "balanced_accuracy"
            ],
            "trial_tie_count": trial_result["tie_count"],
        }
        test_summary_rows.append(summary)
        all_final_predictions[family] = prediction

        family_root = FINAL_ROOT / family
        atomic_npz_dump(
            family_root / "fixed_holdout_predictions.npz",
            **{
                key: np.asarray(value)
                for key, value in prediction.items()
            },
        )
        atomic_json_dump(
            summary,
            family_root / "test_summary.json",
        )
        atomic_csv_dump(
            pd.DataFrame([summary]),
            family_root / "test_summary.csv",
        )
        atomic_csv_dump(
            trial_result["trial_frame"],
            family_root / "trial_direction_predictions.csv",
        )

        cm = confusion_matrix(
            trial_result["trial_frame"]["direction_true"],
            trial_result["trial_frame"]["direction_pred"],
            labels=np.arange(N_DIRECTION_CLASSES),
        )
        cm_rows = []
        for true_class in range(N_DIRECTION_CLASSES):
            for pred_class in range(N_DIRECTION_CLASSES):
                cm_rows.append({
                    "true_class": true_class,
                    "predicted_class": pred_class,
                    "count": int(cm[true_class, pred_class]),
                })
        atomic_csv_dump(
            pd.DataFrame(cm_rows),
            family_root / "trial_direction_confusion.csv",
        )

    test_summary_df = pd.DataFrame(test_summary_rows)
    atomic_csv_dump(
        test_summary_df,
        FINAL_ROOT / "all_baseline_test_summary.csv",
    )

    print("FINAL FIXED HOLD-OUT SUMMARY")
    print("=" * 100)
    display(test_summary_df)

    # %% [code cell 25]
    # ============================================================
    # Per-output metrics and stratified trial-entry bootstrap
    # ============================================================

    def build_per_output_metrics(prediction):
        rows = []

        for mode_value, mode_name in ((0, "active"), (1, "passive")):
            mode_indices = np.where(
                prediction["mode_true"] == mode_value
            )[0]

            for output_index, output_name in enumerate(OUTPUT_NAMES):
                y_true = prediction["Y_true"][
                    mode_indices,
                    output_index,
                ]
                y_pred = prediction["Y_pred"][
                    mode_indices,
                    output_index,
                ]

                rows.append({
                    "mode": mode_name,
                    "output_index": output_index,
                    "output_name": output_name,
                    "r": pearson_r_1d(y_true, y_pred),
                    "r2": float(r2_score(y_true, y_pred)),
                    "rmse": float(
                        np.sqrt(mean_squared_error(y_true, y_pred))
                    ),
                    "mae": float(mean_absolute_error(y_true, y_pred)),
                })

        return pd.DataFrame(rows)


    def build_group_mode_metrics(prediction):
        rows = []

        for mode_value, mode_name in ((0, "active"), (1, "passive")):
            indices = np.where(
                prediction["mode_true"] == mode_value
            )[0]
            metrics = regression_metrics(
                prediction["Y_true"][indices],
                prediction["Y_pred"][indices],
                REG_SLICES,
            )

            for group_name, values in metrics.items():
                rows.append({
                    "mode": mode_name,
                    "group": group_name,
                    **values,
                })

        return pd.DataFrame(rows)


    def bootstrap_prediction_metrics(
        prediction,
        n_bootstrap,
        seed,
    ):
        group_keys = np.asarray(
            prediction["group_key"]
        ).astype(str)
        unique_groups = np.unique(group_keys)

        group_to_indices = {
            key: np.where(group_keys == key)[0]
            for key in unique_groups
        }
        assert len(group_to_indices) == 270
        assert {
            len(indices)
            for indices in group_to_indices.values()
        } == {40}

        metadata_rows = []
        for key, indices in group_to_indices.items():
            first = int(indices[0])
            metadata_rows.append({
                "group_key": key,
                "session_id": int(
                    prediction["session_id"][first]
                ),
                "mode": int(
                    prediction["mode_true"][first]
                ),
                "direction": int(
                    prediction["direction_true"][first]
                ),
            })

        metadata_frame = pd.DataFrame(metadata_rows)
        strata = {
            stratum: frame["group_key"].tolist()
            for stratum, frame in metadata_frame.groupby(
                ["session_id", "mode", "direction"],
                sort=True,
            )
        }

        rng = np.random.default_rng(seed)
        rows = []

        for bootstrap_id in range(1, n_bootstrap + 1):
            sampled_indices = []
            synthetic_group_keys = []
            synthetic_id = 0

            for stratum_groups in strata.values():
                sampled_groups = rng.choice(
                    stratum_groups,
                    size=len(stratum_groups),
                    replace=True,
                )
                for original_group in sampled_groups:
                    indices = group_to_indices[original_group]
                    sampled_indices.extend(indices.tolist())
                    synthetic_group_keys.extend(
                        [f"BOOT_{synthetic_id}"] * len(indices)
                    )
                    synthetic_id += 1

            sampled_indices = np.asarray(
                sampled_indices,
                dtype=np.int64,
            )

            Y_true = prediction["Y_true"][sampled_indices]
            Y_pred = prediction["Y_pred"][sampled_indices]
            mode_true = prediction["mode_true"][sampled_indices]

            regression_result = regression_summary(
                Y_true,
                Y_pred,
                mode_true,
                REG_SLICES,
            )
            trial_result = aggregate_trial_direction(
                direction_true=prediction[
                    "direction_true"
                ][sampled_indices],
                direction_proba=prediction[
                    "direction_proba"
                ][sampled_indices],
                group_key=np.asarray(synthetic_group_keys),
                mode_true=mode_true,
                session_id=prediction[
                    "session_id"
                ][sampled_indices],
                expected_samples_per_trial=40,
                n_classes=N_DIRECTION_CLASSES,
            )

            rows.append({
                "bootstrap_id": bootstrap_id,
                "overall_r2": regression_result["overall_r2"],
                "mode_balanced_overall_r2": regression_result[
                    "mode_balanced_overall_r2"
                ],
                "active_overall_r2": regression_result[
                    "active_overall_r2"
                ],
                "passive_overall_r2": regression_result[
                    "passive_overall_r2"
                ],
                "pos_r2": regression_result["pos_r2"],
                "joint_ang_r2": regression_result[
                    "joint_ang_r2"
                ],
                "force_r2": regression_result["force_r2"],
                "vel_r2": regression_result["vel_r2"],
                "overall_rmse": regression_result[
                    "overall_rmse"
                ],
                "sample_direction_accuracy": trial_result[
                    "sample_accuracy"
                ],
                "trial_direction_accuracy": trial_result[
                    "accuracy"
                ],
            })

            if bootstrap_id % 200 == 0:
                print(
                    f"Bootstrap {bootstrap_id}/{n_bootstrap}"
                )

        bootstrap_frame = pd.DataFrame(rows)
        ci_rows = []

        for column in bootstrap_frame.columns:
            if column == "bootstrap_id":
                continue
            values = bootstrap_frame[column].to_numpy(
                dtype=np.float64
            )
            ci_rows.append({
                "metric": column,
                "bootstrap_mean": float(np.mean(values)),
                "ci95_low": float(np.quantile(values, 0.025)),
                "ci95_high": float(np.quantile(values, 0.975)),
                "n_bootstrap": int(n_bootstrap),
                "bootstrap_unit": (
                    "trial_entry_stratified_by_session_mode_direction"
                ),
            })

        return bootstrap_frame, pd.DataFrame(ci_rows)


    for family in BASELINE_FAMILIES:
        family_root = FINAL_ROOT / family
        prediction = all_final_predictions[family]

        per_output = build_per_output_metrics(prediction)
        group_mode = build_group_mode_metrics(prediction)

        atomic_csv_dump(
            per_output,
            family_root / "per_output_mode_metrics.csv",
        )
        atomic_csv_dump(
            group_mode,
            family_root / "group_mode_metrics.csv",
        )

        bootstrap_frame, bootstrap_ci = (
            bootstrap_prediction_metrics(
                prediction=prediction,
                n_bootstrap=N_BOOTSTRAP,
                seed=BOOTSTRAP_SEED,
            )
        )

        point_summary = test_summary_df[
            test_summary_df["family"] == family
        ].iloc[0].to_dict()

        point_map = {
            "overall_r2": point_summary["overall_r2"],
            "mode_balanced_overall_r2": point_summary[
                "mode_balanced_overall_r2"
            ],
            "active_overall_r2": point_summary[
                "active_overall_r2"
            ],
            "passive_overall_r2": point_summary[
                "passive_overall_r2"
            ],
            "pos_r2": point_summary["pos_r2"],
            "joint_ang_r2": point_summary["joint_ang_r2"],
            "force_r2": point_summary["force_r2"],
            "vel_r2": point_summary["vel_r2"],
            "overall_rmse": point_summary["overall_rmse"],
            "sample_direction_accuracy": point_summary[
                "sample_direction_accuracy"
            ],
            "trial_direction_accuracy": point_summary[
                "trial_direction_accuracy"
            ],
        }
        bootstrap_ci["point_estimate"] = bootstrap_ci[
            "metric"
        ].map(point_map)

        atomic_csv_dump(
            bootstrap_frame,
            family_root / "bootstrap_metric_samples.csv",
        )
        atomic_csv_dump(
            bootstrap_ci,
            family_root / "bootstrap_95ci.csv",
        )

    print("Detailed metrics and bootstrap intervals saved.")

    # %% [code cell 26]
    # ============================================================
    # Final manifest and checksums
    # The completion marker is written last.
    # ============================================================

    FINAL_PROTOCOL = {
        "experiment_name": EXPERIMENT_NAME,
        "source_notebook": (
            "BaseLineModel_CLEAN_5x5_MLPOnlyDirection(3).ipynb"
        ),
        "baseline_families": BASELINE_FAMILIES,
        "repeat_ids": REPEAT_IDS,
        "folds_per_repeat": N_SPLITS,
        "n_cv_folds": 25,
        "global_hyperparameter_selection": True,
        "selection_based_on": (
            "mean of five repeat-level pooled out-of-fold metrics"
        ),
        "full_development_refit": True,
        "fold_models_transferred": False,
        "holdout_transformed_during_cv": False,
        "holdout_evaluated_during_cv": False,
        "final_holdout_evaluations": {
            family: 1
            for family in BASELINE_FAMILIES
        },
        "development_trial_entries": 2422,
        "holdout_trial_entries": 270,
        "development_hash": DEVELOPMENT_HASH,
        "holdout_hash": HOLDOUT_HASH,
        "selected_hyperparameters": selected_hyperparameters,
        "pls_grid": PLS_N_COMPONENTS_GRID,
        "logistic_C_grid": LOGISTIC_C_GRID,
        "target_interval_ms": "[200,600)",
        "n_bootstrap": N_BOOTSTRAP,
    }
    FINAL_PROTOCOL_SHA256 = stable_json_hash(FINAL_PROTOCOL)
    FINAL_PROTOCOL["protocol_sha256"] = FINAL_PROTOCOL_SHA256
    atomic_json_dump(
        FINAL_PROTOCOL,
        FINAL_ROOT / "final_protocol.json",
    )

    manifest = {
        "experiment_name": EXPERIMENT_NAME,
        "protocol_sha256": FINAL_PROTOCOL_SHA256,
        "development_hash": DEVELOPMENT_HASH,
        "holdout_hash": HOLDOUT_HASH,
        "n_cv_folds": 25,
        "n_pooled_oof_repeats": 5,
        "n_final_refits": 2,
        "n_final_holdout_evaluations": 2,
        "one_holdout_evaluation_per_baseline_family": True,
        "selected_hyperparameters": selected_hyperparameters,
        "test_results": test_summary_df.to_dict(orient="records"),
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
    }
    atomic_json_dump(
        manifest,
        FINAL_ROOT / "final_manifest.json",
    )

    artifact_paths = [
        path
        for path in OUTPUT_ROOT.rglob("*")
        if path.is_file()
        and path.name != "artifact_checksums_sha256.csv"
        and not path.name.endswith(".tmp")
    ]

    checksum_rows = []
    for path in sorted(artifact_paths):
        checksum_rows.append({
            "relative_path": str(path.relative_to(OUTPUT_ROOT)),
            "size_bytes": int(path.stat().st_size),
            "sha256": sha256_file(path),
        })

    atomic_csv_dump(
        pd.DataFrame(checksum_rows),
        OUTPUT_ROOT / "artifact_checksums_sha256.csv",
    )

    atomic_json_dump(
        {
            "complete": True,
            "protocol_sha256": FINAL_PROTOCOL_SHA256,
            "development_hash": DEVELOPMENT_HASH,
            "holdout_hash": HOLDOUT_HASH,
            "n_final_holdout_evaluations": 2,
            "one_per_baseline_family": True,
            "completed_utc": datetime.now(
                timezone.utc
            ).isoformat(),
        },
        FINAL_COMPLETE_PATH,
    )

    print("BASELINE PIPELINE COMPLETE")
    print("=" * 100)
    print("Output root:", OUTPUT_ROOT)
    print("Selected hyperparameters:")
    print(json.dumps(selected_hyperparameters, indent=2))
    display(test_summary_df)

    # %% [code cell 27]
    import numpy as np
    import pandas as pd

    rows = []

    for family in ("mode_informed", "mode_specific"):
        models = final_models[family]["pls_models"]

        for session_id, session_models in enumerate(models, start=1):

            if family == "mode_informed":
                model_items = [
                    ("pooled", session_models)
                ]
            else:
                model_items = [
                    ("active", session_models[0]),
                    ("passive", session_models[1]),
                ]

            for mode_name, model in model_items:
                iterations = np.asarray(
                    model.n_iter_,
                    dtype=int,
                )

                rows.append({
                    "family": family,
                    "session": session_id,
                    "mode": mode_name,
                    "n_components": int(model.n_components),
                    "max_iter_setting": int(model.max_iter),
                    "maximum_observed_iteration": int(
                        iterations.max()
                    ),
                    "hit_iteration_limit": bool(
                        np.any(
                            iterations
                            >= model.max_iter
                        )
                    ),
                })

    convergence_audit = pd.DataFrame(rows)

    display(convergence_audit)

    print(
        "\nAny final model hit iteration limit:",
        convergence_audit[
            "hit_iteration_limit"
        ].any(),
    )

    # %% [code cell 29]
