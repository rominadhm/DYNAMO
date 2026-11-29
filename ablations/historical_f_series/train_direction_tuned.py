"""Direction-tuned f1-f5 Development trainer."""

if __name__ == "__main__":
    import argparse as _argparse
    import os as _os
    _cli = _argparse.ArgumentParser(description=__doc__)
    _cli.add_argument("--data", required=True, help="Original MAT session directory or trial_data_cell.mat")
    _cli.add_argument("--out", required=True, help="Output directory for this protocol")
    _args = _cli.parse_args()
    _os.environ["DYNAMO_MAT_PATH"] = _args.data
    _os.environ["DYNAMO_ABLATION_UPDATED_OUTPUT_ROOT"] = _args.out

    # ============================================================
    # CELL 2
    # ============================================================
    # ============================================================
    # Imports, seed, and device check
    # ============================================================
    import os

    # Disable TorchDynamo/torch.compile path for stability in this notebook.
    os.environ.setdefault("TORCH_DISABLE_DYNAMO", "1")
    import glob
    import random
    import warnings
    from collections import defaultdict, Counter

    import numpy as np
    import pandas as pd
    import scipy.io as sio

    from sklearn.model_selection import (
        train_test_split,
        StratifiedGroupKFold,
        StratifiedShuffleSplit,
        StratifiedKFold,
        KFold,
        GroupShuffleSplit
    )

    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import r2_score, mean_squared_error

    from sklearn.decomposition import PCA
    from sklearn.cross_decomposition import PLSRegression

    import torch

    try:
        import torch._dynamo
        torch._dynamo.config.suppress_errors = True
    except Exception as _dynamo_error:
        print("TorchDynamo disabled / unavailable:", repr(_dynamo_error))

    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader

    try:
        from IPython.display import display
    except Exception:
        def display(obj):
            print(obj)


    # ============================================================
    # Reproducibility
    # ============================================================

    SEED = 42


    def set_seed(seed=42, deterministic=False):
        """
        Set random seeds for Python, NumPy, and PyTorch.

        deterministic=False:
            Faster, suitable for exploration.

        deterministic=True:
            More reproducible, better for final paper runs,
            but can be slower.
        """

        os.environ["PYTHONHASHSEED"] = str(seed)

        random.seed(seed)
        np.random.seed(seed)

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

        if deterministic:
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
        else:
            torch.backends.cudnn.benchmark = True
            torch.backends.cudnn.deterministic = False


    # For development / debugging:
    set_seed(SEED, deterministic=False)

    # For final paper / final K-fold runs, you can use:
    # set_seed(SEED, deterministic=True)


    # ============================================================
    # Device check
    # ============================================================

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("PyTorch version:", torch.__version__)
    print("Device:", device)

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
        print("CUDA version:", torch.version.cuda)




    # ============================================================
    # CELL 3
    # ============================================================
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




    # ============================================================
    # CELL 4
    # ============================================================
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




    # ============================================================
    # CELL 5
    # ============================================================
    # ============================================================
    # Frozen five-repeat, five-fold F1-F5 Development-only protocol
    # ============================================================

    SPIKE_FIELD = "S1_spikes"
    REG_FIELDS = ["pos", "joint_ang", "force", "vel"]
    MODE_FIELD = "ctrHoldBump"
    ACTIVE_DIR_FIELD = "tgtDir"
    PASSIVE_DIR_FIELD = "bumpDir"
    ONSET_FIELD = "idx_movement_on"
    BIN_SIZE_FIELD = "bin_size"
    TRIAL_ID_FIELD = "trialID"
    ORIGINAL_TRIAL_INDEX_FIELD = "original_trial_index"

    HOLDOUT_TEST_SIZE = 0.10
    N_SPLITS = 5
    REPEAT_IDS = (3, 4, 5, 6, 7)
    N_REPEATS_TO_RUN = len(REPEAT_IDS)
    N_FOLDS_TO_RUN = N_SPLITS * N_REPEATS_TO_RUN

    ABLATION_VARIANT_IDS = ("F1", "F2", "F3", "F4", "F5")
    TRAINED_VARIANT_IDS = ABLATION_VARIANT_IDS
    REFERENCE_VARIANT_ID = None
    REPORT_VARIANT_IDS = ABLATION_VARIANT_IDS
    N_ABLATION_VARIANTS = len(ABLATION_VARIANT_IDS)
    N_TRAINED_VARIANTS = len(TRAINED_VARIANT_IDS)
    TOTAL_CV_TRAINING_RUNS = N_FOLDS_TO_RUN * N_TRAINED_VARIANTS
    FINAL_REFIT_RUNS = 0
    FINAL_HOLDOUT_EVALUATIONS = 0

    KFOLD_BASE_RANDOM_STATE = 42
    TARGET_SPLIT_SEEDS = {
        repeat_id: KFOLD_BASE_RANDOM_STATE + repeat_id * 1000
        for repeat_id in REPEAT_IDS
    }
    TARGET_TRAINING_SEEDS = {
        (repeat_id, fold_id):
            KFOLD_BASE_RANDOM_STATE + repeat_id * 1000 + fold_id
        for repeat_id in REPEAT_IDS
        for fold_id in range(1, N_SPLITS + 1)
    }

    DETERMINISTIC_RUNS = True
    EVALUATE_HOLDOUT_TEST = False
    EVALUATE_FINAL_HOLDOUT_AFTER_CV = False
    SELECT_BEST_FOLD_BY = "best_val_reg"

    KEEP_DIRECTIONS = [0.0, 90.0, 180.0, 270.0]
    DIRECTION_TOL = 1e-6
    WINDOW_START_MS = 0.0
    WINDOW_END_MS = 600.0
    USE_SQRT_SPIKES = True
    SCALE_Y_REG = True

    assert SPIKE_FIELD == "S1_spikes"
    assert REG_FIELDS == ["pos", "joint_ang", "force", "vel"]
    assert N_SPLITS == 5
    assert REPEAT_IDS == (3, 4, 5, 6, 7)
    assert N_REPEATS_TO_RUN == 5
    assert N_FOLDS_TO_RUN == 25
    assert ABLATION_VARIANT_IDS == ("F1", "F2", "F3", "F4", "F5")
    assert TRAINED_VARIANT_IDS == ABLATION_VARIANT_IDS
    assert TOTAL_CV_TRAINING_RUNS == 125
    assert TARGET_SPLIT_SEEDS == {
        3: 3042,
        4: 4042,
        5: 5042,
        6: 6042,
        7: 7042,
    }
    assert TARGET_TRAINING_SEEDS[(3, 1)] == 3043
    assert TARGET_TRAINING_SEEDS[(7, 5)] == 7047
    assert FINAL_REFIT_RUNS == 0
    assert FINAL_HOLDOUT_EVALUATIONS == 0
    assert EVALUATE_HOLDOUT_TEST is False
    assert EVALUATE_FINAL_HOLDOUT_AFTER_CV is False
    assert SELECT_BEST_FOLD_BY == "best_val_reg"

    print("DYNAMO F1-F5 final hierarchical 5x5 ablation protocol")
    print("Repeats:", REPEAT_IDS)
    print("Split seeds:", TARGET_SPLIT_SEEDS)
    print("Folds per variant:", N_FOLDS_TO_RUN)
    print("Total training runs:", TOTAL_CV_TRAINING_RUNS)


    # ============================================================
    # CELL 6
    # ============================================================
    # ============================================================
    # Load complete MATLAB data
    # ============================================================

    # Set DYNAMO_MAT_PATH before running, for example:
    #   Linux/macOS:         export DYNAMO_MAT_PATH=/path/trial_data_cell.mat
    mat_path = os.environ.get("DYNAMO_MAT_PATH", "").strip()
    if not mat_path:
        raise RuntimeError(
            "DYNAMO_MAT_PATH is not set. Point it to the complete MATLAB dataset."
        )

    sessions = load_all_sessions(mat_path)
    validate_loaded_sessions(sessions)

    print("Number of sessions:", len(sessions))
    for s_id, sess in enumerate(sessions):
        print(f"Session {s_id + 1}: {len(sess)} trials")

    if len(sessions) != 4:
        raise ValueError(
            "This ablation notebook must use the same four recording sessions "
            f"as the audited DYNAMO pipeline; loaded {len(sessions)} session(s)."
        )





    # ============================================================
    # CELL 7
    # ============================================================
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





    # ============================================================
    # CELL 8
    # ============================================================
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




    # ============================================================
    # CELL 9
    # ============================================================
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




    # ============================================================
    # CELL 10
    # ============================================================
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




    # ============================================================
    # CELL 11
    # ============================================================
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

        For this screening notebook, split_names must be ("train", "val").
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
                "This validation-only notebook permits only split_names=('train', 'val')."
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





    # ============================================================
    # CELL 12
    # ============================================================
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




    # ============================================================
    # CELL 13
    # ============================================================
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





    # ============================================================
    # CELL 14
    # ============================================================
    # ============================================================
    # Build fixed hold-out once + five complete 5-fold Development repeats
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

    from ablations.historical_f_series.protocol import verify_folds
    verify_folds(catalog_all, cv_folds)

    assert len(cv_folds) == N_FOLDS_TO_RUN == 25
    assert {
        int(fold["repeat_id"])
        for fold in cv_folds
    } == set(REPEAT_IDS)

    for repeat_id in REPEAT_IDS:
        repeat_rows = [
            fold
            for fold in cv_folds
            if int(fold["repeat_id"]) == repeat_id
        ]
        assert len(repeat_rows) == N_SPLITS
        assert {
            int(fold["fold_id"])
            for fold in repeat_rows
        } == set(range(1, N_SPLITS + 1))
        assert {
            int(fold["split_seed"])
            for fold in repeat_rows
        } == {TARGET_SPLIT_SEEDS[repeat_id]}

    for fold in cv_folds:
        key = (
            int(fold["repeat_id"]),
            int(fold["fold_id"]),
        )
        assert int(fold["seed"]) == TARGET_TRAINING_SEEDS[key]

    assert EVALUATE_HOLDOUT_TEST is False
    assert EVALUATE_FINAL_HOLDOUT_AFTER_CV is False

    print("\nSplit objects ready.")
    print("=" * 90)
    print("Total trial-entries:", len(catalog_all))
    print("Development trial-entries:", len(dev_idx))
    print("Fixed hold-out test trial-entries:", len(holdout_idx))
    print("Fresh repeats:", REPEAT_IDS)
    print("Total development folds:", len(cv_folds))
    print("Split seeds:", TARGET_SPLIT_SEEDS)
    print(
        "Training seed range:",
        min(TARGET_TRAINING_SEEDS.values()),
        "to",
        max(TARGET_TRAINING_SEEDS.values()),
    )
    print("Evaluate hold-out during validation study:", EVALUATE_HOLDOUT_TEST)





    # ============================================================
    # CELL 15
    # ============================================================
    # ============================================================
    # Constants after cropped base dataset
    # ============================================================

    REG_SLICES = reg_slices
    Y_SCALER = None

    # Local neural history for each decoded target time-bin.
    # With 10 ms bins, 0..20 means 200 ms of causal history plus current bin.
    LAG_BINS = list(range(0, 21))

    # Each cropped 600 ms trial contains 60 bins. Targets 20..59 give 40
    # ordered target time-bins per trial.
    EXPECTED_TRIAL_SEQUENCE_STEPS = 40

    # Whole trials must remain intact in a batch. Twelve trials correspond to
    # 12 * 40 = 480 local windows, close to the B-series batch size of 512.
    TRIAL_BATCH_SIZE = int(os.environ.get("DYNAMO_F_TRIAL_BATCH_SIZE", "12"))
    NUM_WORKERS = 0

    if TRIAL_BATCH_SIZE <= 0:
        raise ValueError("DYNAMO_F_TRIAL_BATCH_SIZE must be positive.")

    print("REG_SLICES:", REG_SLICES)
    print("Y_SCALER:", Y_SCALER, "(fold-specific; created inside each fold)")
    print("LAG_BINS:", LAG_BINS)
    print("n_lags:", len(LAG_BINS))
    print("EXPECTED_TRIAL_SEQUENCE_STEPS:", EXPECTED_TRIAL_SEQUENCE_STEPS)
    print("TRIAL_BATCH_SIZE:", TRIAL_BATCH_SIZE)
    print("effective local windows/complete batch:", TRIAL_BATCH_SIZE * EXPECTED_TRIAL_SEQUENCE_STEPS)
    print("N_FOLDS_TO_RUN:", N_FOLDS_TO_RUN)
    print("EVALUATE_HOLDOUT_TEST:", EVALUATE_HOLDOUT_TEST)

    # ============================================================
    # CELL 16
    # ============================================================
    # ============================================================
    # Global mixed-session trial-sequence dataset
    # ============================================================

    class GlobalTrialSequenceDataset(Dataset):
        """
        One item is one complete cropped trial-entry.

        For a 60-bin cropped trial and lag bins 0..20, each item contains:
            X_windows: [40 target steps, 21 local lags, neurons]
            y_sequence: [40 target steps, 17 outputs]

        Local-window order is oldest to newest:
            X[t-20], ..., X[t]

        Trial-sequence order is also oldest to newest:
            target t=20, 21, ..., 59

        Splitting occurs before this dataset is created, at trial-entry level.
        Therefore every overlapping local window from one trial remains entirely
        inside train or validation and cannot leak across the split.
        """

        def __init__(self, data_by_session_split, lag_bins):
            if len(lag_bins) == 0:
                raise ValueError("lag_bins must not be empty.")

            self.data_by_session_split = data_by_session_split
            self.lag_bins = sorted(int(x) for x in lag_bins)
            self.max_lag = max(self.lag_bins)
            self.lag_order = sorted(self.lag_bins, reverse=True)
            self.index = self._build_index()

        def _valid_target_times(self, data, trial_idx):
            mask = np.asarray(data["mask"][trial_idx], dtype=bool)
            T = int(mask.shape[0])
            candidate_times = np.arange(self.max_lag, T, dtype=np.int64)
            lag_offsets = np.asarray(self.lag_order, dtype=np.int64)
            source_times = candidate_times[:, None] - lag_offsets[None, :]
            valid = mask[candidate_times] & mask[source_times].all(axis=1)
            return candidate_times[valid]

        def _build_index(self):
            index = []
            expected_steps = None

            for session_id, data in enumerate(self.data_by_session_split):
                n_trials = int(data["X"].shape[0])
                for trial_idx in range(n_trials):
                    target_times = self._valid_target_times(data, trial_idx)
                    if target_times.size == 0:
                        continue
                    if expected_steps is None:
                        expected_steps = int(target_times.size)
                    if int(target_times.size) != expected_steps:
                        raise ValueError(
                            "Variable trial sequence length detected: "
                            f"session={session_id}, trial={trial_idx}, "
                            f"got={target_times.size}, expected={expected_steps}."
                        )
                    if not np.array_equal(
                        target_times,
                        np.arange(target_times[0], target_times[0] + target_times.size),
                    ):
                        raise ValueError(
                            "Target time bins must be contiguous and chronological."
                        )
                    index.append((session_id, trial_idx, target_times))

            if len(index) == 0:
                raise ValueError("No valid trial sequences were constructed.")
            self.sequence_steps = int(expected_steps)
            return index

        def __len__(self):
            return len(self.index)

        def __getitem__(self, idx):
            session_id, trial_idx, target_times = self.index[idx]
            data = self.data_by_session_split[session_id]

            lag_offsets = np.asarray(self.lag_order, dtype=np.int64)
            source_times = target_times[:, None] - lag_offsets[None, :]

            X_windows = np.asarray(
                data["X"][trial_idx, source_times, :],
                dtype=np.float32,
            )
            y_sequence = np.asarray(
                data["y_reg"][trial_idx, target_times, :],
                dtype=np.float32,
            )

            if "group_key" in data:
                group_key = str(data["group_key"][trial_idx])
            else:
                group_key = (
                    f"S{int(data['session_id'][trial_idx])}_"
                    f"I{int(data['original_trial_index'][trial_idx])}_"
                    f"M{int(data['mode'][trial_idx])}"
                )

            return {
                "X": X_windows,
                "y": y_sequence,
                "session_id": np.int64(session_id),
                "direction": np.int64(data["direction"][trial_idx]),
                "mode": np.int64(data["mode"][trial_idx]),
                "trial_id": np.int64(data["trial_id"][trial_idx]),
                "original_trial_index": np.int64(
                    data["original_trial_index"][trial_idx]
                ),
                "group_key": group_key,
                "time_bin": target_times.astype(np.int64),
            }


    # ============================================================
    # Collate complete trials while padding only the neuron dimension
    # ============================================================

    def trial_sequence_padding_collate_fn(batch):
        if len(batch) == 0:
            raise ValueError("Cannot collate an empty batch.")

        batch_size = len(batch)
        sequence_steps = int(batch[0]["X"].shape[0])
        n_lags = int(batch[0]["X"].shape[1])
        y_dim = int(batch[0]["y"].shape[-1])
        max_neurons = max(int(item["X"].shape[-1]) for item in batch)

        X_pad = np.zeros(
            (batch_size, sequence_steps, n_lags, max_neurons),
            dtype=np.float32,
        )
        y = np.zeros(
            (batch_size, sequence_steps, y_dim),
            dtype=np.float32,
        )
        time_bin = np.zeros(
            (batch_size, sequence_steps),
            dtype=np.int64,
        )

        session_id = np.zeros(batch_size, dtype=np.int64)
        direction = np.zeros(batch_size, dtype=np.int64)
        mode = np.zeros(batch_size, dtype=np.int64)
        trial_id = np.zeros(batch_size, dtype=np.int64)
        original_trial_index = np.zeros(batch_size, dtype=np.int64)
        group_key = []

        for i, item in enumerate(batch):
            if int(item["X"].shape[0]) != sequence_steps:
                raise ValueError("Mixed trial sequence lengths in one batch.")
            if int(item["X"].shape[1]) != n_lags:
                raise ValueError("Mixed local-window lengths in one batch.")

            n_neurons = int(item["X"].shape[-1])
            X_pad[i, :, :, :n_neurons] = item["X"]
            y[i] = item["y"]
            time_bin[i] = item["time_bin"]
            session_id[i] = item["session_id"]
            direction[i] = item["direction"]
            mode[i] = item["mode"]
            trial_id[i] = item["trial_id"]
            original_trial_index[i] = item["original_trial_index"]
            group_key.append(str(item["group_key"]))

        return {
            "X": torch.from_numpy(X_pad),
            "y": torch.from_numpy(y),
            "session_id": torch.from_numpy(session_id),
            "direction": torch.from_numpy(direction),
            "mode": torch.from_numpy(mode),
            "trial_id": torch.from_numpy(trial_id),
            "original_trial_index": torch.from_numpy(original_trial_index),
            "time_bin": torch.from_numpy(time_bin),
            "group_key": group_key,
        }

    # ============================================================
    # CELL 17
    # ============================================================
    # ============================================================
    # Build global mixed-session trial-sequence Development DataLoaders
    # ============================================================

    def build_global_trial_sequence_loaders(
        reg_data_by_session,
        lag_bins,
        trial_batch_size=12,
        num_workers=0,
        split_names=("train", "val"),
        train_shuffle_seed=None,
    ):
        split_names = tuple(split_names)
        if train_shuffle_seed is None:
            raise ValueError(
                "train_shuffle_seed is required for reproducible paired CV."
            )
        if split_names != ("train", "val"):
            raise ValueError(
                "This Development-only notebook permits train and val only."
            )
        if set(reg_data_by_session) != {"train", "val"}:
            raise ValueError(
                "reg_data_by_session must contain train and val only."
            )

        loaders = {}
        datasets = {}

        for split_name in split_names:
            dataset = GlobalTrialSequenceDataset(
                data_by_session_split=reg_data_by_session[split_name],
                lag_bins=lag_bins,
            )
            if dataset.sequence_steps != EXPECTED_TRIAL_SEQUENCE_STEPS:
                raise RuntimeError(
                    f"{split_name}: expected {EXPECTED_TRIAL_SEQUENCE_STEPS} "
                    f"trial steps, got {dataset.sequence_steps}."
                )

            generator = None
            if split_name == "train":
                generator = torch.Generator()
                generator.manual_seed(int(train_shuffle_seed))

            loader = DataLoader(
                dataset,
                batch_size=int(trial_batch_size),
                shuffle=(split_name == "train"),
                num_workers=int(num_workers),
                pin_memory=torch.cuda.is_available(),
                drop_last=False,
                collate_fn=trial_sequence_padding_collate_fn,
                generator=generator,
            )

            expected_trial_entries = sum(
                int(data["X"].shape[0])
                for data in reg_data_by_session[split_name]
            )
            if len(dataset) != expected_trial_entries:
                raise RuntimeError(
                    f"{split_name}: expected {expected_trial_entries} trial entries, "
                    f"got {len(dataset)}."
                )

            datasets[split_name] = dataset
            loaders[split_name] = loader

            print(
                f"{split_name.upper()} | trial entries: {len(dataset)} | "
                f"expanded target samples: "
                f"{len(dataset) * dataset.sequence_steps} | "
                f"trial batches: {len(loader)}"
            )

        return loaders, datasets

    # ============================================================
    # CELL 18
    # ============================================================
    # ============================================================
    # Trial-sequence leakage and chronology checks
    # ============================================================

    def get_trial_sequence_group_key(sample):
        return str(sample["group_key"])


    def check_trial_sequence_leakage(trial_datasets):
        if set(trial_datasets) != {"train", "val"}:
            raise ValueError("Expected train and val trial datasets only.")

        groups_by_split = {}
        for split_name, dataset in trial_datasets.items():
            groups = [
                get_trial_sequence_group_key(dataset[i])
                for i in range(len(dataset))
            ]
            if len(groups) != len(set(groups)):
                raise RuntimeError(
                    f"Duplicate trial-entry group inside {split_name}."
                )
            groups_by_split[split_name] = set(groups)

            for i in range(len(dataset)):
                item = dataset[i]
                time_bins = np.asarray(item["time_bin"], dtype=np.int64)
                if time_bins.size != EXPECTED_TRIAL_SEQUENCE_STEPS:
                    raise RuntimeError("Unexpected trial sequence length.")
                if not np.array_equal(
                    time_bins,
                    np.arange(time_bins[0], time_bins[0] + time_bins.size),
                ):
                    raise RuntimeError("Trial time bins are not chronological.")
                if item["X"].shape[:2] != (
                    EXPECTED_TRIAL_SEQUENCE_STEPS,
                    len(LAG_BINS),
                ):
                    raise RuntimeError("Unexpected local-window tensor shape.")

        overlap = groups_by_split["train"] & groups_by_split["val"]
        if overlap:
            raise RuntimeError(
                f"Train/validation trial-entry leakage: {len(overlap)} groups."
            )

        print("Trial-sequence leakage check passed.")
        print("Train trial entries:", len(groups_by_split["train"]))
        print("Validation trial entries:", len(groups_by_split["val"]))
        print("Expanded samples remain grouped 40-per-trial: YES")
        return {
            "train_trial_entries": len(groups_by_split["train"]),
            "val_trial_entries": len(groups_by_split["val"]),
            "train_val_overlap": 0,
        }

    # ============================================================
    # CELL 19
    # ============================================================
    # ============================================================
    # Training utilities: device, inverse scaling, loss, metrics
    # ============================================================

    def move_batch_to_device(batch, device):
        """
        Move tensor values in a batch to the selected device.

        Non-tensor metadata such as group_key remains unchanged.
        """

        out = {}

        for key, value in batch.items():
            if torch.is_tensor(value):
                out[key] = value.to(device)
            else:
                out[key] = value

        return out

    def inverse_transform_y(Y_scaled, y_scaler=None):
        """
        Convert scaled regression targets/predictions back to original units.

        Important for K-fold:
            Pass the fold-specific y_scaler explicitly.

        Input:
            Y_scaled:
                numpy array, shape = n_samples × output_dim

            y_scaler:
                fitted StandardScaler for current fold,
                or None if targets were not scaled.

        Output:
            Y_original:
                numpy array in original behavioral units
        """

        Y_scaled = np.asarray(Y_scaled)

        if y_scaler is None:
            return Y_scaled

        return y_scaler.inverse_transform(Y_scaled)


    def group_weighted_mse_loss(
        y_pred,
        y_true,
        reg_slices,
        group_weights
    ):
        """
        Compute weighted MSE across regression output groups.

        Groups:
            pos
            joint_ang
            force
            vel

        Example:
            If joint_ang weight is 2.0, joint angle error contributes
            twice as much as groups with weight 1.0.
        """

        total_loss = 0.0
        total_weight = 0.0

        for name, (start, end) in reg_slices.items():
            weight = float(group_weights.get(name, 1.0))

            group_loss = F.mse_loss(
                y_pred[:, start:end],
                y_true[:, start:end]
            )

            total_loss = total_loss + weight * group_loss
            total_weight = total_weight + weight

        return total_loss / total_weight

    # ============================================================
    # Mode-balanced regression loss
    # ============================================================

    def mode_balanced_group_weighted_mse_loss(
        y_pred,
        y_true,
        mode_true,
        reg_slices,
        group_weights
    ):
        """
        Compute regression loss separately for active and passive samples,
        then average the two mode-specific losses.

        Purpose:
            Prevent one mode from dominating the regression objective.

        Modes:
            0 = active
            1 = passive

        Important:
            This does NOT change group weights.
            It only balances active/passive contribution to regression loss.
        """

        mode_true = mode_true.long()

        mode_losses = []

        for mode_value in [0, 1]:
            idx = torch.where(mode_true == mode_value)[0]

            # If this mini-batch does not contain this mode, skip it.
            if idx.numel() == 0:
                continue

            loss_mode = group_weighted_mse_loss(
                y_pred=y_pred[idx],
                y_true=y_true[idx],
                reg_slices=reg_slices,
                group_weights=group_weights
            )

            mode_losses.append(loss_mode)

        # Fallback, should rarely happen.
        if len(mode_losses) == 0:
            return group_weighted_mse_loss(
                y_pred=y_pred,
                y_true=y_true,
                reg_slices=reg_slices,
                group_weights=group_weights
            )

        return torch.stack(mode_losses).mean()

    # ============================================================
    # Multitask loss with optional mode-balanced regression
    # ============================================================

    def multitask_loss(
        outputs,
        y_true,
        direction_true,
        reg_slices,
        group_weights,
        lambda_direction=0.02,
        mode_true=None,
        passive_direction_weight=None,
    ):
        """
        Multitask loss with unchanged mode-balanced regression and a minimally
        modified direction loss.

        Direction-loss weighting:
            Active observations  -> weight 1.00
            Passive observations -> weight PASSIVE_DIRECTION_WEIGHT

        The weighted mean is normalized by the sum of observation weights.
        """

        # ------------------------------------------------------------
        # Regression loss — unchanged
        # ------------------------------------------------------------
        if mode_true is None:
            loss_reg = group_weighted_mse_loss(
                y_pred=outputs["y_pred"],
                y_true=y_true,
                reg_slices=reg_slices,
                group_weights=group_weights,
            )
        else:
            loss_reg = mode_balanced_group_weighted_mse_loss(
                y_pred=outputs["y_pred"],
                y_true=y_true,
                mode_true=mode_true,
                reg_slices=reg_slices,
                group_weights=group_weights,
            )

        # ------------------------------------------------------------
        # Direction classification loss with an explicit passive weight
        # ------------------------------------------------------------
        direction_logits = outputs["direction_logits"]
        direction_targets = direction_true.long().reshape(-1)

        if direction_logits.ndim != 2:
            raise ValueError(
                "direction_logits must have shape [N, n_directions]; "
                f"received {tuple(direction_logits.shape)}."
            )
        if direction_logits.shape[0] != direction_targets.shape[0]:
            raise ValueError("direction logits and targets have different lengths.")

        per_observation_ce = F.cross_entropy(
            direction_logits,
            direction_targets,
            reduction="none",
        )

        if mode_true is None:
            loss_direction = per_observation_ce.mean()
        else:
            mode_targets = mode_true.long().reshape(-1)
            if mode_targets.shape[0] != per_observation_ce.shape[0]:
                raise ValueError("mode_true and direction targets have different lengths.")
            if not torch.all((mode_targets == 0) | (mode_targets == 1)):
                raise ValueError("mode_true must contain only 0=Active and 1=Passive.")

            if passive_direction_weight is None:
                passive_direction_weight = PASSIVE_DIRECTION_WEIGHT
            passive_direction_weight = float(passive_direction_weight)
            if passive_direction_weight <= 0:
                raise ValueError("passive_direction_weight must be positive.")

            observation_weights = torch.ones_like(per_observation_ce)
            observation_weights = torch.where(
                mode_targets == 1,
                torch.full_like(observation_weights, passive_direction_weight),
                observation_weights,
            )
            loss_direction = (
                per_observation_ce * observation_weights
            ).sum() / observation_weights.sum().clamp_min(1e-12)

        total_loss = loss_reg + float(lambda_direction) * loss_direction

        return {
            "total": total_loss,
            "reg": loss_reg.detach(),
            "direction": loss_direction.detach(),
        }

    def compute_group_metrics(Y_true, Y_pred, reg_slices):
        """
        Compute R² and RMSE for each regression output group.

        Inputs must be in original behavioral units,
        not scaled units.
        """

        Y_true = np.asarray(Y_true)
        Y_pred = np.asarray(Y_pred)

        results = {}

        for name, (start, end) in reg_slices.items():
            y_true_group = Y_true[:, start:end]
            y_pred_group = Y_pred[:, start:end]

            r2 = r2_score(
                y_true_group,
                y_pred_group,
                multioutput="uniform_average"
            )

            rmse = np.sqrt(
                mean_squared_error(
                    y_true_group,
                    y_pred_group
                )
            )

            results[name] = {
                "r2": float(r2),
                "rmse": float(rmse)
            }

        overall_r2 = r2_score(
            Y_true,
            Y_pred,
            multioutput="uniform_average"
        )

        overall_rmse = np.sqrt(
            mean_squared_error(
                Y_true,
                Y_pred
            )
        )

        results["overall"] = {
            "r2": float(overall_r2),
            "rmse": float(overall_rmse)
        }
        return results


    def print_metrics(metrics, prefix=""):
        """
        Print regression metrics in a consistent format.
        """

        print(
            f"{prefix}overall  | "
            f"R2: {metrics['overall']['r2']:.4f} | "
            f"RMSE: {metrics['overall']['rmse']:.4f}"
        )

        for name in ["pos", "joint_ang", "force", "vel"]:
            print(
                f"{prefix}{name:9s} | "
                f"R2: {metrics[name]['r2']:.4f} | "
                f"RMSE: {metrics[name]['rmse']:.4f}"
            )


    def classification_accuracy(y_true, y_pred):
        """
        Simple classification accuracy.
        """

        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)

        return float(np.mean(y_true == y_pred))




    # ============================================================
    # CELL 20
    # ============================================================
    # ============================================================
    # Regression group loss weights
    # ============================================================

    GROUP_LOSS_WEIGHTS = {
        "pos": 1.0,
        "joint_ang": 2.0,
        "force": 1.0,
        "vel": 1.0,
    }




    # ============================================================
    # CELL 21
    # ============================================================
    # ============================================================
    # A10-style plain CNN blocks and regression heads
    # ============================================================

    class NonlinearSessionAdapter(nn.Module):
        """Session-specific nonlinear adapter: N_s -> hidden -> latent_k."""

        def __init__(self, n_neurons, latent_k, hidden_dim=128, dropout=0.20):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(n_neurons, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, latent_k),
                nn.LayerNorm(latent_k),
                nn.GELU(),
            )

        def forward(self, x):
            return self.net(x)


    def _valid_group_count(channels, requested_groups=8):
        """Largest positive divisor of channels not exceeding requested_groups."""
        channels = int(channels)
        requested_groups = max(1, min(int(requested_groups), channels))
        for groups in range(requested_groups, 0, -1):
            if channels % groups == 0:
                return groups
        return 1


    class A10PlainPreActConvBlock1D(nn.Module):
        """
        Plain no-skip counterpart of the redesigned A10 main branch.

        One convolution per block:
            GroupNorm -> GELU -> Dropout(0.15) -> Conv1d

        Two convolutions per block:
            GroupNorm -> GELU -> Conv1d
            GroupNorm -> GELU -> Dropout(0.15) -> Conv1d

        There is exactly one CNN dropout per block in both cases. This keeps the
        B1-versus-B2 comparison focused on convolutional depth rather than changing
        both depth and dropout count.
        """

        block_style = "a10_preact_groupnorm_plain"

        def __init__(
            self,
            in_channels,
            out_channels,
            kernel_size,
            n_convs,
            dropout=0.15,
            requested_groups=8,
        ):
            super().__init__()
            if int(n_convs) not in (1, 2):
                raise ValueError("n_convs must be 1 or 2.")
            if int(kernel_size) % 2 != 1:
                raise ValueError("kernel_size must be odd.")
            if not 0.0 <= float(dropout) < 1.0:
                raise ValueError("dropout must be in [0, 1).")

            self.in_channels = int(in_channels)
            self.out_channels = int(out_channels)
            self.kernel_size_value = int(kernel_size)
            self.n_convs = int(n_convs)
            self.use_residual = False
            self.dropout_probability = float(dropout)
            self.requested_groups = int(requested_groups)

            padding = self.kernel_size_value // 2
            groups_in = _valid_group_count(
                self.in_channels, requested_groups=self.requested_groups
            )

            self.norm1 = nn.GroupNorm(groups_in, self.in_channels)
            self.activation1 = nn.GELU()
            self.conv1 = nn.Conv1d(
                self.in_channels,
                self.out_channels,
                kernel_size=self.kernel_size_value,
                padding=padding,
            )

            if self.n_convs == 2:
                groups_out = _valid_group_count(
                    self.out_channels, requested_groups=self.requested_groups
                )
                self.norm2 = nn.GroupNorm(groups_out, self.out_channels)
                self.activation2 = nn.GELU()
                self.conv2 = nn.Conv1d(
                    self.out_channels,
                    self.out_channels,
                    kernel_size=self.kernel_size_value,
                    padding=padding,
                )
            else:
                self.norm2 = None
                self.activation2 = None
                self.conv2 = None

            # Exactly one dropout per temporal block, immediately before the final
            # convolution of that block.
            self.dropout = nn.Dropout(self.dropout_probability)

        def main_conv_layers(self):
            layers = [self.conv1]
            if self.conv2 is not None:
                layers.append(self.conv2)
            return layers

        def forward(self, x):
            y = self.norm1(x)
            y = self.activation1(y)

            if self.n_convs == 1:
                y = self.dropout(y)
                return self.conv1(y)

            y = self.conv1(y)
            y = self.norm2(y)
            y = self.activation2(y)
            y = self.dropout(y)
            return self.conv2(y)



    class GroupConditionedRegressionExpert(nn.Module):
        """One regression expert receiving four group-specific representations."""

        def __init__(
            self,
            hidden_dim,
            group_slices,
            dropout=0.40,
            output_order=("pos", "joint_ang", "force", "vel"),
        ):
            super().__init__()
            self.output_order = tuple(output_order)
            self.group_slices = dict(group_slices)
            if tuple(self.group_slices.keys()) != self.output_order:
                raise ValueError(
                    f"Expected group order {self.output_order}, "
                    f"got {tuple(self.group_slices.keys())}."
                )

            self.heads = nn.ModuleDict()
            for name in self.output_order:
                start, end = self.group_slices[name]
                if end <= start:
                    raise ValueError(f"Invalid slice for {name}: {(start, end)}")
                self.heads[name] = nn.Sequential(
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim, end - start),
                )

        def forward(self, h_by_group):
            if h_by_group.ndim != 3:
                raise ValueError(f"Expected [B,G,H], got {tuple(h_by_group.shape)}.")
            if h_by_group.shape[1] != len(self.output_order):
                raise ValueError(
                    f"Expected {len(self.output_order)} groups, "
                    f"got {h_by_group.shape[1]}."
                )
            return torch.cat([
                self.heads[name](h_by_group[:, group_index, :])
                for group_index, name in enumerate(self.output_order)
            ], dim=-1)


    class ModeGatedGroupConditionedRegressionHead(nn.Module):
        """Two group-conditioned experts selected by the true Active/Passive mode."""

        def __init__(
            self,
            hidden_dim,
            group_slices,
            dropout=0.40,
            output_order=("pos", "joint_ang", "force", "vel"),
        ):
            super().__init__()
            self.experts = nn.ModuleList([
                GroupConditionedRegressionExpert(
                    hidden_dim, group_slices, dropout, output_order
                ),
                GroupConditionedRegressionExpert(
                    hidden_dim, group_slices, dropout, output_order
                ),
            ])

        def forward(self, h_by_group, mode_gate):
            mode_gate = mode_gate.to(
                device=h_by_group.device,
                dtype=h_by_group.dtype,
            )
            y_active = self.experts[0](h_by_group)
            y_passive = self.experts[1](h_by_group)
            y_all = torch.stack([y_active, y_passive], dim=1)
            y_pred = torch.sum(mode_gate.unsqueeze(-1) * y_all, dim=1)
            return y_pred, y_active, y_passive

    # ============================================================
    # CELL 22
    # ============================================================
    # ============================================================
    # Configurable F1-F5 hierarchical trial decoder
    # ============================================================

    class DYNAMOFinalTrialDecoder(nn.Module):
        """Final configurable DYNAMO decoder for F1-F5."""

        def __init__(
            self,
            n_neurons_per_session,
            latent_k,
            n_lags,
            output_dim,
            reg_slices,
            cnn_block_specs,
            recurrent_type,
            use_mode_embedding,
            use_mode_gated_experts,
            adapter_hidden=128,
            cnn_channels=128,
            lstm_hidden=128,
            mlp_branch_hidden=256,
            fusion_hidden=256,
            dropout=0.40,
            direction_dropout=0.25,
            reg_dropout=0.40,
            n_sessions=4,
            session_emb_dim=8,
            mode_emb_dim=8,
            n_directions=4,
            n_modes=2,
            cnn_dropout=0.15,
            groupnorm_groups=8,
            detach_direction_branch=True,
            share_session_embedding_with_direction=True,
        ):
            super().__init__()

            if len(n_neurons_per_session) != int(n_sessions):
                raise ValueError("n_neurons_per_session and n_sessions disagree.")
            recurrent_type = str(recurrent_type).lower()
            if recurrent_type not in {"none", "trial_lstm"}:
                raise ValueError("recurrent_type must be none or trial_lstm.")
            if recurrent_type == "none" and int(lstm_hidden) != 0:
                raise ValueError("CNN-only variants must set lstm_hidden=0.")
            if recurrent_type == "trial_lstm" and int(lstm_hidden) not in (64, 128):
                raise ValueError("F-series LSTM hidden size must be 64 or 128.")
            if bool(use_mode_gated_experts) and not bool(use_mode_embedding):
                raise ValueError("Mode-gated experts require the mode embedding.")

            block_specs = tuple((int(k), int(n)) for k, n in cnn_block_specs)
            if block_specs not in {((3, 2),), ((3, 2), (5, 2))}:
                raise ValueError("F-series CNN must be [(3,2)] or [(3,2),(5,2)].")

            expected_group_order = ("pos", "joint_ang", "force", "vel")
            if tuple(reg_slices.keys()) != expected_group_order:
                raise ValueError("Unexpected regression group order.")
            expected_start = 0
            for name, (start, end) in reg_slices.items():
                if int(start) != expected_start or int(end) <= int(start):
                    raise ValueError(f"Invalid regression slice for {name}.")
                expected_start = int(end)
            if expected_start != int(output_dim):
                raise ValueError("Regression slices do not cover output_dim.")

            self.n_neurons_per_session = list(map(int, n_neurons_per_session))
            self.latent_k = int(latent_k)
            self.n_lags = int(n_lags)
            self.output_dim = int(output_dim)
            self.n_sessions = int(n_sessions)
            self.n_modes = int(n_modes)
            self.n_directions = int(n_directions)
            self.cnn_block_specs = block_specs
            self.n_cnn_blocks = len(block_specs)
            self.cnn_convs_total = sum(n for _, n in block_specs)
            self.cnn_dropout = float(cnn_dropout)
            self.direction_dropout = float(direction_dropout)
            if not 0.0 <= self.direction_dropout < 1.0:
                raise ValueError("direction_dropout must be in [0, 1).")
            self.groupnorm_groups = int(groupnorm_groups)
            self.use_residual = False
            self.cnn_block_style = "a10_preact_groupnorm_plain"
            self.normalization_type = "groupnorm"
            self.recurrent_type = recurrent_type
            self.use_mode_embedding = bool(use_mode_embedding)
            self.use_mode_gated_experts = bool(use_mode_gated_experts)
            self.mode_gate_strategy = (
                "true" if self.use_mode_gated_experts else "none"
            )
            self.detach_direction_branch = bool(detach_direction_branch)
            self.share_session_embedding_with_direction = bool(
                share_session_embedding_with_direction
            )
            self.local_pooling_strategy = "mean_over_21_lags"
            self.trial_sequence_strategy = (
                "independent_time_bins"
                if self.recurrent_type == "none"
                else "unidirectional_lstm_many_to_many"
            )
            self.pooling_strategy = self.trial_sequence_strategy
            self.group_order = expected_group_order
            self.group_slices = dict(reg_slices)

            self.session_adapters = nn.ModuleList([
                NonlinearSessionAdapter(
                    n_neurons=n_neurons,
                    latent_k=self.latent_k,
                    hidden_dim=int(adapter_hidden),
                    dropout=float(dropout),
                )
                for n_neurons in self.n_neurons_per_session
            ])
            self.session_embedding = nn.Embedding(
                self.n_sessions, int(session_emb_dim)
            )
            self.mode_embedding = (
                nn.Embedding(self.n_modes, int(mode_emb_dim))
                if self.use_mode_embedding
                else None
            )
            self.temporal_input_dim = self.latent_k + (
                int(mode_emb_dim) if self.use_mode_embedding else 0
            )

            blocks = []
            current_channels = self.temporal_input_dim
            for kernel_size, n_convs in self.cnn_block_specs:
                block = A10PlainPreActConvBlock1D(
                    current_channels,
                    int(cnn_channels),
                    kernel_size=kernel_size,
                    n_convs=n_convs,
                    dropout=self.cnn_dropout,
                    requested_groups=self.groupnorm_groups,
                )
                blocks.append(block)
                current_channels = int(cnn_channels)
            self.cnn_encoder = nn.Sequential(*blocks)

            self.local_feature_dim = int(cnn_channels)
            self.temporal_output_dim = (
                self.local_feature_dim
                if self.recurrent_type == "none"
                else int(lstm_hidden)
            )

            self.direction_mlp_branch = nn.Sequential(
                nn.Linear(
                    self.n_lags * self.temporal_input_dim,
                    int(mlp_branch_hidden),
                ),
                nn.LayerNorm(int(mlp_branch_hidden)),
                nn.GELU(),
                nn.Dropout(self.direction_dropout),
                nn.Linear(int(mlp_branch_hidden), int(mlp_branch_hidden)),
                nn.LayerNorm(int(mlp_branch_hidden)),
                nn.GELU(),
                nn.Dropout(self.direction_dropout),
            )

            self.regression_fusion = nn.Sequential(
                nn.Linear(
                    self.temporal_output_dim + int(session_emb_dim),
                    int(fusion_hidden),
                ),
                nn.LayerNorm(int(fusion_hidden)),
                nn.GELU(),
                nn.Dropout(float(dropout)),
                nn.Linear(int(fusion_hidden), int(fusion_hidden)),
                nn.LayerNorm(int(fusion_hidden)),
                nn.GELU(),
                nn.Dropout(float(dropout)),
            )

            self.direction_head = nn.Sequential(
                nn.Linear(
                    int(mlp_branch_hidden) + int(session_emb_dim),
                    int(fusion_hidden),
                ),
                nn.LayerNorm(int(fusion_hidden)),
                nn.GELU(),
                nn.Dropout(self.direction_dropout),
                nn.Linear(int(fusion_hidden), self.n_directions),
            )

            if self.use_mode_gated_experts:
                self.regression_head = ModeGatedGroupConditionedRegressionHead(
                    hidden_dim=int(fusion_hidden),
                    group_slices=reg_slices,
                    dropout=float(reg_dropout),
                    output_order=expected_group_order,
                )
            else:
                self.regression_head = GroupConditionedRegressionExpert(
                    hidden_dim=int(fusion_hidden),
                    group_slices=reg_slices,
                    dropout=float(reg_dropout),
                    output_order=expected_group_order,
                )

            # Optional recurrent module is constructed last. F2 and F4 therefore
            # start with bitwise-identical parameters for every shared tensor.
            self.trial_rnn = None
            if self.recurrent_type == "trial_lstm":
                self.trial_rnn = nn.LSTM(
                    input_size=self.local_feature_dim,
                    hidden_size=int(lstm_hidden),
                    num_layers=1,
                    batch_first=True,
                    bidirectional=False,
                )

        def make_mode_gate(self, flat_mode, dtype):
            if self.use_mode_gated_experts:
                return F.one_hot(
                    flat_mode.long(),
                    num_classes=self.n_modes,
                ).to(device=flat_mode.device, dtype=dtype)
            return torch.zeros(
                flat_mode.shape[0],
                self.n_modes,
                device=flat_mode.device,
                dtype=dtype,
            )

        def _encode_local_windows(self, X_trial, mode_trial, session_id):
            batch_size, trial_steps, n_lags, n_neurons = X_trial.shape
            if n_lags != self.n_lags:
                raise ValueError("Unexpected local lag dimension.")

            flat_windows = X_trial.reshape(
                batch_size * trial_steps,
                n_lags,
                n_neurons,
            )
            z = self.session_adapters[int(session_id)](flat_windows)
            flat_mode = mode_trial.long().repeat_interleave(trial_steps)

            if self.use_mode_embedding:
                mode_emb = self.mode_embedding(flat_mode)
                mode_sequence = mode_emb.unsqueeze(1).expand(-1, n_lags, -1)
                temporal_input = torch.cat([z, mode_sequence], dim=-1)
            else:
                temporal_input = z

            cnn_sequence = self.cnn_encoder(
                temporal_input.transpose(1, 2)
            ).transpose(1, 2)
            local_context = cnn_sequence.mean(dim=1)
            local_features = local_context.reshape(batch_size, trial_steps, -1)
            return local_features, temporal_input, flat_mode

        def forward_single_session(self, X_trial, session_id, mode_true_for_reg):
            batch_size, trial_steps, _, _ = X_trial.shape
            local_features, direction_input, flat_mode = self._encode_local_windows(
                X_trial=X_trial,
                mode_trial=mode_true_for_reg,
                session_id=session_id,
            )

            if self.trial_rnn is None:
                trial_context_sequence = local_features
            else:
                # Zero state per trial batch; causal sequence; no inter-trial carry.
                trial_context_sequence, _ = self.trial_rnn(local_features)

            flat_context = trial_context_sequence.reshape(
                batch_size * trial_steps,
                self.temporal_output_dim,
            )
            group_contexts = flat_context.unsqueeze(1).expand(
                -1, len(self.group_order), -1
            )

            flat_session_ids = torch.full(
                (batch_size * trial_steps,),
                fill_value=int(session_id),
                dtype=torch.long,
                device=X_trial.device,
            )
            session_emb = self.session_embedding(flat_session_ids)

            direction_features = (
                direction_input.detach()
                if self.detach_direction_branch
                else direction_input
            )
            direction_session_emb = (
                session_emb
                if self.share_session_embedding_with_direction
                else session_emb.detach()
            )
            direction_mlp_context = self.direction_mlp_branch(
                direction_features.reshape(batch_size * trial_steps, -1)
            )

            n_flat, n_groups, _ = group_contexts.shape
            expanded_session = session_emb.unsqueeze(1).expand(-1, n_groups, -1)
            fusion_input = torch.cat([group_contexts, expanded_session], dim=-1)
            h_reg_by_group = self.regression_fusion(
                fusion_input.reshape(n_flat * n_groups, -1)
            ).reshape(n_flat, n_groups, -1)

            direction_logits = self.direction_head(torch.cat(
                [direction_mlp_context, direction_session_emb], dim=-1
            ))

            mode_gate = self.make_mode_gate(flat_mode, h_reg_by_group.dtype)
            if self.use_mode_gated_experts:
                y_pred, y_active, y_passive = self.regression_head(
                    h_by_group=h_reg_by_group,
                    mode_gate=mode_gate,
                )
            else:
                y_pred = self.regression_head(h_reg_by_group)
                y_active = y_pred
                y_passive = y_pred

            return {
                "y_pred": y_pred.reshape(batch_size, trial_steps, -1),
                "y_active": y_active.reshape(batch_size, trial_steps, -1),
                "y_passive": y_passive.reshape(batch_size, trial_steps, -1),
                "direction_logits": direction_logits.reshape(
                    batch_size, trial_steps, -1
                ),
                "mode_gate": mode_gate.reshape(batch_size, trial_steps, -1),
                "local_features": local_features,
                "trial_context_sequence": trial_context_sequence,
            }

        def forward(self, X_padded, session_id, mode_true_for_reg):
            if X_padded.ndim != 4:
                raise ValueError("Expected [B,trial_steps,lags,neurons].")
            batch_size, trial_steps, _, _ = X_padded.shape
            session_id = session_id.long()
            mode_true_for_reg = mode_true_for_reg.long()

            y_pred_all = torch.zeros(
                batch_size, trial_steps, self.output_dim,
                device=X_padded.device, dtype=X_padded.dtype,
            )
            y_active_all = torch.zeros_like(y_pred_all)
            y_passive_all = torch.zeros_like(y_pred_all)
            direction_logits_all = torch.zeros(
                batch_size, trial_steps, self.n_directions,
                device=X_padded.device, dtype=X_padded.dtype,
            )
            mode_gate_all = torch.zeros(
                batch_size, trial_steps, self.n_modes,
                device=X_padded.device, dtype=X_padded.dtype,
            )

            for session_tensor in torch.unique(session_id):
                current_session = int(session_tensor.item())
                if not 0 <= current_session < self.n_sessions:
                    raise ValueError(f"Invalid session_id: {current_session}.")
                idx = torch.where(session_id == current_session)[0]
                n_neurons = self.n_neurons_per_session[current_session]
                out = self.forward_single_session(
                    X_trial=X_padded[idx, :, :, :n_neurons],
                    session_id=current_session,
                    mode_true_for_reg=mode_true_for_reg[idx],
                )
                y_pred_all[idx] = out["y_pred"]
                y_active_all[idx] = out["y_active"]
                y_passive_all[idx] = out["y_passive"]
                direction_logits_all[idx] = out["direction_logits"]
                mode_gate_all[idx] = out["mode_gate"]

            return {
                "y_pred": y_pred_all,
                "y_active": y_active_all,
                "y_passive": y_passive_all,
                "direction_logits": direction_logits_all,
                "mode_gate": mode_gate_all,
            }


    # ============================================================
    # CELL 23
    # ============================================================
    # ============================================================
    # F1-F5 definitions, construction, and architecture audit
    # ============================================================

    REG_GROUP_ORDER = ("pos", "joint_ang", "force", "vel")
    REG_GROUP_SLICES = {
        "pos": (0, 2),
        "joint_ang": (2, 9),
        "force": (9, 15),
        "vel": (15, 17),
    }
    OUTPUT_NAMES = (
        "pos_1", "pos_2",
        "joint_ang_1", "joint_ang_2", "joint_ang_3", "joint_ang_4",
        "joint_ang_5", "joint_ang_6", "joint_ang_7",
        "force_1", "force_2", "force_3",
        "moment_1", "moment_2", "moment_3",
        "vel_1", "vel_2",
    )

    assert tuple(REG_GROUP_SLICES.keys()) == REG_GROUP_ORDER
    assert REG_GROUP_SLICES == REG_SLICES
    assert len(OUTPUT_NAMES) == 17

    DIRECTION_DROPOUT = 0.25
    PASSIVE_DIRECTION_WEIGHT = 1.00

    COMMON_MODEL_CONFIG = {
        "latent_k": 64,
        "adapter_hidden": 128,
        "cnn_channels": 128,
        "mlp_branch_hidden": 256,
        "fusion_hidden": 256,
        "dropout": 0.40,
        "direction_dropout": DIRECTION_DROPOUT,
        "passive_direction_weight": PASSIVE_DIRECTION_WEIGHT,
        "reg_dropout": 0.40,
        "session_emb_dim": 8,
        "mode_emb_dim": 8,
        "use_direction_branch": True,
        "detach_direction_branch": True,
        "share_session_embedding_with_direction": True,
        "lambda_direction": 0.02,
        "mode_balanced_regression_loss": True,
        "normalization_type": "groupnorm",
        "cnn_dropout": 0.15,
        "groupnorm_groups": 8,
        "local_pooling_strategy": "mean_over_21_lags",
        "trial_sequence_steps": 40,
        "residual_initial_scale": 0.1,
    }


    def _make_variant(
        variant_id,
        label,
        cnn_block_specs,
        recurrent_type,
        lstm_hidden,
        use_mode_embedding=True,
        use_mode_gated_experts=True,
    ):
        config = dict(COMMON_MODEL_CONFIG)
        specs = tuple((int(k), int(n)) for k, n in cnn_block_specs)
        temporal_output_dim = (
            128 if recurrent_type == "none" else int(lstm_hidden)
        )
        config.update({
            "variant_id": variant_id,
            "variant_label": label,
            "model_variant": f"DYNAMO_{variant_id}_{label}",
            "cnn_block_specs": specs,
            "n_cnn_blocks": len(specs),
            "cnn_convs_total": sum(n for _, n in specs),
            "kernel_sizes": tuple(k for k, _ in specs),
            "cnn_block_style": "a10_preact_groupnorm_plain",
            "use_residual": False,
            "recurrent_type": str(recurrent_type),
            "lstm_hidden": int(lstm_hidden),
            "temporal_output_dim": temporal_output_dim,
            "use_mode_embedding": bool(use_mode_embedding),
            "use_mode_gated_experts": bool(use_mode_gated_experts),
            "mode_gate_strategy": (
                "true" if use_mode_gated_experts else "none"
            ),
            "pooling_strategy": (
                "independent_time_bins"
                if recurrent_type == "none"
                else "trial_lstm_many_to_many"
            ),
            "trial_sequence_strategy": (
                "independent_time_bins"
                if recurrent_type == "none"
                else "unidirectional_lstm_many_to_many"
            ),
            "lstm_initialization": (
                "none" if recurrent_type == "none" else "pytorch_default"
            ),
        })
        config["architecture_signature"] = (
            f"dynamo_fseries_{variant_id.lower()}_blocks{specs}_"
            f"groupnorm_res0_localmean_"
            f"trial_{recurrent_type}_h{lstm_hidden}_"
            f"modeemb{int(use_mode_embedding)}_modegate{int(use_mode_gated_experts)}_"
            f"dirdrop{int(round(config['direction_dropout'] * 100)):02d}_"
            f"passw{int(round(config['passive_direction_weight'] * 100)):03d}"
        )
        return config


    F1_CONFIG = _make_variant(
        "F1", "block1_k3x2_cnn_only",
        ((3, 2),), "none", 0,
    )
    F2_CONFIG = _make_variant(
        "F2", "block1_k3x2_plus_block2_k5x2_cnn_only",
        ((3, 2), (5, 2)), "none", 0,
    )
    F3_CONFIG = _make_variant(
        "F3", "f2_plus_trial_lstm64_many_to_many",
        ((3, 2), (5, 2)), "trial_lstm", 64,
    )
    F4_CONFIG = _make_variant(
        "F4", "f2_plus_trial_lstm128_many_to_many",
        ((3, 2), (5, 2)), "trial_lstm", 128,
    )
    F5_CONFIG = _make_variant(
        "F5", "f4_without_mode_embedding_or_mode_gated_experts",
        ((3, 2), (5, 2)), "trial_lstm", 128,
        use_mode_embedding=False,
        use_mode_gated_experts=False,
    )

    ABLATION_CONFIGS = {
        "F1": F1_CONFIG,
        "F2": F2_CONFIG,
        "F3": F3_CONFIG,
        "F4": F4_CONFIG,
        "F5": F5_CONFIG,
    }
    VARIANT_IDS_TO_RUN = TRAINED_VARIANT_IDS
    VARIANT_IDS_TO_REPORT = REPORT_VARIANT_IDS
    assert tuple(ABLATION_CONFIGS) == ABLATION_VARIANT_IDS


    def build_state_model_from_data(
        reg_data_by_session,
        lag_bins,
        reg_slices,
        model_config,
        device,
    ):
        neurons = [
            int(item["X"].shape[-1])
            for item in reg_data_by_session["train"]
        ]
        output_dim = int(reg_data_by_session["train"][0]["y_reg"].shape[-1])

        model = DYNAMOFinalTrialDecoder(
            n_neurons_per_session=neurons,
            latent_k=model_config["latent_k"],
            n_lags=len(lag_bins),
            output_dim=output_dim,
            reg_slices=reg_slices,
            cnn_block_specs=model_config["cnn_block_specs"],
            recurrent_type=model_config["recurrent_type"],
            use_mode_embedding=model_config["use_mode_embedding"],
            use_mode_gated_experts=model_config["use_mode_gated_experts"],
            adapter_hidden=model_config["adapter_hidden"],
            cnn_channels=model_config["cnn_channels"],
            lstm_hidden=model_config["lstm_hidden"],
            mlp_branch_hidden=model_config["mlp_branch_hidden"],
            fusion_hidden=model_config["fusion_hidden"],
            dropout=model_config["dropout"],
            direction_dropout=model_config["direction_dropout"],
            reg_dropout=model_config["reg_dropout"],
            n_sessions=len(neurons),
            session_emb_dim=model_config["session_emb_dim"],
            mode_emb_dim=model_config["mode_emb_dim"],
            n_directions=len(KEEP_DIRECTIONS),
            n_modes=2,
            cnn_dropout=model_config["cnn_dropout"],
            groupnorm_groups=model_config["groupnorm_groups"],
            detach_direction_branch=True,
            share_session_embedding_with_direction=True,
        ).to(device)

        info = {
            "model_variant": model_config["model_variant"],
            "variant_id": model_config["variant_id"],
            "variant_label": model_config["variant_label"],
            "architecture_signature": model_config["architecture_signature"],
            "direction_branch": (
                "per-target detached local temporal input plus shared session embedding"
            ),
            "regression_branch": (
                "GroupNorm local CNN; optional causal trial LSTM many-to-many"
            ),
            "n_neurons_per_session": neurons,
            "output_dim": output_dim,
            "n_lags": len(lag_bins),
            "trial_sequence_steps": EXPECTED_TRIAL_SEQUENCE_STEPS,
            "n_sessions": len(neurons),
            "n_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "n_total_params": sum(p.numel() for p in model.parameters()),
            "cnn_block_specs": model.cnn_block_specs,
            "n_cnn_blocks": model.n_cnn_blocks,
            "cnn_convs_total": model.cnn_convs_total,
            "cnn_block_style": model.cnn_block_style,
            "normalization_type": model.normalization_type,
            "cnn_dropout": model.cnn_dropout,
            "use_residual": model.use_residual,
            "recurrent_type": model.recurrent_type,
            "lstm_hidden": model_config["lstm_hidden"],
            "temporal_output_dim": model.temporal_output_dim,
            "mode_gate_strategy": model.mode_gate_strategy,
            "use_mode_embedding": model.use_mode_embedding,
            "use_mode_gated_experts": model.use_mode_gated_experts,
            "local_pooling_strategy": model.local_pooling_strategy,
            "pooling_strategy": model.pooling_strategy,
            "trial_sequence_strategy": model.trial_sequence_strategy,
            "lstm_initialization": model_config["lstm_initialization"],
        }
        return model, info


    # ============================================================
    # Canonical paired initialization for all F-series contrasts
    # ============================================================

    CANONICAL_SHARED_INITIALIZATION_VARIANT_ID = "F4"


    def _capture_global_rng_state():
        return {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch_cpu": torch.get_rng_state().clone(),
            "torch_cuda": (
                [state.clone() for state in torch.cuda.get_rng_state_all()]
                if torch.cuda.is_available()
                else None
            ),
            "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
            "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        }


    def _restore_global_rng_state(state):
        random.setstate(state["python"])
        np.random.set_state(state["numpy"])
        torch.set_rng_state(state["torch_cpu"])
        if torch.cuda.is_available() and state["torch_cuda"] is not None:
            torch.cuda.set_rng_state_all(state["torch_cuda"])
        torch.backends.cudnn.benchmark = bool(state["cudnn_benchmark"])
        torch.backends.cudnn.deterministic = bool(
            state["cudnn_deterministic"]
        )


    def _copy_matching_state_tensors_from_reference(
        target_model,
        reference_model,
    ):
        """
        Copy every state tensor with the same key and shape.

        This makes all architecturally shared tensors start bitwise-identically
        across F1-F5. Variant-specific tensors retain their own default PyTorch
        initialization.
        """

        target_state = target_model.state_dict()
        reference_state = reference_model.state_dict()
        copied_keys = []

        for key, target_tensor in target_state.items():
            if key not in reference_state:
                continue
            reference_tensor = reference_state[key]
            if tuple(reference_tensor.shape) != tuple(target_tensor.shape):
                continue
            target_state[key] = reference_tensor.detach().to(
                device=target_tensor.device,
                dtype=target_tensor.dtype,
            ).clone()
            copied_keys.append(key)

        target_model.load_state_dict(target_state, strict=True)

        verified_target_state = target_model.state_dict()
        for key in copied_keys:
            if not torch.equal(
                verified_target_state[key].detach().cpu(),
                reference_state[key].detach().cpu(),
            ):
                raise RuntimeError(
                    f"Canonical shared initialization failed for tensor: {key}"
                )

        return tuple(sorted(copied_keys))


    def apply_canonical_f4_shared_initialization(
        model,
        reg_data_by_session,
        lag_bins,
        reg_slices,
        fold_seed,
    ):
        """
        Use an independently reconstructed F4 model as the canonical source for
        all same-key, same-shape tensors.

        RNG state is restored afterward, so constructing the reference model cannot
        perturb the target model's later training stream.
        """

        rng_state = _capture_global_rng_state()
        try:
            set_seed(int(fold_seed), deterministic=DETERMINISTIC_RUNS)
            reference_model, _ = build_state_model_from_data(
                reg_data_by_session=reg_data_by_session,
                lag_bins=lag_bins,
                reg_slices=reg_slices,
                model_config=F4_CONFIG,
                device=torch.device("cpu"),
            )
            copied_keys = _copy_matching_state_tensors_from_reference(
                target_model=model,
                reference_model=reference_model,
            )
        finally:
            _restore_global_rng_state(rng_state)

        if len(copied_keys) == 0:
            raise RuntimeError("No canonical shared tensors were copied.")

        return {
            "reference_variant_id": CANONICAL_SHARED_INITIALIZATION_VARIANT_ID,
            "n_copied_tensors": int(len(copied_keys)),
            "copied_keys": copied_keys,
        }


    def print_model_info(model_config, model_info):
        required = {
            "variant_id", "variant_label", "normalization_type",
            "local_pooling_strategy", "trial_sequence_strategy", "n_params",
            "n_total_params", "cnn_block_specs", "n_cnn_blocks",
            "cnn_convs_total", "cnn_block_style", "cnn_dropout",
            "use_residual", "recurrent_type", "lstm_hidden",
            "temporal_output_dim", "mode_gate_strategy",
            "use_mode_embedding", "use_mode_gated_experts",
            "n_neurons_per_session", "n_lags", "trial_sequence_steps",
        }
        missing = sorted(required - set(model_info))
        if missing:
            raise KeyError(f"Missing model-info fields: {missing}")

        print("Variant:", model_info["variant_id"], model_info["variant_label"])
        print(
            "CNN:", model_info["cnn_block_style"],
            "specs:", model_info["cnn_block_specs"],
            "normalization:", model_info["normalization_type"],
        )
        print(
            "CNN blocks:", model_info["n_cnn_blocks"],
            "total convs:", model_info["cnn_convs_total"],
            "dropout:", model_info["cnn_dropout"],
            "residual:", model_info["use_residual"],
        )
        print(
            "RNN:", model_info["recurrent_type"],
            "hidden:", model_info["lstm_hidden"],
            "trial strategy:", model_info["trial_sequence_strategy"],
        )
        print(
            "Mode embedding:", model_info["use_mode_embedding"],
            "mode-gated experts:", model_info["use_mode_gated_experts"],
        )
        print("Parameters:", model_info["n_params"])


    def _conv_layers(block):
        return block.main_conv_layers()


    def audit_ablation_architecture(model, model_config):
        if not isinstance(model, DYNAMOFinalTrialDecoder):
            raise TypeError("Unexpected model type.")
        if model.cnn_block_specs != model_config["cnn_block_specs"]:
            raise AssertionError("CNN block specification mismatch.")
        if len(model.cnn_encoder) != model_config["n_cnn_blocks"]:
            raise AssertionError("Wrong number of CNN blocks.")
        if not np.isclose(model.cnn_dropout, 0.15):
            raise AssertionError("Unexpected CNN dropout.")

        for block, (kernel, n_convs) in zip(
            model.cnn_encoder, model_config["cnn_block_specs"]
        ):
            if not isinstance(block, A10PlainPreActConvBlock1D):
                raise TypeError("Unexpected CNN block type.")
            convs = _conv_layers(block)
            if len(convs) != n_convs:
                raise AssertionError("Wrong number of Conv1d layers in block.")
            if not all(tuple(conv.kernel_size) == (kernel,) for conv in convs):
                raise AssertionError("Wrong kernel size.")
            if not isinstance(block.norm1, nn.GroupNorm):
                raise AssertionError("GroupNorm is required.")
            if not isinstance(block.norm2, nn.GroupNorm):
                raise AssertionError("Second GroupNorm is required.")
            if sum(isinstance(m, nn.Dropout) for m in block.modules()) != 1:
                raise AssertionError("Exactly one CNN dropout is required per block.")

            if block.use_residual or hasattr(block, "residual_scale"):
                raise AssertionError("F1–F5 must use plain CNN blocks.")

        expected_input_dim = 72 if model_config["use_mode_embedding"] else 64
        if model.temporal_input_dim != expected_input_dim:
            raise AssertionError("Temporal input dimension mismatch.")
        if (model.mode_embedding is not None) != model_config["use_mode_embedding"]:
            raise AssertionError("Mode embedding mismatch.")
        if model.use_mode_gated_experts != model_config["use_mode_gated_experts"]:
            raise AssertionError("Mode-gated expert flag mismatch.")
        if model_config["use_mode_gated_experts"]:
            if not isinstance(model.regression_head, ModeGatedGroupConditionedRegressionHead):
                raise AssertionError("Expected two true-mode regression experts.")
        else:
            if not isinstance(model.regression_head, GroupConditionedRegressionExpert):
                raise AssertionError("Expected one shared regression expert.")

        if model.temporal_output_dim != model_config["temporal_output_dim"]:
            raise AssertionError("Temporal output dimension mismatch.")
        if model.regression_fusion[0].in_features != model.temporal_output_dim + 8:
            raise AssertionError("Regression fusion input dimension mismatch.")

        if model_config["recurrent_type"] == "none":
            if model.trial_rnn is not None:
                raise AssertionError("F1/F2 must not contain an LSTM.")
            if model.trial_sequence_strategy != "independent_time_bins":
                raise AssertionError("CNN-only variants must decode bins independently.")
        else:
            if not isinstance(model.trial_rnn, nn.LSTM):
                raise AssertionError("F3-F5 must contain an LSTM.")
            if model.trial_rnn.input_size != 128:
                raise AssertionError("Trial LSTM input size must be 128.")
            if model.trial_rnn.hidden_size != model_config["lstm_hidden"]:
                raise AssertionError("Trial LSTM hidden size mismatch.")
            if model.trial_rnn.num_layers != 1:
                raise AssertionError("Trial LSTM must have one layer.")
            if model.trial_rnn.bidirectional:
                raise AssertionError("Trial LSTM must be causal and unidirectional.")
            if model.trial_rnn.dropout != 0.0:
                raise AssertionError("Single-layer LSTM dropout must be zero.")
            if model.trial_sequence_strategy != "unidirectional_lstm_many_to_many":
                raise AssertionError("F3-F5 must decode every LSTM output.")

        return {
            "variant_id": model_config["variant_id"],
            "n_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "audit_passed": True,
        }


    # ============================================================
    # CELL 24
    # ============================================================
    # ============================================================
    # Synthetic architecture, causality, mode, residual, and gradient audits
    # ============================================================

    SYNTHETIC_NEURON_COUNTS = [29, 23, 65, 56]


    def _build_synthetic_ablation_model(config):
        return DYNAMOFinalTrialDecoder(
            n_neurons_per_session=SYNTHETIC_NEURON_COUNTS,
            latent_k=config["latent_k"],
            n_lags=21,
            output_dim=17,
            reg_slices=REG_GROUP_SLICES,
            cnn_block_specs=config["cnn_block_specs"],
            recurrent_type=config["recurrent_type"],
            use_mode_embedding=config["use_mode_embedding"],
            use_mode_gated_experts=config["use_mode_gated_experts"],
            adapter_hidden=128,
            cnn_channels=128,
            lstm_hidden=config["lstm_hidden"],
            mlp_branch_hidden=256,
            fusion_hidden=256,
            dropout=0.40,
            direction_dropout=config["direction_dropout"],
            reg_dropout=0.40,
            n_sessions=4,
            session_emb_dim=8,
            mode_emb_dim=8,
            n_directions=4,
            n_modes=2,
            cnn_dropout=0.15,
            groupnorm_groups=8,
            detach_direction_branch=True,
            share_session_embedding_with_direction=True,
        )


    B = 8
    TRIAL_STEPS = 40
    X_SYNTHETIC = torch.randn(B, TRIAL_STEPS, 21, 65)
    SESSION_SYNTHETIC = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3])
    MODE_SYNTHETIC = torch.tensor([0, 1, 0, 1, 1, 0, 1, 0])
    DIRECTION_SYNTHETIC = torch.tensor([0, 1, 2, 3, 1, 2, 3, 0])

    architecture_rows = []
    parameter_counts = {}

    for variant_id, config in ABLATION_CONFIGS.items():
        set_seed(3043, deterministic=True)
        model = _build_synthetic_ablation_model(config)
        audit = audit_ablation_architecture(model, config)
        parameter_counts[variant_id] = audit["n_params"]

        model.train()
        model.zero_grad(set_to_none=True)
        outputs = model(
            X_padded=X_SYNTHETIC,
            session_id=SESSION_SYNTHETIC,
            mode_true_for_reg=MODE_SYNTHETIC,
        )
        assert outputs["y_pred"].shape == (B, TRIAL_STEPS, 17)
        assert outputs["direction_logits"].shape == (B, TRIAL_STEPS, 4)
        assert outputs["mode_gate"].shape == (B, TRIAL_STEPS, 2)
        assert torch.isfinite(outputs["y_pred"]).all()

        if config["use_mode_gated_experts"]:
            expected_gate = F.one_hot(MODE_SYNTHETIC, 2).float().unsqueeze(1)
            expected_gate = expected_gate.expand(-1, TRIAL_STEPS, -1)
            assert torch.equal(outputs["mode_gate"], expected_gate)
        else:
            assert torch.count_nonzero(outputs["mode_gate"]) == 0
            assert torch.equal(outputs["y_pred"], outputs["y_active"])
            assert torch.equal(outputs["y_pred"], outputs["y_passive"])

        outputs["y_pred"].square().mean().backward()
        assert _conv_layers(model.cnn_encoder[0])[0].weight.grad is not None
        assert float(_conv_layers(model.cnn_encoder[0])[0].weight.grad.abs().sum()) > 0.0
        if model.trial_rnn is not None:
            assert model.trial_rnn.weight_ih_l0.grad is not None
            assert float(model.trial_rnn.weight_ih_l0.grad.abs().sum()) > 0.0

        # Direction loss must not update CNN, trial LSTM, or regression heads.
        model.zero_grad(set_to_none=True)
        outputs = model(X_SYNTHETIC, SESSION_SYNTHETIC, MODE_SYNTHETIC)
        direction_flat = DIRECTION_SYNTHETIC.repeat_interleave(TRIAL_STEPS)
        F.cross_entropy(
            outputs["direction_logits"].reshape(-1, 4), direction_flat
        ).backward()
        allowed = (
            "direction_mlp_branch.",
            "direction_head.",
            "session_embedding.",
        )
        leaked = [
            name
            for name, parameter in model.named_parameters()
            if parameter.grad is not None
            and float(parameter.grad.detach().abs().sum()) > 0.0
            and not name.startswith(allowed)
        ]
        assert not leaked, (variant_id, leaked)

        architecture_rows.append({
            "variant_id": variant_id,
            "variant_label": config["variant_label"],
            "n_params_synthetic": audit["n_params"],
            "cnn_block_specs": str(config["cnn_block_specs"]),
            "n_cnn_blocks": config["n_cnn_blocks"],
            "cnn_convs_total": config["cnn_convs_total"],
            "cnn_dropout_modules_total": sum(
                isinstance(module, nn.Dropout)
                for block in model.cnn_encoder
                for module in block.modules()
            ),
            "use_residual": config["use_residual"],
            "recurrent_type": config["recurrent_type"],
            "lstm_hidden": config["lstm_hidden"],
            "temporal_output_dim": config["temporal_output_dim"],
            "use_mode_embedding": config["use_mode_embedding"],
            "use_mode_gated_experts": config["use_mode_gated_experts"],
            "audit_passed": True,
        })

    # Exact trainable-parameter contrasts implied by the frozen architecture.
    assert parameter_counts["F4"] - parameter_counts["F2"] == 132_096
    assert parameter_counts["F4"] - parameter_counts["F3"] == 98_816

    # F2 and F4 have identical shared tensor shapes and construct the LSTM last.
    set_seed(3043, deterministic=True)
    f2_initial = _build_synthetic_ablation_model(F2_CONFIG).state_dict()
    set_seed(3043, deterministic=True)
    f4_initial = _build_synthetic_ablation_model(F4_CONFIG).state_dict()
    shared_keys = sorted(set(f2_initial) & set(f4_initial))
    assert shared_keys
    assert all(torch.equal(f2_initial[key], f4_initial[key]) for key in shared_keys)
    assert set(f4_initial) - set(f2_initial) == {
        "trial_rnn.weight_ih_l0",
        "trial_rnn.weight_hh_l0",
        "trial_rnn.bias_ih_l0",
        "trial_rnn.bias_hh_l0",
    }

    # Causality: future trial bins cannot affect earlier predictions.
    for config in (F3_CONFIG, F4_CONFIG, F5_CONFIG):
        set_seed(777, deterministic=True)
        model = _build_synthetic_ablation_model(config).eval()
        X_BASE = torch.randn(2, TRIAL_STEPS, 21, 65)
        X_FUTURE_CHANGED = X_BASE.clone()
        X_FUTURE_CHANGED[:, 25:, :, :] += 50.0
        S_BASE = torch.tensor([2, 2])
        M_BASE = torch.tensor([0, 1])
        with torch.no_grad():
            Y_BASE = model(X_BASE, S_BASE, M_BASE)["y_pred"]
            Y_CHANGED = model(X_FUTURE_CHANGED, S_BASE, M_BASE)["y_pred"]
        assert torch.equal(Y_BASE[:, :25], Y_CHANGED[:, :25])
        assert not torch.equal(Y_BASE[:, 25:], Y_CHANGED[:, 25:])


    # Canonical F4 shared initialization must match every same-key/same-shape tensor.
    set_seed(3043, deterministic=True)
    canonical_f4_model = _build_synthetic_ablation_model(F4_CONFIG)
    canonical_f4_state = canonical_f4_model.state_dict()

    canonical_copy_counts = {}
    for variant_id, config in ABLATION_CONFIGS.items():
        set_seed(3043, deterministic=True)
        target_model = _build_synthetic_ablation_model(config)
        copied_keys = _copy_matching_state_tensors_from_reference(
            target_model=target_model,
            reference_model=canonical_f4_model,
        )
        canonical_copy_counts[variant_id] = len(copied_keys)
        target_state = target_model.state_dict()
        for key in copied_keys:
            assert torch.equal(target_state[key], canonical_f4_state[key])

    assert canonical_copy_counts["F4"] == len(canonical_f4_state)
    # F5 must be exactly invariant to supplied mode labels.
    set_seed(991, deterministic=True)
    f5_mode_test = _build_synthetic_ablation_model(F5_CONFIG).eval()
    x_mode_test = torch.randn(3, TRIAL_STEPS, 21, 65)
    session_mode_test = torch.tensor([2, 2, 2])
    with torch.no_grad():
        f5_mode0 = f5_mode_test(
            x_mode_test,
            session_mode_test,
            torch.zeros(3, dtype=torch.long),
        )
        f5_mode1 = f5_mode_test(
            x_mode_test,
            session_mode_test,
            torch.ones(3, dtype=torch.long),
        )
    assert torch.equal(f5_mode0["y_pred"], f5_mode1["y_pred"])
    assert torch.count_nonzero(f5_mode0["mode_gate"]) == 0
    assert torch.count_nonzero(f5_mode1["mode_gate"]) == 0

    # Trials must remain independent within a mixed-session batch.
    set_seed(992, deterministic=True)
    f4_batch_test = _build_synthetic_ablation_model(F4_CONFIG).eval()
    anchor_trial = torch.randn(1, TRIAL_STEPS, 21, 65)
    other_a = torch.randn(1, TRIAL_STEPS, 21, 65)
    other_b = torch.randn(1, TRIAL_STEPS, 21, 65)
    with torch.no_grad():
        anchor_a = f4_batch_test(
            torch.cat([anchor_trial, other_a], dim=0),
            torch.tensor([2, 0]),
            torch.tensor([0, 1]),
        )["y_pred"][0]
        anchor_b = f4_batch_test(
            torch.cat([anchor_trial, other_b], dim=0),
            torch.tensor([2, 3]),
            torch.tensor([0, 1]),
        )["y_pred"][0]
    assert torch.equal(anchor_a, anchor_b)

    architecture_audit_df = pd.DataFrame(architecture_rows)
    assert tuple(architecture_audit_df["variant_id"]) == ABLATION_VARIANT_IDS
    assert architecture_audit_df["audit_passed"].all()
    assert architecture_audit_df["cnn_dropout_modules_total"].tolist() == [1, 2, 2, 2, 2]

    print("All F1-F5 architecture, mode, gradient, and causality audits passed.")
    display(architecture_audit_df)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


    # ============================================================
    # CELL 25
    # ============================================================
    # ============================================================
    # Generic forward sanity check for F1-F5 trial-sequence models
    # ============================================================

    def forward_sanity_check(
        model,
        loader,
        device,
        output_dim,
        n_directions,
        n_modes=2,
        keep_directions=None,
    ):
        was_training = bool(model.training)
        try:
            model.eval()
            with torch.no_grad():
                batch = move_batch_to_device(next(iter(loader)), device)
                outputs = model(
                    X_padded=batch["X"],
                    session_id=batch["session_id"],
                    mode_true_for_reg=batch["mode"],
                )
        finally:
            model.train(was_training)

        batch_size, trial_steps = batch["X"].shape[:2]
        assert set(outputs) == {
            "y_pred", "y_active", "y_passive",
            "direction_logits", "mode_gate",
        }
        assert outputs["y_pred"].shape == (batch_size, trial_steps, output_dim)
        assert outputs["y_active"].shape == (batch_size, trial_steps, output_dim)
        assert outputs["y_passive"].shape == (batch_size, trial_steps, output_dim)
        assert outputs["direction_logits"].shape == (
            batch_size, trial_steps, n_directions
        )
        assert outputs["mode_gate"].shape == (
            batch_size, trial_steps, n_modes
        )

        if model.use_mode_gated_experts:
            expected_gate = F.one_hot(
                batch["mode"].long(), num_classes=n_modes
            ).float().unsqueeze(1).expand(-1, trial_steps, -1)
            assert torch.allclose(
                outputs["mode_gate"].cpu(), expected_gate.cpu(), atol=1e-6
            )
        else:
            assert torch.count_nonzero(outputs["mode_gate"]) == 0
            assert torch.equal(outputs["y_pred"], outputs["y_active"])
            assert torch.equal(outputs["y_pred"], outputs["y_passive"])

        assert torch.isfinite(outputs["y_pred"]).all()
        assert torch.isfinite(outputs["direction_logits"]).all()

        print(
            "Forward check passed:",
            f"blocks={model.cnn_block_specs},",
            f"rnn={model.recurrent_type},",
            f"hidden={model.temporal_output_dim},",
            f"mode={model.mode_gate_strategy},",
            f"residual={model.use_residual}",
        )
        return batch, outputs


    # ============================================================
    # CELL 26
    # ============================================================
    # ============================================================
    # Train / evaluation loops for hierarchical trial-sequence models
    # ============================================================


    def _flatten_trial_batch(batch, outputs):
        batch_size, trial_steps, output_dim = batch["y"].shape
        flat_count = batch_size * trial_steps

        flat = {
            "y": batch["y"].reshape(flat_count, output_dim),
            "mode": batch["mode"].long().repeat_interleave(trial_steps),
            "direction": batch["direction"].long().repeat_interleave(trial_steps),
            "y_pred": outputs["y_pred"].reshape(flat_count, output_dim),
            "direction_logits": outputs["direction_logits"].reshape(
                flat_count, -1
            ),
        }
        if flat["y_pred"].shape[0] != flat_count:
            raise RuntimeError("Flattened prediction count mismatch.")
        return flat


    def train_one_epoch_state_conditioned(
        model,
        loader,
        optimizer,
        device,
        reg_slices,
        group_weights,
        lambda_direction=0.02,
        grad_clip=1.0,
    ):
        model.train()

        running = {
            "total": 0.0,
            "reg": 0.0,
            "direction": 0.0,
            "n_samples": 0,
            "n_trial_entries": 0,
            "n_batches": 0,
        }
        correct_direction = 0

        for batch in loader:
            batch = move_batch_to_device(batch, device)
            batch_trials, trial_steps = batch["X"].shape[:2]
            flat_count = int(batch_trials * trial_steps)

            optimizer.zero_grad(set_to_none=True)
            outputs = model(
                X_padded=batch["X"],
                session_id=batch["session_id"],
                mode_true_for_reg=batch["mode"],
            )
            flat = _flatten_trial_batch(batch, outputs)

            flat_outputs = {
                "y_pred": flat["y_pred"],
                "direction_logits": flat["direction_logits"],
            }
            losses = multitask_loss(
                outputs=flat_outputs,
                y_true=flat["y"],
                direction_true=flat["direction"],
                reg_slices=reg_slices,
                group_weights=group_weights,
                lambda_direction=lambda_direction,
                mode_true=flat["mode"],
            )

            losses["total"].backward()
            if grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    float(grad_clip),
                )
            optimizer.step()

            with torch.no_grad():
                direction_pred = torch.argmax(
                    flat["direction_logits"], dim=-1
                )
                correct_direction += int(
                    (direction_pred == flat["direction"]).sum().item()
                )

            running["total"] += float(losses["total"].item()) * flat_count
            running["reg"] += float(losses["reg"].item()) * flat_count
            running["direction"] += (
                float(losses["direction"].item()) * flat_count
            )
            running["n_samples"] += flat_count
            running["n_trial_entries"] += int(batch_trials)
            running["n_batches"] += 1

        n_samples = max(running["n_samples"], 1)
        return {
            "total": running["total"] / n_samples,
            "reg": running["reg"] / n_samples,
            "direction": running["direction"] / n_samples,
            "direction_acc": correct_direction / n_samples,
            "n_samples": running["n_samples"],
            "n_trial_entries": running["n_trial_entries"],
            "n_batches": running["n_batches"],
        }


    @torch.no_grad()
    def evaluate_state_conditioned(
        model,
        loader,
        device,
        reg_slices,
        group_weights,
        lambda_direction=0.02,
    ):
        model.eval()

        group_names = tuple(reg_slices.keys())
        mode_values = (0, 1)
        squared_error_sum = {
            mode_value: {name: 0.0 for name in group_names}
            for mode_value in mode_values
        }
        element_count = {
            mode_value: {name: 0 for name in group_names}
            for mode_value in mode_values
        }

        direction_loss_sum = 0.0
        correct_direction = 0
        n_samples = 0
        n_trial_entries = 0
        n_batches = 0

        for batch in loader:
            batch = move_batch_to_device(batch, device)
            batch_trials, trial_steps = batch["X"].shape[:2]
            outputs = model(
                X_padded=batch["X"],
                session_id=batch["session_id"],
                mode_true_for_reg=batch["mode"],
            )
            flat = _flatten_trial_batch(batch, outputs)
            flat_count = int(flat["y"].shape[0])

            direction_loss_sum += float(F.cross_entropy(
                flat["direction_logits"],
                flat["direction"],
                reduction="sum",
            ).item())
            direction_pred = torch.argmax(
                flat["direction_logits"], dim=-1
            )
            correct_direction += int(
                (direction_pred == flat["direction"]).sum().item()
            )

            squared_error = (flat["y_pred"] - flat["y"]).pow(2)
            for mode_value in mode_values:
                mode_mask = flat["mode"] == mode_value
                if not torch.any(mode_mask):
                    continue
                for group_name, (start, end) in reg_slices.items():
                    group_error = squared_error[mode_mask, start:end]
                    squared_error_sum[mode_value][group_name] += float(
                        group_error.sum().item()
                    )
                    element_count[mode_value][group_name] += int(
                        group_error.numel()
                    )

            n_samples += flat_count
            n_trial_entries += int(batch_trials)
            n_batches += 1

        if n_samples == 0:
            raise RuntimeError("Validation loader produced zero target samples.")

        mode_losses = []
        for mode_value in mode_values:
            weighted_group_loss = 0.0
            total_group_weight = 0.0
            for group_name in group_names:
                count = element_count[mode_value][group_name]
                if count <= 0:
                    raise RuntimeError(
                        f"No validation elements for mode={mode_value}, "
                        f"group={group_name}."
                    )
                group_mse = squared_error_sum[mode_value][group_name] / count
                weight = float(group_weights.get(group_name, 1.0))
                weighted_group_loss += weight * group_mse
                total_group_weight += weight
            mode_losses.append(weighted_group_loss / total_group_weight)

        reg_loss = float(np.mean(mode_losses))
        direction_loss = float(direction_loss_sum / n_samples)
        total_loss = float(
            reg_loss + float(lambda_direction) * direction_loss
        )

        return {
            "total": total_loss,
            "reg": reg_loss,
            "direction": direction_loss,
            "direction_acc": correct_direction / n_samples,
            "n_samples": n_samples,
            "n_trial_entries": n_trial_entries,
            "n_batches": n_batches,
        }

    # ============================================================
    # CELL 27
    # ============================================================
    # ============================================================
    # Full training routine with validation-based checkpointing
    # Includes elapsed-time and ETA reporting
    # ============================================================

    import time

    TRAIN_CONFIG = {
        "epochs": 100,
        "lr": 3e-4,
        "weight_decay": 1e-3,
        "patience": 10,
        "min_delta": 1e-4,
        "scheduler_patience": 5,
        "scheduler_factor": 0.5,
        "grad_clip": 1.0,
        "log_every": 5,
    }


    def train_state_conditioned_model(
        model,
        mixed_loaders,
        device,
        reg_slices,
        group_weights,
        model_config,
        train_config,
        verbose=True
    ):
        """
        Train one model on one fold.

        Important:
            mixed_loaders must belong to the current fold only.

            mixed_loaders["train"] is used for weight updates.
            mixed_loaders["val"] is used for:
                early stopping
                best checkpoint selection
                LR scheduling

            The hold-out loader is absent from mixed_loaders in this notebook.
        """

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=train_config["lr"],
            weight_decay=train_config["weight_decay"]
        )

        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=train_config["scheduler_factor"],
            patience=train_config["scheduler_patience"]
        )

        best_val_reg = np.inf
        best_state_dict = None
        best_epoch = None
        bad_epochs = 0

        training_start_time = time.perf_counter()
        epoch_durations = []

        history = {
            "epoch": [],

            "train_total": [],
            "train_reg": [],
            "train_direction": [],
            "train_direction_acc": [],

            "val_total": [],
            "val_reg": [],
            "val_direction": [],
            "val_direction_acc": [],

            "lr": [],
            "epoch_seconds": [],
            "elapsed_seconds": [],
            "eta_max_seconds": []
        }

        for epoch in range(1, train_config["epochs"] + 1):

            epoch_start_time = time.perf_counter()

            train_metrics = train_one_epoch_state_conditioned(
                model=model,
                loader=mixed_loaders["train"],
                optimizer=optimizer,
                device=device,
                reg_slices=reg_slices,
                group_weights=group_weights,
                lambda_direction=model_config["lambda_direction"],
                grad_clip=train_config["grad_clip"]
            )

            val_metrics = evaluate_state_conditioned(
                model=model,
                loader=mixed_loaders["val"],
                device=device,
                reg_slices=reg_slices,
                group_weights=group_weights,
                lambda_direction=model_config["lambda_direction"]
            )

            scheduler.step(val_metrics["reg"])

            current_lr = optimizer.param_groups[0]["lr"]

            history["epoch"].append(epoch)

            history["train_total"].append(train_metrics["total"])
            history["train_reg"].append(train_metrics["reg"])
            history["train_direction"].append(train_metrics["direction"])
            history["train_direction_acc"].append(train_metrics["direction_acc"])

            history["val_total"].append(val_metrics["total"])
            history["val_reg"].append(val_metrics["reg"])
            history["val_direction"].append(val_metrics["direction"])
            history["val_direction_acc"].append(val_metrics["direction_acc"])

            history["lr"].append(current_lr)

            epoch_seconds = time.perf_counter() - epoch_start_time
            epoch_durations.append(epoch_seconds)
            elapsed_seconds = time.perf_counter() - training_start_time
            mean_epoch_seconds = float(np.mean(epoch_durations))
            remaining_epochs = max(train_config["epochs"] - epoch, 0)
            eta_max_seconds = mean_epoch_seconds * remaining_epochs

            history["epoch_seconds"].append(epoch_seconds)
            history["elapsed_seconds"].append(elapsed_seconds)
            history["eta_max_seconds"].append(eta_max_seconds)

            if val_metrics["reg"] < best_val_reg - train_config["min_delta"]:
                best_val_reg = val_metrics["reg"]
                best_epoch = epoch

                best_state_dict = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }

                bad_epochs = 0
            else:
                bad_epochs += 1

            should_log = (
                epoch == 1
                or epoch % int(train_config.get("log_every", 5)) == 0
                or bad_epochs >= train_config["patience"]
            )
            if verbose and should_log:
                print(
                    f"Epoch {epoch:03d} | "
                    f"train total: {train_metrics['total']:.5f} | "
                    f"train reg: {train_metrics['reg']:.5f} | "
                    f"train dir: {train_metrics['direction']:.5f} | "
                    f"train dir acc: {train_metrics['direction_acc']:.4f} | "
                    f"val total: {val_metrics['total']:.5f} | "
                    f"val reg: {val_metrics['reg']:.5f} | "
                    f"val dir: {val_metrics['direction']:.5f} | "
                    f"val dir acc: {val_metrics['direction_acc']:.4f} | "
                    f"best val reg: {best_val_reg:.5f} | "
                    f"bad epochs: {bad_epochs}/{train_config['patience']} | "
                    f"lr: {current_lr:.2e} | "
                    f"epoch sec: {epoch_seconds:.1f} | "
                    f"elapsed min: {elapsed_seconds / 60.0:.1f} | "
                    f"ETA max min: {eta_max_seconds / 60.0:.1f}"
                )

            if bad_epochs >= train_config["patience"]:
                if verbose:
                    print("Early stopping.")
                break

        if best_state_dict is not None:
            model.load_state_dict(best_state_dict)

        train_result = {
            "model": model,
            "history": history,
            "best_epoch": best_epoch,
            "best_val_reg": best_val_reg,
        }

        if verbose:
            print("\nTraining finished.")
            print("Best epoch:", best_epoch)
            print("Best val reg loss:", best_val_reg)
            print("Total training minutes:", (time.perf_counter() - training_start_time) / 60.0)

        return train_result





    # ============================================================
    # CELL 28
    # ============================================================
    # ============================================================
    # Collect flattened target-bin predictions from complete trial sequences
    # ============================================================

    @torch.no_grad()
    def collect_predictions_state_conditioned(
        model,
        loader,
        device,
        y_scaler=None,
    ):
        model.eval()

        keys = {
            "Y_true_scaled": [],
            "Y_pred_scaled": [],
            "direction_true": [],
            "direction_pred": [],
            "direction_logits": [],
            "mode_true": [],
            "mode_gate": [],
            "session_id": [],
            "trial_id": [],
            "original_trial_index": [],
            "time_bin": [],
        }

        for batch in loader:
            batch = move_batch_to_device(batch, device)
            outputs = model(
                X_padded=batch["X"],
                session_id=batch["session_id"],
                mode_true_for_reg=batch["mode"],
            )

            batch_trials, trial_steps, output_dim = batch["y"].shape
            flat_count = int(batch_trials * trial_steps)
            y_true_flat = batch["y"].reshape(flat_count, output_dim)
            y_pred_flat = outputs["y_pred"].reshape(flat_count, output_dim)
            direction_logits_flat = outputs["direction_logits"].reshape(
                flat_count, -1
            )
            direction_pred_flat = torch.argmax(
                direction_logits_flat, dim=-1
            )
            mode_gate_flat = outputs["mode_gate"].reshape(flat_count, -1)

            keys["Y_true_scaled"].append(
                y_true_flat.detach().cpu().numpy()
            )
            keys["Y_pred_scaled"].append(
                y_pred_flat.detach().cpu().numpy()
            )
            keys["direction_true"].append(
                batch["direction"].repeat_interleave(trial_steps).cpu().numpy()
            )
            keys["direction_pred"].append(
                direction_pred_flat.detach().cpu().numpy()
            )
            keys["direction_logits"].append(
                direction_logits_flat.detach().cpu().numpy()
            )
            keys["mode_true"].append(
                batch["mode"].repeat_interleave(trial_steps).cpu().numpy()
            )
            keys["mode_gate"].append(
                mode_gate_flat.detach().cpu().numpy()
            )
            keys["session_id"].append(
                batch["session_id"].repeat_interleave(trial_steps).cpu().numpy()
            )
            keys["trial_id"].append(
                batch["trial_id"].repeat_interleave(trial_steps).cpu().numpy()
            )
            keys["original_trial_index"].append(
                batch["original_trial_index"].repeat_interleave(
                    trial_steps
                ).cpu().numpy()
            )
            keys["time_bin"].append(
                batch["time_bin"].reshape(flat_count).cpu().numpy()
            )

        concatenated = {
            key: np.concatenate(values, axis=0)
            for key, values in keys.items()
        }
        concatenated["Y_true"] = inverse_transform_y(
            concatenated["Y_true_scaled"],
            y_scaler=y_scaler,
        )
        concatenated["Y_pred"] = inverse_transform_y(
            concatenated["Y_pred_scaled"],
            y_scaler=y_scaler,
        )
        return concatenated

    # ============================================================
    # CELL 29
    # ============================================================
    # ============================================================
    # Trial-entry grouping checks and trial-level direction voting
    # ============================================================

    def make_pred_group_key(pred_dict, i, use_original_trial_index=True):
        """
        Build the same trial-entry key used for leakage-safe splitting.

        Preferred:
            session_id + original_trial_index + mode

        Fallback:
            session_id + trial_id + mode
        """

        session_id = int(pred_dict["session_id"][i])
        mode = int(pred_dict["mode_true"][i])

        if use_original_trial_index and "original_trial_index" in pred_dict:
            trial_key = int(pred_dict["original_trial_index"][i])
            key_type = "orig"
        else:
            trial_key = int(pred_dict["trial_id"][i])
            key_type = "trialID"

        return (session_id, key_type, trial_key, mode)


    def check_trial_grouping(
        pred_dict,
        expected_samples_per_trial=40,
        use_original_trial_index=True
    ):
        """
        Check that expanded samples can be grouped back into trial-entries.
        """

        n_samples = len(pred_dict["direction_true"])

        groups = defaultdict(list)
        true_labels = defaultdict(list)
        time_bins = defaultdict(list)

        for i in range(n_samples):
            key = make_pred_group_key(
                pred_dict=pred_dict,
                i=i,
                use_original_trial_index=use_original_trial_index
            )

            groups[key].append(i)
            true_labels[key].append(int(pred_dict["direction_true"][i]))
            time_bins[key].append(int(pred_dict["time_bin"][i]))

        group_sizes = np.asarray(
            [len(v) for v in groups.values()],
            dtype=np.int64
        )

        mixed_label_groups = 0
        bad_size_groups = 0
        bad_timebin_groups = 0

        for key in groups.keys():
            unique_true = set(true_labels[key])

            if len(unique_true) > 1:
                mixed_label_groups += 1

            if len(groups[key]) != expected_samples_per_trial:
                bad_size_groups += 1

            tb = sorted(time_bins[key])

            if len(tb) != expected_samples_per_trial:
                bad_timebin_groups += 1
            else:
                expected_tb = list(
                    range(
                        min(tb),
                        min(tb) + expected_samples_per_trial
                    )
                )

                if tb != expected_tb:
                    bad_timebin_groups += 1

        print("TRIAL-ENTRY GROUPING CHECK")
        print("=" * 80)
        print("Total expanded samples:", n_samples)
        print("Number of trial-entry groups:", len(groups))
        print("Expected samples per trial-entry:", expected_samples_per_trial)
        print("Expected groups from samples:", n_samples // expected_samples_per_trial)
        print()

        if len(group_sizes) > 0:
            print("Group size summary:")
            print("min:", int(group_sizes.min()))
            print("max:", int(group_sizes.max()))
            print("mean:", float(group_sizes.mean()))
            print("unique group sizes:", dict(sorted(Counter(group_sizes.tolist()).items())))
        else:
            print("No groups found.")

        print()
        print("Mixed-label groups:", mixed_label_groups)
        print("Groups with wrong sample count:", bad_size_groups)
        print("Groups with irregular time bins:", bad_timebin_groups)

        assert mixed_label_groups == 0, (
            "Some trial-entry groups contain mixed direction labels."
        )

        assert bad_size_groups == 0, (
            "Some trial-entry groups do not have expected sample count."
        )

        assert bad_timebin_groups == 0, (
            "Some trial-entry groups have irregular time bins."
        )

        print("\nOK: trial-entry grouping is valid.")

        return {
            "n_samples": int(n_samples),
            "n_groups": int(len(groups)),
            "group_sizes": group_sizes,
            "mixed_label_groups": int(mixed_label_groups),
            "bad_size_groups": int(bad_size_groups),
            "bad_timebin_groups": int(bad_timebin_groups),
        }


    def trial_level_direction_accuracy_majority_vote(
        pred_dict,
        expected_samples_per_trial=40,
        use_original_trial_index=True
    ):
        """
        Trial-level direction accuracy usingmajority vote over time-bin predictions.
        """

        groups_pred = defaultdict(list)
        groups_true = defaultdict(list)

        for i in range(len(pred_dict["direction_true"])):
            key = make_pred_group_key(
                pred_dict=pred_dict,
                i=i,
                use_original_trial_index=use_original_trial_index
            )

            groups_pred[key].append(int(pred_dict["direction_pred"][i]))
            groups_true[key].append(int(pred_dict["direction_true"][i]))

        y_true_trial = []
        y_pred_trial = []

        mixed_label_groups = 0
        bad_size_groups = 0

        for key in sorted(groups_pred.keys()):
            preds = groups_pred[key]
            true_list = groups_true[key]

            if len(preds) != expected_samples_per_trial:
                bad_size_groups += 1

            unique_true = sorted(set(true_list))

            if len(unique_true) > 1:
                mixed_label_groups += 1

            true_label = Counter(true_list).most_common(1)[0][0]
            pred_label = Counter(preds).most_common(1)[0][0]

            y_true_trial.append(true_label)
            y_pred_trial.append(pred_label)

        y_true_trial = np.asarray(y_true_trial, dtype=np.int64)
        y_pred_trial = np.asarray(y_pred_trial, dtype=np.int64)

        acc = float(np.mean(y_true_trial == y_pred_trial))

        print("TRIAL-LEVEL MAJORITY VOTE DIRECTION")
        print("=" * 80)
        print("Accuracy:", acc)
        print("Number of trial-entry groups:", len(y_true_trial))
        print("Mixed-label groups:", mixed_label_groups)
        print("Groups with wrong sample count:", bad_size_groups)

        assert mixed_label_groups == 0, (
            "Mixed direction labels found inside trial-entry groups."
        )

        assert bad_size_groups == 0, (
            "Some trial-entry groups do not have expected sample count."
        )

        return {
            "trial_direction_acc": acc,
            "y_true_trial": y_true_trial,
            "y_pred_trial": y_pred_trial,
            "n_trials": int(len(y_true_trial)),
            "mixed_label_groups": int(mixed_label_groups),
            "bad_size_groups": int(bad_size_groups),
        }




    # ============================================================
    # CELL 30
    # ============================================================
    # ============================================================
    # Direction evaluation: sample-level, trial-level MV, bin/window
    # ============================================================

    def direction_confusion(y_true, y_pred, n_classes=4):
        """
        Compute confusion matrix, row-normalized confusion matrix,
        accuracy, and balanced accuracy.
        """

        y_true = np.asarray(y_true, dtype=np.int64)
        y_pred = np.asarray(y_pred, dtype=np.int64)

        cm = np.zeros((n_classes, n_classes), dtype=np.int64)

        for yt, yp in zip(y_true, y_pred):
            cm[int(yt), int(yp)] += 1

        row_sums = cm.sum(axis=1, keepdims=True)
        cm_norm = cm / np.maximum(row_sums, 1)

        acc = np.trace(cm) / np.maximum(cm.sum(), 1)
        balanced_acc = np.mean(np.diag(cm_norm))

        return cm, cm_norm, float(acc), float(balanced_acc)


    def make_direction_group_key(pred_dict, i, use_original_trial_index=True):
        """
        Build leakage-safe trial-entry key for direction majority vote.

        Preferred:
            session_id + original_trial_index + mode

        Fallback:
            session_id + trial_id + mode
        """

        session_id = int(pred_dict["session_id"][i])
        mode = int(pred_dict["mode_true"][i])

        if use_original_trial_index and "original_trial_index" in pred_dict:
            trial_key = int(pred_dict["original_trial_index"][i])
            key_type = "orig"
        else:
            trial_key = int(pred_dict["trial_id"][i])
            key_type = "trialID"

        return (session_id, key_type, trial_key, mode)


    def majority_vote_direction(
        pred_dict,
        indices=None,
        expected_samples_per_trial=None,
        use_original_trial_index=True
    ):
        """
        Trial-level direction majority vote.

        Grouping key:
            session_id + original_trial_index + mode_true

        This matches the leakage-safe split definition.
        """

        if indices is None:
            indices = np.arange(len(pred_dict["direction_true"]))
        else:
            indices = np.asarray(indices)

        groups_pred = defaultdict(list)
        groups_true = defaultdict(list)
        groups_logits = defaultdict(list)
        groups_time = defaultdict(list)

        for i in indices:
            key = make_direction_group_key(
                pred_dict=pred_dict,
                i=i,
                use_original_trial_index=use_original_trial_index
            )

            groups_pred[key].append(int(pred_dict["direction_pred"][i]))
            groups_true[key].append(int(pred_dict["direction_true"][i]))
            if "direction_logits" in pred_dict:
                groups_logits[key].append(
                    np.asarray(pred_dict["direction_logits"][i], dtype=np.float64)
                )

            if "time_bin" in pred_dict:
                groups_time[key].append(int(pred_dict["time_bin"][i]))

        y_true_trial = []
        y_pred_trial = []

        mixed_label_groups = 0
        bad_size_groups = 0
        tied_vote_groups = 0

        group_sizes = []

        for key in sorted(groups_pred.keys()):
            pred_list = groups_pred[key]
            true_list = groups_true[key]

            group_sizes.append(len(pred_list))

            if len(set(true_list)) > 1:
                mixed_label_groups += 1

            if expected_samples_per_trial is not None:
                if len(pred_list) != expected_samples_per_trial:
                    bad_size_groups += 1

            true_label = Counter(true_list).most_common(1)[0][0]

            vote_counts = Counter(pred_list)
            maximum_votes = max(vote_counts.values())
            tied_classes = sorted(
                class_id
                for class_id, count in vote_counts.items()
                if count == maximum_votes
            )
            if len(tied_classes) == 1:
                pred_label = tied_classes[0]
            else:
                tied_vote_groups += 1
                if key not in groups_logits or len(groups_logits[key]) != len(pred_list):
                    pred_label = tied_classes[0]
                else:
                    summed_logits = np.sum(
                        np.stack(groups_logits[key], axis=0),
                        axis=0,
                    )
                    tied_scores = np.asarray(
                        [summed_logits[class_id] for class_id in tied_classes],
                        dtype=np.float64,
                    )
                    pred_label = tied_classes[int(np.argmax(tied_scores))]

            y_true_trial.append(true_label)
            y_pred_trial.append(pred_label)

        y_true_trial = np.asarray(y_true_trial, dtype=np.int64)
        y_pred_trial = np.asarray(y_pred_trial, dtype=np.int64)
        group_sizes = np.asarray(group_sizes, dtype=np.int64)

        return {
            "y_true": y_true_trial,
            "y_pred": y_pred_trial,
            "n_trials": int(len(y_true_trial)),
            "mixed_label_groups": int(mixed_label_groups),
            "bad_size_groups": int(bad_size_groups),
            "tied_vote_groups": int(tied_vote_groups),
            "group_sizes": group_sizes,
        }


    def check_direction_grouping_for_eval(
        pred_dict,
        expected_samples_per_trial=40,
        use_original_trial_index=True
    ):
        """
        Validate grouping before trial-level majority vote.
        """

        mv = majority_vote_direction(
            pred_dict=pred_dict,
            indices=None,
            expected_samples_per_trial=expected_samples_per_trial,
            use_original_trial_index=use_original_trial_index
        )

        n_samples = len(pred_dict["direction_true"])
        expected_groups = n_samples // expected_samples_per_trial

        print("DIRECTION GROUPING CHECK")
        print("=" * 80)
        print("Total expanded samples:", n_samples)
        print("Trial-entry groups:", mv["n_trials"])
        print("Expected groups:", expected_groups)
        print("Expected samples per group:", expected_samples_per_trial)
        print("Mixed-label groups:", mv["mixed_label_groups"])
        print("Groups with wrong sample count:", mv["bad_size_groups"])
        print("Tied majority-vote groups:", mv["tied_vote_groups"])
        print("Unique group sizes:", dict(sorted(Counter(mv["group_sizes"].tolist()).items())))

        assert mv["n_trials"] == expected_groups, (
            f"Expected {expected_groups} groups, got {mv['n_trials']}."
        )

        assert mv["mixed_label_groups"] == 0, (
            "Some trial-entry groups contain mixed true direction labels."
        )

        assert mv["bad_size_groups"] == 0, (
            "Some trial-entry groups do not have the expected number of samples."
        )

        print("\nOK: direction grouping is valid.")

        return mv


    def print_direction_eval(
        pred_dict,
        direction_labels,
        bin_size_ms=10.0,
        window_start_ms=0.0,
        expected_samples_per_trial=40,
        use_original_trial_index=True
    ):
        """
        Print direction classification evaluation.

        Reports:
            1. sample/bin-level accuracy
            2. trial-level majority-vote accuracy
            3. bin-by-bin accuracy
            4. window-level sample and majority-vote accuracy
        """

        n_classes = len(direction_labels)

        y_true = np.asarray(pred_dict["direction_true"], dtype=np.int64)
        y_pred = np.asarray(pred_dict["direction_pred"], dtype=np.int64)

        # ------------------------------------------------------------
        # Sample / bin-level evaluation
        # ------------------------------------------------------------
        cm, cm_norm, acc, bal_acc = direction_confusion(
            y_true,
            y_pred,
            n_classes=n_classes
        )

        print("\nSAMPLE / BIN-LEVEL DIRECTION")
        print("=" * 80)
        print(f"Accuracy:          {acc:.4f}")
        print(f"Balanced accuracy: {bal_acc:.4f}")
        print("Confusion matrix:")
        print(cm)
        print("Row-normalized:")
        print(np.round(cm_norm, 3))

        # ------------------------------------------------------------
        # Trial-level majority vote
        # ------------------------------------------------------------
        mv = majority_vote_direction(
            pred_dict=pred_dict,
            indices=None,
            expected_samples_per_trial=expected_samples_per_trial,
            use_original_trial_index=use_original_trial_index
        )

        cm_mv, cm_mv_norm, acc_mv, bal_acc_mv = direction_confusion(
            mv["y_true"],
            mv["y_pred"],
            n_classes=n_classes
        )

        print("\nTRIAL-LEVEL MAJORITY VOTE DIRECTION")
        print("=" * 80)
        print(f"Accuracy:          {acc_mv:.4f}")
        print(f"Balanced accuracy: {bal_acc_mv:.4f}")
        print(f"N trial entries:   {mv['n_trials']}")
        print(f"Mixed groups:      {mv['mixed_label_groups']}")
        print(f"Bad-size groups:   {mv['bad_size_groups']}")
        print("Group sizes:")
        print(dict(sorted(Counter(mv["group_sizes"].tolist()).items())))
        print("Confusion matrix:")
        print(cm_mv)
        print("Row-normalized:")
        print(np.round(cm_mv_norm, 3))

        assert mv["mixed_label_groups"] == 0, "Mixed direction labels inside trial-entry groups."
        assert mv["bad_size_groups"] == 0, "Some trial-entry groups have wrong sample count."

        # ------------------------------------------------------------
        # Bin-by-bin direction accuracy
        # ------------------------------------------------------------
        time_ms = window_start_ms + np.asarray(pred_dict["time_bin"]) * bin_size_ms
        unique_times = np.array(sorted(np.unique(time_ms)))

        print("\nBIN-BY-BIN DIRECTION ACCURACY")
        print("=" * 80)
        print(f"{'Time ms':<10} {'N':<8} {'Acc':<10}")

        bin_rows = []

        for t in unique_times:
            idx = np.where(time_ms == t)[0]

            bin_acc = np.mean(
                pred_dict["direction_true"][idx]
                == pred_dict["direction_pred"][idx]
            )

            bin_rows.append({
                "time_ms": float(t),
                "n": int(len(idx)),
                "acc": float(bin_acc)
            })

            print(f"{t:<10.1f} {len(idx):<8} {bin_acc:<10.4f}")

        # ------------------------------------------------------------
        # Window-level direction accuracy
        # ------------------------------------------------------------
        windows = [
            (200, 300),
            (300, 400),
            (400, 500),
            (500, 600),
            (200, 600),
        ]

        print("\nWINDOW-LEVEL DIRECTION ACCURACY")
        print("=" * 95)
        print(
            f"{'Window':<16} "
            f"{'N samples':<12} "
            f"{'Sample Acc':<12} "
            f"{'N trials':<10} "
            f"{'MV Acc':<10} "
            f"{'Mixed':<8}"
        )

        window_rows = []

        for start_ms, end_ms in windows:
            idx = np.where(
                (time_ms >= start_ms)
                & (time_ms < end_ms)
            )[0]

            if len(idx) == 0:
                continue

            sample_acc = np.mean(
                pred_dict["direction_true"][idx]
                == pred_dict["direction_pred"][idx]
            )

            expected_samples_win = int(round((end_ms - start_ms) / bin_size_ms))

            mv_win = majority_vote_direction(
                pred_dict=pred_dict,
                indices=idx,
                expected_samples_per_trial=expected_samples_win,
                use_original_trial_index=use_original_trial_index
            )

            mv_acc = np.mean(
                mv_win["y_true"]
                == mv_win["y_pred"]
            )

            window_rows.append({
                "window": (start_ms, end_ms),
                "n_samples": int(len(idx)),
                "sample_acc": float(sample_acc),
                "n_trials": int(mv_win["n_trials"]),
                "majority_vote_acc": float(mv_acc),
                "mixed_label_groups": int(mv_win["mixed_label_groups"]),
                "bad_size_groups": int(mv_win["bad_size_groups"]),
            })

            print(
                f"{str((start_ms, end_ms)):<16} "
                f"{len(idx):<12} "
                f"{sample_acc:<12.4f} "
                f"{mv_win['n_trials']:<10} "
                f"{mv_acc:<10.4f} "
                f"{mv_win['mixed_label_groups']:<8}"
            )

        return {
            "sample_cm": cm,
            "sample_cm_norm": cm_norm,
            "sample_acc": acc,
            "sample_balanced_acc": bal_acc,

            "majority_vote": mv,
            "majority_vote_acc": acc_mv,
            "majority_vote_balanced_acc": bal_acc_mv,
            "majority_vote_cm": cm_mv,
            "majority_vote_cm_norm": cm_mv_norm,

            "bin_rows": bin_rows,
            "window_rows": window_rows
        }




    # ============================================================
    # CELL 31
    # ============================================================
    # ============================================================
    # Split-level, group-by-mode, and per-output result summarization
    # ============================================================


    def _safe_single_output_r2(y_true, y_pred):
        y_true = np.asarray(y_true, dtype=np.float64).reshape(-1)
        y_pred = np.asarray(y_pred, dtype=np.float64).reshape(-1)
        if y_true.shape != y_pred.shape:
            raise ValueError("y_true and y_pred shapes differ.")
        if y_true.size < 2:
            return np.nan
        if not np.isfinite(y_true).all() or not np.isfinite(y_pred).all():
            return np.nan
        if np.var(y_true) <= np.finfo(np.float64).eps:
            return np.nan
        return float(r2_score(y_true, y_pred))


    def _safe_single_output_pearson_r(y_true, y_pred):
        y_true = np.asarray(y_true, dtype=np.float64).reshape(-1)
        y_pred = np.asarray(y_pred, dtype=np.float64).reshape(-1)
        if y_true.shape != y_pred.shape:
            raise ValueError("y_true and y_pred shapes differ.")
        if y_true.size < 2:
            return np.nan
        if not np.isfinite(y_true).all() or not np.isfinite(y_pred).all():
            return np.nan
        eps = np.finfo(np.float64).eps
        if np.var(y_true) <= eps or np.var(y_pred) <= eps:
            return np.nan
        return float(np.corrcoef(y_true, y_pred)[0, 1])


    def _single_output_mae(y_true, y_pred):
        y_true = np.asarray(y_true, dtype=np.float64).reshape(-1)
        y_pred = np.asarray(y_pred, dtype=np.float64).reshape(-1)
        if y_true.shape != y_pred.shape:
            raise ValueError("y_true and y_pred shapes differ.")
        if y_true.size == 0:
            return np.nan
        if not np.isfinite(y_true).all() or not np.isfinite(y_pred).all():
            return np.nan
        return float(np.mean(np.abs(y_true - y_pred)))


    def _single_output_rmse(y_true, y_pred):
        y_true = np.asarray(y_true, dtype=np.float64).reshape(-1)
        y_pred = np.asarray(y_pred, dtype=np.float64).reshape(-1)
        if y_true.shape != y_pred.shape:
            raise ValueError("y_true and y_pred shapes differ.")
        if y_true.size == 0:
            return np.nan
        if not np.isfinite(y_true).all() or not np.isfinite(y_pred).all():
            return np.nan
        return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


    def _metrics_for_slice(y_true, y_pred, start, end):
        y_true_group = np.asarray(y_true, dtype=np.float64)[:, start:end]
        y_pred_group = np.asarray(y_pred, dtype=np.float64)[:, start:end]
        if y_true_group.shape != y_pred_group.shape:
            raise ValueError("Group metric shapes differ.")
        if y_true_group.shape[0] < 2:
            return {
                "r": np.nan,
                "r2": np.nan,
                "rmse": np.nan,
                "mae": np.nan,
            }

        per_output_r = [
            _safe_single_output_pearson_r(
                y_true_group[:, output_offset],
                y_pred_group[:, output_offset],
            )
            for output_offset in range(y_true_group.shape[1])
        ]

        return {
            "r": float(np.nanmean(per_output_r)),
            "r2": float(
                r2_score(
                    y_true_group,
                    y_pred_group,
                    multioutput="uniform_average",
                )
            ),
            "rmse": float(
                np.sqrt(np.mean((y_true_group - y_pred_group) ** 2))
            ),
            "mae": float(
                np.mean(np.abs(y_true_group - y_pred_group))
            ),
        }


    def build_per_output_mode_metrics(
        pred_dict,
        output_names=OUTPUT_NAMES,
        reg_group_slices=REG_GROUP_SLICES,
    ):
        """Return 34 rows: 17 outputs × active/passive mode."""

        y_true = np.asarray(pred_dict["Y_true"], dtype=np.float64)
        y_pred = np.asarray(pred_dict["Y_pred"], dtype=np.float64)
        modes = np.asarray(pred_dict["mode_true"], dtype=np.int64)
        if y_true.shape != y_pred.shape:
            raise ValueError("Prediction and target shapes differ.")
        if y_true.ndim != 2 or y_true.shape[1] != len(output_names):
            raise ValueError(
                f"Expected [N,{len(output_names)}] outputs, got {y_true.shape}."
            )

        output_to_group = {}
        for group_name, (start, end) in reg_group_slices.items():
            for output_index in range(start, end):
                if output_index in output_to_group:
                    raise ValueError("Output assigned to multiple groups.")
                output_to_group[output_index] = group_name
        if set(output_to_group) != set(range(len(output_names))):
            raise ValueError("Regression groups do not cover all outputs exactly once.")

        rows = []
        for mode_value, mode_name in ((0, "active"), (1, "passive")):
            mask = modes == mode_value
            if not np.any(mask):
                raise ValueError(f"No validation samples for mode {mode_name}.")
            for output_index, output_name in enumerate(output_names):
                rows.append({
                    "mode": mode_name,
                    "mode_value": int(mode_value),
                    "output_index": int(output_index),
                    "output_name": output_name,
                    "group": output_to_group[output_index],
                    "n_samples": int(mask.sum()),
                    "r": _safe_single_output_pearson_r(
                        y_true[mask, output_index],
                        y_pred[mask, output_index],
                    ),
                    "r2": _safe_single_output_r2(
                        y_true[mask, output_index],
                        y_pred[mask, output_index],
                    ),
                    "rmse": _single_output_rmse(
                        y_true[mask, output_index],
                        y_pred[mask, output_index],
                    ),
                    "mae": _single_output_mae(
                        y_true[mask, output_index],
                        y_pred[mask, output_index],
                    ),
                })

        result = pd.DataFrame(rows)
        if len(result) != 2 * len(output_names):
            raise RuntimeError("Per-output metric row count is incorrect.")
        return result


    def build_group_mode_metrics(
        pred_dict,
        reg_group_slices=REG_GROUP_SLICES,
    ):
        """Mode-specific metrics for overall and every regression output group."""

        y_true = np.asarray(pred_dict["Y_true"], dtype=np.float64)
        y_pred = np.asarray(pred_dict["Y_pred"], dtype=np.float64)
        modes = np.asarray(pred_dict["mode_true"], dtype=np.int64)

        metric_slices = {
            "overall": (0, y_true.shape[1]),
            "pos": reg_group_slices["pos"],
            "joint_ang": reg_group_slices["joint_ang"],
            # Architecture uses one combined six-output force/moment group.
            "force_moment": reg_group_slices["force"],
            # These two are reporting-only submetrics; they are not
            # separate regression groups.
            "force_only": (9, 12),
            "moment_only": (12, 15),
            "vel": reg_group_slices["vel"],
        }

        rows = []
        for mode_value, mode_name in ((0, "active"), (1, "passive")):
            mask = modes == mode_value
            if not np.any(mask):
                raise ValueError(f"No validation samples for mode {mode_name}.")
            for group_name, (start, end) in metric_slices.items():
                metrics = _metrics_for_slice(
                    y_true[mask],
                    y_pred[mask],
                    start,
                    end,
                )
                rows.append({
                    "mode": mode_name,
                    "mode_value": int(mode_value),
                    "group": group_name,
                    "start": int(start),
                    "end": int(end),
                    "n_outputs": int(end - start),
                    "n_samples": int(mask.sum()),
                    "r": metrics["r"],
                    "r2": metrics["r2"],
                    "rmse": metrics["rmse"],
                    "mae": metrics["mae"],
                })
        return pd.DataFrame(rows)


    def summarize_predictions_for_split(
        pred_dict,
        reg_slices,
        direction_labels,
        expected_samples_per_trial=40,
        use_original_trial_index=True,
        split_name="split",
    ):
        reg_metrics = compute_group_metrics(
            pred_dict["Y_true"],
            pred_dict["Y_pred"],
            reg_slices,
        )

        n_classes = len(direction_labels)
        _, _, sample_acc, sample_bal_acc = direction_confusion(
            y_true=pred_dict["direction_true"],
            y_pred=pred_dict["direction_pred"],
            n_classes=n_classes,
        )

        mv = majority_vote_direction(
            pred_dict=pred_dict,
            indices=None,
            expected_samples_per_trial=expected_samples_per_trial,
            use_original_trial_index=use_original_trial_index,
        )
        _, _, mv_acc, mv_bal_acc = direction_confusion(
            y_true=mv["y_true"],
            y_pred=mv["y_pred"],
            n_classes=n_classes,
        )

        force_only = _metrics_for_slice(
            pred_dict["Y_true"], pred_dict["Y_pred"], 9, 12
        )
        moment_only = _metrics_for_slice(
            pred_dict["Y_true"], pred_dict["Y_pred"], 12, 15
        )

        row = {
            "split": split_name,
            "n_samples": int(len(pred_dict["direction_true"])),
            "n_trial_entries": int(mv["n_trials"]),
            "overall_r2": reg_metrics["overall"]["r2"],
            "pos_r2": reg_metrics["pos"]["r2"],
            "joint_ang_r2": reg_metrics["joint_ang"]["r2"],
            # Backward-compatible: original force field contains force + moment.
            "force_r2": reg_metrics["force"]["r2"],
            "force_moment_r2": reg_metrics["force"]["r2"],
            "force_only_r2": force_only["r2"],
            "moment_only_r2": moment_only["r2"],
            "vel_r2": reg_metrics["vel"]["r2"],
            "overall_rmse": reg_metrics["overall"]["rmse"],
            "pos_rmse": reg_metrics["pos"]["rmse"],
            "joint_ang_rmse": reg_metrics["joint_ang"]["rmse"],
            "force_rmse": reg_metrics["force"]["rmse"],
            "force_moment_rmse": reg_metrics["force"]["rmse"],
            "force_only_rmse": force_only["rmse"],
            "moment_only_rmse": moment_only["rmse"],
            "vel_rmse": reg_metrics["vel"]["rmse"],
            "sample_dir_acc": sample_acc,
            "sample_dir_bal_acc": sample_bal_acc,
            "trial_mv_dir_acc": mv_acc,
            "trial_mv_dir_bal_acc": mv_bal_acc,
            "mixed_label_groups": int(mv["mixed_label_groups"]),
            "bad_size_groups": int(mv["bad_size_groups"]),
        }

        per_output_df = build_per_output_mode_metrics(pred_dict)
        group_mode_df = build_group_mode_metrics(pred_dict)

        for mode_name in ("active", "passive"):
            mode_rows = group_mode_df[group_mode_df["mode"] == mode_name]
            row[f"{mode_name}_n_samples"] = int(
                mode_rows["n_samples"].iloc[0]
            )
            group_key_map = {
                "overall": "overall",
                "pos": "pos",
                "joint_ang": "joint_ang",
                "force_moment": "force_moment",
                "force_only": "force_only",
                "moment_only": "moment_only",
                "vel": "vel",
            }
            for group_name, output_key in group_key_map.items():
                selected = mode_rows[mode_rows["group"] == group_name]
                if len(selected) != 1:
                    raise RuntimeError(
                        f"Missing {mode_name}/{group_name} group metric."
                    )
                row[f"{mode_name}_{output_key}_r"] = float(
                    selected["r"].iloc[0]
                )
                row[f"{mode_name}_{output_key}_r2"] = float(
                    selected["r2"].iloc[0]
                )
                row[f"{mode_name}_{output_key}_rmse"] = float(
                    selected["rmse"].iloc[0]
                )
                row[f"{mode_name}_{output_key}_mae"] = float(
                    selected["mae"].iloc[0]
                )

            # Backward-compatible aliases: previous CSVs used force for the
            # combined six-dimensional force/moment field.
            row[f"{mode_name}_force_r"] = row[
                f"{mode_name}_force_moment_r"
            ]
            row[f"{mode_name}_force_r2"] = row[
                f"{mode_name}_force_moment_r2"
            ]
            row[f"{mode_name}_force_rmse"] = row[
                f"{mode_name}_force_moment_rmse"
            ]
            row[f"{mode_name}_force_mae"] = row[
                f"{mode_name}_force_moment_mae"
            ]

            mode_value = 0 if mode_name == "active" else 1
            mode_idx = np.where(pred_dict["mode_true"] == mode_value)[0]
            row[f"{mode_name}_dir_acc"] = classification_accuracy(
                pred_dict["direction_true"][mode_idx],
                pred_dict["direction_pred"][mode_idx],
            )

            mode_outputs = per_output_df[per_output_df["mode"] == mode_name]
            for _, output_row in mode_outputs.iterrows():
                prefix = f"{mode_name}_{output_row['output_name']}"
                row[f"{prefix}_r"] = float(output_row["r"])
                row[f"{prefix}_r2"] = float(output_row["r2"])
                row[f"{prefix}_rmse"] = float(output_row["rmse"])
                row[f"{prefix}_mae"] = float(output_row["mae"])

        return row


    def summarize_predictions_for_cv_fold(
        pred_dict,
        reg_slices,
        direction_labels,
        expected_samples_per_trial=40,
        use_original_trial_index=True,
    ):
        return summarize_predictions_for_split(
            pred_dict=pred_dict,
            reg_slices=reg_slices,
            direction_labels=direction_labels,
            expected_samples_per_trial=expected_samples_per_trial,
            use_original_trial_index=use_original_trial_index,
            split_name="test",
        )






    # ============================================================
    # CELL 32
    # ============================================================
    # ============================================================
    # Atomic artifacts and one Development fold
    # The fixed hold-out is forbidden in this function.
    # ============================================================

    from pathlib import Path
    import hashlib
    import json
    import os


    def _json_safe(value):
        if isinstance(value, dict):
            return {str(k): _json_safe(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [_json_safe(v) for v in value]
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, (bool, str, int, float)) or value is None:
            return value
        return repr(value)


    def _stable_json_hash(payload):
        serialized = json.dumps(
            _json_safe(payload),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


    def _sha256_file(path, chunk_size=1024 * 1024):
        path = Path(path)
        digest = hashlib.sha256()
        with path.open("rb") as file:
            for chunk in iter(lambda: file.read(chunk_size), b""):
                digest.update(chunk)
        return digest.hexdigest()


    def _state_dict_sha256(state_dict, excluded_prefixes=()):
        excluded_prefixes = tuple(str(x) for x in excluded_prefixes)
        digest = hashlib.sha256()
        for key in sorted(state_dict):
            if any(key.startswith(prefix) for prefix in excluded_prefixes):
                continue
            tensor = state_dict[key].detach().cpu().contiguous()
            digest.update(key.encode("utf-8"))
            digest.update(str(tensor.dtype).encode("utf-8"))
            digest.update(
                np.asarray(tensor.shape, dtype=np.int64).tobytes()
            )
            digest.update(tensor.numpy().tobytes())
        return digest.hexdigest()


    def _atomic_json_dump(payload, destination):
        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(destination.name + ".tmp")
        if temporary.exists():
            temporary.unlink()
        with temporary.open("w", encoding="utf-8") as file:
            json.dump(
                _json_safe(payload),
                file,
                indent=2,
                ensure_ascii=False,
            )
        os.replace(temporary, destination)


    def _atomic_dataframe_to_csv(frame, destination):
        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(destination.name + ".tmp")
        if temporary.exists():
            temporary.unlink()
        frame.to_csv(temporary, index=False)
        os.replace(temporary, destination)


    def _atomic_torch_save(payload, destination):
        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(destination.name + ".tmp")
        if temporary.exists():
            temporary.unlink()
        torch.save(payload, temporary)
        os.replace(temporary, destination)

        try:
            loaded = torch.load(
                destination,
                map_location="cpu",
                weights_only=False,
            )
        except TypeError:
            loaded = torch.load(destination, map_location="cpu")

        if not isinstance(loaded, dict):
            raise RuntimeError("Saved checkpoint did not reload as a dictionary.")
        if "model_state_dict" not in loaded:
            raise RuntimeError("Saved checkpoint is missing model_state_dict.")
        return _sha256_file(destination)


    def _atomic_torch_payload_save(payload, destination):
        """Atomic Torch serialization for non-model payloads such as scalers."""
        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(destination.name + ".tmp")
        if temporary.exists():
            temporary.unlink()
        torch.save(payload, temporary)
        os.replace(temporary, destination)

        try:
            loaded = torch.load(
                destination,
                map_location="cpu",
                weights_only=False,
            )
        except TypeError:
            loaded = torch.load(destination, map_location="cpu")

        if not isinstance(loaded, dict):
            raise RuntimeError(
                "Saved Torch payload did not reload as a dictionary."
            )
        return _sha256_file(destination)


    def _scaler_state_dict(scaler):
        if scaler is None:
            return None
        return {
            "mean_": np.asarray(scaler.mean_, dtype=np.float64),
            "scale_": np.asarray(scaler.scale_, dtype=np.float64),
            "var_": np.asarray(scaler.var_, dtype=np.float64),
            "n_features_in_": int(scaler.n_features_in_),
            "n_samples_seen_": np.asarray(scaler.n_samples_seen_),
        }


    def _atomic_prediction_npz_save(pred_dict, destination):
        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(destination.name + ".tmp")
        if temporary.exists():
            temporary.unlink()

        arrays = {
            "Y_true_scaled": np.asarray(
                pred_dict["Y_true_scaled"], dtype=np.float32
            ),
            "Y_pred_scaled": np.asarray(
                pred_dict["Y_pred_scaled"], dtype=np.float32
            ),
            "Y_true": np.asarray(
                pred_dict["Y_true"], dtype=np.float32
            ),
            "Y_pred": np.asarray(
                pred_dict["Y_pred"], dtype=np.float32
            ),
            "direction_true": np.asarray(
                pred_dict["direction_true"], dtype=np.int8
            ),
            "direction_pred": np.asarray(
                pred_dict["direction_pred"], dtype=np.int8
            ),
            "direction_logits": np.asarray(
                pred_dict["direction_logits"], dtype=np.float32
            ),
            "mode_true": np.asarray(
                pred_dict["mode_true"], dtype=np.int8
            ),
            "mode_gate": np.asarray(
                pred_dict["mode_gate"], dtype=np.float32
            ),
            "session_id": np.asarray(
                pred_dict["session_id"], dtype=np.int16
            ),
            "trial_id": np.asarray(
                pred_dict["trial_id"], dtype=np.int64
            ),
            "original_trial_index": np.asarray(
                pred_dict["original_trial_index"], dtype=np.int64
            ),
            "time_bin": np.asarray(
                pred_dict["time_bin"], dtype=np.int16
            ),
            "output_names": np.asarray(OUTPUT_NAMES, dtype="U64"),
        }

        for key, value in arrays.items():
            if value.dtype.kind in {"f", "c"}:
                if not np.isfinite(value).all():
                    raise ValueError(
                        f"Prediction archive contains non-finite values in {key}."
                    )

        with temporary.open("wb") as file:
            np.savez_compressed(file, **arrays)
        os.replace(temporary, destination)

        with np.load(destination, allow_pickle=False) as loaded:
            required = {
                "Y_true",
                "Y_pred",
                "direction_true",
                "direction_pred",
                "mode_true",
                "session_id",
                "original_trial_index",
                "time_bin",
            }
            if not required.issubset(set(loaded.files)):
                raise RuntimeError(
                    "Saved prediction archive is missing required arrays."
                )
            if loaded["Y_true"].shape != loaded["Y_pred"].shape:
                raise RuntimeError(
                    "Saved prediction archive has mismatched Y shapes."
                )

        return _sha256_file(destination)


    def _direction_artifact_frames(
        pred_dict,
        n_classes,
        expected_samples_per_trial,
    ):
        direction_true = np.asarray(
            pred_dict["direction_true"], dtype=np.int64
        )
        direction_pred = np.asarray(
            pred_dict["direction_pred"], dtype=np.int64
        )
        modes = np.asarray(pred_dict["mode_true"], dtype=np.int64)
        sessions_array = np.asarray(
            pred_dict["session_id"], dtype=np.int64
        )
        time_bins = np.asarray(
            pred_dict["time_bin"], dtype=np.int64
        )

        sample_cm, sample_cm_norm, sample_acc, sample_bal_acc = (
            direction_confusion(
                direction_true,
                direction_pred,
                n_classes=n_classes,
            )
        )

        majority_vote = majority_vote_direction(
            pred_dict=pred_dict,
            indices=None,
            expected_samples_per_trial=expected_samples_per_trial,
            use_original_trial_index=True,
        )
        trial_cm, trial_cm_norm, trial_acc, trial_bal_acc = (
            direction_confusion(
                majority_vote["y_true"],
                majority_vote["y_pred"],
                n_classes=n_classes,
            )
        )

        metric_rows = [
            {
                "scope": "sample_all",
                "mode": "all",
                "session_id": -1,
                "time_bin": -1,
                "n": int(direction_true.size),
                "accuracy": float(sample_acc),
                "balanced_accuracy": float(sample_bal_acc),
            },
            {
                "scope": "trial_majority_vote_all",
                "mode": "all",
                "session_id": -1,
                "time_bin": -1,
                "n": int(majority_vote["n_trials"]),
                "accuracy": float(trial_acc),
                "balanced_accuracy": float(trial_bal_acc),
            },
        ]

        for mode_value, mode_name in ((0, "active"), (1, "passive")):
            mode_mask = modes == mode_value
            _, _, accuracy, balanced_accuracy = direction_confusion(
                direction_true[mode_mask],
                direction_pred[mode_mask],
                n_classes=n_classes,
            )
            metric_rows.append({
                "scope": "sample_mode",
                "mode": mode_name,
                "session_id": -1,
                "time_bin": -1,
                "n": int(mode_mask.sum()),
                "accuracy": float(accuracy),
                "balanced_accuracy": float(balanced_accuracy),
            })

            for time_bin_value in sorted(
                np.unique(time_bins[mode_mask]).tolist()
            ):
                mask = mode_mask & (time_bins == time_bin_value)
                _, _, accuracy, balanced_accuracy = direction_confusion(
                    direction_true[mask],
                    direction_pred[mask],
                    n_classes=n_classes,
                )
                metric_rows.append({
                    "scope": "sample_mode_time_bin",
                    "mode": mode_name,
                    "session_id": -1,
                    "time_bin": int(time_bin_value),
                    "n": int(mask.sum()),
                    "accuracy": float(accuracy),
                    "balanced_accuracy": float(balanced_accuracy),
                })

            for session_id in sorted(
                np.unique(sessions_array[mode_mask]).tolist()
            ):
                mask = mode_mask & (sessions_array == session_id)
                _, _, accuracy, balanced_accuracy = direction_confusion(
                    direction_true[mask],
                    direction_pred[mask],
                    n_classes=n_classes,
                )
                metric_rows.append({
                    "scope": "sample_mode_session",
                    "mode": mode_name,
                    "session_id": int(session_id),
                    "time_bin": -1,
                    "n": int(mask.sum()),
                    "accuracy": float(accuracy),
                    "balanced_accuracy": float(balanced_accuracy),
                })

        confusion_rows = []
        for scope, cm, cm_norm in (
            ("sample", sample_cm, sample_cm_norm),
            ("trial_majority_vote", trial_cm, trial_cm_norm),
        ):
            for true_class in range(n_classes):
                for predicted_class in range(n_classes):
                    confusion_rows.append({
                        "scope": scope,
                        "true_class": int(true_class),
                        "predicted_class": int(predicted_class),
                        "count": int(cm[true_class, predicted_class]),
                        "row_fraction": float(
                            cm_norm[true_class, predicted_class]
                        ),
                    })

        trial_prediction_df = pd.DataFrame({
            "direction_true": majority_vote["y_true"],
            "direction_pred": majority_vote["y_pred"],
        })

        return (
            pd.DataFrame(metric_rows),
            pd.DataFrame(confusion_rows),
            trial_prediction_df,
        )


    def run_one_train_val_fold(
        fold,
        cropped_sessions,
        reg_slices,
        direction_map,
        model_config,
        train_config,
        lag_bins,
        batch_size,
        num_workers,
        device,
        group_weights,
        direction_labels,
        prediction_path,
        checkpoint_path=None,
        checkpoint_metadata=None,
        save_checkpoint=False,
        evaluate_holdout_test=False,
        base_seed=42,
        run_leakage_check=True,
        run_forward_check=True,
        verbose_train=True,
    ):
        if evaluate_holdout_test:
            raise RuntimeError("Fixed hold-out evaluation is forbidden during ablation CV.")

        repeat_id = int(fold["repeat_id"])
        fold_id = int(fold["fold_id"])
        fold_seed = base_seed + repeat_id * 1000 + fold_id
        assert int(fold["seed"]) == fold_seed
        set_seed(fold_seed, deterministic=DETERMINISTIC_RUNS)

        variant_id = model_config["variant_id"]
        print("\n" + "#" * 100)
        print(
            f"Hierarchical trial CV | {variant_id} | Repeat {repeat_id} | "
            f"Fold {fold_id} | seed={fold_seed}"
        )
        print("#" * 100)

        leak = check_cv_fold_leakage(fold)
        assert leak["train_val_overlap"] == 0
        assert leak["train_test_overlap"] == 0
        assert leak["val_test_overlap"] == 0

        processed_fold, reg_data_fold = build_dataset_from_cropped_splits(
            cropped_sessions=cropped_sessions,
            splits_by_session=fold["splits_by_session"],
            reg_slices=reg_slices,
            direction_map=direction_map,
            print_summary=False,
            split_names=("train", "val"),
        )

        mixed_loaders_fold, mixed_datasets_fold = build_global_trial_sequence_loaders(
            reg_data_by_session=reg_data_fold,
            lag_bins=lag_bins,
            trial_batch_size=batch_size,
            num_workers=num_workers,
            split_names=("train", "val"),
            train_shuffle_seed=fold_seed,
        )
        assert set(mixed_loaders_fold) == {"train", "val"}
        assert set(mixed_datasets_fold) == {"train", "val"}

        if run_leakage_check:
            check_trial_sequence_leakage(mixed_datasets_fold)

        model_fold, model_info_fold = build_state_model_from_data(
            reg_data_by_session=reg_data_fold,
            lag_bins=lag_bins,
            reg_slices=reg_slices,
            model_config=model_config,
            device=device,
        )
        canonical_init = apply_canonical_f4_shared_initialization(
            model=model_fold,
            reg_data_by_session=reg_data_fold,
            lag_bins=lag_bins,
            reg_slices=reg_slices,
            fold_seed=fold_seed,
        )
        print_model_info(model_config, model_info_fold)
        print(
            "Canonical shared initialization:",
            canonical_init["reference_variant_id"],
            "| copied tensors:",
            canonical_init["n_copied_tensors"],
        )
        audit_ablation_architecture(model_fold, model_config)

        initial_state_sha256 = _state_dict_sha256(model_fold.state_dict())
        shared_initial_state_sha256 = _state_dict_sha256(
            model_fold.state_dict(),
            excluded_prefixes=("trial_rnn.",),
        )

        if run_forward_check:
            forward_sanity_check(
                model=model_fold,
                loader=mixed_loaders_fold["train"],
                device=device,
                output_dim=model_info_fold["output_dim"],
                n_directions=len(direction_labels),
                n_modes=2,
                keep_directions=direction_labels,
            )

        # Reset the global training RNG after architecture construction and audits.
        # This removes arbitrary RNG offsets caused by variant-specific modules.
        training_stream_seed = int(fold_seed)
        set_seed(training_stream_seed, deterministic=DETERMINISTIC_RUNS)

        train_result = train_state_conditioned_model(
            model=model_fold,
            mixed_loaders=mixed_loaders_fold,
            device=device,
            reg_slices=reg_slices,
            group_weights=group_weights,
            model_config=model_config,
            train_config=train_config,
            verbose=verbose_train,
        )
        model_fold = train_result["model"]
        best_state_sha256 = _state_dict_sha256(model_fold.state_dict())

        expected_samples_per_trial = (
            reg_data_fold["val"][0]["X"].shape[1] - max(lag_bins)
        )
        if expected_samples_per_trial != 40:
            raise RuntimeError(
                f"Expected 40 samples per validation trial, got {expected_samples_per_trial}."
            )

        pred_val = collect_predictions_state_conditioned(
            model=model_fold,
            loader=mixed_loaders_fold["val"],
            device=device,
            y_scaler=processed_fold["y_scaler"],
        )

        grouping = check_trial_grouping(
            pred_dict=pred_val,
            expected_samples_per_trial=expected_samples_per_trial,
            use_original_trial_index=True,
        )
        assert grouping["mixed_label_groups"] == 0
        assert grouping["bad_size_groups"] == 0

        val_row = summarize_predictions_for_split(
            pred_dict=pred_val,
            reg_slices=reg_slices,
            direction_labels=direction_labels,
            expected_samples_per_trial=expected_samples_per_trial,
            use_original_trial_index=True,
            split_name="val",
        )
        val_row["mode_balanced_overall_r2"] = 0.5 * (
            val_row["active_overall_r2"] + val_row["passive_overall_r2"]
        )

        per_output_metrics_df = build_per_output_mode_metrics(pred_val)
        group_mode_metrics_df = build_group_mode_metrics(pred_val)
        (
            direction_metrics_df,
            direction_confusion_df,
            trial_direction_predictions_df,
        ) = _direction_artifact_frames(
            pred_dict=pred_val,
            n_classes=len(direction_labels),
            expected_samples_per_trial=expected_samples_per_trial,
        )

        history_df = pd.DataFrame(train_result["history"])
        if len(history_df) == 0:
            raise RuntimeError("Training history is empty.")

        lower_lr = history_df.loc[
            history_df["lr"] < float(train_config["lr"]) * (1.0 - 1e-12),
            "epoch",
        ]
        first_lr_reduction_epoch = (
            int(lower_lr.iloc[0]) if len(lower_lr) > 0 else None
        )

        val_row.update({
            "variant_id": variant_id,
            "variant_label": model_config["variant_label"],
            "repeat_id": repeat_id,
            "fold_id": fold_id,
            "seed": fold_seed,
            "split_seed": int(fold["split_seed"]),
            "best_epoch": int(train_result["best_epoch"]),
            "best_val_reg": float(train_result["best_val_reg"]),
            "first_lr_reduction_epoch": first_lr_reduction_epoch,
            "epochs_ran": int(len(history_df)),
            "training_elapsed_seconds": float(history_df["elapsed_seconds"].iloc[-1]),
            "model_variant": model_info_fold["model_variant"],
            "direction_branch": model_info_fold["direction_branch"],
            "regression_branch": model_info_fold["regression_branch"],
            "detach_direction_branch": True,
            "n_model_params": model_info_fold["n_params"],
            "n_total_params": model_info_fold["n_total_params"],
            "architecture_signature": model_config["architecture_signature"],
            "initial_state_sha256": initial_state_sha256,
            "shared_initial_state_sha256": shared_initial_state_sha256,
            "best_state_sha256": best_state_sha256,
            "canonical_shared_initialization_reference": (
                canonical_init["reference_variant_id"]
            ),
            "canonical_shared_initialization_copied_tensors": (
                canonical_init["n_copied_tensors"]
            ),
            "training_stream_seed": training_stream_seed,
            "training_rng_reset_after_model_construction": True,
            "pooling_strategy": model_config["pooling_strategy"],
            "local_pooling_strategy": model_config["local_pooling_strategy"],
            "trial_sequence_strategy": model_config["trial_sequence_strategy"],
            "lstm_initialization": model_config["lstm_initialization"],
            "mode_gate_strategy": model_info_fold["mode_gate_strategy"],
            "use_mode_embedding": model_info_fold["use_mode_embedding"],
            "use_mode_gated_experts": model_info_fold["use_mode_gated_experts"],
            "mode_balanced_regression_loss": True,
            "holdout_evaluated": False,
            "n_train_trial_entries_loader": len(mixed_datasets_fold["train"]),
            "n_train_samples": len(mixed_datasets_fold["train"]) * expected_samples_per_trial,
            "n_val_trial_entries_loader": len(mixed_datasets_fold["val"]),
            "n_val_samples_loader": len(mixed_datasets_fold["val"]) * expected_samples_per_trial,
            "n_train_trial_entries": sum(
                item["X"].shape[0] for item in reg_data_fold["train"]
            ),
            "n_val_trial_entries_from_data": sum(
                item["X"].shape[0] for item in reg_data_fold["val"]
            ),
        })

        required_finite_metrics = [
            "overall_r2", "mode_balanced_overall_r2",
            "active_overall_r2", "passive_overall_r2",
            "pos_r2", "joint_ang_r2", "force_moment_r2", "vel_r2",
            "trial_mv_dir_acc", "best_val_reg",
        ]
        for metric_name in required_finite_metrics:
            if not np.isfinite(float(val_row[metric_name])):
                raise ValueError(
                    f"Non-finite validation metric: {metric_name}={val_row[metric_name]}"
                )

        prediction_sha256 = _atomic_prediction_npz_save(
            pred_dict=pred_val,
            destination=prediction_path,
        )

        checkpoint_sha256 = None
        if save_checkpoint:
            if checkpoint_path is None:
                raise ValueError("checkpoint_path is required when save_checkpoint=True.")
            checkpoint_metadata = dict(checkpoint_metadata or {})
            checkpoint = {
                "architecture_signature": model_config["architecture_signature"],
                "initial_state_sha256": initial_state_sha256,
                "shared_initial_state_sha256": shared_initial_state_sha256,
                "best_state_sha256": best_state_sha256,
                "canonical_shared_initialization_reference": (
                    canonical_init["reference_variant_id"]
                ),
                "canonical_shared_initialization_copied_tensors": (
                    canonical_init["n_copied_tensors"]
                ),
                "training_stream_seed": training_stream_seed,
                "training_rng_reset_after_model_construction": True,
                "variant_id": variant_id,
                "variant_label": model_config["variant_label"],
                "model_variant": model_info_fold["model_variant"],
                "pooling_strategy": model_config["pooling_strategy"],
                "local_pooling_strategy": model_config["local_pooling_strategy"],
                "trial_sequence_strategy": model_config["trial_sequence_strategy"],
                "lstm_initialization": model_config["lstm_initialization"],
                "model_config": dict(model_config),
                "train_config": dict(train_config),
                "repeat_id": repeat_id,
                "fold_id": fold_id,
                "split_seed": int(fold["split_seed"]),
                "seed": fold_seed,
                "best_epoch": int(train_result["best_epoch"]),
                "best_val_reg": float(train_result["best_val_reg"]),
                "first_lr_reduction_epoch": first_lr_reduction_epoch,
                "n_neurons_per_session": model_info_fold["n_neurons_per_session"],
                "reg_slices": dict(reg_slices),
                "output_names": list(OUTPUT_NAMES),
                "lag_bins": list(lag_bins),
                "direction_labels": list(direction_labels),
                "model_state_dict": {
                    key: value.detach().cpu()
                    for key, value in model_fold.state_dict().items()
                },
                "x_scalers": [
                    _scaler_state_dict(session["x_scaler"])
                    for session in processed_fold["sessions"]
                ],
                "y_scaler": _scaler_state_dict(processed_fold["y_scaler"]),
                "prediction_archive_sha256": prediction_sha256,
                "holdout_evaluated": False,
                "checkpoint_metadata": checkpoint_metadata,
            }
            checkpoint_sha256 = _atomic_torch_save(checkpoint, checkpoint_path)

        val_row["prediction_archive_sha256"] = prediction_sha256
        val_row["checkpoint_sha256"] = checkpoint_sha256

        print("\nValidation result")
        print("-" * 80)
        print(f"Variant:                  {variant_id}")
        print(f"Overall R²:               {val_row['overall_r2']:.4f}")
        print(f"Mode-balanced R²:         {val_row['mode_balanced_overall_r2']:.4f}")
        print(f"Active overall R²:        {val_row['active_overall_r2']:.4f}")
        print(f"Passive overall R²:       {val_row['passive_overall_r2']:.4f}")
        print(f"Trial direction accuracy: {val_row['trial_mv_dir_acc']:.4f}")
        print("Hold-out evaluated:       NO")

        del model_fold, mixed_loaders_fold, mixed_datasets_fold, pred_val
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return {
            "val_row": val_row,
            "history_df": history_df,
            "per_output_metrics_df": per_output_metrics_df,
            "group_mode_metrics_df": group_mode_metrics_df,
            "direction_metrics_df": direction_metrics_df,
            "direction_confusion_df": direction_confusion_df,
            "trial_direction_predictions_df": trial_direction_predictions_df,
        }

    # ============================================================
    # CELL 33
    # ============================================================
    # ============================================================
    # Portable pre-run audit for 125 Development-only F1-F5 runs
    # ============================================================

    from datetime import datetime, timezone
    from pathlib import Path
    import gc
    import platform
    import shutil
    import sys
    import tempfile
    import scipy
    import sklearn

    EXPECTED_DEVELOPMENT_HASH = (
        "9eff04211fd02b290328b94cbadd24156c8c3394ac94a372dce616117ff12105"
    )
    EXPECTED_FIXED_HOLDOUT_HASH = (
        "31507ca65b688350a48200c3f763edd906091f64552d4b0438bf7df65d1be05d"
    )
    F_SERIES_PROTOCOL_NOTE = (
        "F1-F5 use the E-series hierarchical trial packaging. F1/F2 isolate "
        "one versus two GroupNorm CNN blocks; F3/F4 compare trial LSTM hidden "
        "sizes 64 and 128; F5 removes both mode embedding and true-mode experts."
    )


    def _fold_group_keys(fold, index_field):
        return set(map(str, fold["catalog"].iloc[
            np.asarray(fold[index_field], dtype=np.int64)
        ]["group_key"].tolist()))


    def _hash_group_keys(keys):
        return hashlib.sha256(
            "\n".join(sorted(keys)).encode("utf-8")
        ).hexdigest()


    required_objects = [
        "sessions", "processed_base", "cropped_sessions", "REG_SLICES",
        "OUTPUT_NAMES", "ABLATION_CONFIGS", "catalog_all", "dev_idx",
        "holdout_idx", "cv_folds", "print_model_info",
        "run_one_train_val_fold", "device",
    ]
    missing = [name for name in required_objects if name not in globals()]
    assert not missing, f"Missing required objects: {missing}"
    assert callable(print_model_info)

    assert tuple(ABLATION_CONFIGS) == ABLATION_VARIANT_IDS
    assert len(cv_folds) == 25
    assert len(dev_idx) == 2422
    assert len(holdout_idx) == 270
    assert TOTAL_CV_TRAINING_RUNS == 125
    assert EVALUATE_HOLDOUT_TEST is False
    assert EVALUATE_FINAL_HOLDOUT_AFTER_CV is False

    split_hashes_by_run = {}
    holdout_hashes = set()
    validation_group_counts_by_repeat = {
        repeat_id: Counter() for repeat_id in REPEAT_IDS
    }
    for fold in cv_folds:
        repeat_id = int(fold["repeat_id"])
        fold_id = int(fold["fold_id"])
        assert repeat_id in REPEAT_IDS
        assert int(fold["split_seed"]) == TARGET_SPLIT_SEEDS[repeat_id]
        assert int(fold["seed"]) == TARGET_TRAINING_SEEDS[(repeat_id, fold_id)]

        train_keys = _fold_group_keys(fold, "train_idx")
        val_keys = _fold_group_keys(fold, "val_idx")
        holdout_keys_fold = _fold_group_keys(fold, "test_idx")
        assert train_keys.isdisjoint(val_keys)
        assert train_keys.isdisjoint(holdout_keys_fold)
        assert val_keys.isdisjoint(holdout_keys_fold)

        split_hashes_by_run[(repeat_id, fold_id)] = {
            "train": _hash_group_keys(train_keys),
            "val": _hash_group_keys(val_keys),
            "holdout": _hash_group_keys(holdout_keys_fold),
        }
        holdout_hashes.add(split_hashes_by_run[(repeat_id, fold_id)]["holdout"])
        validation_group_counts_by_repeat[repeat_id].update(val_keys)

    assert len(holdout_hashes) == 1
    FIXED_HOLDOUT_HASH = next(iter(holdout_hashes))
    assert FIXED_HOLDOUT_HASH == EXPECTED_FIXED_HOLDOUT_HASH

    dev_keys = set(catalog_all.iloc[
        np.asarray(dev_idx, dtype=np.int64)
    ]["group_key"].astype(str))
    holdout_keys = set(catalog_all.iloc[
        np.asarray(holdout_idx, dtype=np.int64)
    ]["group_key"].astype(str))
    assert dev_keys.isdisjoint(holdout_keys)
    assert _hash_group_keys(dev_keys) == EXPECTED_DEVELOPMENT_HASH
    for repeat_id in REPEAT_IDS:
        assert set(validation_group_counts_by_repeat[repeat_id]) == dev_keys
        assert set(validation_group_counts_by_repeat[repeat_id].values()) == {1}

    example_bin_size = float(cropped_sessions[0][0]["bin_size"])
    expected_samples_per_trial = (
        int(round((WINDOW_END_MS - WINDOW_START_MS) / 1000.0 / example_bin_size))
        - max(LAG_BINS)
    )
    assert np.isclose(example_bin_size, 0.01)
    assert expected_samples_per_trial == 40

    print("F1-F5 PRE-RUN AUDIT PASSED")
    print("Trained variants:", VARIANT_IDS_TO_RUN)
    print("Expected training runs:", TOTAL_CV_TRAINING_RUNS)
    print("Development entries:", len(dev_idx))
    print("Fixed hold-out entries, never evaluated:", len(holdout_idx))
    print("Fixed hold-out SHA-256:", FIXED_HOLDOUT_HASH)
    display(architecture_audit_df)

    # ============================================================
    # CELL 34
    # ============================================================
    # ============================================================
    # Execute 125 F1-F5 Development-only CV runs with resumable saving
    # ============================================================

    from pathlib import Path
    from datetime import datetime, timezone
    import gc
    import platform
    import shutil
    import sys
    import tempfile
    import scipy
    import sklearn

    ABLATION_VERSION = "UPDATED"
    EXPERIMENT_NAME = f"dynamo_f1_f5_ablation_{ABLATION_VERSION.lower()}"
    OUTPUT_ROOT = Path(os.environ.get(
        "DYNAMO_ABLATION_UPDATED_OUTPUT_ROOT", f"outputs/{EXPERIMENT_NAME}",
    )).expanduser().resolve()

    SAVE_CHECKPOINTS = False
    SAVE_VALIDATION_PREDICTIONS = True
    RESUME_COMPLETED_RUNS = True

    RUN_FILE_NAMES = {
        "result": "result.csv",
        "history": "history.csv",
        "per_output": "per_output.csv",
        "group_mode": "group_mode.csv",
        "direction_metrics": "direction.csv",
        "direction_confusion": "direction_confusion.csv",
        "trial_direction_predictions": "trial_direction.csv",
        "predictions": "pred_val.npz",
        "checkpoint": "best.pt",
        "config": "config.json",
        "complete": "complete.json",
    }


    def _prepare_output_root(output_root, protocol):
        """Claim a fresh output folder or verify the protocol before resuming."""
        output_root.mkdir(parents=True, exist_ok=True)
        protocol_path = output_root / "protocol.json"
        if not protocol_path.exists() and not any(output_root.iterdir()):
            try:
                # Exclusive creation prevents a different version claiming the same folder.
                with protocol_path.open("x", encoding="utf-8") as file:
                    json.dump(_json_safe(protocol), file, indent=2, ensure_ascii=False)
            except FileExistsError:
                pass
            else:
                return

        if not protocol_path.is_file():
            raise RuntimeError("Use a fresh output directory or a verified ablation run.")
        existing = json.loads(protocol_path.read_text(encoding="utf-8"))
        existing_hash = existing.pop("protocol_sha256", None)
        if (
            existing.get("ablation_version") != protocol["ablation_version"]
            or existing_hash != protocol["protocol_sha256"]
            or _stable_json_hash(existing) != existing_hash
        ):
            raise RuntimeError("Output directory belongs to a different ablation protocol.")


    def _run_paths(variant_id, repeat_id, fold_id, seed):
        run_tag = (
            f"{variant_id}_r{int(repeat_id):02d}"
            f"f{int(fold_id)}s{int(seed)}"
        )
        run_dir = RUNS_ROOT / variant_id / run_tag
        return {
            "tag": run_tag,
            "dir": run_dir,
            **{
                name: run_dir / file_name
                for name, file_name in RUN_FILE_NAMES.items()
            },
        }


    from ablations.historical_f_series.protocol import verify_configuration
    verify_configuration(ABLATION_CONFIGS, TRAIN_CONFIG, GROUP_LOSS_WEIGHTS,
                         TRIAL_BATCH_SIZE, LAG_BINS, direction_tuned=True)

    PROTOCOL_PAYLOAD = {
        "experiment_name": EXPERIMENT_NAME,
        "ablation_version": ABLATION_VERSION,
        "audit_revision": EXPERIMENT_NAME,
        "reported_variant_ids": list(VARIANT_IDS_TO_REPORT),
        "trained_variant_ids": list(VARIANT_IDS_TO_RUN),
        "ablation_configs": {
            variant_id: ABLATION_CONFIGS[variant_id]
            for variant_id in VARIANT_IDS_TO_REPORT
        },
        "design_note": F_SERIES_PROTOCOL_NOTE,
        "repeat_ids": list(REPEAT_IDS),
        "n_splits": N_SPLITS,
        "n_repeats": N_REPEATS_TO_RUN,
        "n_folds_per_variant": N_FOLDS_TO_RUN,
        "total_cv_training_runs": TOTAL_CV_TRAINING_RUNS,
        "fixed_holdout_size": HOLDOUT_TEST_SIZE,
        "development_hash": EXPECTED_DEVELOPMENT_HASH,
        "fixed_holdout_hash": FIXED_HOLDOUT_HASH,
        "split_seeds": TARGET_SPLIT_SEEDS,
        "training_seeds": {
            f"r{repeat_id}_f{fold_id}": seed
            for (repeat_id, fold_id), seed in TARGET_TRAINING_SEEDS.items()
        },
        "train_config": TRAIN_CONFIG,
        "group_loss_weights": GROUP_LOSS_WEIGHTS,
        "lag_bins": LAG_BINS,
        "trial_batch_size": TRIAL_BATCH_SIZE,
        "effective_local_windows_per_full_batch": TRIAL_BATCH_SIZE * EXPECTED_TRIAL_SEQUENCE_STEPS,
        "num_workers": NUM_WORKERS,
        "deterministic_runs": DETERMINISTIC_RUNS,
        "cv_checkpoint_criterion": SELECT_BEST_FOLD_BY,
        "same_split_and_training_seed_across_variants": True,
        "canonical_shared_initialization_reference": (
            CANONICAL_SHARED_INITIALIZATION_VARIANT_ID
        ),
        "copy_all_same_key_same_shape_tensors_from_canonical_reference": True,
        "reset_training_rng_after_model_construction": True,
        "mode_balanced_regression_loss_for_all_variants": True,
        "save_checkpoints": SAVE_CHECKPOINTS,
        "holdout_transformed": False,
        "holdout_evaluated": False,
        "target_interval_ms": "[200,600)",
        "trial_sequence_steps": EXPECTED_TRIAL_SEQUENCE_STEPS,
        "trial_lstm_scope": "ordered target bins within each trial",
    }
    PROTOCOL_SHA256 = _stable_json_hash(PROTOCOL_PAYLOAD)
    PROTOCOL_PAYLOAD["protocol_sha256"] = PROTOCOL_SHA256

    _prepare_output_root(OUTPUT_ROOT, PROTOCOL_PAYLOAD)
    RUNS_ROOT = OUTPUT_ROOT / "variant_runs"
    REPORTS_ROOT = OUTPUT_ROOT / "reports"
    PROGRESS_ROOT = OUTPUT_ROOT / "progress"
    for directory in (RUNS_ROOT, REPORTS_ROOT, PROGRESS_ROOT):
        directory.mkdir(parents=True, exist_ok=True)


    _atomic_json_dump({
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "sklearn": sklearn.__version__,
        "torch": torch.__version__,
        "device": str(device),
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_version": torch.version.cuda,
        "cudnn_version": (
            torch.backends.cudnn.version() if torch.cuda.is_available() else None
        ),
        "gpu_name": (
            torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        ),
        "protocol_sha256": PROTOCOL_SHA256,
        "ablation_version": ABLATION_VERSION,
    }, OUTPUT_ROOT / "environment.json")

    expected_run_count = len(VARIANT_IDS_TO_RUN) * len(cv_folds)
    print("Output root:", OUTPUT_ROOT)
    print("Expected resumable runs:", expected_run_count)

    completed_run_tags = []
    run_number = 0
    for variant_id in VARIANT_IDS_TO_RUN:
        model_config = ABLATION_CONFIGS[variant_id]
        for fold in sorted(
            cv_folds,
            key=lambda item: (int(item["repeat_id"]), int(item["fold_id"])),
        ):
            run_number += 1
            repeat_id = int(fold["repeat_id"])
            fold_id = int(fold["fold_id"])
            seed = int(fold["seed"])
            paths = _run_paths(variant_id, repeat_id, fold_id, seed)
            split_hashes = split_hashes_by_run[(repeat_id, fold_id)]

            run_config = {
                "protocol_sha256": PROTOCOL_SHA256,
                "ablation_version": ABLATION_VERSION,
                "run_tag": paths["tag"],
                "variant_id": variant_id,
                "repeat_id": repeat_id,
                "fold_id": fold_id,
                "split_seed": int(fold["split_seed"]),
                "seed": seed,
                "architecture_signature": model_config["architecture_signature"],
                "canonical_shared_initialization_reference": (
                    CANONICAL_SHARED_INITIALIZATION_VARIANT_ID
                ),
                "reset_training_rng_after_model_construction": True,
                "model_config": model_config,
                "train_config": TRAIN_CONFIG,
                "group_loss_weights": GROUP_LOSS_WEIGHTS,
                "lag_bins": LAG_BINS,
                "trial_batch_size": TRIAL_BATCH_SIZE,
                "effective_local_windows_per_full_batch": TRIAL_BATCH_SIZE * EXPECTED_TRIAL_SEQUENCE_STEPS,
                "split_hashes": split_hashes,
                "save_checkpoint": SAVE_CHECKPOINTS,
                "holdout_evaluated": False,
            }
            run_config_sha256 = _stable_json_hash(run_config)
            run_config["run_config_sha256"] = run_config_sha256

            for metadata_path in (paths["config"], paths["complete"]):
                if metadata_path.is_file():
                    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                    if (
                        metadata.get("ablation_version") != ABLATION_VERSION
                        or metadata.get("protocol_sha256") != PROTOCOL_SHA256
                    ):
                        raise RuntimeError(f"Run directory contains foreign metadata: {paths['dir']}")

            required_artifact_names = [
                "result", "history", "per_output", "group_mode",
                "direction_metrics", "direction_confusion",
                "trial_direction_predictions", "predictions", "config",
            ] + (["checkpoint"] if SAVE_CHECKPOINTS else [])

            valid_completed_run = False
            if RESUME_COMPLETED_RUNS and paths["complete"].exists():
                completion = json.loads(paths["complete"].read_text(encoding="utf-8"))
                valid_completed_run = (
                    completion.get("protocol_sha256") == PROTOCOL_SHA256
                    and completion.get("run_config_sha256") == run_config_sha256
                    and completion.get("holdout_evaluated") is False
                    and all(
                        paths[name].exists() and paths[name].stat().st_size > 0
                        for name in required_artifact_names
                    )
                )
                if valid_completed_run:
                    for name, expected_hash in completion.get("artifact_sha256", {}).items():
                        if expected_hash is None or name not in paths:
                            continue
                        if _sha256_file(paths[name]) != expected_hash:
                            valid_completed_run = False
                            break

            if valid_completed_run:
                print(
                    f"[{run_number:03d}/{expected_run_count}] Resume skip: "
                    f"{paths['tag']}"
                )
                completed_run_tags.append(paths["tag"])
                continue

            if paths["dir"].exists():
                shutil.rmtree(paths["dir"])
            paths["dir"].mkdir(parents=True, exist_ok=True)
            _atomic_json_dump(run_config, paths["config"])

            print(f"\n[{run_number:03d}/{expected_run_count}] Starting {paths['tag']}")
            result = run_one_train_val_fold(
                fold=fold,
                cropped_sessions=cropped_sessions,
                reg_slices=REG_SLICES,
                direction_map=direction_map,
                model_config=model_config,
                train_config=TRAIN_CONFIG,
                lag_bins=LAG_BINS,
                batch_size=TRIAL_BATCH_SIZE,
                num_workers=NUM_WORKERS,
                device=device,
                group_weights=GROUP_LOSS_WEIGHTS,
                direction_labels=KEEP_DIRECTIONS,
                prediction_path=paths["predictions"],
                checkpoint_path=paths["checkpoint"],
                checkpoint_metadata={
                    "protocol_sha256": PROTOCOL_SHA256,
                    "ablation_version": ABLATION_VERSION,
                    "run_config_sha256": run_config_sha256,
                    "split_hashes": split_hashes,
                },
                save_checkpoint=SAVE_CHECKPOINTS,
                evaluate_holdout_test=False,
                base_seed=KFOLD_BASE_RANDOM_STATE,
                run_leakage_check=True,
                run_forward_check=True,
                verbose_train=True,
            )

            result_row = dict(result["val_row"])
            result_row.update({
                "run_tag": paths["tag"],
                "protocol_sha256": PROTOCOL_SHA256,
                "ablation_version": ABLATION_VERSION,
                "run_config_sha256": run_config_sha256,
            })
            _atomic_dataframe_to_csv(pd.DataFrame([result_row]), paths["result"])
            _atomic_dataframe_to_csv(result["history_df"], paths["history"])
            _atomic_dataframe_to_csv(result["per_output_metrics_df"], paths["per_output"])
            _atomic_dataframe_to_csv(result["group_mode_metrics_df"], paths["group_mode"])
            _atomic_dataframe_to_csv(result["direction_metrics_df"], paths["direction_metrics"])
            _atomic_dataframe_to_csv(result["direction_confusion_df"], paths["direction_confusion"])
            _atomic_dataframe_to_csv(
                result["trial_direction_predictions_df"],
                paths["trial_direction_predictions"],
            )

            artifact_hashes = {
                name: _sha256_file(paths[name])
                for name in required_artifact_names
            }
            completion = {
                "status": "COMPLETE",
                "protocol_sha256": PROTOCOL_SHA256,
                "ablation_version": ABLATION_VERSION,
                "run_config_sha256": run_config_sha256,
                "run_tag": paths["tag"],
                "variant_id": variant_id,
                "repeat_id": repeat_id,
                "fold_id": fold_id,
                "seed": seed,
                "holdout_evaluated": False,
                "artifact_sha256": artifact_hashes,
                "completed_utc": datetime.now(timezone.utc).isoformat(),
            }
            _atomic_json_dump(completion, paths["complete"])
            completed_run_tags.append(paths["tag"])

            _atomic_json_dump({
                "completed_runs": len(completed_run_tags),
                "expected_runs": expected_run_count,
                "last_completed_run": paths["tag"],
                "updated_utc": datetime.now(timezone.utc).isoformat(),
                "holdout_evaluated": False,
                "ablation_version": ABLATION_VERSION,
            }, PROGRESS_ROOT / "cv_status.json")

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    if len(completed_run_tags) != expected_run_count:
        raise RuntimeError(
            f"Expected {expected_run_count} completed runs, "
            f"found {len(completed_run_tags)}."
        )

    CV_TRAINING_COMPLETE = True
    print("\nAll ablation CV runs are complete.")
    print("Fixed hold-out transformed/evaluated: NO")

    # ============================================================
    # CELL 35
    # ============================================================
    # ============================================================
    # Aggregate F1-F5 fold artifacts, reconstruct OOF, and compare
    # ============================================================

    TABLES_ROOT = REPORTS_ROOT / "tables"
    TABLES_ROOT.mkdir(parents=True, exist_ok=True)

    prediction_keys = [
        "Y_true_scaled", "Y_pred_scaled", "Y_true", "Y_pred",
        "direction_true", "direction_pred", "direction_logits",
        "mode_true", "mode_gate", "session_id", "trial_id",
        "original_trial_index", "time_bin",
    ]


    def _canonicalize_oof(pred_oof):
        order = np.lexsort((
            np.asarray(pred_oof["time_bin"]),
            np.asarray(pred_oof["original_trial_index"]),
            np.asarray(pred_oof["session_id"]),
        ))
        return {
            key: np.asarray(value)[order]
            for key, value in pred_oof.items()
        }


    all_fold_result_frames = []
    all_oof_summary_rows = []
    all_oof_per_output_frames = []
    all_oof_group_mode_frames = []
    manifest_rows = []
    identity_by_repeat = {}

    for variant_id in VARIANT_IDS_TO_REPORT:
        model_config = ABLATION_CONFIGS[variant_id]

        variant_report_root = REPORTS_ROOT / variant_id
        raw_root = variant_report_root / "raw"
        oof_root = variant_report_root / "oof"
        tables_root = variant_report_root / "tables"
        for directory in (raw_root, oof_root, tables_root):
            directory.mkdir(parents=True, exist_ok=True)

        fold_result_frames = []
        history_frames = []
        per_output_frames = []
        group_mode_frames = []
        direction_metric_frames = []
        direction_confusion_frames = []
        trial_direction_frames = []

        for fold in sorted(
            cv_folds,
            key=lambda item: (int(item["repeat_id"]), int(item["fold_id"])),
        ):
            repeat_id = int(fold["repeat_id"])
            fold_id = int(fold["fold_id"])
            seed = int(fold["seed"])
            paths = _run_paths(variant_id, repeat_id, fold_id, seed)
            completion = json.loads(paths["complete"].read_text(encoding="utf-8"))
            assert completion["protocol_sha256"] == PROTOCOL_SHA256
            assert completion["variant_id"] == variant_id
            assert completion["holdout_evaluated"] is False

            result_frame = pd.read_csv(paths["result"])
            result_frame["training_status"] = f"trained_f1_f5_{ABLATION_VERSION.lower()}"
            fold_result_frames.append(result_frame)

            for path_key, destination_list in (
                ("history", history_frames),
                ("per_output", per_output_frames),
                ("group_mode", group_mode_frames),
                ("direction_metrics", direction_metric_frames),
                ("direction_confusion", direction_confusion_frames),
                ("trial_direction_predictions", trial_direction_frames),
            ):
                frame = pd.read_csv(paths[path_key])
                frame["variant_id"] = variant_id
                frame["variant_label"] = model_config["variant_label"]
                frame["run_tag"] = paths["tag"]
                frame["repeat_id"] = repeat_id
                frame["fold_id"] = fold_id
                destination_list.append(frame)

            manifest_rows.append({
                "variant_id": variant_id,
                "run_tag": paths["tag"],
                "repeat_id": repeat_id,
                "fold_id": fold_id,
                "seed": seed,
                "prediction_sha256": _sha256_file(paths["predictions"]),
                "checkpoint_sha256": (
                    _sha256_file(paths["checkpoint"])
                    if SAVE_CHECKPOINTS else None
                ),
                "completed_utc": completion.get("completed_utc"),
                "holdout_evaluated": False,
                "protocol_sha256": PROTOCOL_SHA256,
                "ablation_version": ABLATION_VERSION,
            })

        fold_results_df = pd.concat(fold_result_frames, ignore_index=True)
        assert len(fold_results_df) == N_FOLDS_TO_RUN == 25
        assert set(fold_results_df["variant_id"]) == {variant_id}
        all_fold_result_frames.append(fold_results_df)

        _atomic_dataframe_to_csv(
            fold_results_df, raw_root / "all_5_fold_results.csv"
        )
        _atomic_dataframe_to_csv(
            pd.concat(history_frames, ignore_index=True),
            raw_root / "all_5_training_histories.csv",
        )
        _atomic_dataframe_to_csv(
            pd.concat(per_output_frames, ignore_index=True),
            raw_root / "all_5_per_output_mode_metrics.csv",
        )
        _atomic_dataframe_to_csv(
            pd.concat(group_mode_frames, ignore_index=True),
            raw_root / "all_5_group_mode_metrics.csv",
        )
        _atomic_dataframe_to_csv(
            pd.concat(direction_metric_frames, ignore_index=True),
            raw_root / "all_5_direction_metrics.csv",
        )
        _atomic_dataframe_to_csv(
            pd.concat(direction_confusion_frames, ignore_index=True),
            raw_root / "all_5_direction_confusions.csv",
        )
        _atomic_dataframe_to_csv(
            pd.concat(trial_direction_frames, ignore_index=True),
            raw_root / "all_5_trial_direction_predictions.csv",
        )

        variant_oof_rows = []
        variant_per_output = []
        variant_group_mode = []

        for repeat_id in REPEAT_IDS:
            loaded_by_key = {key: [] for key in prediction_keys}
            output_names_seen = None

            for fold_id in range(1, N_SPLITS + 1):
                seed = TARGET_TRAINING_SEEDS[(repeat_id, fold_id)]
                paths = _run_paths(variant_id, repeat_id, fold_id, seed)
                with np.load(paths["predictions"], allow_pickle=False) as loaded:
                    current_output_names = np.asarray(loaded["output_names"])
                    if output_names_seen is None:
                        output_names_seen = current_output_names
                    else:
                        assert np.array_equal(
                            output_names_seen, current_output_names
                        )
                    for key in prediction_keys:
                        loaded_by_key[key].append(np.asarray(loaded[key]))

            assert np.array_equal(output_names_seen, np.asarray(OUTPUT_NAMES))
            pred_oof = _canonicalize_oof({
                key: np.concatenate(values, axis=0)
                for key, values in loaded_by_key.items()
            })

            sample_group_keys = np.asarray([
                f"S{int(s)}_orig{int(i)}_M{int(m)}"
                for s, i, m in zip(
                    pred_oof["session_id"],
                    pred_oof["original_trial_index"],
                    pred_oof["mode_true"],
                )
            ])
            unique_keys, counts = np.unique(
                sample_group_keys, return_counts=True
            )
            assert set(unique_keys) == dev_keys
            assert len(unique_keys) == 2422
            assert set(counts.tolist()) == {40}
            assert pred_oof["Y_true"].shape == (2422 * 40, 17)

            identity_arrays = (
                "Y_true", "direction_true", "mode_true", "session_id",
                "original_trial_index", "time_bin",
            )
            identity_hash = {
                key: hashlib.sha256(
                    np.ascontiguousarray(pred_oof[key]).tobytes()
                ).hexdigest()
                for key in identity_arrays
            }
            if repeat_id not in identity_by_repeat:
                identity_by_repeat[repeat_id] = identity_hash
            else:
                assert identity_by_repeat[repeat_id] == identity_hash, (
                    f"Paired OOF identity mismatch for repeat {repeat_id}."
                )

            summary = summarize_predictions_for_split(
                pred_dict=pred_oof,
                reg_slices=REG_SLICES,
                direction_labels=KEEP_DIRECTIONS,
                expected_samples_per_trial=40,
                use_original_trial_index=True,
                split_name=f"{variant_id}_repeat_{repeat_id}_pooled_oof",
            )
            summary["mode_balanced_overall_r2"] = 0.5 * (
                summary["active_overall_r2"]
                + summary["passive_overall_r2"]
            )
            summary.update({
                "variant_id": variant_id,
                "variant_label": model_config["variant_label"],
                "repeat_id": int(repeat_id),
                "n_oof_trial_entries": 2422,
                "n_oof_samples": 2422 * 40,
                "holdout_evaluated": False,
                "protocol_sha256": PROTOCOL_SHA256,
                "ablation_version": ABLATION_VERSION,
            })
            variant_oof_rows.append(summary)
            all_oof_summary_rows.append(summary)

            per_output = build_per_output_mode_metrics(pred_oof)
            per_output["variant_id"] = variant_id
            per_output["variant_label"] = model_config["variant_label"]
            per_output["repeat_id"] = int(repeat_id)
            variant_per_output.append(per_output)
            all_oof_per_output_frames.append(per_output)

            group_mode = build_group_mode_metrics(pred_oof)
            group_mode["variant_id"] = variant_id
            group_mode["variant_label"] = model_config["variant_label"]
            group_mode["repeat_id"] = int(repeat_id)
            variant_group_mode.append(group_mode)
            all_oof_group_mode_frames.append(group_mode)

            destination = (
                oof_root / f"{variant_id}_repeat_{repeat_id}_pooled_oof.npz"
            )
            _atomic_prediction_npz_save(pred_oof, destination)

        _atomic_dataframe_to_csv(
            pd.DataFrame(variant_oof_rows),
            tables_root / "pooled_oof_repeat_summary.csv",
        )
        _atomic_dataframe_to_csv(
            pd.concat(variant_per_output, ignore_index=True),
            tables_root / "pooled_oof_per_output_metrics.csv",
        )
        _atomic_dataframe_to_csv(
            pd.concat(variant_group_mode, ignore_index=True),
            tables_root / "pooled_oof_group_mode_metrics.csv",
        )


    all_fold_results_df = pd.concat(
        all_fold_result_frames, ignore_index=True
    )
    all_oof_summary_df = pd.DataFrame(all_oof_summary_rows)
    all_oof_per_output_df = pd.concat(
        all_oof_per_output_frames, ignore_index=True
    )
    all_oof_group_mode_df = pd.concat(
        all_oof_group_mode_frames, ignore_index=True
    )
    run_manifest_df = pd.DataFrame(manifest_rows)

    # F2 and F4 use bitwise-identical initialization for every shared parameter.
    f2_shared_init = all_fold_results_df.loc[
        all_fold_results_df["variant_id"] == "F2"
    ].set_index(["repeat_id", "fold_id"])[
        "shared_initial_state_sha256"
    ].sort_index()
    f4_shared_init = all_fold_results_df.loc[
        all_fold_results_df["variant_id"] == "F4"
    ].set_index(["repeat_id", "fold_id"])[
        "shared_initial_state_sha256"
    ].sort_index()
    assert f2_shared_init.index.equals(f4_shared_init.index)
    assert f2_shared_init.equals(f4_shared_init), (
        "F2/F4 shared-parameter initialization mismatch."
    )

    assert len(all_fold_results_df) == TOTAL_CV_TRAINING_RUNS == 125
    assert len(all_oof_summary_df) == len(VARIANT_IDS_TO_REPORT) * N_REPEATS_TO_RUN
    assert len(run_manifest_df) == TOTAL_CV_TRAINING_RUNS == 125
    assert set(all_fold_results_df["variant_id"]) == set(ABLATION_VARIANT_IDS)
    assert set(all_oof_summary_df["variant_id"]) == set(ABLATION_VARIANT_IDS)
    assert all_oof_summary_df.groupby(
        "variant_id"
    )["repeat_id"].nunique().eq(N_REPEATS_TO_RUN).all()

    _atomic_dataframe_to_csv(
        all_fold_results_df,
        TABLES_ROOT / "all_variants_5fold_results.csv",
    )
    _atomic_dataframe_to_csv(
        all_oof_summary_df,
        TABLES_ROOT / "all_variants_pooled_oof_repeat_metrics.csv",
    )
    _atomic_dataframe_to_csv(
        all_oof_per_output_df,
        TABLES_ROOT / "all_variants_pooled_oof_per_output_metrics.csv",
    )
    _atomic_dataframe_to_csv(
        all_oof_group_mode_df,
        TABLES_ROOT / "all_variants_pooled_oof_group_mode_metrics.csv",
    )
    _atomic_dataframe_to_csv(
        run_manifest_df,
        TABLES_ROOT / "run_manifest.csv",
    )

    primary_metrics = [
        "overall_r2", "mode_balanced_overall_r2",
        "active_overall_r2", "passive_overall_r2",
        "pos_r2", "joint_ang_r2", "force_moment_r2", "vel_r2",
        "sample_dir_acc", "trial_mv_dir_acc",
    ]

    main_rows = []
    for variant_id in VARIANT_IDS_TO_REPORT:
        values_df = all_oof_summary_df.loc[
            all_oof_summary_df["variant_id"] == variant_id
        ].sort_values("repeat_id")
        fold_values = all_fold_results_df.loc[
            all_fold_results_df["variant_id"] == variant_id
        ].sort_values(["repeat_id", "fold_id"])
        assert len(values_df) == N_REPEATS_TO_RUN == 5
        assert len(fold_values) == N_FOLDS_TO_RUN == 25

        config = ABLATION_CONFIGS[variant_id]
        row = {
            "variant_id": variant_id,
            "variant_label": config["variant_label"],
            "n_trainable_parameters": int(fold_values["n_model_params"].iloc[0]),
            "cnn_block_style": config["cnn_block_style"],
            "cnn_block_specs": str(config["cnn_block_specs"]),
            "n_cnn_blocks": config["n_cnn_blocks"],
            "cnn_convs_total": config["cnn_convs_total"],
            "use_residual": config["use_residual"],
            "cnn_dropout": config["cnn_dropout"],
            "normalization_type": config["normalization_type"],
            "local_pooling_strategy": config["local_pooling_strategy"],
            "trial_sequence_strategy": config["trial_sequence_strategy"],
            "trial_sequence_steps": config["trial_sequence_steps"],
            "kernel_sizes": str(config["kernel_sizes"]),
            "recurrent_type": config["recurrent_type"],
            "lstm_hidden": config["lstm_hidden"],
            "temporal_output_dim": config["temporal_output_dim"],
            "use_mode_embedding": config["use_mode_embedding"],
            "use_mode_gated_experts": config["use_mode_gated_experts"],
            "median_best_epoch_across_25_folds": int(
                np.median(fold_values["best_epoch"])
            ),
            "mean_training_seconds_per_fold": float(
                fold_values["training_elapsed_seconds"].mean()
            ),
        }
        for metric in primary_metrics:
            values = values_df[metric].to_numpy(dtype=np.float64)
            row[f"{metric}_mean"] = float(np.mean(values))
            row[f"{metric}_sd"] = (
                float(np.std(values, ddof=1)) if len(values) > 1 else np.nan
            )
        main_rows.append(row)

    main_table_df = pd.DataFrame(main_rows)
    _atomic_dataframe_to_csv(
        main_table_df,
        TABLES_ROOT / "f1_f5_main_table.csv",
    )

    # Prespecified F-series contrasts. Delta is comparison minus reference.
    PAIRWISE_COMPARISONS = (
        {"contrast_id":"F2_minus_F1","reference_variant":"F1","comparison_variant":"F2",
         "isolated_change":"add a second two-convolution GroupNorm block with kernel 5"},
        {"contrast_id":"F3_minus_F2","reference_variant":"F2","comparison_variant":"F3",
         "isolated_change":"add causal trial-level LSTM-64 with many-to-many readout"},
        {"contrast_id":"F4_minus_F3","reference_variant":"F3","comparison_variant":"F4",
         "isolated_change":"increase trial LSTM hidden size from 64 to 128"},
        {"contrast_id":"F4_minus_F5","reference_variant":"F5","comparison_variant":"F4",
         "isolated_change":"restore the complete mode-conditioning package: mode embedding plus true-mode experts"},
    )

    paired_repeat_rows = []
    paired_summary_rows = []
    paired_fold_rows = []
    paired_fold_summary_rows = []

    for comparison in PAIRWISE_COMPARISONS:
        reference_id = comparison["reference_variant"]
        comparison_id = comparison["comparison_variant"]
        contrast_id = comparison["contrast_id"]

        reference_repeat = all_oof_summary_df.loc[
            all_oof_summary_df["variant_id"] == reference_id
        ].set_index("repeat_id")
        comparison_repeat = all_oof_summary_df.loc[
            all_oof_summary_df["variant_id"] == comparison_id
        ].set_index("repeat_id")
        assert set(reference_repeat.index) == set(comparison_repeat.index) == set(REPEAT_IDS)

        for metric in primary_metrics:
            delta = (
                comparison_repeat.loc[list(REPEAT_IDS), metric].to_numpy(dtype=np.float64)
                - reference_repeat.loc[list(REPEAT_IDS), metric].to_numpy(dtype=np.float64)
            )
            for repeat_id, value in zip(REPEAT_IDS, delta):
                paired_repeat_rows.append({
                    **comparison,
                    "repeat_id": int(repeat_id),
                    "metric": metric,
                    "delta_comparison_minus_reference": float(value),
                })
            paired_summary_rows.append({
                **comparison,
                "metric": metric,
                "mean_delta": float(np.mean(delta)),
                "sd_delta": (float(np.std(delta, ddof=1)) if len(delta) > 1 else np.nan),
                "min_delta": float(np.min(delta)),
                "max_delta": float(np.max(delta)),
                "positive_repeats": int(np.sum(delta > 0)),
                "negative_repeats": int(np.sum(delta < 0)),
                "zero_repeats": int(np.sum(delta == 0)),
                "n_paired_repeats": N_REPEATS_TO_RUN,
                "inference_note": (
                    "five paired repeats; summarize repeat-level deltas as the primary "
                    "stability analysis; folds are paired partitions, not biological replicates"
                ),
            })

        reference_fold = all_fold_results_df.loc[
            all_fold_results_df["variant_id"] == reference_id
        ].set_index(["repeat_id", "fold_id"]).sort_index()
        comparison_fold = all_fold_results_df.loc[
            all_fold_results_df["variant_id"] == comparison_id
        ].set_index(["repeat_id", "fold_id"]).sort_index()
        assert reference_fold.index.equals(comparison_fold.index)

        fold_metrics = [
            metric for metric in primary_metrics
            if metric in reference_fold.columns and metric in comparison_fold.columns
        ]
        for metric in fold_metrics:
            delta = (
                comparison_fold[metric].to_numpy(dtype=np.float64)
                - reference_fold[metric].to_numpy(dtype=np.float64)
            )
            for (repeat_id, fold_id), value in zip(reference_fold.index, delta):
                paired_fold_rows.append({
                    **comparison,
                    "repeat_id": int(repeat_id),
                    "fold_id": int(fold_id),
                    "metric": metric,
                    "delta_comparison_minus_reference": float(value),
                })
            paired_fold_summary_rows.append({
                **comparison,
                "metric": metric,
                "mean_delta": float(np.mean(delta)),
                "sd_delta": (float(np.std(delta, ddof=1)) if len(delta) > 1 else np.nan),
                "positive_folds": int(np.sum(delta > 0)),
                "negative_folds": int(np.sum(delta < 0)),
                "zero_folds": int(np.sum(delta == 0)),
                "n_paired_folds": N_FOLDS_TO_RUN,
            })

    paired_repeat_df = pd.DataFrame(paired_repeat_rows)
    paired_summary_df = pd.DataFrame(paired_summary_rows)
    paired_fold_df = pd.DataFrame(paired_fold_rows)
    paired_fold_summary_df = pd.DataFrame(paired_fold_summary_rows)

    _atomic_dataframe_to_csv(
        paired_repeat_df,
        TABLES_ROOT / "prespecified_paired_repeat_deltas.csv",
    )
    _atomic_dataframe_to_csv(
        paired_summary_df,
        TABLES_ROOT / "prespecified_paired_repeat_summary.csv",
    )
    _atomic_dataframe_to_csv(
        paired_fold_df,
        TABLES_ROOT / "prespecified_paired_fold_deltas.csv",
    )
    _atomic_dataframe_to_csv(
        paired_fold_summary_df,
        TABLES_ROOT / "prespecified_paired_fold_summary.csv",
    )

    checksum_rows = []
    for path in sorted(OUTPUT_ROOT.rglob("*")):
        if not path.is_file():
            continue
        if path.name == "artifact_checksums_sha256.csv":
            continue
        checksum_rows.append({
            "relative_path": path.relative_to(OUTPUT_ROOT).as_posix(),
            "size_bytes": int(path.stat().st_size),
            "sha256": _sha256_file(path),
        })
    _atomic_dataframe_to_csv(
        pd.DataFrame(checksum_rows),
        OUTPUT_ROOT / "artifact_checksums_sha256.csv",
    )

    _atomic_json_dump({
        "status": "COMPLETE",
        "completed_runs": TOTAL_CV_TRAINING_RUNS,
        "expected_runs": TOTAL_CV_TRAINING_RUNS,
        "reported_variants": list(ABLATION_VARIANT_IDS),
        "prespecified_contrasts": list(PAIRWISE_COMPARISONS),
        "protocol_sha256": PROTOCOL_SHA256,
        "ablation_version": ABLATION_VERSION,
        "holdout_transformed": False,
        "holdout_evaluated": False,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
    }, OUTPUT_ROOT / "complete.json")

    print(f"\n{ABLATION_VERSION} F1-F5 DEVELOPMENT OOF PIPELINE COMPLETE")
    print("Output root:", OUTPUT_ROOT)
    print("Fixed hold-out transformed/evaluated: NO")
    display(main_table_df)
    display(paired_summary_df)
