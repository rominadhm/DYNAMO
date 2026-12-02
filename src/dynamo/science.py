"""Canonical F9 multitask decoder and selective MATLAB input reader."""
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import os
import random
import struct
import zlib
from types import SimpleNamespace
import numpy as np
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader

WIDTHS = (29, 23, 65, 56)
RECORDINGS = (("C", "2017/9/12"), ("C", "2017/9/13"), ("H", "2017/12/4"), ("H", "2017/12/7"))
DEV = "development_train"
HOLDOUT = "fixed_holdout_test"
CROP_BINS = 60
LAGS = tuple(range(21))
GROUPS = {"pos": (0, 2, 1), "joint_ang": (2, 9, 2), "force": (9, 15, 1), "vel": (15, 17, 1)}
SLICES = {key:(value[0], value[1]) for key,value in GROUPS.items()}
SCORE_GROUPS = {**SLICES, "overall": (0, 17), "force_only": (9, 12), "moment_only": (12, 15)}
REG_GROUP_ORDER = tuple(SLICES)
IDENTITY = ("session_id", "original_trial_index", "time_bin", "trial_id", "mode_true")
EXPECTED_TRIAL_SEQUENCE_STEPS = 40
KEEP_DIRECTIONS = [0., 90., 180., 270.]
PASSIVE_DIRECTION_WEIGHT = 1.00
mlp = SimpleNamespace(CROP_BINS=60, LAGS=21)

@dataclass(frozen=True)
class Entry:
    session: int
    row: int
    trial: int
    mode: int
    direction: int
    split: str

    @property
    def physical_key(self):
        return self.session, self.trial

    @property
    def group_key(self):
        return f"S{self.session}_orig{self.row}_M{self.mode}"


class MatStream:
    """Selective reader for the original little-endian compressed MATLAB v5
    files. The stream skips unrelated matrix payloads without decoding or
    retaining their observations. No general MATLAB-format support is implied.
    """
    NUMERIC = {1: "i1", 2: "u1", 3: "<i2", 4: "<u2", 5: "<i4", 6: "<u4",
               7: "<f4", 9: "<f8", 12: "<i8", 13: "<u8"}

    def __init__(self, stream):
        self.stream = stream
        header = stream.read(128)
        tag = stream.read(8)
        if not header.startswith(b"MATLAB 5.0") or header[126:] != b"IM" or len(tag) != 8:
            raise ValueError("Expected the original little-endian MATLAB v5 data")
        kind, self.left = struct.unpack("<II", tag)
        if kind != 15:
            raise ValueError("Expected a compressed MATLAB matrix")
        self.decoder = zlib.decompressobj()
        self.buffer = b""
        self.offset = self.position = 0

    def read(self, count, keep=True):
        if count < 0:
            raise ValueError("Inconsistent MATLAB element length")
        parts = []
        while count:
            if self.offset == len(self.buffer):
                chunk = self.stream.read(min(131072, self.left))
                if not chunk:
                    raise EOFError("Truncated MATLAB stream")
                self.left -= len(chunk)
                self.buffer = self.decoder.decompress(chunk)
                self.offset = 0
            size = min(count, len(self.buffer) - self.offset)
            if keep:
                parts.append(self.buffer[self.offset:self.offset + size])
            self.offset += size
            self.position += size
            count -= size
        return b"".join(parts) if keep else None

    def skip_to(self, end):
        self.read(end - self.position, keep=False)

    def tag(self):
        raw = self.read(8)
        kind, size = struct.unpack("<II", raw)
        inline_size = kind >> 16
        if inline_size:
            if inline_size > 4:
                raise ValueError("Invalid MATLAB small element")
            return kind & 65535, inline_size, raw[4:4 + inline_size], self.position
        return kind, size, None, self.position + ((size + 7) // 8) * 8

    def element(self):
        kind, size, inline, end = self.tag()
        if inline is not None:
            return kind, inline
        data = self.read(size)
        self.skip_to(end)
        return kind, data

    def matrix(self):
        kind, _, inline, end = self.tag()
        if kind != 14 or inline is not None:
            raise ValueError("Expected a MATLAB matrix")
        flags = struct.unpack("<II", self.element()[1])[0]
        dims = tuple(np.frombuffer(self.element()[1], dtype="<i4").tolist())
        name = self.element()[1].decode("ascii")
        fields = ()
        if flags & 255 == 2:
            width = struct.unpack("<I", self.element()[1])[0]
            names = self.element()[1]
            if not width or len(names) % width:
                raise ValueError("Invalid MATLAB struct field table")
            fields = tuple(names[i:i + width].split(b"\0", 1)[0].decode("ascii")
                           for i in range(0, len(names), width))
        return flags, dims, name, fields, end

    def numeric_matrix(self):
        flags, dims, _, _, end = self.matrix()
        if flags & 0x800 or flags & 255 not in range(6, 16):
            raise ValueError("Expected a real dense numeric MATLAB field")
        kind, raw = self.element()
        self.skip_to(end)
        if kind not in self.NUMERIC:
            raise ValueError("Unsupported numeric MATLAB field type")
        return np.frombuffer(raw, dtype=self.NUMERIC[kind]).reshape(dims, order="F")

    def character_matrix(self):
        flags, dims, _, _, end = self.matrix()
        kind, data = self.element()
        self.skip_to(end)
        encodings = {2: "latin-1", 4: "utf-16-le", 16: "utf-8", 17: "utf-16-le", 18: "utf-32-le"}
        if flags & 255 != 4 or len(dims) != 2 or dims[0] != 1 or kind not in encodings:
            raise ValueError("Expected a MATLAB character row for recording identity")
        return data.decode(encodings[kind])

    def session(self, selected, read_to_end, *, compatibility_session=None):
        flags, dims, name, fields, end = self.matrix()
        if flags & 255 != 2 or not selected or max(selected) >= int(np.prod(dims)):
            raise ValueError("Expected a MATLAB trial struct with the catalog rows")
        check_identity = compatibility_session is not None
        if check_identity and (name != "trial_data" or len(dims) != 2 or dims[0] != 1):
            raise ValueError("Expected one trial_data struct row per MATLAB session file")
        identity_fields = {"monkey", "date_time", "S1_unit_guide"} if check_identity else set()
        unit_guide = None
        signals = {}
        for row in range(dims[1] if check_identity else max(selected) + 1):
            entry = selected.get(row)
            required = set(identity_fields)
            if entry is not None:
                required.update(("S1_spikes", "idx_movement_on", "bin_size", "trialID",
                                 "ctrHoldBump", "tgtDir" if entry.mode == 0 else "bumpDir", *GROUPS))
            raw = {}
            for field in fields:
                if check_identity and field in ("monkey", "date_time"):
                    raw[field] = self.character_matrix()
                elif field in required:
                    raw[field] = self.numeric_matrix()
                else:
                    _, _, _, field_end = self.tag()
                    self.skip_to(field_end)
            if required.difference(raw):
                raise ValueError(f"Missing data fields: {sorted(required.difference(raw))}")
            if check_identity:
                monkey, date = RECORDINGS[compatibility_session]
                if raw["monkey"].strip().upper() != monkey or raw["date_time"].strip().split(" ", 1)[0] != date:
                    raise ValueError(f"Unexpected recording identity for session {compatibility_session + 1}, row {row + 1}")
                guide = raw["S1_unit_guide"]
                width = WIDTHS[compatibility_session]
                if (guide.ndim != 2 or guide.shape != (width, 2) or not np.isfinite(guide).all()
                        or len(np.unique(guide, axis=0)) != width):
                    raise ValueError(f"Invalid neural unit guide for session {compatibility_session + 1}, row {row + 1}")
                if unit_guide is not None and not np.array_equal(unit_guide, guide):
                    raise ValueError(f"Neural unit order changes within session {compatibility_session + 1}, row {row + 1}")
                unit_guide = guide
            if entry is not None:
                signals[entry] = crop_trial(entry, raw)
                if check_identity:
                    onset = float(raw["idx_movement_on"].item())
                    if (raw["trialID"].item() != entry.trial or raw["ctrHoldBump"].item() != entry.mode
                            or not onset.is_integer() or (signals[entry][0] < 0).any()):
                        raise ValueError(f"Invalid trial identity, movement onset or spike counts: {entry.group_key}")
        if read_to_end:
            self.skip_to(end)
        return signals


def crop_trial(entry, fields):
    def scalar(name):
        return float(fields[name].item())

    direction = scalar("tgtDir" if entry.mode == 0 else "bumpDir") % 360
    expected_direction = entry.direction * 90
    circular_error = (direction - expected_direction + 180) % 360 - 180
    if (round(scalar("trialID")) != entry.trial or
            round(scalar("ctrHoldBump")) != entry.mode or
            not np.isfinite(circular_error) or abs(circular_error) > 1e-6):
        raise ValueError(f"MATLAB record does not match catalog: {entry.group_key}")

    if not np.isclose(scalar("bin_size"), 0.01, rtol=0, atol=1e-8):
        raise ValueError("Expected 10 ms bins")
    start = round(scalar("idx_movement_on")) - 1
    if start < 0:
        raise ValueError("Invalid one-based movement index")

    def crop(name, width):
        window = np.asarray(fields[name][start:start + CROP_BINS], dtype=np.float32)
        if window.shape != (CROP_BINS, width) or not np.isfinite(window).all():
            raise ValueError(f"Invalid {name} window for {entry.group_key}: {window.shape}")
        return window

    x = crop("S1_spikes", WIDTHS[entry.session])
    y = np.concatenate([crop(name, end - start_col)
                        for name, (start_col, end, _) in GROUPS.items()], axis=1)
    return x, y


def load_signals(path, selected, *, partition=DEV, check_compatibility=False):
    if partition not in (DEV, HOLDOUT) or not selected or any(entry.split != partition for entry in selected):
        raise ValueError("The selection must belong to one explicit partition")
    by_session = [{e.row: e for e in selected if e.session == session}
                  for session in range(len(WIDTHS))]
    if not all(by_session):
        raise ValueError("Expected selected entries from all four sessions")
    signals = {}
    if path.is_dir():
        for session, rows in enumerate(by_session):
            with (path / f"trial_data_{session + 1}.mat").open("rb") as stream:
                signals.update(MatStream(stream).session(
                    rows, read_to_end=False, compatibility_session=session if check_compatibility else None))
    else:
        if check_compatibility:
            raise ValueError("Expected a directory containing the four MATLAB session files")
        with path.open("rb") as stream:
            reader = MatStream(stream)
            flags, dims, name, _, _ = reader.matrix()
            if flags & 255 != 1 or int(np.prod(dims)) != len(WIDTHS) or name != "trial_data_cell":
                raise ValueError("Expected trial_data_cell with four MATLAB session structs")
            for session, rows in enumerate(by_session):
                signals.update(reader.session(rows, read_to_end=session < len(WIDTHS) - 1))
    if signals.keys() != set(selected):
        raise ValueError("MATLAB selection did not match the requested partition entries")
    return signals


class HistoricalDenseScaler(StandardScaler):
    """Dense sklearn 1.6 scaling with float64 statistics and float32 buffers.

    New sklearn versions can cast fitted statistics to float32 before arithmetic.
    Reproduce the historical two in-place operations and their rounding here.
    """
    def transform(self, values, copy=None):
        x = np.array(values, dtype=np.float32, copy=True)
        x -= self.mean_
        x /= self.scale_
        return x

    def inverse_transform(self, values, copy=None):
        x = np.array(values, dtype=np.float32, copy=True)
        x *= self.scale_
        x += self.mean_
        return x


def canonical(predictions):
    order = np.lexsort(tuple(predictions[k] for k in reversed(IDENTITY[:3])))
    return {key: value[order] for key, value in predictions.items()}


def identities(entries):
    steps = mlp.CROP_BINS - mlp.LAGS + 1
    return dict(
        session_id=np.repeat([e.session for e in entries], steps),
        original_trial_index=np.repeat([e.row for e in entries], steps),
        time_bin=np.tile(np.arange(mlp.LAGS - 1, mlp.CROP_BINS), len(entries)),
        trial_id=np.repeat([e.trial for e in entries], steps),
        mode_true=np.repeat([e.mode for e in entries], steps),
    )


def scores(pred):
    true, estimate = (pred[key] for key in ("Y_true", "Y_pred"))
    mode = pred["mode_true"]
    result = {}
    for name, (a, b) in SCORE_GROUPS.items():
        for label, mask in (("pooled", slice(None)), ("active", mode == 0),
                            ("passive", mode == 1)):
            observed, predicted = true[mask, a:b], estimate[mask, a:b]
            if label != "pooled":
                observed, predicted = observed.astype(np.float64), predicted.astype(np.float64)
            result[f"{label}_{name}_r2"] = float(
                r2_score(observed, predicted, multioutput="uniform_average"))
        result[f"mode_balanced_{name}_r2"] = (
            result[f"active_{name}_r2"] + result[f"passive_{name}_r2"]) / 2
    return result


def pack(entries,signals,neural,target):
    out=[]
    for s in range(4):
        use=[e for e in entries if e.session==s]
        n=len(use)
        x=neural[s].transform(np.concatenate([np.sqrt(np.maximum(signals[e][0],0.))
                                              for e in use])).reshape(n,60,-1)
        y=target.transform(np.concatenate([signals[e][1] for e in use])).reshape(n,60,17)
        out.append(dict(X=x,y_reg=y,mask=np.ones((n,60),dtype=bool),
                        mode=np.asarray([e.mode for e in use]),session_id=np.full(n,s),
                        trial_id=np.asarray([e.trial for e in use]),
                        original_trial_index=np.asarray([e.row for e in use]),
                        direction=np.asarray([e.direction for e in use]),
                        group_key=np.asarray([e.group_key for e in use])))
    return out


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


class ScaledPreActResidualBlock1D(nn.Module):
    """
    Exact A10 residual redesign.

    Main branch:
        GroupNorm -> GELU -> Conv1d
        GroupNorm -> GELU -> Dropout -> Conv1d

    Output:
        skip(x) + learnable_scale * branch(x)

    The learnable residual scale is initialized to 0.10.
    """

    block_style = "a10_scaled_preact_residual"

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        dropout=0.15,
        requested_groups=8,
        initial_scale=0.10,
    ):
        super().__init__()
        if int(kernel_size) % 2 != 1:
            raise ValueError("kernel_size must be odd.")
        if not 0.0 <= float(dropout) < 1.0:
            raise ValueError("dropout must be in [0, 1).")
        if not np.isfinite(float(initial_scale)):
            raise ValueError("initial_scale must be finite.")

        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.kernel_size_value = int(kernel_size)
        self.n_convs = 2
        self.use_residual = True
        self.dropout_probability = float(dropout)
        self.initial_scale = float(initial_scale)

        padding = self.kernel_size_value // 2
        groups_in = _valid_group_count(
            self.in_channels, requested_groups=requested_groups
        )
        groups_out = _valid_group_count(
            self.out_channels, requested_groups=requested_groups
        )

        self.norm1 = nn.GroupNorm(groups_in, self.in_channels)
        self.activation1 = nn.GELU()
        self.conv1 = nn.Conv1d(
            self.in_channels,
            self.out_channels,
            kernel_size=self.kernel_size_value,
            padding=padding,
        )

        self.norm2 = nn.GroupNorm(groups_out, self.out_channels)
        self.activation2 = nn.GELU()
        self.dropout = nn.Dropout(self.dropout_probability)
        self.conv2 = nn.Conv1d(
            self.out_channels,
            self.out_channels,
            kernel_size=self.kernel_size_value,
            padding=padding,
        )

        self.skip = (
            nn.Conv1d(self.in_channels, self.out_channels, kernel_size=1)
            if self.in_channels != self.out_channels
            else nn.Identity()
        )
        self.residual_scale = nn.Parameter(
            torch.tensor(self.initial_scale, dtype=torch.float32)
        )

    def main_conv_layers(self):
        return [self.conv1, self.conv2]

    def forward(self, x):
        skip = self.skip(x)

        y = self.norm1(x)
        y = self.activation1(y)
        y = self.conv1(y)
        y = self.norm2(y)
        y = self.activation2(y)
        y = self.dropout(y)
        y = self.conv2(y)

        return skip + self.residual_scale * y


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


class DYNAMOFinalTrialDecoder(nn.Module):
    """DYNAMO temporal multitask decoder with configurable research components."""

    def __init__(
        self,
        n_neurons_per_session,
        latent_k,
        n_lags,
        output_dim,
        reg_slices,
        cnn_block_specs,
        use_residual,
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
        residual_initial_scale=0.10,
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
        if bool(use_residual) and block_specs != ((3, 2), (5, 2)):
            raise ValueError("F6 residual CNN requires both two-convolution blocks.")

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
        self.use_residual = bool(use_residual)
        self.cnn_block_style = (
            "a10_scaled_preact_residual"
            if self.use_residual
            else "a10_preact_groupnorm_plain"
        )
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
            if self.use_residual:
                block = ScaledPreActResidualBlock1D(
                    current_channels,
                    int(cnn_channels),
                    kernel_size=kernel_size,
                    dropout=self.cnn_dropout,
                    requested_groups=self.groupnorm_groups,
                    initial_scale=float(residual_initial_scale),
                )
            else:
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
        use_residual=model_config["use_residual"],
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
        residual_initial_scale=model_config["residual_initial_scale"],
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

    Predictions are grouped by movement-epoch identity.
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


def build_single_trial_sequence_loader(
    data_by_session_split,
    lag_bins,
    trial_batch_size,
    shuffle,
    shuffle_seed=None,
    num_workers=0,
):
    dataset = GlobalTrialSequenceDataset(
        data_by_session_split=data_by_session_split,
        lag_bins=lag_bins,
    )
    if dataset.sequence_steps != EXPECTED_TRIAL_SEQUENCE_STEPS:
        raise RuntimeError(
            f"Expected {EXPECTED_TRIAL_SEQUENCE_STEPS} trial steps, "
            f"got {dataset.sequence_steps}."
        )

    generator = None
    if shuffle:
        if shuffle_seed is None:
            raise ValueError("shuffle_seed is required when shuffle=True.")
        generator = torch.Generator()
        generator.manual_seed(int(shuffle_seed))

    loader = DataLoader(
        dataset,
        batch_size=int(trial_batch_size),
        shuffle=bool(shuffle),
        num_workers=int(num_workers),
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
        collate_fn=trial_sequence_padding_collate_fn,
        generator=generator,
    )
    expected_entries = sum(int(data["X"].shape[0]) for data in data_by_session_split)
    assert len(dataset) == expected_entries
    return loader, dataset, generator
