"""Regression-only DYNAMO baseline. The CLI runs validation checks or one small
Development smoke test. Full grouped CV is intentionally a separate next step.

Example:
  python DYNAMO_MLP_Baseline.py --smoke --mat-data /path/to/data \
      --split-catalog /path/to/split_catalog.csv --output-dir outputs/mlp_smoke

Use the archived F4 split catalog. The MATLAB input can be the original
trial_data_cell.mat or a directory containing trial_data_1.mat through _4.mat.
"""
import argparse
import csv
import hashlib
import json
import os
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler
from torch import nn

WIDTHS = (29, 23, 65, 56)
LAGS = 21
CROP_BINS = 60
HIDDEN = 128
DROPOUT = 0.40
GROUPS = {"pos": (0, 2, 1), "joint_ang": (2, 9, 2),
          "force": (9, 15, 1), "vel": (15, 17, 1)}
CONFIG = {
    "batch_size": 12, "max_epochs": 100, "lr": 3e-4, "weight_decay": 1e-3,
    "scheduler_patience": 5, "scheduler_factor": 0.5, "patience": 10,
    "min_delta": 1e-4, "grad_clip": 1.0,
}
DEV = "development_train"
FIXED = "fixed_holdout_test"
SPLIT_HASHES = {
    DEV: "9eff04211fd02b290328b94cbadd24156c8c3394ac94a372dce616117ff12105",
    FIXED: "31507ca65b688350a48200c3f763edd906091f64552d4b0438bf7df65d1be05d",
}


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


def read_catalog(path, *, include_historical_development=False):
    """Use fixed-partition identities solely to quarantine physical trials."""
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    entries = []
    for row in rows:
        entry = Entry(*(int(row[key]) for key in
                        ("session_id", "original_trial_index", "trial_id",
                         "mode", "direction")), row["final_split"])
        if (entry.group_key != row["group_key"] or entry.split not in SPLIT_HASHES
                or entry.session not in range(len(WIDTHS)) or entry.row < 0
                or entry.mode not in (0, 1) or entry.direction not in range(4)):
            raise ValueError("Unexpected identity in split catalog")
        entries.append(entry)
    if len({(e.session, e.row) for e in entries}) != len(entries):
        raise ValueError("Duplicate MATLAB row identity in split catalog")
    for split, expected in SPLIT_HASHES.items():
        keys = sorted(e.group_key for e in entries if e.split == split)
        if hashlib.sha256("\n".join(keys).encode()).hexdigest() != expected:
            raise ValueError(f"Archived partition checksum mismatch: {split}")
    fixed_keys = {e.physical_key for e in entries if e.split == FIXED}
    development = [e for e in entries if e.split == DEV]
    eligible = tuple(e for e in development if e.physical_key not in fixed_keys)
    return (tuple(development) if include_historical_development else eligible,
            len(development) - len(eligible))


def smoke_split(entries, seed):
    """Select four distinct physical trials per session and movement mode."""
    rng = np.random.default_rng(seed)
    used = set()
    train, validation = [], []
    for session in range(len(WIDTHS)):
        for mode in (0, 1):
            selected = []
            for entry in rng.permutation([e for e in entries
                                          if e.session == session and e.mode == mode]):
                if entry.physical_key not in used:
                    selected.append(entry)
                    used.add(entry.physical_key)
                if len(selected) == 4:
                    break
            if len(selected) != 4:
                raise ValueError("Insufficient physical trials for smoke test")
            train.extend(selected[:3])
            validation.append(selected[3])
    return train, validation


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

    def session(self, selected, read_to_end):
        flags, dims, _, fields, end = self.matrix()
        if flags & 255 != 2 or not selected or max(selected) >= int(np.prod(dims)):
            raise ValueError("Expected a MATLAB trial struct with the catalog rows")
        signals = {}
        for row in range(max(selected) + 1):
            if row not in selected:
                for _ in fields:
                    _, _, _, field_end = self.tag()
                    self.skip_to(field_end)
                continue
            entry = selected[row]
            required = {"S1_spikes", "idx_movement_on", "bin_size", "trialID",
                        "ctrHoldBump", "tgtDir" if entry.mode == 0 else "bumpDir",
                        *GROUPS}
            raw = {}
            for field in fields:
                if field in required:
                    raw[field] = self.numeric_matrix()
                else:
                    _, _, _, field_end = self.tag()
                    self.skip_to(field_end)
            if required.difference(raw):
                raise ValueError(f"Missing data fields: {sorted(required.difference(raw))}")
            signals[entry] = crop_trial(entry, raw)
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


def load_signals(path, selected):
    if not selected or any(entry.split != DEV for entry in selected):
        raise ValueError("Only selected Development entries may be loaded")
    by_session = [{e.row: e for e in selected if e.session == session}
                  for session in range(len(WIDTHS))]
    if not all(by_session):
        raise ValueError("This baseline expects every session in the data selection")
    signals = {}
    if path.is_dir():
        for session, rows in enumerate(by_session):
            with (path / f"trial_data_{session + 1}.mat").open("rb") as stream:
                signals.update(MatStream(stream).session(rows, read_to_end=False))
    else:
        with path.open("rb") as stream:
            reader = MatStream(stream)
            flags, dims, name, _, _ = reader.matrix()
            if flags & 255 != 1 or int(np.prod(dims)) != len(WIDTHS) or name != "trial_data_cell":
                raise ValueError("Expected trial_data_cell with four MATLAB session structs")
            for session, rows in enumerate(by_session):
                signals.update(reader.session(rows, read_to_end=session < len(WIDTHS) - 1))
    if signals.keys() != set(selected):
        raise ValueError("MATLAB selection did not match the requested Development entries")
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


def prepare_fold(train, validation, signals, *, allow_historical_overlap=False):
    if set(train) & set(validation):
        raise ValueError("Movement entry crosses the Development fold")
    if (not allow_historical_overlap and
            {e.physical_key for e in train} & {e.physical_key for e in validation}):
        raise ValueError("Physical trial crossing the Development fold")
    neural = {e: np.sqrt(np.maximum(x, 0.0)) for e, (x, _) in signals.items()}
    scaler_type = HistoricalDenseScaler if allow_historical_overlap else StandardScaler
    x_scalers = [
        scaler_type().fit(np.concatenate([neural[e] for e in train if e.session == s]))
        for s in range(len(WIDTHS))
    ]
    y_scaler = scaler_type().fit(np.concatenate([signals[e][1] for e in train]))

    def transform(entries):
        examples = []
        for e in entries:
            x = x_scalers[e.session].transform(neural[e])
            windows = np.lib.stride_tricks.sliding_window_view(x, LAGS, axis=0)
            windows = windows.transpose(0, 2, 1).copy()
            y = y_scaler.transform(signals[e][1])[LAGS - 1:]
            examples.append((e, windows, y))
        return examples

    return transform(train), transform(validation), y_scaler


def model_layers(input_width, output_width):
    return nn.Sequential(nn.Linear(input_width, output_width), nn.GELU(), nn.Dropout(DROPOUT))


class RegressionMLP(nn.Module):
    """Session selects input width, with no mode input, embeddings or experts."""
    def __init__(self):
        super().__init__()
        self.input_layers = nn.ModuleList([model_layers(LAGS * width, HIDDEN) for width in WIDTHS])
        self.shared = nn.Sequential(model_layers(HIDDEN, HIDDEN), nn.Linear(HIDDEN, 17))

    def forward(self, x, session):
        return self.shared(self.input_layers[session](x.flatten(start_dim=-2)))


def forward_batch(model, batch, device):
    prediction, truth, modes = [], [], []
    for session in range(len(WIDTHS)):
        examples = [(e, x, y) for e, x, y in batch if e.session == session]
        if not examples:
            continue
        x = torch.as_tensor(np.stack([x for _, x, _ in examples]), device=device)
        y = torch.as_tensor(np.stack([y for _, _, y in examples]), device=device)
        prediction.append(model(x, session).reshape(-1, 17))
        truth.append(y.reshape(-1, 17))
        modes.append(torch.as_tensor([e.mode for e, _, _ in examples], device=device)
                     .repeat_interleave(y.shape[1]))
    return tuple(torch.cat(parts) for parts in (prediction, truth, modes))


def regression_loss(pred, truth, modes):
    error = (pred - truth).square()
    losses = []
    total_weight = sum(weight for _, _, weight in GROUPS.values())
    for mode in modes.unique():
        by_mode = error[modes == mode]
        losses.append(sum(weight * by_mode[:, start:end].mean()
                          for start, end, weight in GROUPS.values()) / total_weight)
    return torch.stack(losses).mean()


def regression_metrics(pred, truth, modes, scaler):
    pred, truth = [scaler.inverse_transform(t.cpu().numpy()).astype(np.float64)
                   for t in (pred, truth)]
    modes = modes.cpu().numpy()
    result = {}
    for label, mask in (("pooled", np.ones(len(modes), dtype=bool)),
                        ("active", modes == 0), ("passive", modes == 1)):
        result[label] = {
            name: float(r2_score(truth[mask, start:end], pred[mask, start:end],
                                 multioutput="uniform_average"))
            for name, (start, end, _) in {**GROUPS, "overall": (0, 17, 1)}.items()
        }
    result["mode_balanced"] = {
        name: (result["active"][name] + result["passive"][name]) / 2
        for name in result["pooled"]
    }
    return result


def fit_fold(model, train, validation, scaler, device, epochs, seed, *,
             history=None, progress=None):
    optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG["lr"],
                                  weight_decay=CONFIG["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=CONFIG["scheduler_patience"], factor=CONFIG["scheduler_factor"])
    rng = np.random.default_rng(seed)
    best_loss, best_state, best_epoch = float("inf"), None, 0
    batch_size = CONFIG["batch_size"]

    @torch.no_grad()
    def evaluate():
        model.eval()
        parts = [forward_batch(model, validation[start:start + batch_size], device)
                 for start in range(0, len(validation), batch_size)]
        return tuple(torch.cat(tensors) for tensors in zip(*parts))

    for epoch in range(1, epochs + 1):
        model.train()
        training_losses = []
        order = rng.permutation(len(train))
        for start in range(0, len(order), batch_size):
            batch = [train[index] for index in order[start:start + batch_size]]
            loss = regression_loss(*forward_batch(model, batch, device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), CONFIG["grad_clip"], error_if_nonfinite=True)
            optimizer.step()
            if history is not None:
                training_losses.append(loss.detach())
        val = float(regression_loss(*evaluate()).item())
        if not np.isfinite(val):
            raise ValueError("Nonfinite validation loss")
        scheduler.step(val)
        if history is not None:
            row = dict(epoch=epoch, train_reg_loss=float(torch.stack(training_losses).mean()),
                       val_reg_loss=val, lr=optimizer.param_groups[0]["lr"])
            history.append(row)
            if progress is not None and (epoch == 1 or epoch % 5 == 0):
                progress(row)
        if val < best_loss - CONFIG["min_delta"]:
            best_loss, best_epoch = val, epoch
            best_state = {key: value.detach().cpu().clone()
                          for key, value in model.state_dict().items()}
        if epoch - best_epoch >= CONFIG["patience"]:
            break

    model.load_state_dict(best_state)
    return {"epochs_run": epoch, "best_epoch": best_epoch, "val_reg_loss": best_loss,
            "validation_r2": regression_metrics(*evaluate(), scaler)}


def self_test(device):
    model = RegressionMLP().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG["lr"])
    examples = [(Entry(s, 0, 1, s % 2, 0, DEV),
                 np.ones((3, LAGS, width), dtype=np.float32),
                 np.ones((3, 17), dtype=np.float32)) for s, width in enumerate(WIDTHS)]
    prediction, targets, modes = forward_batch(model, examples, device)
    if prediction.shape != (12, 17) or targets.shape != prediction.shape:
        raise AssertionError("Unexpected prediction or target shape")
    regression_loss(prediction, targets, modes).backward()
    if any(p.grad is None or not torch.isfinite(p.grad).all() for p in model.parameters()):
        raise AssertionError("Missing or nonfinite gradients")
    before = model.shared[-1].weight.detach().clone()
    optimizer.step()
    if torch.equal(before, model.shared[-1].weight):
        raise AssertionError("Optimizer did not update the regression output layer")
    print(f"Synthetic forward/backward passed on {device}: {parameter_count(model):,} parameters")


def parameter_count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    operation = parser.add_mutually_exclusive_group(required=True)
    operation.add_argument("--self-test", action="store_true")
    operation.add_argument("--smoke", action="store_true")
    parser.add_argument("--mat-data", type=Path)
    parser.add_argument("--split-catalog", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--seed", type=int, default=3043)
    args = parser.parse_args()
    if args.smoke and not all((args.mat_data, args.split_catalog, args.output_dir)):
        parser.error("--smoke requires --mat-data, --split-catalog and --output-dir")
    if args.smoke and args.output_dir.exists():
        parser.error("--output-dir must be new")
    choice = args.device
    if choice == "auto":
        choice = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(choice)
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    if args.self_test:
        self_test(device)
        return

    eligible, excluded_overlap = read_catalog(args.split_catalog)
    train, validation = smoke_split(eligible, args.seed)
    signals = load_signals(args.mat_data, train + validation)
    train_data, validation_data, scaler = prepare_fold(train, validation, signals)
    model = RegressionMLP().to(device)
    results = fit_fold(model, train_data, validation_data, scaler, device, epochs=1, seed=args.seed)
    summary = {
        "purpose": "Development-only plumbing check; these scores are not scientific estimates",
        "device": str(device), "seed": args.seed, "parameters": parameter_count(model),
        "architecture": {"session_neural_widths": WIDTHS, "lags": LAGS,
                         "hidden_widths": [HIDDEN, HIDDEN], "activation": "GELU",
                         "dropout": DROPOUT, "regression_outputs": 17},
        "optimizer": "AdamW", "training_defaults": CONFIG, "eligible_entries": len(eligible),
        "quarantined_development_entries": excluded_overlap,
        "train_entries": len(train), "validation_entries": len(validation),
        "train_physical_trials": len({e.physical_key for e in train}),
        "validation_physical_trials": len({e.physical_key for e in validation}),
        "group_overlap": 0,
        "decoded_matlab_entries": len(signals),
        "train_group_keys": [e.group_key for e in train],
        "validation_group_keys": [e.group_key for e in validation],
        **results,
    }
    args.output_dir.mkdir(parents=True, exist_ok=False)
    output = args.output_dir / "smoke_summary.json"
    with output.open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"Development smoke passed on {device}: {len(train)}/{len(validation)} "
          f"train/validation entries, one epoch, {parameter_count(model):,} parameters")
    print(output)


if __name__ == "__main__":
    main()
