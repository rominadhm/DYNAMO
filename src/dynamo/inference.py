"""Load the unified F9 reference export and decode movement-aligned spike counts."""
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path

import numpy as np
import torch

from . import science, workflow

REFERENCE_SHA256 = "8b77303652c537fd500df2538bdb01296931982ed93faaaa545c9b640ad5c196"


@dataclass
class Decoder:
    model: torch.nn.Module
    inputs: list
    targets: science.HistoricalDenseScaler
    device: torch.device

    @torch.inference_mode()
    def predict(self, counts, *, session: int, mode: int):
        """Decode one 60-bin count crop in the original neural-unit order."""
        if (not isinstance(session, Integral) or isinstance(session, (bool, np.bool_))
                or not isinstance(mode, Integral) or isinstance(mode, (bool, np.bool_))
                or session not in range(len(science.WIDTHS)) or mode not in (0, 1)):
            raise ValueError("Use session 0–3 and mode 0 (active) or 1 (passive).")
        counts = np.asarray(counts, dtype=np.float32)
        expected = (science.CROP_BINS, science.WIDTHS[session])
        if counts.shape != expected or not np.isfinite(counts).all() or (counts < 0).any():
            raise ValueError(f"Expected finite nonnegative spike counts with shape {expected}.")
        scaled = self.inputs[session].transform(np.sqrt(counts))
        lag = np.asarray(science.LAGS)
        windows = scaled[np.arange(science.EXPECTED_TRIAL_SEQUENCE_STEPS)[:, None] + lag]
        result = self.model(
            torch.as_tensor(windows[None], device=self.device, dtype=torch.float32),
            torch.tensor([session], device=self.device),
            torch.tensor([mode], device=self.device),
        )
        return {
            "time_bin": np.arange(lag[-1], science.CROP_BINS),
            "regression": science.inverse_transform_y(result["y_pred"][0].cpu().numpy(), self.targets),
            "direction_logits": result["direction_logits"][0].cpu().numpy(),
            "direction_classes": science.KEEP_DIRECTIONS,
        }


def load_reference(path, *, device="cpu"):
    """Verify and load the unified F9 reference checkpoint."""
    path = Path(path)
    if workflow.sha(path) != REFERENCE_SHA256:
        raise ValueError("Reference export SHA-256 mismatch.")
    return _load_export(path, torch.device(device))


def _load_export(path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config, development, _ = workflow.package()
    workflow.require(
        checkpoint["format_version"] == 1
        and checkpoint["display_variant"] == "F9"
        and checkpoint["model_config"] == config["architecture"]
        and checkpoint["best_epoch"] == config["refit"]["epochs"],
        "Unexpected F9 reference configuration.",
    )
    packed = [{"X": np.empty((0, width)), "y_reg": np.empty((0, 17))} for width in science.WIDTHS]
    model, info = science.build_state_model_from_data(
        {"train": packed}, science.LAGS, science.SLICES, config["architecture"], torch.device("cpu")
    )
    state = checkpoint["model_state_dict"]
    workflow.require(
        info["n_params"] == 1_591_910 and science._state_dict_sha256(state) == checkpoint["model_state_sha256"],
        "Unexpected F9 reference model state.",
    )
    model.load_state_dict(state, strict=True)
    scaler_arrays = {key: value.numpy() for key, value in checkpoint["scalers"].items()}
    inputs, targets = workflow.restore_refit_scalers(scaler_arrays, development)
    return Decoder(model.requires_grad_(False).eval().to(device), inputs, targets, device)
