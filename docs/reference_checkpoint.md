# Reference checkpoint and inference

Download [`DYNAMO_F9_multitask.pt`](https://github.com/rominadhm/DYNAMO/releases/download/v1.0.0/DYNAMO_F9_multitask.pt) from [release v1.0.0](https://github.com/rominadhm/DYNAMO/releases/tag/v1.0.0) into `private/`. It contains both output heads, four input scalers, the 17-output target scaler, the architecture configuration and the training provenance. Its SHA-256 is `8b77303652c537fd500df2538bdb01296931982ed93faaaa545c9b640ad5c196`.

With the GitHub CLI installed, you can download both release files from the repository root. For a private checkout, sign in with a GitHub account that has repository access.

```sh
gh release download v1.0.0 --repo rominadhm/DYNAMO --dir private --pattern DYNAMO_F9_multitask.pt --pattern split_catalog.csv
```

## Extract a crop in MATLAB

After [preparing your session files](DATA.md), select a one-based row from the exported session struct. Use an epoch of the original recording with at least 60 10 ms bins from its movement onset. Keep the columns in the saved `S1_unit_guide` order, which must match the reference model’s training order for the selected session.

```matlab
session = 1;
trial_row = 1;
loaded = load(fullfile('dynamo_data', sprintf('trial_data_%d.mat', session)), 'trial_data');
trial = loaded.trial_data(trial_row);
first_bin = trial.idx_movement_on;
assert(isfinite(first_bin) && first_bin == fix(first_bin) && first_bin >= 1);
assert(abs(trial.bin_size - 0.01) <= 1e-8);
assert(first_bin + 59 <= size(trial.S1_spikes, 1));
spike_counts = trial.S1_spikes(first_bin:first_bin + 59, :);
movement_mode = double(trial.ctrHoldBump);
session_index = session - 1;
save('dynamo_inference_input.mat', 'spike_counts', 'movement_mode', 'session_index', '-v7');
```

## Decode a movement epoch

Install the package with `python -m pip install .`. Pass a two-dimensional array of raw nonnegative spike counts with 60 rows at 10 ms per bin, starting at movement onset, with columns in the original training unit order. Input widths for session indices 0 to 3 are 29, 23, 65 and 56, respectively. Supply the recorded mode as `0` for active or `1` for passive. An existing reference adapter is tied to its recorded neural population.

```python
import numpy as np
from scipy.io import loadmat
from dynamo.inference import load_reference

model = load_reference("private/DYNAMO_F9_multitask.pt", device="cpu")
inputs = loadmat("dynamo_inference_input.mat")
prediction = model.predict(inputs["spike_counts"], session=int(inputs["session_index"].item()),
                           mode=int(inputs["movement_mode"].item()))
direction_by_bin = np.asarray(prediction["direction_classes"])[prediction["direction_logits"].argmax(axis=1)]
```

The loader verifies the file hash and restores the complete model and frozen scalers. The decoder applies the square-root transform and input standardization. The output contains `time_bin` (indices 20–59), `regression` (40 × 17 in the original target units), `direction_logits` (40 × 4), and `direction_classes` (0°, 90°, 180°, 270°). Regression columns follow the order position (2), joint angles (7), force and moment (6), and velocity (2) defined in the loader.

## Recalculate metrics from saved predictions

Use the [complete split catalog](https://github.com/rominadhm/DYNAMO/releases/download/v1.0.0/split_catalog.csv) with your saved Fixed Holdout prediction file.

```sh
python -m dynamo.evaluation private/holdout/predictions.npz --holdout-catalog private/split_catalog.csv
```

Evaluation checks finite array shapes, consistent labels and logits, and 40 unique time bins per movement epoch. The catalog option additionally verifies the locked trial identities and direction labels. Evaluation averages R² uniformly over outputs and computes mode-balanced R² as the mean of the active and passive scores. For direction, each epoch receives a majority vote over its 40 bin predictions, with summed logits breaking vote ties. The result is a fraction with the number correct and denominator. For fresh fits, use the [training workflow](full_model_workflow.md) to create the evaluation file.
