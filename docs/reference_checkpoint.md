# Reference checkpoint and inference

The reference file is `DYNAMO_F9_multitask.pt`. Obtain an authorized copy through the project maintainers. It contains both output heads, four input scalers, the 17-output target scaler, the architecture configuration and the training provenance. The SHA-256 is `8b77303652c537fd500df2538bdb01296931982ed93faaaa545c9b640ad5c196`.

## Decode a movement epoch

Install the package with `python -m pip install .`. Pass a two-dimensional array of raw nonnegative spike counts with 60 rows at 10 ms per bin, starting at movement onset, with columns in the original training unit order. Input widths for session indices 0 to 3 are 29, 23, 65 and 56, respectively. Supply the recorded mode as `0` for active or `1` for passive. An existing reference adapter is tied to its recorded neural population.

```python
import numpy as np
from dynamo.inference import load_reference

model = load_reference("private/DYNAMO_F9_multitask.pt", device="cpu")
prediction = model.predict(np.load("private/session1_counts.npy"), session=0, mode=0)
direction_by_bin = np.asarray(prediction["direction_classes"])[prediction["direction_logits"].argmax(axis=1)]
```

The loader verifies the file hash and restores the complete model and frozen scalers. The decoder applies the square-root transform and input standardization. The output contains `time_bin` (indices 20–59), `regression` (40 × 17 in the original target units), `direction_logits` (40 × 4), and `direction_classes` (0°, 90°, 180°, 270°). Regression columns follow the order position (2), joint angles (7), force and moment (6), and velocity (2) defined in the loader.

## Recalculate metrics from saved predictions

```sh
python -m dynamo.evaluation private/holdout/predictions.npz --holdout-catalog private/split_catalog.csv
```

The catalog option verifies the locked trial identities and direction labels. Evaluation averages R² uniformly over outputs and computes mode-balanced R² as the mean of the active and passive scores. For direction, each epoch receives a majority vote over its 40 bin predictions, with summed logits breaking vote ties. The result is a fraction with the number correct and denominator. For fresh fits, use the [training workflow](full_model_workflow.md) to create the evaluation file.
