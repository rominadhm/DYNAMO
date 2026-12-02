# Full-model workflow

Install DYNAMO from the [repository root](../README.md#install-and-start) and [prepare your four MATLAB session files](DATA.md) from Dryad. The standard workflow checks their compatibility with the fixed Development entries. Before evaluating Fixed Holdout, download [`split_catalog.csv`](https://github.com/rominadhm/DYNAMO/releases/download/v1.0.0/split_catalog.csv) into `private/`. Keep its bytes intact so the evaluator can verify the frozen memberships. Its SHA-256 is `8b8eca086f056ad4721a8c19fe4964514230f83ea0892a18df8c14c0d93c0bc6`.

## Canonical model

The packaged configuration in `src/dynamo/protocol/frozen_config.json` uses session-specific adapters, two temporal CNN blocks, a unidirectional 128-unit LSTM, a movement-mode embedding, and mode-gated regression experts. The direction branch uses dropout 0.25 and a detached feature input with a shared session embedding. The passive direction weight is 1.0 and the direction loss coefficient is 0.02. Adapter, fusion, and regression dropout is 0.40, CNN dropout is 0.15, and LSTM internal dropout is 0.0.

F9 is the publication label for the full model; `F4` in configuration fields is its retained experiment identifier. See the [ablation mapping](../ablations/README.md).

## Experimental workflow

The standard CLI runs 25 Development fits for a full repeated cross-validation report. The reference checkpoint's training record contains only repeat 3 for Development characterization and uses the same fixed full-Development refit schedule described below. Use the existing [reference checkpoint](reference_checkpoint.md) to reproduce inference with its trained weights.

Run these commands from the repository root. Adjust `--data-dir` and `--run-dir` for your setup and use the same run directory throughout. Set `--device cpu` for CPU execution or `--device cuda` to require CUDA.

```sh
python -m dynamo.workflow preflight --data-dir data
python -m dynamo.workflow cv --data-dir data --run-dir outputs/dynamo --device cuda
python -m dynamo.workflow refit --data-dir data --run-dir outputs/dynamo --device cuda
python -m dynamo.workflow holdout --data-dir data --run-dir outputs/dynamo --device cuda --holdout-catalog private/split_catalog.csv --confirm "EVALUATE FIXED HOLDOUT"
```

1. **Development cross-validation.** Runs 25 independent fits using historical repeats 3–7, five folds per repeat. Model selection uses the fold's Development validation regression loss. Each selected checkpoint produces regression and direction predictions on its validation fold. The runner pools out-of-fold predictions within each repeat before calculating original-unit R² and trial-majority direction accuracy. It reports the mean and sample SD across repeats. These are validation-selected scores. The validation scores describe performance under the fixed movement-epoch partition.
2. **Full-Development refit.** Once all 25 folds pass verification, this command trains one model from scratch on all 2,422 Development entries. It uses seed 8043 and 38 epochs, with the learning rate halved after epoch 31. Direction dropout is 0.25, passive direction weight is 1.0, and the direction loss coefficient is 0.02 in both CV and refit.
3. **Fixed Holdout.** The explicit evaluation command reads the completed refit checkpoint and its saved Development scalers and produces predictions and metrics for the 270 sealed entries. It never trains or rewrites the checkpoint. A verified prior evaluation is returned as saved. An interrupted evaluation is flagged for review without an automatic retry.

The inputs use a movement-aligned 600 ms crop, 10 ms bins and 21-bin neural windows. Each eligible epoch contributes 40 predictions. Feature and target scalers are fitted on training observations only. Direction is scored per bin and per epoch, using majority vote with logit-based tie-breaking. Fixed Holdout evaluation also produces original-unit regression and direction tables and trial-entry bootstrap intervals.


The packaged fold manifest fixes the Development memberships. Use the same prepared exports throughout a run. Under `input-verification/`, the runner records the validation mode and observed file fingerprints for each training or evaluation stage it starts. These fingerprints identify the inputs used.

### Optional archival verification

For parties with lawful access to the byte-locked originals, add `--archival` to preflight and each subsequent command for the same run. This mode checks the historical MATLAB file digests and the archived Development target digests. Use a separate run directory for archival replay.

```sh
dynamo-train preflight --data-dir data --archival
```

## Outputs and resuming

- `cv/r*/` contains a selected checkpoint, scalers, configuration, history, validation predictions, metrics and completion checksums for each fold. `cv_summary.json` contains repeat-level metrics.
- `refit/best_model.pt` is the final multitask checkpoint. Its provenance, scalers and history are saved beside it.
- `holdout/` holds inference results and the one-attempt record.

Use `python -m dynamo.workflow status --run-dir outputs/dynamo` to check progress or `summarize` to recompute the CV summary from verified saved predictions. Rerun an interrupted `cv` or `refit` command with the same run directory, code and CPU/CUDA backend. Complete fits are skipped, and active fits resume from the last saved epoch. If a disconnected process leaves a writer lock, verify it has stopped, read the token in `.writer/owner.json`, and run `python -m dynamo.workflow unlock --run-dir outputs/dynamo --token TOKEN --confirm "PREVIOUS DYNAMO PROCESS HAS ENDED"`. Device and dependency versions are recorded. Initialization hashes can differ across PyTorch builds, and GPU results can vary numerically across environments.

## Validation

Run `python -m unittest discover -s tests` for CPU tests of model structure, input validation, checkpoint recovery and one-time evaluation guards. Standard preflight checks the independently prepared inputs against the frozen Development catalog.

The workflow above produces a new canonical fit. See [reported and reference performance](SUBMITTED_RESULTS.md) for the corresponding result sources and [reference inference](reference_checkpoint.md) to use the unified checkpoint.
