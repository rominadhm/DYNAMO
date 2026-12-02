# Comparator experiments

Run commands from the repository root. Install the package and its analysis dependencies from the source checkout with `python -m pip install -e ".[figures]"`. [Prepare your own MATLAB files](../docs/DATA.md) from Dryad. The historical comparison runners also require the listed study archives where applicable. Use those archives only if you already have authorized access. Store inputs in an ignored directory and write new outputs under `outputs/`.

| Experiment | Entry point | Inputs |
|---|---|---|
| MLP | `python -m experiments.mlp.DYNAMO_MLP_Historical_CV --help` | Historical F-series archive, MATLAB inputs, split catalog |
| Active/passive CNN–LSTM specialists | `python -m experiments.movement_mode_specialists.DYNAMO_Mode_Specific_CNN_LSTM --help` | Historical result and source archives, MATLAB inputs, split catalog |
| One CNN–LSTM per session | `python -m experiments.session_specialists.DYNAMO_Per_Session_Complete_CV --help` | Historical archives, MATLAB inputs, split catalog, prior specialist run |
| PLS regression and logistic direction baselines | `python -m experiments.pls_logistic.PLS_Baselines_5x5_GlobalCV_FullDevelopmentRefit_Test_V1 --help` | Combined four-session MATLAB input |
| Mean-feature mode classifier | `python -m experiments.mode_inference.mean_features --help` | MATLAB inputs, split catalog, F-series predictions and MLP reader |
| Temporal logistic and CNN mode inference | `python -m experiments.mode_inference.temporal --help` | MATLAB inputs and verified mode-classification inputs |

For the MLP, verify the inputs first, then supply an output directory for a new Development run.

```sh
python -m experiments.mlp.DYNAMO_MLP_Historical_CV --archive private/archives/historical_development.zip --mat-data data --split-catalog private/split_catalog.csv --verify-only
python -m experiments.mlp.DYNAMO_MLP_Historical_CV --archive private/archives/historical_development.zip --mat-data data --split-catalog private/split_catalog.csv --output-dir outputs/mlp
```

The PLS and logistic baseline runner takes a combined MATLAB file with `trial_data_cell` as its top-level variable. Save this variable from the upstream preprocessing workspace in a SciPy-readable MAT format such as `-v7`. This historical command includes its own final evaluation, so run it only under an appropriate evaluation protocol.

```sh
python -m experiments.pls_logistic.PLS_Baselines_5x5_GlobalCV_FullDevelopmentRefit_Test_V1 --data private/trial_data_cell.mat --out outputs/pls_logistic
```

The CUDA specialist programs take `--archive`, `--code-archive`, `--mat-data`, `--split-catalog` and `--output-dir`. Supply the original F-series source ZIP as the code archive and a new subdirectory of `outputs/` as the destination. The per-session runner additionally takes `--prior-run`, the validated specialist run used by its protocol.

Use `experiments/mlp/DYNAMO_MLP_Baseline.py` for the mean-feature classifier's `--reader` argument. The temporal mode root contains `data/trial_data_1.mat` through `trial_data_4.mat` and the original `inputs/fold_manifest.json`, `split_catalog.csv`, `epoch_mode_probabilities.csv`, and `classifier_fit_records.csv`.

Run `python -m analysis.stratified --archive private/archives/historical_development.zip --out outputs/stratified` for session- and animal-level Development comparison. The [figure notebook](../notebooks/DYNAMO_paper_figures.ipynb) generates Figure 10 and exports its summary CSV.
