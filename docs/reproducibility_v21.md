# Recovering the archived DYNAMO results

See the [submitted results guide](SUBMITTED_RESULTS.md) for the submitted Table 5 routing analysis and exact submitted figure assets.

Install from the repository root with `python -m pip install -e '.[figures]'`. The archived analysis uses saved predictions and the fixed protocol in `src/dynamo/protocol/`. Use Python 3.11 or later.

The [manifest](result_manifest_v21.json) lists artifact roles, original identities and available checksums. Analysis inputs are external to the source tree. Use the exact [DYNAMO MATLAB exports](DATA.md) and the applicable saved results for each workflow. Use the [example role map](artifacts.example.json) to specify your local input paths. Confirm access before attempting archival recovery. The implementation and protocol are included, and the required saved inputs are separate. Names in the role map can be neutral while the original archive bytes and in-archive member paths are preserved.

## Recover archived results

| Manuscript result | Source and inputs |
|---|---|
| Figure 1 and 3, architecture | `analysis.figure_assets.copy_manual_panels` imports the matching PDFs in `figure_assets`. |
| Figure 2 and Response, rates by session | `analysis.figure2_firing_rates` reads the four `matlab_sessions` and locked Development catalog. It exports raw-count-derived per-unit rates, session medians and the panel. |
| Figures 4 and 5, single-unit examples and associations | `analysis.figure_assets.copy_manual_panels` checks and imports the version-matched PDFs. This workflow verifies and loads the submitted PDFs for these panels. |
| Tables 1–2, Figure 6, original regression | `analysis.recover_table1` and `dynamo.metrics` read `holdout_regression` and export the intervals and per-output metrics. `analysis.predicted_vs_true` renders the panel. |
| Table 1, Figure 7 and Figure 8 direction | `analysis.direction_confusion`, `analysis.direction_comparison` and `analysis.posthoc` read `holdout_direction`. The D025/PW100 predictions share Holdout identities with the original regression predictions. The reported 259/270 result comes from this direction archive. |
| Table 3 and Figure 8, paired classical comparisons | `analysis.posthoc` uses `holdout_regression`, `holdout_direction`, and the inner `final_refit_and_test.zip` of `linear_baselines`. `analysis.combined_comparison` renders Figure 8. |
| Table 4, nonlinear and specialist baselines | `experiments.mlp.DYNAMO_MLP_Historical_CV`, `experiments.movement_mode_specialists.DYNAMO_Mode_Specific_CNN_LSTM`, and `experiments.session_specialists.DYNAMO_Per_Session_Complete_CV` define the comparisons. For recovery, obtain `mlp_development`, `mode_specialists_development`, and `session_specialists_development`. Compare their pooled repeat NPZ files with the historical fold identities and recompute scores using `experiments.mlp.DYNAMO_MLP_Historical_CV.scores`. |
| Table 5, binary classifier columns | Obtain `movement_mode_results` and the `movement_mode_inputs` recorded in its completion metadata. `experiments.mode_inference.mode_data.catalog_and_folds` checks memberships and Stage A inputs. `experiments.mode_inference.temporal.summarize` aggregates the saved `historical_epoch` predictions. The three reported accuracies are 88.96%, 95.76%, and 96.66%. |
| Figure 9, F1–F9 | `ablations.evaluate` reconstructs 125 historical and 100 component fits. It checks archived fit completion, fold identities, source and prediction checksums, and targets. F9 is historical F4, manuscript F4 is historical F5, and F5–F8 are A1–A4. |
| Figure 10, session and monkey results | `analysis.plot_figure10_session_monkey` uses the 25 saved F9 fold predictions in `historical_development`. It checks the archived trial votes and exports the plotted means and SDs. `analysis.stratified` reproduces the parallel F9/F4 regression comparison. |

The [figure notebook](../notebooks/DYNAMO_paper_figures.ipynb) runs the panel workflow. Examples for specific analyses, with paths that correspond to roles in the manifest:

```sh
python -m ablations.evaluate --artifact-map private/artifacts.json --out outputs/ablation
python -m analysis.figure2_firing_rates --data-dir private/data --output outputs/figure_2
python -m analysis.plot_figure10_session_monkey --archive private/archives/historical_development.zip --output-dir outputs/figure_10
python -m analysis.recover_table1 --regression-archive private/archives/holdout_regression.zip --output-dir outputs/table_1
python -m analysis.recover_development --artifact-map private/artifacts.json --output-dir outputs/development
python -m analysis.posthoc --f4-zip private/archives/holdout_regression.zip --direction-zip private/archives/holdout_direction.zip --baseline-zip private/final_refit_and_test.zip --output-dir outputs/posthoc
```

For the submitted Table 3 post-hoc workflow, supply all three manifest roles. Pass `holdout_regression` to `--f4-zip`, `holdout_direction` to `--direction-zip`, and the checksum-verified inner `final_refit_and_test.zip` from `linear_baselines` to `--baseline-zip`. Within the same run, paired regression contrasts use the original regression predictions and direction comparisons use the final D025/PW100 predictions. The separate historical replay omits both `--direction-zip` and `--direction-npz` and uses the original refit's direction predictions. The paired summary CSV includes 16 unique metrics per baseline, including the eight active/passive group-specific contrasts.

Use `analysis.recover_development --table 4` to recover Table 4 with the historical Development and three comparator roles. Use `--table 5` for the Table 5 classifier results with the two movement-mode roles. The default `--table both` requires all six roles. Paired Table 5 routing has its [own recovery command](SUBMITTED_RESULTS.md#table-5-paired-routing).

For Figure 10, see the [font setup and preview option](../notebooks/README.md#figure-10-typography).

Table 1 regression intervals use 2,000 trial-entry bootstrap draws with seed 18043. Each mode is resampled separately and all 40 time points for a selected entry stay together. The archived post-hoc direction workflow uses 10,000 trial-entry draws with seed 20260804. The submitted direction interval endpoints remain the manuscript reference.

## Independent training

Use the [full-model workflow](full_model_workflow.md), [Development ablation guide](../ablations/README.md), and [comparison entry points](../experiments/README.md) with the original data, split definitions and applicable archived configurations. The fixed Holdout has an explicit evaluation command. Use a persistent run directory to resume interrupted work and keep the recorded versions, device settings and checksums. The historical Development validation split selects checkpoints and supplies the out-of-fold evaluation. Holdout is separate.
