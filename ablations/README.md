# Development ablations

| Display label | Experiment identifier | Description |
|---|---|---|
| F1 | F1 | One CNN block |
| F2 | F2 | Two CNN blocks |
| F3 | F3 | Temporal CNN and LSTM-64 |
| F4 | F5 | Mode-conditioning package removed |
| F5 | A1 | Mode embedding removed |
| F6 | A2 | Mode-gated experts removed |
| F7 | A3 | Shared session adapter |
| F8 | A4 | Direction branch removed |
| F9 | F4 | Historical full DYNAMO, LSTM-128 |

The display mapping is defined in [mapping.py](mapping.py). The full-model command independently uses the direction-dropout 0.25 protocol in [src/dynamo](../src/dynamo/). Historical F-series predictions use their archived settings.

## Optional comparison of saved Development results

Supply the historical Development archive and the four component artifacts using the [role map](../docs/artifacts.example.json).

```sh
python -m ablations.evaluate --artifact-map private/artifacts.json --out outputs/ablation_comparison
```

The comparison checks 125 historical and 100 component fits against their split identities, settings, and saved prediction hashes. It pools out-of-fold predictions across the five validation folds within each repeat, then reports repeat scores and fit provenance.

## Train Development variants

Start with your [locally prepared MATLAB files](../docs/DATA.md). Some historical commands verify archived inputs or use saved reference metrics. Their required inputs are listed below.

The [F-series configuration reference](historical_f_series/configurations.json) lists the block specifications, recurrent widths, mode conditioning and loss settings. The trainer checks these settings and the locked folds before fitting. Use scikit-learn 1.6.1 when regenerating F-series fold memberships. For component ablations, the [runner](component_a_series/run_component_ablation.py) constructs A1–A4 from its [recorded full-model configuration](component_a_series/archived_F4_config.json). Use `--mode smoke` for the first Development fold across A1–A4, or `--mode full` for all locked folds. Treat new architecture definitions as separate experiments with their own run directory and provenance.

```sh
python -m ablations.historical_f_series.train --data data --out outputs/historical_f_series
python -m ablations.component_a_series.run_component_ablation --data data --output outputs/component_ablation --mode full --confirm "TRAIN 100 NEW DYNAMO ABLATIONS" --reference-metrics private/archived_reference_metrics.csv
```

The first command verifies the historical folds and variant configurations before fitting. The second uses one shared A1–A4 implementation on CUDA. The aggregation input `archived_reference_metrics.csv` is the verified reference table from the component-ablation bundle. Completed component fits are checksum-verified and skipped. A separate [direction-tuned F-series command](historical_f_series/train_direction_tuned.py) accepts the same arguments and requires its own output directory.

