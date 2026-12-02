# Submitted results

The revised DYNAMO manuscript is under consideration at NeuroImage. This guide separates the reported result sources from new training runs. Cite the software using [CITATION.cff](../CITATION.cff). The [MIT License](../LICENSE) covers the original DYNAMO software. Distribution of saved outputs is subject to separate permissions.

## Result sources

| Submitted item | Verified configuration or recovery path |
|---|---|
| Tables 1–2 and Figures 6–7 | Original full-Development F4 for regression and D025/PW100 result2 for direction, on the identical 270 Fixed Holdout entries. Use the paired originals when recovering reported metrics. |
| Table 3 and Figure 8 | PLSR/logistic baselines with Development-selected hyperparameters. Use the original regression and direction-tuned prediction inputs for the corresponding paired tests. |
| Table 4 | Manuscript F9 and F4 predictions (archived as F4 and F5), feedforward MLP, two independently trained movement-mode specialists, and four session-specific specialists. Pool the five Development folds within each repeat before computing R². |
| Table 5 | Three binary movement-mode classifiers and four matched routing conditions for separately retrained F9 decoders. Decoder checkpoint selection for this experiment used inner Development partitions. Each fold uses the same frozen decoder in all four routing conditions. |
| Figure 9 | Five historical repeats. Display labels F1, F2, F3, F4, F5, F6, F7, F8, and F9 map to historical F1, F2, F3, F5, A1, A2, A3, A4, and F4, respectively. |
| Figure 10 | The 25 historical F9 Development prediction files. Panel A uses original-unit regression. Panel B scores four-class direction by the historical 40-bin majority vote with a summed-logit tie-break. |
| Figures 1–5 | Author-supplied architecture artwork, firing-rate recovery from the locked Development MATLAB data, and author-supplied single-unit panels. See the analysis guide for panel-specific inputs. |

The published-data source and expected inputs are in the [data guide](DATA.md). The [archived analysis workflow](reproducibility_v21.md) provides commands for Tables 1–4 and Figures 1–10. Treat the exact submitted PDF files as the authority for presentation. Older regenerated panels can differ in layout even when they use the same predictions.

For Holdout recovery, the original F4 regression refit in `F4_RESULTS_TESTt.zip` used direction dropout 0.40. The reported direction refit is `dir_test.zip` → `result2.zip`, with direction dropout 0.25, passive direction weight 1.00, and direction loss coefficient 0.02. Identify it by the [result manifest](result_manifest_v21.json) and the internal configuration. The adjacent `results.zip` used passive direction weight 1.50. Both submitted sources have the same locked 270 entry identities. These archive records establish which results were reported. The rationale and information available when the direction variant was selected require separate historical evidence.

## Table 5 paired routing

The four reconstruction rows were computed on Development, pooling all five validation folds within each repeat. Mode-specific scores use the recorded mode labels to select evaluations. The three classifier inputs are saved mean-feature logistic, temporal logistic, and temporal CNN predictions. The submitted temporal CNN mode accuracy is 96.66%, with mode-balanced reconstruction R² of 0.6693 compared with 0.7695 for oracle context. These checkpoints are separate from the historical F9 checkpoints used for Figure 9 and from the full-Development refits used for Fixed Holdout.

With the original `DYNAMO_F4_FINAL_RESULTS.zip` and `F1-F5.zip` available under `private/archives`, use:

```sh
python -m analysis.recover_routing --routing-archive private/archives/DYNAMO_F4_FINAL_RESULTS.zip --historical-archive private/archives/F1-F5.zip --output-dir outputs/routing
```

The recovery command checks the 25 fold records, prediction and replay checksums, original validation identities, target values, and mode labels before aggregating predictions. It reads saved arrays and uses no inference or training. The oracle and mean-feature rows can also be recovered from their earlier matched predictions. A complete four-condition replay requires the original four-condition archive.

The classifiers use 210 ms of onset-aligned data and assume known movement onset. The temporal CNN uses the outer validation fold for checkpoint selection and reporting. Temporal logistic regression uses fixed regularization and is fitted on training entries. Historical epoch partitioning may assign epochs from the same physical execution to different folds or partitions.

## Verify exact submitted figure assets

With an author-supplied `DYNAMO_REVISED.zip` in `private/`, use:

```sh
python -m analysis.figure_assets --submitted-archive private/DYNAMO_REVISED.zip --output-dir outputs/submitted_figures
```

This reads and verifies the ten figure PDFs using the submitted checksums in the [result manifest](result_manifest_v21.json). The submission can contain the original asset names in `DYNAMO_LaTeX_Source/` or the numbered PDFs `fig1.pdf` through `fig10.pdf` inside `DYNAMO_REVISED/LaTeX_Source.zip`. A figure-only ZIP with the original asset names under `figures/` is also supported. The [Figure 10 notebook notes](../notebooks/README.md) describe the font required for regeneration.

