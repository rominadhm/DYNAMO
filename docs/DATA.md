# Data for DYNAMO

The original neural and behavioral recordings are available via [Dryad](https://doi.org/10.5061/dryad.nk98sf7q7). Cite Chowdhury RH, Glaser JI, and Miller LE (2020), *Area 2 of primary somatosensory cortex encodes kinematics of the whole arm*, [eLife 9:e48198](https://doi.org/10.7554/eLife.48198). The Dryad record supplies the upstream data and notes. Its [CC0 terms](https://datadryad.org/terms) apply to deposited data. DYNAMO's exact MATLAB exports are separate artifacts.

## Upstream analysis

The [s1-kinematics repository](https://github.com/raeedcho/s1-kinematics) documents how to obtain the code with its submodules (TrialData, circ-toolbox, neuron-table, and matlab-colors), put `lib/` on the MATLAB path, and point the analysis scripts at the unzipped Dryad data. The upstream authors report testing MATLAB R2019a and list their environment [in the README](https://github.com/raeedcho/s1-kinematics#environmental-requirements).

For the active/passive recordings, [`actpas_analysis.m`](https://github.com/raeedcho/s1-kinematics/blob/master/actpas_analysis.m) reads `reaching_experiments/*COactpas*.mat` into `trial_data`. In order, its preprocessing smooths marker data and computes derivatives, removes unsorted units, splits rewarded trials and filters invalid records, detects movement onset separately by mode, balances the two modes, and filters low-rate units. It keeps the processed sessions in an in-memory `trial_data_cell` for the upstream analyses. Its verified source does not write the four checksum-pinned DYNAMO exports. The export serialization step and exact byte-for-byte reconstruction from upstream were not verified. Do not substitute upstream MAT files or independently saved arrays for the study inputs.

## DYNAMO inputs

The runner expects four files in the directory supplied with `--data-dir`.

```text
data/
  trial_data_1.mat
  trial_data_2.mat
  trial_data_3.mat
  trial_data_4.mat
```

Obtain these exact exports through an authorized source and verify them with preflight. Published input hashes are in [`src/dynamo/protocol/matlab_sha256.json`](../src/dynamo/protocol/matlab_sha256.json). The exports preserve the trial row order, original identifiers and mode labels in the archived catalog. The loader expects `S1_spikes`, `trialID`, `ctrHoldBump`, `tgtDir` or `bumpDir`, `idx_movement_on`, `bin_size`, and the `pos`, `joint_ang`, `force`, and `vel` arrays. The decoder applies the archived validity filters, square-root transforms spike counts, and uses 60 post-onset bins at 10 ms per bin. A 21-bin window produces 40 prediction times. Input and target standardization use the current training partition. Session input dimensions are 29, 23, 65, and 56 units. See [the training workflow](full_model_workflow.md) for the exact Development manifest and explicit Fixed Holdout protocol.

```sh
python -m dynamo.workflow preflight --data-dir data
```

Preflight verifies all four file checksums, the 25 historical Development folds, and saved targets. The [artifact role map](artifacts.example.json) lists paths for separately obtained model outputs and analyses.

