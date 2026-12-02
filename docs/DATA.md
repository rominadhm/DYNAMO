# Data for DYNAMO

The original neural and behavioral recordings are available via [Dryad](https://doi.org/10.5061/dryad.nk98sf7q7). Cite Chowdhury RH, Glaser JI, and Miller LE (2020), *Area 2 of primary somatosensory cortex encodes kinematics of the whole arm*, [eLife 9:e48198](https://doi.org/10.7554/eLife.48198). The Dryad record supplies the upstream data and notes. Its [CC0 terms](https://datadryad.org/terms) apply to deposited data. DYNAMO's exact MATLAB exports are separate artifacts.

## Upstream analysis

The [s1-kinematics repository](https://github.com/raeedcho/s1-kinematics) documents how to obtain the code with its submodules (TrialData, circ-toolbox, neuron-table, and matlab-colors), put `lib/` on the MATLAB path, and point the analysis scripts at the unzipped Dryad data. The upstream authors report testing MATLAB R2019a and list their environment [in the README](https://github.com/raeedcho/s1-kinematics#environmental-requirements).

Download and unpack the Dryad recordings. Clone the upstream MATLAB source at the revision used to document preparation, then initialize the submodules for that revision.

```sh
git clone https://github.com/raeedcho/s1-kinematics.git
git -C s1-kinematics checkout efedb43b330c2fd51133bc291de2f4b343b589c2
git -C s1-kinematics submodule update --init --recursive
```

In MATLAB, change to the `s1-kinematics` directory and run `addpath(genpath(fullfile(pwd, 'lib')))`. Set the data path in [`actpas_analysis.m`](https://github.com/raeedcho/s1-kinematics/blob/efedb43b330c2fd51133bc291de2f4b343b589c2/actpas_analysis.m) to the unpacked recording directory. The script processes `reaching_experiments/*COactpas*.mat`. It smooths markers and computes derivatives, filters trials and units, detects movement onset separately by mode, and stores processed sessions in the MATLAB variable `trial_data_cell`. Use the author-authorized exports below for the checksum-locked DYNAMO protocol. This upstream script produces the in-memory study inputs for its own analysis. Identical serialization of the four DYNAMO files requires the author-provided copies.

## DYNAMO inputs

The runner expects four files in the directory supplied with `--data-dir`.

```text
data/
  trial_data_1.mat
  trial_data_2.mat
  trial_data_3.mat
  trial_data_4.mat
```

Request the four exact exports from the project maintainers. If you are authorized to evaluate Fixed Holdout, request the complete `split_catalog.csv` as well. Verify the files with preflight. Input hashes are in [`src/dynamo/protocol/matlab_sha256.json`](../src/dynamo/protocol/matlab_sha256.json). The exports preserve trial row order, original identifiers and mode labels. The loader expects `S1_spikes`, `trialID`, `ctrHoldBump`, `tgtDir` or `bumpDir`, `idx_movement_on`, `bin_size`, and the `pos`, `joint_ang`, `force`, and `vel` arrays. The decoder applies the archived validity filters, square-root transforms spike counts, and uses 60 post-onset bins at 10 ms per bin. A 21-bin window produces 40 prediction times. Input and target standardization use the current training partition. Session input dimensions are 29, 23, 65, and 56 units. See [the training workflow](full_model_workflow.md) for the exact Development manifest and Fixed Holdout protocol.

```sh
python -m dynamo.workflow preflight --data-dir data
```

Preflight verifies all four file checksums, the 25 historical Development folds, and saved targets. The [artifact role map](artifacts.example.json) lists paths for separately obtained model outputs and analyses.

