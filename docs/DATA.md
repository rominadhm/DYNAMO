# Data for DYNAMO

Download the original recordings from [Dryad](https://doi.org/10.5061/dryad.nk98sf7q7) and prepare your own session files using the upstream MATLAB code. The author’s prepared session files are unavailable for redistribution. Cite Chowdhury RH, Glaser JI, and Miller LE (2020), *Area 2 of primary somatosensory cortex encodes kinematics of the whole arm*, [eLife 9:e48198](https://doi.org/10.7554/eLife.48198).

## Upstream analysis

The [s1-kinematics repository](https://github.com/raeedcho/s1-kinematics) documents how to obtain the code with its submodules (TrialData, circ-toolbox, neuron-table, and matlab-colors), put `lib/` on the MATLAB path, and point the analysis scripts at the unzipped Dryad data. The upstream authors report testing MATLAB R2019a and list their environment [in the README](https://github.com/raeedcho/s1-kinematics#environmental-requirements).

Download and unpack the Dryad recordings. Clone the upstream MATLAB source at the revision used to document preparation, then initialize the submodules for that revision.

```sh
git clone https://github.com/raeedcho/s1-kinematics.git
git -C s1-kinematics checkout efedb43b330c2fd51133bc291de2f4b343b589c2
git -C s1-kinematics submodule update --init --recursive
```

In MATLAB, change to the `s1-kinematics` directory and run `addpath(genpath(fullfile(pwd, 'lib')))`. Open [`actpas_analysis.m`](https://github.com/raeedcho/s1-kinematics/blob/efedb43b330c2fd51133bc291de2f4b343b589c2/actpas_analysis.m). Set `dataroot` in the active platform branch to the unpacked directory that contains `reaching_experiments/`. In the MATLAB Editor, select from **Set up meta info** through the closing `end` of **Loop through trial data files to clean them up**, immediately before **Plot trial info (hand speed and example rasters)**, then use **Evaluate Selection**. The preprocessing reads `reaching_experiments/*COactpas*.mat` and creates `trial_data_cell`, with one trial struct array per session. Keep the script's preprocessing parameters, file order, trial order, and unit order.

## Export the four session files

Run this in the same MATLAB workspace after preprocessing. Set `output_dir` to the intended DYNAMO data directory.

```matlab
output_dir = fullfile(pwd, 'dynamo_data');
if ~isfolder(output_dir)
    mkdir(output_dir);
end

assert(iscell(trial_data_cell) && numel(trial_data_cell) == 4, ...
    'Expected four preprocessed sessions.');
expected_units = [29, 23, 65, 56];
for session = 1:4
    trial_data = trial_data_cell{session};
    assert(isstruct(trial_data) && isrow(trial_data) && ~isempty(trial_data), ...
        'Expected a nonempty row vector of trial structs.');
    assert(size(trial_data(1).S1_spikes, 2) == expected_units(session), ...
        'Unexpected neural width for this session.');
    filename = fullfile(output_dir, sprintf('trial_data_%d.mat', session));
    save(filename, 'trial_data', '-v7');
end
```

Each file contains one top-level variable named `trial_data`, a MATLAB struct array. Assign the cell contents with braces, `trial_data_cell{session}`, to save the struct array directly. Use `-v7` on a little-endian MATLAB host. This produces the compressed Level 5 MAT format with the `MATLAB 5.0 MAT-file` header that the DYNAMO loader expects. MATLAB `-v7.3` writes HDF5, which this reader does not support.

The file suffix is the one-based index in the upstream `trial_data_cell`. The table shows the corresponding session order in the reference inputs.

| File | Recording | S1 units | Python session ID |
|---|---|---:|---:|
| `trial_data_1.mat` | C, 2017-09-12 | 29 | 0 |
| `trial_data_2.mat` | C, 2017-09-13 | 23 | 1 |
| `trial_data_3.mat` | H, 2017-12-04 | 65 | 2 |
| `trial_data_4.mat` | H, 2017-12-07 | 56 | 3 |

Preserve the struct fields and their values, including `monkey`, `date_time`, `S1_unit_guide`, `S1_spikes`, `trialID`, `ctrHoldBump`, `tgtDir` or `bumpDir`, `idx_movement_on`, `bin_size`, `pos`, `joint_ang`, `force`, and `vel`. DYNAMO handles the 60-bin movement-aligned crop, 21-bin windows and training-partition scalers after loading.

## Validate your exports

Point preflight at the directory containing the four session files.

```sh
dynamo-train preflight --data-dir dynamo_data
```

Preflight checks the recording order and neural widths, a consistent unit guide within each recording, and the trial IDs, movement modes and direction labels at the frozen Development row positions. It checks the movement-onset crop, 10 ms temporal resolution and the shape and finiteness of the model inputs and behavioral targets. Pass the same files to the [training workflow](full_model_workflow.md). For Fixed Holdout, download the [complete `split_catalog.csv`](https://github.com/rominadhm/DYNAMO/releases/download/v1.0.0/split_catalog.csv) from release v1.0.0.

The standard workflow accepts independently saved files that pass these checks. Exact archival comparison is an optional `--archival` mode for parties who already have lawful access to the exact historical inputs. The compatibility checks do not establish numerical equivalence with the archived study data.

