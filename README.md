# DYNAMO

[![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)
[![CPU tests](https://github.com/rominadhm/DYNAMO/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/rominadhm/DYNAMO/actions/workflows/tests.yml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue)](https://www.python.org/)
[![PyTorch 2.5+](https://img.shields.io/badge/PyTorch-2.5%2B-orange)](https://pytorch.org/)

**Dynamic Neural Active–Passive Multi-Output Decoder**

*Mode-Conditioned Temporal Decoding of Multidimensional Limb State and Movement Direction from Primary Somatosensory Cortex*

DYNAMO is a session-adaptive, movement-aware temporal framework for decoding multidimensional upper-limb state and movement direction from spiking activity in area 2 of the primary somatosensory cortex (S1).

## Overview

- **Multidimensional reconstruction:** 17 continuous outputs covering handle position, joint angles, interaction forces and moments, and handle velocity.
- **Movement direction:** four-class classification from detached features, with a recording-session embedding shared by both objectives.
- **Session adaptation:** session-specific neural adapters accommodate heterogeneous recorded neural populations.
- **Movement context:** active/passive embeddings and deterministic mode-gated regression experts.
- **Temporal modeling:** two 1D convolutional blocks and a unidirectional 128-unit trial LSTM.

The canonical model uses direction-head dropout of 0.25.

## Reported performance

The submitted study reports the following fixed Holdout results across 270 trial entries:

| Metric | Result |
|---|---:|
| Mode-balanced regression R² | 0.7962 |
| Pooled regression R² | 0.8653 |
| Trial-level direction accuracy | 95.93% |

The reported regression and direction scores come from separate archived full-Development refits evaluated on the same Holdout entries. The manuscript is under consideration at NeuroImage. See the [submitted results guide](docs/SUBMITTED_RESULTS.md) for the evaluation workflows.

## Installation

Use Python 3.11 or later. From the repository root:

```sh
python -m pip install -e '.[figures]'
python -m unittest discover -s tests -v
```

## Data Preprocessing Requirements

The original neural and behavioral recordings are available through the [Dryad dataset](https://doi.org/10.5061/dryad.nk98sf7q7).

Before preparing the input data, clone the original S1 kinematics repository, including its submodules.

```bash
git clone --recurse-submodules https://github.com/raeedcho/s1-kinematics.git
```

Add the `lib/` directory and all its subdirectories to the MATLAB path.

```matlab
addpath(genpath('s1-kinematics/lib'));
```

Follow the original preprocessing workflow in [`actpas_analysis.m`](https://github.com/raeedcho/s1-kinematics/blob/master/actpas_analysis.m).

DYNAMO uses four prepared MATLAB session exports. See [`docs/DATA.md`](docs/DATA.md) for the expected input format and validation requirements.

## Training and evaluation

Verify the inputs before training.

```sh
dynamo-train preflight --data-dir data
dynamo-train --help
```

Run Development cross-validation and the full-Development refit using the same output directory.

```sh
dynamo-train cv --data-dir data --run-dir outputs/dynamo --device cuda
dynamo-train refit --data-dir data --run-dir outputs/dynamo --device cuda
```

[Fixed Holdout evaluation](docs/full_model_workflow.md#experimental-workflow) is a separate command that requires the original split catalog. The [reproducibility guide](docs/reproducibility_v21.md) lists the external inputs for comparisons and figures.

## Repository structure

| Directory | Purpose |
|---|---|
| `src/dynamo/` | Canonical model, preprocessing, training and evaluation |
| `ablations/` | Architectural and component ablations |
| `experiments/` | Classical and neural baselines, specialist models and movement-mode inference |
| `analysis/` | Metrics, statistical comparisons and figure workflows |
| `notebooks/` | Paper figure notebook |
| `docs/` | Data, model and experimental workflows |
| `tests/` | CPU tests |

Explore the [ablation guide](ablations/README.md), [comparator experiments](experiments/README.md) and [figure notebook instructions](notebooks/README.md) for experiment-specific commands.

## Citation

Cite the software using [CITATION.cff](CITATION.cff). The original recordings are described by Chowdhury, Glaser, and Miller (2020), [eLife 9:e48198](https://doi.org/10.7554/eLife.48198), with data deposited in [Dryad](https://doi.org/10.5061/dryad.nk98sf7q7).

## License

The original DYNAMO software is licensed under the [MIT License](LICENSE). Third-party materials retain their own terms. Datasets, manuscript figures, and other research artifacts are subject to separate permissions.
