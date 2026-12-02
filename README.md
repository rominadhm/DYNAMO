# DYNAMO

**Dynamic Neural Active–Passive Multi-Output Decoder**

DYNAMO reconstructs upper-limb behavior and predicts movement direction from spiking activity in area 2 of primary somatosensory cortex. Active and passive movement provide different sensory contexts. DYNAMO combines adapted neural activity with the recorded movement mode and uses that mode to route the regression prediction.

## Model

Session-specific adapters map four neural populations into a common feature space. Two temporal convolution blocks encode 21-bin neural windows. A unidirectional 128-unit trial LSTM integrates information across the 40 prediction times of each movement-aligned crop. A movement-mode embedding conditions mode-gated regression experts, which predict 17 outputs covering handle position, joint angles, interaction forces and moments, and handle velocity. The direction head uses detached local features and a shared session embedding to produce logits for 0°, 90°, 180°, and 270°. The full F9 model has 1,591,910 parameters and produces both outputs from one checkpoint.

```mermaid
flowchart LR
    A["10 ms spike counts"] --> B["Session-specific adapters"]
    B --> W["Mode-conditioned neural windows"]
    M["Recorded active/passive mode"] --> W
    W --> C["Temporal CNN"]
    C --> D["Trial LSTM"]
    D --> E["Mode-conditioned regression experts"]
    M --> E
    E --> F["17 behavioral outputs"]
    W -->|"Detached features"| G["Direction head"]
    S["Shared session embedding"] --> E
    S --> G
    G --> H["Four movement directions"]
```

## Performance

| Result source | Mode-balanced regression R² | Pooled regression R² | Trial-entry direction accuracy |
|---|---:|---:|---:|
| NeuroImage manuscript, reported results | 0.7962 | 0.8653 | 95.93% (259/270) |
| Unified F9 reference checkpoint, retrained | 0.8002 | 0.8688 | 97.41% (263/270) |

Both rows use the same fixed set of 270 movement-epoch entries. The reference row comes from one new full-Development refit using seed 8043, 38 epochs, and direction-head dropout 0.25. The manuscript row records the original reported figures. These measurements describe performance on the fixed movement-epoch partition. See [evaluation and provenance](docs/SUBMITTED_RESULTS.md).

## Install and start

Use Python 3.11 or later and a PyTorch build suitable for your CPU or GPU. Clone the repository and install from its root:

```sh
git clone https://github.com/rominadhm/DYNAMO.git
cd DYNAMO
python -m pip install .
dynamo-train --help
```

Download the [F9 reference checkpoint](https://github.com/rominadhm/DYNAMO/releases/download/v1.0.0/DYNAMO_F9_multitask.pt) from [release v1.0.0](https://github.com/rominadhm/DYNAMO/releases/tag/v1.0.0) into `private/`. Use the [MATLAB crop example](docs/reference_checkpoint.md#extract-a-crop-in-matlab) to create the inference input.

```python
from scipy.io import loadmat
from dynamo.inference import load_reference

decoder = load_reference("private/DYNAMO_F9_multitask.pt")
crop = loadmat("dynamo_inference_input.mat")
result = decoder.predict(crop["spike_counts"], session=int(crop["session_index"].item()),
                         mode=int(crop["movement_mode"].item()))
print(result["regression"].shape, result["direction_logits"].shape)
```

Session indices are zero-based. Mode 0 is active and mode 1 is passive. See the [checkpoint and inference guide](docs/reference_checkpoint.md) for the input contract and output units.

Prepare the four session exports from the original Dryad recordings using the [MATLAB data guide](docs/DATA.md), then run `dynamo-train preflight --data-dir dynamo_data`.

The [complete split catalog](https://github.com/rominadhm/DYNAMO/releases/download/v1.0.0/split_catalog.csv) is available in the same release for Fixed Holdout evaluation.

## Research workflows

| Task | Entry point |
|---|---|
| Acquire the original recordings and prepare MATLAB inputs | [Data preparation](docs/DATA.md) |
| Validate prepared inputs and train a fresh model | [Training and evaluation](docs/full_model_workflow.md) |
| Load the reference model, decode a crop, and calculate metrics | [Reference model](docs/reference_checkpoint.md) |
| Follow an interactive walkthrough | [Colab notebooks](notebooks/README.md) |
| Run classical and neural comparison models | [Baselines](experiments/README.md) |
| Configure architectural and component variants | [Ablations](ablations/README.md) |

The core package lives in `src/dynamo/`. The `experiments/`, `ablations/`, and `analysis/` directories contain research entry points for use from a source checkout. Run `python -m unittest discover -s tests -v` from the repository root.

## Citation and license

Cite DYNAMO using [CITATION.cff](CITATION.cff). Cite the source recordings as Chowdhury, Glaser, and Miller (2020), [eLife 9:e48198](https://doi.org/10.7554/eLife.48198). DYNAMO software is licensed under the [MIT License](LICENSE). Data and research artifacts have separate access and reuse terms.
