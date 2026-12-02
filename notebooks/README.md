# DYNAMO notebooks

Open either notebook in Google Colab using **File → Upload notebook**. Put the extracted [v1.0.0 source](https://github.com/rominadhm/DYNAMO/archive/refs/tags/v1.0.0.zip) in your Drive at `MyDrive/DYNAMO/source`, or edit the source path in the setup cell. Save the [F9 checkpoint](https://github.com/rominadhm/DYNAMO/releases/download/v1.0.0/DYNAMO_F9_multitask.pt) for inference and the [complete split catalog](https://github.com/rominadhm/DYNAMO/releases/download/v1.0.0/split_catalog.csv) for Fixed Holdout under `MyDrive/DYNAMO/artifacts`. The notebooks use the same installed package as the command line.

| Notebook | Workflow |
|---|---|
| [Reference inference](DYNAMO_reference_inference.ipynb) | Load the checksum-verified F9 checkpoint, decode a single crop, and calculate metrics from saved predictions |
| [Training from scratch](DYNAMO_training.ipynb) | Verify the locked inputs, train with the standard Development workflow, and evaluate a frozen refit |
| [Figure tools](DYNAMO_paper_figures.ipynb) | Source-checkout illustrations and optional analyses from authorized research artifacts |

The [data guide](../docs/DATA.md) explains how to prepare your own MATLAB exports from Dryad. The [training guide](../docs/full_model_workflow.md) explains input validation, output files, and recovery after interruption. The [reference guide](../docs/reference_checkpoint.md) shows how to export the small MATLAB input used by the inference notebook.
