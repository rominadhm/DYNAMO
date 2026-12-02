# DYNAMO notebooks

Open either notebook in Google Colab using **File → Upload notebook**. Place an authorized source checkout and the requested inputs in your Drive, then edit the paths in the setup cells. The notebooks use the same installed package as the command line.

| Notebook | Workflow |
|---|---|
| [Reference inference](DYNAMO_reference_inference.ipynb) | Load the checksum-verified F9 checkpoint, decode a single crop, and calculate metrics from saved predictions |
| [Training from scratch](DYNAMO_training.ipynb) | Verify the locked inputs, train with the standard Development workflow, and evaluate a frozen refit |
| [Figure tools](DYNAMO_paper_figures.ipynb) | Source-checkout illustrations and optional analyses from authorized research artifacts |

The [data guide](../docs/DATA.md) lists the original dataset and the exact MATLAB inputs. The [training guide](../docs/full_model_workflow.md) explains the standard run, output files, and recovery after interruption.
