# Reproducible workflows

Use the [data guide](DATA.md) to download the original recordings and prepare your MATLAB files. The [training guide](full_model_workflow.md) describes the fixed Development protocol and separate Fixed Holdout evaluation. The [reference checkpoint guide](reference_checkpoint.md) covers verification, inference and metric calculation.

Optional historical analyses include per-output metrics, direction confusion, paired baseline comparisons and session-level summaries. Run each module from the source checkout after installing `.[figures]`. Use `--help` for its expected inputs. The [artifact role map](artifacts.example.json) describes the historical inputs. These analyses require independently authorized access to their archived model outputs and comparison artifacts.

```sh
python -m analysis.recover_table1 --help
python -m analysis.posthoc --help
python -m analysis.recover_development --help
python -m analysis.plot_figure10_session_monkey --help
```

The [baseline guide](../experiments/README.md) and [ablation guide](../ablations/README.md) describe their entry points and requirements. Keep original inputs and new run outputs in separate local directories.
