# DYNAMO figures

Install `.[figures]` from the repository root. Create a local `private/artifacts.json` using [the example](../docs/artifacts.example.json), with paths relative to that JSON file or absolute paths on your system. Original input identities and checksums are listed in the [artifact manifest](../docs/result_manifest_v21.json). Set `DYNAMO_ARTIFACT_MAP` to use a different map and `DYNAMO_FIGURE_OUTPUT` to choose an output location.

Open `DYNAMO_paper_figures.ipynb` from the repository root or `notebooks/`. Run its setup cell before the figure cells. Full execution requires four original MATLAB files in the `matlab_sessions` directory plus the nine archive roles shown in the example. Figures 1 and 3–5 are loaded from the figure-only ZIP supplied as `figure_assets`. Its members must be `figures/fig1.pdf`, `figures/fig2.pdf`, `figures/representative_unit_manual_S3_U64_dir90.pdf`, and `figures/single_unit_behavior_output_association_journal_ABC_FINAL_FIXED.pdf`. To verify and export the assets directly from the submitted package, use the [asset verification command](../docs/SUBMITTED_RESULTS.md#verify-exact-submitted-figure-assets). Figure 2 is rebuilt from Development spike counts. Figures 6–10 are generated from saved predictions. The [analysis guide](../docs/reproducibility_v21.md) describes the source inputs for each panel.

Figure 6 and Figure 9 have legacy filenames in the archived scripts and outputs. Output directories follow the submitted figure numbering.

### Figure 10 typography

The publication render uses Times New Roman (regular and bold). Install licensed copies of those fonts through your operating system or make them available to the user running the container. Restart Python or the Jupyter kernel after installation. If Matplotlib still sees the old font list, start a new process or kernel with `MPLCONFIGDIR` set to a fresh writable directory. Verify discovery from the same Python environment that will render the figure:

```sh
python -c "from matplotlib.font_manager import FontProperties, findfont; print(*(findfont(FontProperties(family='Times New Roman', weight=w), fallback_to_default=False) for w in ('normal', 'bold')), sep='\n')"
```

The notebook uses the publication font and raises an error if Matplotlib cannot find it. For a local preview, run the standalone command with the explicit DejaVu Serif option:

```sh
python -m analysis.plot_figure10_session_monkey --archive private/archives/historical_development.zip --output-dir outputs/figure_10 --preview-font
```

Preview PDF and PNG filenames end in `_preview_dejavu_serif`, leaving the publication files untouched. The numerical CSV has the same content and filename in both modes.
