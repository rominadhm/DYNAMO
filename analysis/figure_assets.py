"""Import checksum-verified author-supplied panels and saved figure inputs."""
import hashlib
import io
import json
from pathlib import Path
import zipfile


MANUAL_PANELS = {'fig1.pdf': '0ab35881cc0277eeca4d143966fbcd45282442d9fd4b555577f1a783da433be4', 'fig2.pdf': 'acaa568cb337caab95e9215653628d40ba79f82e795a1811abf84cd138716283', 'representative_unit_manual_S3_U64_dir90.pdf': '82c893d637e2bbc18431e299b9aaf4af8b6a44731803cc43a6e72be34b832e9d', 'single_unit_behavior_output_association_journal_ABC_FINAL_FIXED.pdf': '71f03d9591bace222f77cb5998fa72af92cc94edc0418f8182e5a964d137ef72'}
FIRING_RATE_SHA256 = 'a1313d2a2e9db40e48b6a105e2b5b8bbfc0a62326ce34e944c834a5114f31dfe'

SUBMISSION_SOURCE_ZIP = "DYNAMO_REVISED/LaTeX_Source.zip"
SUBMISSION_FIGURES_BY_NUMBER = (
    "fig1.pdf",
    "s1_unit_firing_rates.pdf",
    "fig2.pdf",
    "representative_unit_manual_S3_U64_dir90.pdf",
    "single_unit_behavior_output_association_journal_ABC_FINAL_FIXED.pdf",
    "Figure_5_predict_vs_true_only_fixed_holdout.pdf",
    "dynamo_direction_confusion_active_passive_D025_PW100.pdf",
    "combined_regression_direction_4panel_final.pdf",
    "Figure_8_DYNAMO_F1_F9.pdf",
    "DYNAMO_v19_session_monkey_performance_F9_blue_tall.pdf",
)

def read_artifact_paths(path):
    """Read a local role-to-path map with paths relative to the map file."""
    path = Path(path).resolve()
    roles = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(roles, dict) or not all(isinstance(value, str) and value for value in roles.values()):
        raise ValueError("The artifact map must map role names to nonempty paths")
    return {role: (path.parent / value).resolve() for role, value in roles.items()}


def write_verified(raw, expected, path):
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"Archived asset checksum differs: {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)


def copy_manual_panels(archive, out):
    out = Path(out)
    with zipfile.ZipFile(archive) as z:
        for name, digest in MANUAL_PANELS.items():
            write_verified(z.read(f"figures/{name}"), digest, out / name)


def copy_firing_rates(pdf, out):
    write_verified(Path(pdf).read_bytes(), FIRING_RATE_SHA256, Path(out) / "s1_unit_firing_rates.pdf")


def archived_figure_inputs(regression_zip, direction_zip, pls_zip, out):
    """Materialize only the archived prediction and table members used in the figures."""
    out = Path(out)
    pick = ("fixed_holdout_predictions.npz", "trial_direction_predictions.csv",
            "test_summary.csv", "bootstrap_95ci.csv")
    def copy_test(z, label, destination):
        for name in pick:
            path = destination / "test" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(z.read(f"{label}/test/{name}"))

    regression_dir, direction_dir = out / "regression", out / "direction"
    with zipfile.ZipFile(regression_zip) as z:
        copy_test(z, "F4_RESULTS_TESTt", regression_dir)
    with zipfile.ZipFile(direction_zip) as outer:
        with zipfile.ZipFile(io.BytesIO(outer.read("dir_test/result2.zip"))) as z:
            copy_test(z, "result2", direction_dir)
    pls_dir = out / "pls"
    with zipfile.ZipFile(pls_zip) as outer:
        member, = (name for name in outer.namelist() if name.endswith("/final_refit_and_test.zip"))
        with zipfile.ZipFile(io.BytesIO(outer.read(member))) as z:
            for scope in ("mode_informed", "mode_specific"):
                for name in pick:
                    suffix = f"{scope}/{name}"
                    matches = [n for n in z.namelist() if n.endswith("/" + suffix)]
                    if matches:
                        member_name, = matches
                        path = pls_dir / suffix
                        path.parent.mkdir(parents=True, exist_ok=True)
                        path.write_bytes(z.read(member_name))
    return regression_dir, direction_dir, pls_dir


def _read_verified_figures(source, figures, members):
    validated = {}
    for name, digest in figures.items():
        candidates = members[name]
        if len(candidates) != 1:
            raise ValueError(f"Expected one submitted figure named {name}")
        raw = source.read(candidates[0])
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f"Submitted figure checksum differs: {name}")
        validated[name] = raw
    return validated


def verify_submitted_figures(archive, destination):
    """Verify and copy the exact ten figure PDFs from an author-held submission."""
    manifest = Path(__file__).resolve().parents[1] / "docs" / "result_manifest_v21.json"
    figures = json.loads(manifest.read_text(encoding="utf-8"))["submitted_figure_pdf_sha256"]
    with zipfile.ZipFile(archive) as source:
        entries = source.namelist()
        members = {
            name: [entry for entry in entries
                   if entry.endswith(f"/DYNAMO_LaTeX_Source/{name}")
                   or entry == f"figures/{name}"]
            for name in figures
        }
        if SUBMISSION_SOURCE_ZIP in entries:
            if entries.count(SUBMISSION_SOURCE_ZIP) != 1 or any(members.values()):
                raise ValueError("Ambiguous submitted figure archive layout")
            with zipfile.ZipFile(io.BytesIO(source.read(SUBMISSION_SOURCE_ZIP))) as inner:
                numbered_paths = {
                    name: f"fig{number}.pdf"
                    for number, name in enumerate(SUBMISSION_FIGURES_BY_NUMBER, start=1)
                }
                inner_entries = inner.namelist()
                members = {
                    name: [entry for entry in inner_entries if entry == numbered_paths[name]]
                    for name in figures
                }
                validated = _read_verified_figures(inner, figures, members)
        else:
            validated = _read_verified_figures(source, figures, members)
    for name, raw in validated.items():
        write_verified(raw, figures[name], Path(destination) / name)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=verify_submitted_figures.__doc__)
    parser.add_argument("--submitted-archive", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    verify_submitted_figures(args.submitted_archive, args.output_dir)
