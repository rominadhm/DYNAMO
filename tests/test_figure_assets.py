"""Verify exact figure recovery using small ZIP fixtures."""
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import warnings
import zipfile

from analysis import figure_assets


def zip_bytes(members):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, raw in members:
            archive.writestr(name, raw)
    return buffer.getvalue()


class SubmittedFigureTests(unittest.TestCase):
    def setUp(self):
        work = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.output = work / "figures"
        self.figures = {
            name: f"%PDF-1.4\nFigure {number}".encode()
            for number, name in enumerate(figure_assets.SUBMISSION_FIGURES_BY_NUMBER, start=1)
        }
        manifest_dir = work / "docs"
        manifest_dir.mkdir()
        (manifest_dir / "result_manifest_v21.json").write_text(json.dumps({
            "submitted_figure_pdf_sha256": {
                name: hashlib.sha256(raw).hexdigest() for name, raw in self.figures.items()
            },
        }), encoding="utf-8")
        self.enterContext(patch.object(figure_assets, "__file__", work / "analysis/figure_assets.py"))

    def numbered_members(self):
        return [(f"fig{number}.pdf", raw)
                for number, raw in enumerate(self.figures.values(), start=1)]

    def verify(self, members):
        figure_assets.verify_submitted_figures(io.BytesIO(zip_bytes(members)), self.output)

    def assert_recovered_figures(self):
        self.assertEqual({p.name: p.read_bytes() for p in self.output.iterdir()}, self.figures)

    def test_existing_flat_layouts(self):
        for prefix in ("figures/", "DYNAMO_REVISED/DYNAMO_LaTeX_Source/"):
            with self.subTest(prefix=prefix):
                self.verify([(prefix + name, raw) for name, raw in self.figures.items()])
                self.assert_recovered_figures()

    def test_numbered_pdfs_in_submission_source_zip(self):
        inner = zip_bytes(self.numbered_members() + [("clean.tex", b"unrelated file")])
        self.verify([("DYNAMO_REVISED/LaTeX_Source.zip", inner)])
        self.assert_recovered_figures()

    def test_rejects_numbered_figures_with_swapped_contents(self):
        members = self.numbered_members()
        members[1], members[2] = (members[1][0], members[2][1]), (members[2][0], members[1][1])
        with self.assertRaisesRegex(ValueError, "Submitted figure checksum differs"):
            self.verify([("DYNAMO_REVISED/LaTeX_Source.zip", zip_bytes(members))])
        self.assertFalse(self.output.exists())

    def test_rejects_duplicate_numbered_member(self):
        members = self.numbered_members()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            inner = zip_bytes(members + [members[1]])
        with self.assertRaisesRegex(ValueError, "Expected one submitted figure"):
            self.verify([("DYNAMO_REVISED/LaTeX_Source.zip", inner)])
        self.assertFalse(self.output.exists())

    def test_rejects_mixed_archive_layout(self):
        inner = zip_bytes(self.numbered_members())
        with self.assertRaisesRegex(ValueError, "Ambiguous submitted figure archive layout"):
            self.verify([("DYNAMO_REVISED/LaTeX_Source.zip", inner),
                         ("figures/fig1.pdf", self.figures["fig1.pdf"])])
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
