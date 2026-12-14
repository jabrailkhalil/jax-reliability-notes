"""Regression tests for the standalone whole-plot review."""

import base64
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import plots
from test_review import HtmlParts


SAMPLES = Path(__file__).parent / "plots"
FILES = [SAMPLES / name for name in ("loss.png", "validation.svg", "changes.pdf")]


class PlotTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.notes = self.root / "notes.json"
        self.html = self.root / "plots.html"
        self.contents = {
            f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in FILES
        }
        self.payload = {
            "format": "dvc-plots/1",
            "revision": "r1",
            "plots": self.contents,
            "notes": [{"id": "changes.pdf", "note": "Check both panels \u2713"}],
        }

    def check(self, payload):
        self.notes.write_text(json.dumps(payload), encoding="utf-8")
        return plots.check_notes(FILES, "r1", self.notes)

    def test_build_and_verify_whole_plots(self):
        paths = list(map(str, FILES))
        with redirect_stdout(io.StringIO()):
            plots.main(
                ["build", *paths, "--revision", "r1", "--output", str(self.html)]
            )
            self.assertEqual(self.check(self.payload), 1)
            plots.main(
                ["verify", *paths[::-1], "--revision", "r1", "--notes", str(self.notes)]
            )
        parts = HtmlParts()
        html = self.html.read_text(encoding="utf-8")
        parts.feed(html)
        data = json.loads(parts.scripts["source"])
        self.assertEqual(data["source"]["plots"], self.contents)
        self.assertEqual(list(data["source"]["plots"]), list(self.contents))
        self.assertEqual([len(pages) for pages in data["pages"]], [1, 1, 2])
        for pages in data["pages"]:
            for page in pages:
                self.assertTrue(
                    base64.b64decode(page, validate=True).startswith(
                        b"\x89PNG\r\n\x1a\n"
                    )
                )
        self.assertNotEqual(*data["pages"][2])
        self.assertNotIn(str(SAMPLES), html)
        self.assertNotIn("innerHTML", html)
        self.assertIn("default-src 'none'", parts.policy)
        self.assertIn("img-src data:", parts.policy)
        digest = base64.b64encode(
            hashlib.sha256(parts.scripts["app"].encode()).digest()
        ).decode()
        self.assertIn(f"script-src 'sha256-{digest}'", parts.policy)
        with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
            plots.main(
                ["build", *paths, "--revision", "r1", "--output", str(self.html)]
            )
        self.assertEqual(self.html.read_text(encoding="utf-8"), html)

    def test_wrong_revision_filename_file_set_or_bytes(self):
        self.check(self.payload)
        for files, rev in [(FILES, "r2"), (FILES[1:], "r1")]:
            with self.subTest(rev=rev), self.assertRaises(ValueError):
                plots.check_notes(files, rev, self.notes)
        for i, original in enumerate(FILES):
            for name in (original.name, "new" + original.suffix):
                replacement = self.root / name
                replacement.write_bytes(
                    original.read_bytes() + (b" " if name == original.name else b"")
                )
                edited = FILES.copy()
                edited[i] = replacement
                with (
                    self.subTest(name=name),
                    self.assertRaisesRegex(ValueError, "plots"),
                ):
                    plots.check_notes(edited, "r1", self.notes)

    def test_notes_target_files_once_and_never_pages_or_rows(self):
        note = self.payload["notes"][0]
        all_plots = [dict(note, id=name) for name in self.contents]
        self.assertEqual(self.check(dict(self.payload, notes=all_plots)), 3)
        for invalid in [
            [],
            [note, note],
            [dict(note, page=1)],
            [dict(note, id="epoch-01")],
            [dict(note, id="changes.pdf#2")],
            [dict(note, note=" ")],
            [dict(note, note="x" * 2001)],
        ]:
            with self.subTest(notes=invalid), self.assertRaises(ValueError):
                self.check(dict(self.payload, notes=invalid))
        with self.assertRaises(ValueError):
            self.check(dict(self.payload, format="dvc-review/1"))

    def test_no_external_images_or_embedded_source_markup(self):
        svg = self.root / "a plot.svg"
        svg.write_text(
            '<svg xmlns="http://www.w3.org/2000/svg" width="100" height="70"><image href="file:///not-a-plot.png"/></svg>'
        )
        with self.assertRaisesRegex(ValueError, "self-contained"):
            plots.build([svg], "r1")
        svg.write_text(
            '<svg xmlns="http://www.w3.org/2000/svg" width="100" height="70"><title>secret-metadata</title><rect width="12" height="10"/></svg>'
        )
        data = plots.build([svg], "r1")
        self.assertNotIn("secret-metadata", json.dumps(data))
        self.assertEqual(list(data["source"]["plots"]), ["a plot.svg"])

    def test_reject_ambiguous_names_empty_oversize_or_bad_inputs(self):
        other = self.root / "LOSS.png"
        other.write_bytes(FILES[0].read_bytes())
        for paths in ([], [FILES[0], other], [FILES[0]] * 9, [Path(__file__)]):
            with self.subTest(paths=paths), self.assertRaises(ValueError):
                plots.build(paths, "r1")
        for f in FILES:
            broken = self.root / f.name
            broken.write_bytes(b"not a valid plot")
            with self.subTest(name=f.name), self.assertRaises(ValueError):
                plots.build([broken], "r1")
        with self.assertRaises(ValueError):
            plots.build(FILES, "../oops")
        with self.assertRaises(ValueError), patch.object(plots, "FILE_LIMIT", 20):
            plots.build(FILES, "r1")
        with self.assertRaises(ValueError), patch.object(plots, "PREVIEW_LIMIT", 20):
            plots.build(FILES, "r1")
        with self.assertRaises(ValueError), patch.object(plots, "PAGE_LIMIT", 1):
            plots.build([FILES[2]], "r1")


if __name__ == "__main__":
    unittest.main()
