"""Run with python -m unittest -v from this directory."""

import base64
import csv
from contextlib import redirect_stderr, redirect_stdout
import hashlib
from html.parser import HTMLParser
import io
import json
from pathlib import Path
import tempfile
import unittest

import review


class HtmlParts(HTMLParser):
    def __init__(self):
        super().__init__()
        self.scripts = {}
        self.current = None
        self.policy = ""

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        if tag == "script":
            self.current = values["id"]
            self.scripts[self.current] = ""
        if tag == "meta" and values.get("http-equiv") == "Content-Security-Policy":
            self.policy = values["content"]

    def handle_data(self, data):
        if self.current is not None:
            self.scripts[self.current] += data

    def handle_endtag(self, tag):
        if tag == "script":
            self.current = None


class ReviewTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.csv = Path(directory.name) / "private-name.csv"
        self.notes = Path(directory.name) / "response.json"
        self.csv.write_bytes(b"id,Score,Loss\n001,0.70,0.1\nABC,0.93,0.2\n")
        self.report = review.load_source(self.csv, "rev-04", "Score")
        self.payload = {
            **self.report["source"],
            "notes": [{"id": "001", "note": "Check the labels\non this run."}],
        }

    def check(self, payload):
        self.notes.write_text(json.dumps(payload), encoding="utf-8")
        return review.verify(self.report, self.notes)

    def test_build_then_verify_does_not_change_inputs(self):
        original = self.csv.read_bytes()
        html = self.csv.with_name("report.html")
        args = [str(self.csv), "--revision", "rev-04", "--metric", "Score"]
        with redirect_stdout(io.StringIO()):
            review.main(["build", *args, "--output", str(html)])
            parts = HtmlParts()
            parts.feed(html.read_text(encoding="utf-8"))
            source = json.loads(parts.scripts["source"])["source"]
            self.assertEqual(source["csv_sha256"], hashlib.sha256(original).hexdigest())
            self.assertEqual(source["format"], "dvc-review/1")
            expected = json.dumps({**source, "notes": self.payload["notes"]}).encode()
            self.notes.write_bytes(expected)
            review.main(["verify", *args, "--notes", str(self.notes)])
        self.assertEqual(self.csv.read_bytes(), original)
        self.assertEqual(self.notes.read_bytes(), expected)
        with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
            review.main(["build", *args, "--output", str(html)])

    def test_embedded_data_and_script_hash(self):
        marker = "</script><em>visible text</em>"
        self.csv.write_bytes(
            f'\ufeffid,{marker},Text\r\none,0.050,"{marker}, café 🌳"\r\n'.encode()
        )
        report = review.load_source(self.csv, "v1", marker)
        page = review.render(report)
        self.assertNotIn(marker, page)
        self.assertNotIn(self.csv.name, page)
        self.assertNotIn("innerHTML", page)
        parts = HtmlParts()
        parts.feed(page)
        self.assertEqual(set(parts.scripts), {"source", "app"})
        self.assertEqual(json.loads(parts.scripts["source"]), report)
        self.assertEqual(report["rows"], [["one", "0.050", marker + ", café 🌳"]])
        digest = base64.b64encode(
            hashlib.sha256(parts.scripts["app"].encode()).digest()
        ).decode()
        self.assertIn(f"script-src 'sha256-{digest}'", parts.policy)
        self.assertIn("default-src 'none'", parts.policy)

    def test_bad_csv(self):
        invalid = [
            "",
            "id,Score\n",
            "other,Score\na,3",
            "id,Score,score\na,2,3",
            "id, Score\na,3",
            "id,Score,\na,3,x",
            "id,Score\na,3,x",
            "id,Score\na",
            "id,Score\na,1\n\n",
            "id,Score\na,1\na,2",
            "id,Score\n,1",
            "id,Score\n a,1",
            'id,Score\n"a,3',
            "id,Score,Text\na,3,ok\x00",
            "id,Score,Text\na,3," + "x" * 129,
            "id,Score\n" + "a" * 33 + ",1",
            "id,Score,a,b,c,d,e\na,1,2,3,4,5,6",
        ]
        for text in invalid:
            with self.subTest(text=text), self.assertRaises((ValueError, csv.Error)):
                self.csv.write_bytes(text.encode())
                review.load_source(self.csv, "rev1", "Score")

    def test_invalid_metric_values(self):
        for value in (
            "",
            "NaN",
            "inf",
            "1e9",
            "1.",
            "12x",
            "0.0000001",
            "10000000",
            " 4",
        ):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.csv.write_bytes(f"id,Score\na,{value}".encode())
                review.load_source(self.csv, "v1", "Score")

    def test_bad_bytes(self):
        for raw in (b"id,Score\n\xff,1", b"x" * (64 * 1024 + 1)):
            with self.subTest(size=len(raw)), self.assertRaises(ValueError):
                self.csv.write_bytes(raw)
                review.load_source(self.csv, "v1", "Score")

    def test_single_row_and_row_limit(self):
        for count in (1, 32, 33):
            with self.subTest(count=count):
                body = "".join(f"a{i},-9999999.123456\n" for i in range(count))
                self.csv.write_bytes(("id,Score\n" + body).encode())
                if count > 32:
                    with self.assertRaisesRegex(ValueError, "32"):
                        review.load_source(self.csv, "v1", "Score")
                else:
                    self.assertEqual(
                        len(review.load_source(self.csv, "v1", "Score")["rows"]), count
                    )

    def test_bad_source_parameters(self):
        for rev, col in [
            ("a/b", "Score"),
            ("", "Score"),
            ("rev", "id"),
            ("rev", "Missing"),
        ]:
            with self.subTest(rev=rev, col=col), self.assertRaises(ValueError):
                review.load_source(self.csv, rev, col)

    def test_notes_are_bound_to_source_bytes_revision_and_metric(self):
        self.assertEqual(self.check(self.payload), 1)
        for rev, metric in [("rev-05", "Score"), ("rev-04", "Loss")]:
            with self.subTest(rev=rev, metric=metric), self.assertRaises(ValueError):
                review.verify(review.load_source(self.csv, rev, metric), self.notes)
        self.csv.write_bytes(self.csv.read_bytes().replace(b"\n", b"\r\n"))
        with self.assertRaisesRegex(ValueError, "csv_sha256"):
            review.verify(review.load_source(self.csv, "rev-04", "Score"), self.notes)

    def test_rejects_bad_schema(self):
        for value in [
            False,
            {},
            [],
            None,
            {**self.payload, "format": "unknown"},
            {**self.payload, "extra": 1},
            {**self.payload, "revision": 4},
        ]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.check(value)

    def test_invalid_rows_and_notes(self):
        one = self.payload["notes"][0]
        bad = [
            None,
            [],
            {},
            ["note"],
            [one, one],
            [{"id": "ABC"}],
            [{**one, "other": 1}],
        ]
        bad += [[{**one, "id": v}] for v in (1, "1", "ABC ", [], "unknown")]
        bad += [
            [{**one, "note": v}]
            for v in (2, True, None, [], {}, "", "  ", "\ud800", "\0", "🙂" * 2001)
        ]
        for notes in bad:
            with self.subTest(notes=notes), self.assertRaises(ValueError):
                self.check({**self.payload, "notes": notes})

    def test_notes_can_be_sparse_reordered_and_unicode(self):
        two = [
            {"id": "ABC", "note": "🎯" * 2000},
            {"id": "001", "note": "Проверить\nещё"},
        ]
        for notes in (two[:1], two, two[::-1]):
            self.assertEqual(self.check({**self.payload, "notes": notes}), len(notes))

    def test_duplicate_keys_size_limit_and_broken_json(self):
        original = json.dumps(self.payload)
        for data in (
            original.replace('"id":', '"id":"ABC","id":'),
            '{"notes":[],' + original[1:],
            original[:-1],
            " " * (1024 * 1024) + original,
        ):
            with self.subTest(length=len(data)), self.assertRaises(ValueError):
                self.notes.write_bytes(data.encode())
                review.verify(self.report, self.notes)


if __name__ == "__main__":
    unittest.main()
