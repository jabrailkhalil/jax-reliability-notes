"""Pin the exact failure and check that other discrepancies are still detected."""

import json
import unittest
from pathlib import Path

from check import compare


class TestReports(unittest.TestCase):
    def test_only_the_two_symbolic_widths_are_wrong(self):
        for backend in ("jax", "tensorflow"):
            with self.subTest(backend=backend):
                report = json.loads(Path(f"{backend}.json").read_text(encoding="utf-8"))
                self.assertEqual(report["backend"], backend)
                self.assertEqual(compare(report, "FirstTwo"), [])
                self.assertEqual(
                    compare(report, "WrongWidth"),
                    [
                        "spec shape [None, 3], expected [None, 2]",
                        "symbolic shape [None, 3], expected [None, 2]",
                    ],
                )

    def test_corrupted_reports(self):
        for field, key, value in (
            ("model", "dtype", "float64"),
            ("spec", "dtype", "float16"),
            ("eager", "shape", [2, 3]),
            ("values", 0, [1]),
            ("input_gradient", 0, [2, 4, 1]),
            ("model_values", 0, [1, float("nan")]),
        ):
            with self.subTest(field=field):
                report = json.loads(Path("jax.json").read_text(encoding="utf-8"))
                report["cases"]["FirstTwo"][field][key] = value
                issues = compare(report, "FirstTwo")
                self.assertEqual(len(issues), 1)
                self.assertTrue(issues[0].startswith(field))


if __name__ == "__main__":
    unittest.main()
