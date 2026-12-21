"""Run from the repo root after installing the backends in the walkthrough."""

import json
import subprocess
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parents[1] / "examples" / "keras_portability"
sys.path.insert(0, str(HERE))

from audit_layer import differences


class Checks(unittest.TestCase):
    def compare(self, filename, expected):
        p = subprocess.run(
            [
                sys.executable,
                str(HERE / "audit_layer.py"),
                str(HERE / filename),
                "--backends",
                "jax",
                "torch",
                "tensorflow",
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(p.returncode, expected, p.stderr + p.stdout)
        report = json.loads(p.stdout)
        self.assertFalse(report["errors"])
        self.assertEqual(
            [r["backend"] for r in report["results"]], ["jax", "torch", "tensorflow"]
        )
        for r in report["results"]:
            self.assertEqual(r["output"]["values"], [[2, -0.25], [0.3125, 12]])
            self.assertEqual(r["output"]["dtype"], "float32")
        return report

    def test_derivative(self):
        report = self.compare("square.py", 0)
        self.assertEqual(report["differences"], [])
        for r in report["results"]:
            self.assertEqual(r["gradient"]["values"], [[-3, 0], [1.5, 7]])

    def test_equal_values_can_hide_broken_derivatives(self):
        report = self.compare("detached.py", 1)
        self.assertEqual(len(report["differences"]), 2)
        for msg in report["differences"]:
            self.assertIn("gradient[0]", msg)
            self.assertIn("torch", msg)
        self.assertEqual(
            report["results"][1]["gradient"]["values"], [[-4, -1], [0.5, 6]]
        )

    def test_shape_and_tolerance(self):
        item = {"shape": [1], "dtype": "float32", "values": [1.0]}
        x = {
            "backend": "jax",
            "initial_weights": [],
            "spec": item,
            "output": item,
            "gradient": item,
        }
        y = dict(x, backend="torch", output=dict(item, values=[1.000001]))
        self.assertEqual(list(differences([x, y], 0, 1e-5)), [])
        self.assertEqual(len(list(differences([x, y], 0, 0))), 1)
        y["spec"] = dict(item, shape=[2])
        self.assertIn("symbolic", next(differences([x, y], 0, 1e-5)))
        y["spec"] = item
        y["initial_weights"] = [[2.0]]
        self.assertIn("weights", next(differences([x, y], 0, 1e-5)))


if __name__ == "__main__":
    unittest.main()
