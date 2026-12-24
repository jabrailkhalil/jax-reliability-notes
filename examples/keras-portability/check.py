"""Compare both backends with the same hand-computed result, without Keras."""

import argparse
import json
import math
from pathlib import Path


INPUT = [[1, 2, 3], [4, 5, 6]]
OUTPUT = [[1, 2], [4, 5]]
GRADIENT = [[2, 4, 0], [8, 10, 0]]
RTOL = 1e-6
ATOL = 1e-6


def matches(actual, expected):
    return (
        len(actual) == len(expected)
        and all(
            len(row) == len(want)
            and all(
                math.isfinite(x) and math.isclose(x, y, rel_tol=RTOL, abs_tol=ATOL)
                for x, y in zip(row, want)
            )
            for row, want in zip(actual, expected)
        )
    )


def compare(report, case):
    result = report["cases"][case]
    issues = []
    if report["input"] != INPUT:
        issues.append("input differs from the fixture")
    for mode in ("spec", "symbolic", "eager", "model", "gradient"):
        value = result[mode]
        expected = [2, 3] if mode == "gradient" else [2, 2]
        if mode in ("spec", "symbolic"):
            expected = [None, 2]
        if value["shape"] != expected:
            issues.append(f"{mode} shape {value['shape']}, expected {expected}")
        if value["dtype"] != "float32":
            issues.append(f"{mode} dtype {value['dtype']}, expected float32")
    for field, expected in (
        ("values", OUTPUT),
        ("model_values", OUTPUT),
        ("input_gradient", GRADIENT),
    ):
        if not matches(result[field], expected):
            issues.append(f"{field} {result[field]}, expected {expected}")
    return issues


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs=2)
    parser.add_argument("--case", choices=["FirstTwo", "WrongWidth"], default="FirstTwo")
    args = parser.parse_args()
    reports = [json.loads(p.read_text(encoding="utf-8")) for p in args.reports]
    if {r["backend"] for r in reports} != {"tensorflow", "jax"}:
        parser.error("Pass one TensorFlow report and one JAX report.")
    if len({r["keras_version"] for r in reports}) != 1:
        parser.error("Run both backends with the same Keras version.")
    failures = 0
    for report in reports:
        issues = compare(report, args.case)
        failures += len(issues)
        name = f"{report['backend']} {report['backend_version']} / Keras {report['keras_version']}"
        print(f"{name} {args.case} {'FAIL' if issues else 'PASS'}")
        for issue in issues:
            print(f"  {issue}")
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
