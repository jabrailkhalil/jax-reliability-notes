"""Compare a trusted, single-input Keras layer across isolated CPU processes."""

import argparse
import importlib.util
import itertools
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

BACKENDS = ("jax", "torch", "tensorflow")
SEED = 127
EXAMPLE = [[-2.0, -0.5], [0.25, 3.0]]


def worker(backend, fixture, inputs):
    import keras
    import numpy as np

    if keras.backend.backend() != backend:
        raise RuntimeError("Wrong backend")
    keras.utils.set_random_seed(SEED)
    spec = importlib.util.spec_from_file_location("user_fixture", fixture)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    layer = module.make_layer()
    array = np.asarray(inputs, dtype="float32")
    if not array.size or not np.isfinite(array).all():
        raise ValueError("Provide a nonempty finite input")
    symbolic = layer(keras.KerasTensor(shape=array.shape, dtype="float32"))
    weights = [np.asarray(w.numpy()).tolist() for w in layer.weights]

    if backend == "jax":
        import jax as runtime

        def loss(x):
            y = layer(x)
            return y.sum(), y

        (_, y), grad = runtime.value_and_grad(loss, has_aux=True)(
            runtime.numpy.asarray(array)
        )
    elif backend == "torch":
        import torch as runtime

        x = runtime.tensor(array, requires_grad=True)
        y = layer(x)
        (grad,) = runtime.autograd.grad(y.sum(), x)
    else:
        import tensorflow as runtime

        x = runtime.constant(array)
        with runtime.GradientTape() as tape:
            tape.watch(x)
            y = layer(x)
            loss_value = runtime.reduce_sum(y)
        grad = tape.gradient(loss_value, x)
    if grad is None:
        raise ValueError("No input gradient")

    def snapshot(value):
        data = keras.ops.convert_to_numpy(value)
        return {
            "shape": list(data.shape),
            "dtype": str(data.dtype),
            "values": data.tolist(),
        }

    return {
        "backend": backend,
        "version": str(runtime.__version__),
        "keras": keras.__version__,
        "initial_weights": weights,
        "spec": {"shape": list(symbolic.shape), "dtype": str(symbolic.dtype)},
        "output": snapshot(y),
        "gradient": snapshot(grad),
    }


def flat(data):
    if isinstance(data, list):
        for item in data:
            yield from flat(item)
    else:
        yield data


def differences(results, atol, rtol):
    for res in results:
        spec, actual = res["spec"], res["output"]
        shapes = spec["shape"], actual["shape"]
        if (
            spec["dtype"] != actual["dtype"]
            or len(shapes[0]) != len(shapes[1])
            or any(a is not None and a != b for a, b in zip(*shapes))
        ):
            yield f"{res['backend']}: symbolic spec differs from output"
    for first, second in itertools.combinations(results, 2):
        label = f"{first['backend']} vs {second['backend']}"
        if first["initial_weights"] != second["initial_weights"]:
            yield f"{label}: different initial weights, comparison skipped"
            continue
        for key in ("output", "gradient"):
            x, y = first[key], second[key]
            if x["shape"] != y["shape"] or x["dtype"] != y["dtype"]:
                yield f"{label}: {key} shape or dtype differs"
                continue
            pairs = zip(flat(x["values"]), flat(y["values"]), strict=True)
            for i, (left, right) in enumerate(pairs):
                if not math.isclose(left, right, abs_tol=atol, rel_tol=rtol):
                    yield f"{label}: {key}[{i}] {left} vs {right}"
                    break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("--input", type=Path, help="JSON array, cast to float32")
    parser.add_argument(
        "--backends", nargs="+", choices=BACKENDS, default=["jax", "torch"]
    )
    parser.add_argument("--atol", type=float, default=1e-6)
    parser.add_argument("--rtol", type=float, default=1e-5)
    parser.add_argument("--worker", choices=BACKENDS, help=argparse.SUPPRESS)
    parser.add_argument("--result", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        data = worker(args.worker, args.fixture, json.load(sys.stdin))
        args.result.write_text(json.dumps(data, allow_nan=False), encoding="utf-8")
        return 0
    if len(set(args.backends)) < 2 or len(set(args.backends)) != len(args.backends):
        parser.error("Choose at least two distinct backends")
    if not all(math.isfinite(v) and v >= 0 for v in (args.atol, args.rtol)):
        parser.error("Tolerances must be finite and nonnegative")
    inputs = (
        json.loads(args.input.read_text(encoding="utf-8")) if args.input else EXAMPLE
    )
    report = {
        "seed": SEED,
        "inputs": inputs,
        "fixture": args.fixture.name,
        "atol": args.atol,
        "rtol": args.rtol,
        "results": [],
        "errors": {},
    }
    with tempfile.TemporaryDirectory() as tmp:
        for backend in args.backends:
            path = Path(tmp) / (backend + ".json")
            try:
                subprocess.run(
                    [
                        sys.executable,
                        __file__,
                        str(args.fixture.resolve()),
                        "--worker",
                        backend,
                        "--result",
                        str(path),
                    ],
                    env=dict(
                        os.environ,
                        KERAS_BACKEND=backend,
                        CUDA_VISIBLE_DEVICES="-1",
                        JAX_PLATFORMS="cpu",
                    ),
                    input=json.dumps(inputs, allow_nan=False),
                    text=True,
                    timeout=120,
                    stdout=sys.stderr,
                    check=True,
                )
                report["results"].append(json.loads(path.read_text(encoding="utf-8")))
            except (subprocess.SubprocessError, OSError, ValueError) as exc:
                report["errors"][backend] = type(exc).__name__
    report["differences"] = list(differences(report["results"], args.atol, args.rtol))
    print(json.dumps(report, indent=2, allow_nan=False))
    return 2 if report["errors"] else int(bool(report["differences"]))


if __name__ == "__main__":
    sys.exit(main())
