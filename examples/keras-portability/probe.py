"""Run one Keras backend per process. Write only the observations to stdout."""

import json

import keras
import numpy as np


class FirstTwo(keras.layers.Layer):
    def call(self, inputs):
        return inputs[:, :2]


class WrongWidth(FirstTwo):
    def compute_output_shape(self, input_shape):
        return input_shape  # Deliberate bug. The third column was dropped.


def describe(value):
    return {
        "shape": list(value.shape),
        "dtype": keras.backend.standardize_dtype(value.dtype),
    }


def observe(layer, values, differentiate):
    x = keras.Input(shape=values.shape[1:], dtype="float32")
    spec = layer.compute_output_spec(x)
    model = keras.Model(x, layer(x))
    eager = layer(values)
    replay = model(values)
    gradient = differentiate(lambda v: keras.ops.sum(keras.ops.square(layer(v))), values)
    return {
        "spec": describe(spec),
        "symbolic": describe(model.output),
        "eager": describe(eager),
        "model": describe(replay),
        "gradient": describe(gradient),
        "values": keras.ops.convert_to_numpy(eager).tolist(),
        "model_values": keras.ops.convert_to_numpy(replay).tolist(),
        "input_gradient": keras.ops.convert_to_numpy(gradient).tolist(),
    }


def main():
    backend = keras.backend.backend()
    if backend == "tensorflow":
        import tensorflow as tf

        version = tf.__version__

        def differentiate(loss, values):
            x = tf.convert_to_tensor(values)
            with tf.GradientTape() as tape:
                tape.watch(x)
                result = loss(x)
            return tape.gradient(result, x)

    elif backend == "jax":
        import jax

        version = jax.__version__

        def differentiate(loss, values):
            return jax.grad(loss)(values)

    else:
        raise SystemExit("Set KERAS_BACKEND to tensorflow or jax before importing Keras.")

    values = np.array([[1, 2, 3], [4, 5, 6]], dtype="float32")
    report = {
        "backend": backend,
        "backend_version": version,
        "keras_version": keras.__version__,
        "numpy_version": np.__version__,
        "input": values.tolist(),
        "cases": {
            cls.__name__: observe(cls(), values, differentiate)
            for cls in (FirstTwo, WrongWidth)
        },
    }
    print(json.dumps(report, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
