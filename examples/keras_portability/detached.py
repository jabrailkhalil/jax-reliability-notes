"""Deliberately lose one gradient term on Torch without changing the values."""

import keras


class DetachedResidual(keras.layers.Layer):
    def call(self, x):
        residual = (
            keras.ops.stop_gradient(x) if keras.backend.backend() == "torch" else x
        )
        return keras.ops.square(x) + residual


def make_layer():
    return DetachedResidual()
