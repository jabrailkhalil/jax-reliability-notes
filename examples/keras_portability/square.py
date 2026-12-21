import keras


class SquarePlusInput(keras.layers.Layer):
    def call(self, x):
        return keras.ops.square(x) + x


def make_layer():
    return SquarePlusInput()
