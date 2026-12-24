# When both backends agree and the layer is still wrong

I slice off one column of a 2 × 3 input. Both backends return two columns. But
`WrongWidth.compute_output_shape` returns the input shape unchanged, so the model
tells the next layer to expect three. Comparing TensorFlow to JAX alone misses it.

```python
class FirstTwo(keras.layers.Layer):
    def call(self, inputs):
        return inputs[:, :2]

class WrongWidth(FirstTwo):
    def compute_output_shape(self, input_shape):
        return input_shape
```

The fix for this layer is to drop the override and let Keras infer the shape.
The bug is in the example layer itself.

## Reproduce on Linux with Python 3.12

Run these commands from this directory. The environments are separate so each
process sets its backend before importing Keras. No training data or GPU is needed.

```sh
for backend in jax tensorflow; do
  python3.12 -m venv ".venv-$backend"
  exe=".venv-$backend/bin/python"
  "$exe" -m pip install -r "$backend.txt"
  KERAS_BACKEND="$backend" "$exe" probe.py > "$backend.json"
done
python3.12 check.py jax.json tensorflow.json
python3.12 check.py jax.json tensorflow.json --case WrongWidth
```

The first check should exit 0. The second should exit 1 and report the two
symbolic shapes on each backend. Run `python3.12 -m unittest -v test_reports`
to verify that exact failure signature and exercise the comparison logic.

| Check | Expected | WrongWidth |
| --- | --- | --- |
| `compute_output_spec` and symbolic model output | (None, 2) | (None, 3) |
| Eager call and model execution | (2, 2) | (2, 2) |
| Gradient with respect to the input | (2, 3) | (2, 3) |

For the fixed input `[[1, 2, 3], [4, 5, 6]]`, I expect `[[1, 2], [4, 5]]`.
The loss is the sum of the squares of the four returned numbers. Differentiating
doubles the first two columns and gives zero for the dropped column, so the
gradient is `[[2, 4, 0], [8, 10, 0]]`. I check each backend against those values
with absolute and relative tolerances of 1e-6. Shapes and float32 dtypes must
match exactly. The batch dimension is dynamic only in the two symbolic checks.

Each JSON file records the input, versions, predictions and gradients. This
example has no random operations. It covers one dense, stateless layer in eager
and Functional mode. JIT, serialization and Torch are outside this example.

[Discussion in Keras](https://github.com/keras-team/keras/discussions/24095)
