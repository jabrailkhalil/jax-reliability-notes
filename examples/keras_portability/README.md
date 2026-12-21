# Same output, different gradient

I wanted a small way to check a layer before changing Keras backends. In
[detached.py](detached.py) I stopped the gradient through the residual on Torch.
The output stays identical for every input. At x = 3, all three backends return
12. The input gradient should be 7. The broken branch gives 6.

From this directory on Linux x86-64 with Python 3.12 in a clean environment:

```sh
python -m pip install -r requirements.txt
python audit_layer.py square.py --backends jax torch tensorflow
python audit_layer.py detached.py --backends jax torch tensorflow
```

The second audit should exit 1. The JSON shows the first differing flat index
for each pair alongside the input, versions, seed and full arrays. The derivative
is with respect to the input of the sum of all outputs. I check the reference
layer against x² + x and 2x + 1 in [the tests](../../tests/test_keras_portability.py).

## Try a layer

Copy [square.py](square.py) and return a Keras layer from `make_layer()`.
Use one small float32 input, a single dense floating output and deterministic
weights. To change the input, pass `--input values.json` with a nested numeric
array. Each backend runs in a fresh process. Only run fixtures you trust.
They execute Python with your account's permissions. Keep reports private if
inputs or initial weights are sensitive.

The comparison uses an absolute tolerance of 1e-6 and relative tolerance of
1e-5 against the larger magnitude. Override them with `--atol` and `--rtol`.
Exit 0 means the checks agreed for this input. Exit 1 means a difference,
including a symbolic shape or dtype mismatch or unequal starting weights.
For different weights I skip the numerical comparison. Exit 2 means the check
could not run, for example if a backend is missing. Tracebacks go to stderr.

I use this for small deterministic CPU examples. It doesn't test training,
compilation, serialization, or accelerator behavior. The detached branch is a
deliberate test case, not a bug in Keras or Torch.

[Original discussion](https://github.com/keras-team/keras/discussions/24095)
