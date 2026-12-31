"""Compare directions and subspaces in a 3-by-3 symmetric pencil."""

import argparse
import json

import numpy as np
import scipy
from scipy.linalg import eigh, subspace_angles

D = np.diag([1.0, 2.0, 3.0])
M = D @ D
E = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
spectra = {"inside": [1.0, 1.000001, 4.0], "across": [1.0, 2.0, 2.000001]}


def measure(spectrum, step, solve=eigh, coupling=E):
    bases = []
    residuals = []
    for t in (0.0, step):
        K = D @ (np.diag(spectrum) + t * coupling) @ D
        w, V = map(np.asarray, solve(K, M))
        assert np.all(np.diff(w) >= 0)
        U = D @ V
        np.testing.assert_allclose(U.T @ U, np.eye(3), atol=2e-13, rtol=0.0)
        resid = np.linalg.norm(K @ V - (M @ V) * w) / np.linalg.norm(K @ V)
        assert resid < 1e-13
        residuals.append(float(resid))
        bases.append(U)
    a, b = bases
    angles = []
    for k in (1, 2):
        u, v = a[:, :k], b[:, :k]
        largest = subspace_angles(u, v)[0]
        np.testing.assert_allclose(
            np.sin(largest),
            np.linalg.norm(u @ u.T - v @ v.T, ord=2),
            rtol=0.0,
            atol=3e-14,
        )
        changed_basis = v[:, ::-1].copy()
        changed_basis[:, 0] *= -1
        np.testing.assert_allclose(
            largest, subspace_angles(u, changed_basis)[0], atol=3e-14, rtol=0.0
        )
        angles.append(float(np.degrees(largest)))
    return (*angles, max(residuals))


def verify(solve):
    result = {}
    for name, spectrum in spectra.items():
        for t in np.geomspace(1e-8, 1e-2, 25):
            a, b, _ = measure(spectrum, t, solve)
            if name == "inside":
                assert a > b
            else:
                assert b > a
        deg1, deg2, residual = measure(spectrum, 1e-4, solve)
        assert 44.8 < max(deg1, deg2) < 44.9 and min(deg1, deg2) < 0.01
        result[name] = dict(vector_deg=deg1, plane_deg=deg2, relative_residual=residual)
        i = 0 if name == "inside" else 1
        simple = np.zeros((3, 3))
        simple[i, i + 1] = simple[i + 1, i] = 1.0
        gap = spectrum[i + 1] - spectrum[i]
        # Closed-form angle for the isolated two-mode block.
        for t in (1e-7, 1e-6, 1e-4):
            x, y, _ = measure(spectrum, t, solve, simple)
            expected = np.degrees(0.5 * np.arctan2(2 * t, gap))
            np.testing.assert_allclose((x, y)[i], expected, atol=1e-7, rtol=0.0)
            assert (x, y)[1 - i] < 1e-10
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--jax", action="store_true")
    options = cli.parse_args()
    output = dict(numpy=np.__version__, scipy=scipy.__version__, scipy_cpu=verify(eigh))
    if options.jax:
        import jax
        import jax.numpy as jnp
        from jax.scipy.linalg import eigh as jeigh

        jax.config.update("jax_enable_x64", True)
        assert jax.default_backend() == "cpu"
        output.update(
            jax=jax.__version__,
            jax_cpu=verify(lambda k, m: jeigh(jnp.asarray(k), jnp.asarray(m))),
        )
        for name in spectra:
            for angle in ("vector_deg", "plane_deg"):
                np.testing.assert_allclose(
                    output["scipy_cpu"][name][angle],
                    output["jax_cpu"][name][angle],
                    atol=1e-7,
                    rtol=0.0,
                )
    print(json.dumps(output, indent=2))
