"""Differentiate the least-squares gradient as a sensor matrix changes."""
from contextlib import ExitStack

import numpy as np

import aurora_array as ar


def main():
    observations, features = 257, 37
    scale = 1 / observations
    rng = np.random.default_rng(9081)
    with ExitStack() as scope:
        def array(shape):
            return scope.enter_context(ar.Array(shape))

        x, direction = (array((observations, features)) for _ in range(2))
        weights, target = array(features), array(observations)
        gram, change = (array((features, features)) for _ in range(2))
        gradient, sensitivity = array(features), array(features)
        # An accidental read from the unused triangle must be visible.
        gram.numpy().fill(np.nan)
        change.numpy().fill(np.nan)
        with ar.capture() as graph:
            ar.syrk(x, gram, transpose=True, alpha=scale)
            ar.symv(gram, weights, gradient)
            ar.gemv(x, target, gradient, transpose=True, alpha=-scale, beta=1)
            ar.syr2k(x, direction, change, transpose=True, upper=True, alpha=scale)
            ar.symv(change, weights, sensitivity, upper=True)
            ar.gemv(direction, target, sensitivity, transpose=True, alpha=-scale, beta=1)
        scope.callback(graph.close)
        peak = 0.
        for _ in range(12):
            for buf in (x, direction, weights, target):
                buf.numpy()[:] = rng.standard_normal(buf.shape)
            a, d, w, b = (buf.numpy().astype(np.float64) for buf in (x, direction, weights, target))
            graph.replay()

            def reference(matrix):
                residual = matrix @ w - b
                return matrix.T @ residual / observations

            # The gradient is quadratic in the matrix, so a centered
            # difference cancels the second-order term exactly in real arithmetic.
            h = 1 / 64
            derivative = (reference(a + h*d) - reference(a - h*d)) / (2*h)
            ar.synchronize()
            for buf, expected in ((gradient, reference(a)), (sensitivity, derivative)):
                np.testing.assert_allclose(buf.numpy(), expected, atol=3.e-6, rtol=4.e-6)
                peak = max(peak, np.abs(buf.numpy() - expected).max())
        assert np.isnan(gram.numpy()[np.triu_indices(features, 1)]).all()
        assert np.isnan(change.numpy()[np.tril_indices(features, -1)]).all()
        print(f'Least-squares gradient and sensitivity passed 12 graph replays, max error {peak:.3g}')


if __name__ == '__main__':
    main()
