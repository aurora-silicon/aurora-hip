"""Fit multiple sensor channels with shared Huber weights and a captured QR solve."""
from contextlib import ExitStack

import numpy as np

import aurora_array as ar
import aurora_solver as solver


def main():
    rng = np.random.default_rng(486)
    m, n, channels = 197, 13, 5
    design = rng.normal(size=(m, n)).astype('f')
    truth = rng.normal(size=(n, channels))
    observed = (design @ truth + rng.normal(scale=.025, size=(m, channels))).astype('f')
    observed[::9] += rng.normal(scale=15, size=observed[::9].shape)
    with ExitStack() as scope:
        def array(shape, dtype=np.float32):
            return scope.enter_context(ar.Array(shape, dtype))

        at, packed, qt = (array((n, m)) for _ in range(3))
        b, weighted = array((m, channels)), array((m, channels))
        weights, tau, info = array(m), array(n), array(2, np.int32)
        coef, prediction = array((n, channels)), array((m, channels))
        at.numpy()[:] = design.T
        b.numpy()[:] = observed
        weights.numpy().fill(1)
        with ar.capture() as graph:
            # Each observation is a column in A.T and a row in B.
            ar.dgmm(at, weights, packed, left=False)
            ar.dgmm(b, weights, weighted)
            solver.lstsq(packed, weighted, coef, qt, tau, info)
            ar.gemm(at, coef, prediction, transpose_a=True)
        scope.callback(graph.close)
        a64, b64 = design.astype('d'), observed.astype('d')
        errors = []
        for step in range(8):
            w = weights.numpy().astype('d')[:, None]
            graph.replay()
            reference = np.linalg.lstsq(w * a64, w * b64, rcond=None)[0]
            ar.synchronize()
            np.testing.assert_array_equal(info.numpy(), [0, 0])
            np.testing.assert_allclose(coef.numpy(), reference, atol=5e-6, rtol=8e-6)
            np.testing.assert_allclose(prediction.numpy(), a64 @ reference, atol=2e-5, rtol=1e-5)
            errors.append(np.linalg.norm(coef.numpy() - truth))
            residual = np.linalg.norm(prediction.numpy() - b64, axis=1)
            weights.numpy()[:] = np.sqrt(.1 / np.maximum(.1, residual))
        if errors[-1] >= .05 * errors[0]:
            raise AssertionError('robust fit did not suppress injected outliers')
        print(f'Robust QR fit passed {len(errors)} replays, coefficient error {errors[0]:.4g} to {errors[-1]:.4g}')


if __name__ == '__main__':
    main()
