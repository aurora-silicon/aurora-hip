"""Draw a conditioned Gaussian process on a grid using a captured HIP graph."""
from contextlib import ExitStack

import numpy as np

import aurora_array as ar
from aurora_rand import Generator
from aurora_solver import cholesky


def main():
    n, m = 137, 42
    x = np.linspace(-3, 3, n)
    q = np.linspace(-3.4, 3.4, m)
    with ExitStack() as scope:
        def array(shape, dtype=np.float32):
            return scope.enter_context(ar.Array(shape, dtype))

        rng = scope.enter_context(Generator(643))
        train, cross, pred = array((n, n)), array((m, n)), array((m, m))
        y, z, sample = array(n), array(m), array(m)
        status, conditional = array(1, np.int32), array(1, np.int32)
        with ar.capture() as graph:
            cholesky(train, status)
            # V = K_qx L^-T and w = L^-1 y. The conditional covariance
            # is K_qq - V V.T and its mean is V w.
            ar.trsm(train, cross, left=False, transpose=True)
            ar.trsv(train, y)
            ar.syrk(cross, pred, alpha=-1, beta=1)
            cholesky(pred, conditional)
            ar.copy(z, sample)
            ar.trmv(pred, sample)
            ar.gemv(cross, y, sample, beta=1)
        scope.callback(graph.close)
        peak = 0.
        for step in range(12):
            def kernel(a, b):
                d = (a[:, None] - b) / (.15 + .035 * step)
                return np.exp(-.5 * d**2).astype('f')

            a, b, c = kernel(x, x), kernel(q, x), kernel(q, q)
            # Observation noise also applies to future measurements.
            a.flat[::n+1] += .125
            c.flat[::m+1] += .125
            target = np.sin((1 + .1 * step) * x).astype('f')
            train.numpy()[:] = a
            cross.numpy()[:] = b
            pred.numpy()[:] = c
            y.numpy()[:] = target
            rng.normal(z)
            graph.replay()
            # Independent dense solve in FP64 for the entire conditioning map.
            gain = np.linalg.solve(a.astype('d'), b.T.astype('d')).T
            mean = gain @ target
            chol = np.linalg.cholesky(c - gain @ b.T)
            ar.synchronize()
            for info in (status, conditional):
                np.testing.assert_array_equal(info.numpy(), [0])
            reference = mean + chol @ z.numpy()
            np.testing.assert_allclose(sample.numpy(), reference, atol=1.5e-5, rtol=8e-6)
            peak = max(peak, np.abs(sample.numpy() - reference).max())
        print(f'GP posterior passed 12 replays, {n} observations and {m} queries, max error {peak:.3g}')


if __name__ == '__main__':
    main()
