"""Apply a covariance matrix in whitened coordinates to several signals."""
from contextlib import ExitStack

import numpy as np

import aurora_array as ar


def main():
    n, signals = 43, 11
    rng = np.random.default_rng(184)
    with ExitStack() as scope:
        def array(shape):
            return scope.enter_context(ar.Array(shape))

        factor, covariance = array((n, n)), array((n, n))
        x, work, out = (array((n, signals)) for _ in range(3))
        with ar.capture() as graph:
            ar.copy(x, work)
            ar.trsm(factor, work, transpose=True)
            ar.symm(covariance, work, out, upper=True)
            ar.trsm(factor, out)
        scope.callback(graph.close)
        work.close()
        peak = 0.
        for _ in range(16):
            noise = rng.standard_normal((n, 97))
            samples = rng.standard_normal((n, 83))
            # Use two independent sample covariances. The diagonal shift
            # keeps the reference well conditioned in single precision.
            lower = np.linalg.cholesky(noise @ noise.T / 97 + np.eye(n)).astype('f')
            signal = (samples @ samples.T / 83).astype('f')
            factor.numpy()[:] = np.where(np.tri(n, dtype=bool), lower, np.nan)
            covariance.numpy()[:] = np.where(np.tri(n, dtype=bool).T, signal, np.nan)
            x.numpy()[:] = rng.standard_normal(x.shape)
            host = x.numpy().astype('d')
            graph.replay()
            # Form the full transformed covariance independently in FP64.
            l64 = lower.astype('d')
            left = np.linalg.solve(l64, signal.astype('d'))
            transformed = np.linalg.solve(l64, left.T).T
            expected = transformed @ host
            ar.synchronize()
            np.testing.assert_allclose(out.numpy(), expected, rtol=5.e-6, atol=3.e-6)
            np.testing.assert_array_equal(x.numpy(), host)
            peak = max(peak, np.abs(out.numpy() - expected).max())
        print(f'Whitened covariance passed 16 graph replays, {signals} signals, max error {peak:.3g}')


if __name__ == '__main__':
    main()
