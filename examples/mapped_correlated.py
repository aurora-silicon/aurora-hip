"""Generate matrix-normal samples with independent row and column covariances."""
from contextlib import ExitStack

import numpy as np

import aurora_array as ar
from aurora_rand import Generator
from aurora_solver import cholesky


def main():
    rows, cols = 37, 26
    with ExitStack() as scope:
        def array(shape, dtype=np.float32):
            return scope.enter_context(ar.Array(shape, dtype))

        rng = scope.enter_context(Generator(179))
        row, col = (array((n, n)) for n in (rows, cols))
        row_info, col_info = (array(1, np.int32) for _ in range(2))
        noise, sample = (array((rows, cols)) for _ in range(2))
        with ar.capture() as graph:
            cholesky(row, row_info)
            cholesky(col, col_info)
            ar.trmm(row, noise, sample)
            ar.trmm(col, sample, sample, left=False, transpose=True)
        scope.callback(graph.close)

        def covariance(buf, decay):
            idx = np.arange(buf.shape[0])
            cov = np.power(decay, np.abs(idx[:, None] - idx)).astype('f')
            buf.numpy()[:] = np.where(np.tri(len(idx), dtype=bool), cov, np.nan)
            return cov.astype('d')

        peak = 0.
        previous = None
        for step in range(12):
            r = covariance(row, .2 + .05 * step)
            c = covariance(col, -.6 + .08 * step)
            # A captured Philox fill replays its original counter. Submit
            # before each replay so the generator advances on every sample.
            rng.normal(noise)
            graph.replay()
            ar.synchronize()
            for status in (row_info, col_info):
                np.testing.assert_array_equal(status.numpy(), [0])
            z = noise.numpy().astype('d')
            if np.array_equal(z, previous):
                raise AssertionError('generator repeated an input matrix')
            previous = z
            expected = np.linalg.cholesky(r) @ z @ np.linalg.cholesky(c).T
            np.testing.assert_allclose(sample.numpy(), expected, atol=4e-6, rtol=5e-6)
            peak = max(peak, np.abs(sample.numpy() - expected).max())
        print(f'Matrix-normal sampling passed 12 replays, {rows} x {cols}, max error {peak:.3g}')


if __name__ == '__main__':
    main()
