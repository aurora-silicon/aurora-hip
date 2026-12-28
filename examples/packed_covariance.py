"""Accumulate sample covariance in packed storage and measure projected variance."""
from contextlib import ExitStack

import numpy as np

import aurora_array as ar


def main():
    rng = np.random.default_rng(1947)
    samples, features, batch = 96, 65, 8
    # Four shared factors and independent measurement noise model a sensor array.
    signals = rng.normal(size=(samples, 4)) @ rng.normal(size=(4, features))
    signals += rng.normal(scale=.25, size=signals.shape)
    centered = signals - signals.mean(axis=0)
    directions = rng.normal(size=(samples // batch, features))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)

    with ExitStack() as stack:
        def allocate(n):
            return stack.enter_context(ar.Array(n))

        packed = allocate(features * (features + 1) // 2)
        probe, result = allocate(features), allocate(features)
        rows = [allocate(features) for _ in range(batch)]
        packed.numpy().fill(0)
        with ar.capture() as graph:
            for row in rows:
                ar.spr(row, packed, alpha=1 / (samples - 1))
            ar.spmv(packed, probe, result)
        stack.callback(graph.close)

        for step, direction in enumerate(directions, 1):
            end = step * batch
            for row, values in zip(rows, centered[end - batch:end]):
                row.numpy()[:] = values
            probe.numpy()[:] = direction
            graph.replay()
            ar.synchronize()
            # Each prefix contributes to the final covariance, using the
            # full sample mean and denominator throughout accumulation.
            prefix = centered[:end]
            expected = prefix.T @ (prefix @ direction) / (samples - 1)
            np.testing.assert_allclose(result.numpy(), expected, atol=1.e-5, rtol=2.e-5)

        covariance = np.cov(signals, rowvar=False)
        cols, rows_idx = np.triu_indices(features)
        np.testing.assert_allclose(packed.numpy(), covariance[rows_idx, cols],
                                   atol=1.e-5, rtol=2.e-5)
        variance = direction @ result.numpy()
        reference = np.var(signals @ direction, ddof=1)
        np.testing.assert_allclose(variance, reference, atol=1.e-5, rtol=2.e-5)
        print(f'{samples} observations, {features} sensors, {packed.shape[0]} packed entries, '
              f'projected variance {variance:.6g} (FP64 reference {reference:.6g})')


if __name__ == '__main__':
    main()
