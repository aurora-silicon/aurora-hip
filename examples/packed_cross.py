"""Measure symmetrized lag-one covariance for an array of sensors."""
from contextlib import ExitStack

import numpy as np

import aurora_array as ar


def main():
    rng = np.random.default_rng(317)
    pairs, channels, batch = 80, 49, 8
    # A signal travels between neighboring sensors. Time reversal swaps
    # the two cross-covariance terms but preserves their symmetric part.
    readings = rng.normal(scale=.4, size=(pairs + 1, channels))
    for t in range(1, len(readings)):
        readings[t] += .75 * np.roll(readings[t - 1], 1)
    before, after = readings[:-1], readings[1:]
    x = before - before.mean(axis=0)
    y = after - after.mean(axis=0)
    scale = .5 / (pairs - 1)
    cols, rows = np.tril_indices(channels)
    # Test the temporal covariance of a spatial Fourier mode.
    mode = np.cos(2 * np.pi * np.arange(channels) / channels)
    mode /= np.linalg.norm(mode)

    with ExitStack() as stack:
        def allocate(n):
            return stack.enter_context(ar.Array(n))

        packed = allocate(len(cols))
        probe, result = allocate(channels), allocate(channels)
        inputs = [(allocate(channels), allocate(channels)) for _ in range(batch)]
        packed.numpy().fill(0)
        probe.numpy()[:] = mode
        with ar.capture() as graph:
            for first, second in inputs:
                ar.spr2(first, second, packed, upper=True, alpha=scale)
            ar.spmv(packed, probe, result, upper=True)
        stack.callback(graph.close)

        for start in range(0, pairs, batch):
            for i, (first, second) in enumerate(inputs, start):
                first.numpy()[:] = x[i]
                second.numpy()[:] = y[i]
            graph.replay()
            ar.synchronize()
            end = start + batch
            cross = x[:end].T @ y[:end]
            expected = scale * (cross + cross.T)
            np.testing.assert_allclose(packed.numpy(), expected[rows, cols],
                                       atol=5.e-7, rtol=5.e-6)
            np.testing.assert_allclose(result.numpy(), expected @ mode, atol=1.e-6, rtol=5.e-6)

        # Independently project the original time series before taking covariance.
        projected = mode @ result.numpy()
        reference = np.cov(before @ mode, after @ mode)[0, 1]
        np.testing.assert_allclose(projected, reference, atol=1.e-6, rtol=5.e-6)
        print(f'{pairs} time pairs, {channels} sensors, lag-one covariance '
              f'{projected:.6g} (FP64 reference {reference:.6g})')


if __name__ == '__main__':
    main()
