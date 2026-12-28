"""Smooth noisy samples with a captured, matrix-free normal-equation iteration."""
from contextlib import ExitStack

import numpy as np

import aurora_array as ar


def reference(samples, weights, penalty):
    """Solve the tridiagonal normal equations independently in FP64."""
    # Every edge contributes [1, -1; -1, 1] times its squared weight.
    edge = penalty * weights.astype(np.float64) ** 2
    diagonal = np.ones(samples.size)
    diagonal[:-1] += edge
    diagonal[1:] += edge
    rhs = samples.astype(np.float64)
    for i, coupling in enumerate(edge):
        ratio = coupling / diagonal[i]
        diagonal[i + 1] -= ratio * coupling
        rhs[i + 1] += ratio * rhs[i]
    rhs[-1] /= diagonal[-1]
    for i in range(edge.size - 1, -1, -1):
        rhs[i] = (rhs[i] + edge[i] * rhs[i + 1]) / diagonal[i]
    return rhs


def main():
    n, iterations = 257, 56
    penalty, step = 1.5, .25
    t = np.linspace(0, 1, n)
    rng = np.random.default_rng(972)
    with ExitStack() as scope:
        def array(shape):
            return scope.enter_context(ar.Array(shape))

        bands, slopes = array((n, 2)), array(n - 1)
        data, estimate = array(n), array(n)
        layout = dict(rows=n - 1, lower=0, upper=1)
        # D is a weighted first difference with weights in [0, 1]. Hence
        # I + penalty D.T D has eigenvalues in [1, 7] and step 1/4 gives
        # a worst-case contraction factor of 3/4 for this iteration.
        with ar.capture() as graph:
            ar.gbmv(bands, estimate, slopes, **layout)
            ar.gbmv(bands, slopes, estimate, transpose=True, alpha=-step * penalty,
                    beta=1 - step, **layout)
            ar.axpy(step, data, estimate)
        scope.callback(graph.close)

        for name, split in [('smooth', None), ('step', 149)]:
            clean = np.sin(4 * np.pi * t) + .35 * np.cos(10 * np.pi * t)
            weights = np.ones(n - 1, dtype=np.float32)
            if split is not None:
                clean[split:] += 1.5
                # Do not penalize the known jump between adjacent samples.
                weights[split - 1] = 0
            samples = (clean + rng.normal(0, .25, n)).astype(np.float32)
            # D[i, i] = -weights[i] and D[i, i+1] = weights[i].
            packed = bands.numpy()
            packed.fill(np.nan)
            packed[:-1, 1] = -weights
            packed[1:, 0] = weights
            data.numpy()[:] = samples
            estimate.numpy().fill(0)
            for _ in range(iterations):
                graph.replay()
            ar.synchronize()

            result = estimate.numpy().astype(np.float64)
            expected = reference(samples, weights, penalty)
            np.testing.assert_allclose(result, expected, rtol=2.e-6, atol=2.e-6)
            # Check the residual directly from adjacent differences without
            # using either packed storage or the elimination factors.
            flux = penalty * weights ** 2 * np.diff(result)
            residual = result - samples
            residual[:-1] -= flux
            residual[1:] += flux
            peak = np.max(np.abs(residual))
            if not peak < 8.e-6:
                raise AssertionError(f'{name} residual too large: {peak}')
            noisy = np.sqrt(np.mean((samples - clean) ** 2))
            smoothed = np.sqrt(np.mean((result - clean) ** 2))
            if not smoothed < noisy:
                raise AssertionError(f'{name} smoothing did not reduce RMSE')
            print(f'{name}: {iterations} replays, RMSE {noisy:.4f} -> {smoothed:.4f}, '
                  f'max residual {peak:.3g}')


if __name__ == '__main__':
    main()
