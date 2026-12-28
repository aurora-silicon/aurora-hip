"""Solve a discrete beam on an elastic foundation for several moving loads."""
import numpy as np

import aurora_array as ar


def factor(n, foundation, rigidity):
    """Compute the three lower Cholesky diagonals in FP64 on the host."""
    # For n >= 2 the square of the Dirichlet second-difference matrix
    # has diagonal 5, 6, ..., 6, 5 and off-diagonals -4 and 1.
    if n < 2:
        raise ValueError('expected at least two interior nodes')
    lower = np.zeros((n, 3))
    for j in range(n):
        diagonal = foundation + (5 if j in (0, n - 1) else 6) * rigidity
        if j >= 1:
            diagonal -= lower[j - 1, 1] ** 2
        if j >= 2:
            diagonal -= lower[j - 2, 2] ** 2
        lower[j, 0] = np.sqrt(diagonal)
        if j + 1 < n:
            cross = lower[j - 1, 1] * lower[j - 1, 2] if j else 0.
            lower[j, 1] = (-4 * rigidity - cross) / lower[j, 0]
        if j + 2 < n:
            lower[j, 2] = rigidity / lower[j, 0]
    return lower


def main():
    n = 193
    foundation, rigidity = .5, 1.5
    # The independent reference assembles the dense stiffness matrix from
    # the second-difference operator and solves all load cases together.
    off = np.ones(n - 1)
    curvature = 2 * np.eye(n) - np.diag(off, 1) - np.diag(off, -1)
    stiffness = foundation * np.eye(n) + rigidity * (curvature.T @ curvature)
    positions = [0, 3, n // 4, n // 2, n - 4, n - 1]
    loads = np.zeros((len(positions), n))
    loads[np.arange(len(positions)), positions] = 1.
    expected = np.linalg.solve(stiffness, loads.T).T

    with ar.Array((n, 3)) as lower, ar.Array(n) as displacement, ar.Array(n) as recovered:
        lower.numpy()[:] = factor(n, foundation, rigidity)
        with ar.capture() as graph:
            # K = L L.T. Solve L z = load and L.T u = z in one vector.
            ar.tbsv(lower, displacement, bandwidth=2)
            ar.tbsv(lower, displacement, bandwidth=2, transpose=True)
            # Reapply the two factors in reverse order to reconstruct K u.
            ar.copy(displacement, recovered)
            ar.tbmv(lower, recovered, bandwidth=2, transpose=True)
            ar.tbmv(lower, recovered, bandwidth=2)
        try:
            peak_error = peak_residual = 0.
            for load, target in zip(loads, expected):
                displacement.numpy()[:] = load
                graph.replay()
                ar.synchronize()
                actual = displacement.numpy().astype(np.float64)
                np.testing.assert_allclose(actual, target, rtol=4.e-6, atol=2.e-6)
                np.testing.assert_allclose(recovered.numpy(), load, rtol=0, atol=3.e-6)
                residual = np.max(np.abs(stiffness @ actual - load))
                if not residual < 6.e-6:
                    raise AssertionError(f'beam residual too large: {residual}')
                peak_residual = max(peak_residual, residual)
                peak_error = max(peak_error, np.max(np.abs(actual - target)))
            print(f'Beam, {n} nodes, {len(loads)} load cases, max displacement error '
                  f'{peak_error:.3g}, max residual {peak_residual:.3g}')
        finally:
            graph.close()


if __name__ == '__main__':
    main()
