"""Fit several ridge regressions using a shared packed upper QR factor."""
import numpy as np

import aurora_array as ar


def main():
    rng = np.random.default_rng(241)
    samples, features, targets = 256, 65, 6
    design = rng.normal(size=(samples, features)) / np.sqrt(samples)
    responses = design @ rng.normal(size=(features, targets))
    responses += rng.normal(scale=.05, size=responses.shape)

    # Penalize squared coefficient norm by appending scaled identity rows.
    penalty = .125
    augmented = np.vstack((design, np.sqrt(penalty) * np.eye(features)))
    rhs = np.vstack((responses, np.zeros((features, targets))))
    reference = np.linalg.lstsq(augmented, rhs, rcond=None)[0]
    q, r = np.linalg.qr(augmented, mode='reduced')
    projected = q.T @ rhs
    cols, rows = np.tril_indices(features)

    with (ar.Array(features * (features + 1) // 2) as packed,
          ar.Array(features) as weights, ar.Array(features) as check):
        packed.numpy()[:] = r[rows, cols]
        with ar.capture() as graph:
            ar.tpsv(packed, weights, upper=True)
            ar.copy(weights, check)
            ar.tpmv(packed, check, upper=True)
        try:
            max_error = 0.
            for target, expected in zip(projected.T, reference.T):
                weights.numpy()[:] = target
                graph.replay()
                ar.synchronize()
                actual = weights.numpy().astype(np.float64)
                np.testing.assert_allclose(actual, expected, atol=4.e-6, rtol=5.e-6)
                np.testing.assert_allclose(check.numpy(), target, atol=4.e-6, rtol=5.e-6)
                max_error = max(max_error, np.max(np.abs(actual - expected)))
            print(f'Ridge regression, {features} features, {targets} targets, '
                  f'max coefficient error {max_error:.3g}')
        finally:
            graph.close()


if __name__ == '__main__':
    main()
