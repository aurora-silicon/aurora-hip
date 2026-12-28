"""Estimate spatial covariance and detect a coherent wave in complex sensor data."""
from contextlib import ExitStack

import numpy as np

import aurora_array as ar


def main():
    rng = np.random.default_rng(175)
    snapshots, sensors, block = 64, 33, 8
    positions = np.arange(sensors)
    source_angle = 24
    phase = np.pi * np.sin(np.deg2rad(source_angle)) * positions
    source = rng.normal(size=snapshots) + 1j * rng.normal(size=snapshots)
    readings = np.outer(source, np.exp(1j * phase))
    readings += .2 * (rng.normal(size=readings.shape) + 1j * rng.normal(size=readings.shape))
    centered = readings - readings.mean(axis=0)
    lower = np.tril_indices(sensors)

    with ExitStack() as stack:
        covariance = stack.enter_context(ar.Array((sensors, sensors), np.complex64))
        rows = [stack.enter_context(ar.Array(sensors, np.complex64)) for _ in range(block)]
        covariance.numpy().fill(np.nan)
        covariance.numpy()[lower] = 0
        with ar.capture() as graph:
            for row in rows:
                ar.her(row, covariance, alpha=1 / (snapshots - 1))
        stack.callback(graph.close)

        for start in range(0, snapshots, block):
            for i, row in enumerate(rows, start):
                row.numpy()[:] = centered[i]
            graph.replay()
            ar.synchronize()
            prefix = centered[:start + block]
            expected = prefix.conj().T @ prefix / (snapshots - 1)
            np.testing.assert_allclose(covariance.numpy()[lower], expected[lower],
                                       atol=2.e-6, rtol=3.e-6)

        # Apply the covariance directly from its lower triangle on the GPU.
        # The upper triangle still holds NaNs, so any accidental read is visible.
        angles = np.arange(-60, 61)
        shifts = np.pi * np.sin(np.deg2rad(angles))
        weights = np.exp(-1j * np.outer(positions, shifts)) / sensors
        probe = stack.enter_context(ar.Array((angles.size, sensors), np.complex64))
        response = stack.enter_context(ar.Array(probe.shape, np.complex64))
        spectrum = stack.enter_context(ar.Array(angles.size, np.complex64))
        with ar.capture() as scan:
            ar.hemv(covariance, probe, response)
            ar.row_dot(probe, response, spectrum, conjugate=True)
        stack.callback(scan.close)
        probe.numpy()[:] = weights.T
        scan.replay()
        ar.synchronize()
        power = spectrum.numpy()
        # Independent check using the uncentered time series, without forming a covariance.
        reference = np.var(readings @ weights, axis=0, ddof=1)
        np.testing.assert_allclose(power, reference, atol=2.e-6, rtol=3.e-6)
        peak = angles[np.argmax(power.real)]
        if peak != source_angle:
            raise AssertionError(f'expected {source_angle} degrees, found {peak}')
        print(f'{snapshots} snapshots, {sensors} sensors, peak at {peak} degrees')


if __name__ == '__main__':
    main()
