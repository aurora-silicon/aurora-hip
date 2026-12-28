"""Locate a narrowband source with a half-wavelength uniform linear array."""
import numpy as np

import aurora_array as ar


def main():
    sensors = 37
    angles = np.arange(-60, 61)
    phase = np.pi * np.sin(np.deg2rad(angles))
    positions = np.arange(sensors)
    steering = np.exp(1j * np.outer(positions, phase))
    locations = (-52, -18, 0, 13, 46)

    with (ar.Array(steering.shape, np.complex64) as basis,
          ar.Array(len(angles), np.complex64) as sources,
          ar.Array(sensors, np.complex64) as signal,
          ar.Array(len(angles), np.complex64) as beams):
        basis.numpy()[:] = steering
        with ar.capture() as graph:
            # Synthesize the incoming wave, then steer the matched filter
            # toward each candidate angle and normalize by the sensor count.
            ar.gemv(basis, sources, signal)
            ar.gemv(basis, signal, beams, adjoint=True, alpha=1 / sensors)
        try:
            for step, angle in enumerate(locations):
                amplitude = (.8 + .1 * step) * np.exp(.6j * step)
                sources.numpy().fill(0)
                sources.numpy()[angles == angle] = amplitude
                graph.replay()
                ar.synchronize()
                # Direct FP64 sum of per-sensor phase differences. This
                # does not use the stored matrix or the synthesized signal.
                incoming = np.pi * np.sin(np.deg2rad(angle))
                expected = amplitude * np.mean(
                    np.exp(1j * np.outer(incoming - phase, positions)), axis=1)
                np.testing.assert_allclose(signal.numpy(), amplitude * np.exp(1j * incoming * positions),
                                           atol=2.e-6, rtol=2.e-6)
                np.testing.assert_allclose(beams.numpy(), expected, atol=2.e-6, rtol=2.e-6)
                peak = angles[np.argmax(np.abs(beams.numpy()))]
                if peak != angle:
                    raise AssertionError(f'expected {angle} degrees, found {peak}')
            print(f'{sensors} sensors, {len(angles)} beams, located all {len(locations)} sources')
        finally:
            graph.close()


if __name__ == '__main__':
    main()
