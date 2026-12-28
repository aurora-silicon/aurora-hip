"""Simulate pulse echoes and estimate target ranges by batched matched filtering."""
import numpy as np

import aurora_array as ar


def main():
    rng = np.random.default_rng(295)
    sample_rate = 10.e6
    meters_per_bin = 299792458 / (2 * sample_rate)
    width, bins = 41, 89
    samples = width + bins - 1
    # Four independent look directions use different linear frequency sweeps.
    # Each column of the corresponding matrix is one delayed transmit pulse.
    sweeps = np.array([.85, -.75, .65, -.55])
    looks = len(sweeps)
    t = np.arange(width) - (width - 1) / 2
    pulses = np.exp(1j * np.pi * sweeps[:, None] * t**2 / width)
    delays = np.array([4, 28, 53, 88])
    velocities = np.array([3, -2, 1, -4])  # Range bins per frame.
    frames = 6

    with (ar.Array((looks, samples, bins), np.complex64) as bank,
          ar.Array((looks, bins), np.complex64) as targets,
          ar.Array((looks, samples), np.complex64) as echoes,
          ar.Array((looks, bins), np.complex64) as profile):
        bank.numpy().fill(0)
        for delay in range(bins):
            bank.numpy()[:, delay:delay + width, delay] = pulses
        with ar.capture() as graph:
            # The host supplies fresh receiver noise in echoes before each replay.
            ar.gemv(bank, targets, echoes, beta=1)
            ar.gemv(bank, echoes, profile, adjoint=True, alpha=1 / width)
        try:
            for frame in range(frames):
                truth = delays + frame * velocities
                scene = np.zeros((looks, bins), dtype=np.complex128)
                scene[np.arange(looks), truth] = np.exp(1j * (.3 * frame + sweeps))
                # A weaker reflector makes the strongest-peak test nontrivial.
                scene[np.arange(looks), (truth + 23) % bins] = .3j
                noise = .04 * (rng.normal(size=echoes.shape) + 1j * rng.normal(size=echoes.shape))
                targets.numpy()[:] = scene
                echoes.numpy()[:] = noise
                graph.replay()
                ar.synchronize()

                # Independent time-domain reference without a delay matrix.
                expected = noise + np.stack([np.convolve(row, pulse)
                                             for row, pulse in zip(scene, pulses)])
                matched = np.stack([np.correlate(row, pulse, mode='valid')
                                    for row, pulse in zip(expected, pulses)]) / width
                np.testing.assert_allclose(echoes.numpy(), expected, atol=2.e-6, rtol=3.e-6)
                np.testing.assert_allclose(profile.numpy(), matched, atol=2.e-6, rtol=3.e-6)
                peaks = np.argmax(np.abs(profile.numpy()), axis=1)
                np.testing.assert_array_equal(peaks, truth)
                ranges = ', '.join(f'{p * meters_per_bin:.1f}' for p in peaks)
                print(f'Frame {frame + 1} peak ranges (m)  {ranges}')
        finally:
            graph.close()


if __name__ == '__main__':
    main()
