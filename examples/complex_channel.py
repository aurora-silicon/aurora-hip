"""Estimate a multi-antenna channel from streaming orthogonal pilot symbols."""
from contextlib import ExitStack

import numpy as np

import aurora_array as ar


def main():
    rng = np.random.default_rng(173)
    transmit, receive, steps, block = 13, 9, 48, 8

    def noise(shape):
        return rng.normal(size=shape) + 1j * rng.normal(size=shape)

    channel = noise((transmit, receive)) / np.sqrt(2 * transmit)
    # Distinct Fourier tones give P.H @ P = steps * I. For R = P @ H + noise,
    # the full least-squares estimate is the sum of per-symbol updates / steps.
    pilots = np.exp(2j * np.pi * np.outer(np.arange(steps), np.arange(transmit)) / steps)
    received = pilots @ channel + .01 * noise((steps, receive))
    reference = np.linalg.lstsq(pilots, received, rcond=None)[0]

    with ExitStack() as stack:
        def allocate(shape):
            return stack.enter_context(ar.Array(shape, np.complex64))

        estimate = allocate(channel.shape)
        estimate.numpy().fill(0)
        pairs = [(allocate(transmit), allocate(receive)) for _ in range(block)]
        symbol, prediction = allocate(transmit), allocate(receive)
        with ar.capture() as graph:
            for x, y in pairs:
                ar.ger(x, y, estimate, conjugate=True, alpha=1 / steps)
            ar.gemv(estimate, symbol, prediction, transpose=True)
        stack.callback(graph.close)

        for start in range(0, steps, block):
            for i, (x, y) in enumerate(pairs, start):
                x.numpy()[:] = pilots[i]
                y.numpy()[:] = received[i]
            probe = (1j) ** rng.integers(0, 4, transmit)
            symbol.numpy()[:] = probe
            graph.replay()
            ar.synchronize()

            # Check the contribution so far with the full training denominator.
            end = start + block
            partial = pilots[:end].conj().T @ received[:end] / steps
            np.testing.assert_allclose(estimate.numpy(), partial, atol=2.e-6, rtol=3.e-6)
            np.testing.assert_allclose(prediction.numpy(), probe @ partial, atol=3.e-6, rtol=4.e-6)

        np.testing.assert_allclose(estimate.numpy(), reference, atol=2.e-6, rtol=3.e-6)
        error = np.linalg.norm(estimate.numpy() - channel) / np.linalg.norm(channel)
        print(f'{transmit} transmitters, {receive} receivers, {steps} pilots, '
              f'relative channel error {error:.3%}')


if __name__ == '__main__':
    main()
