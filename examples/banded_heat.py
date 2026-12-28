"""Diffuse heat on an insulated plate using a replayed symmetric band operator."""
import numpy as np

import aurora_array as ar


def pack_step(bands, height, width, rate):
    """Build the lower band of I - rate * grid Laplacian, with no exterior edges."""
    # Flatten in row-major order. A cell's right and lower neighbors are
    # one and width positions ahead. Omit the wrap between successive rows.
    row, col = np.divmod(np.arange(height * width), width)
    degree = ((row > 0).astype(int) + (row + 1 < height) + (col > 0) + (col + 1 < width))
    bands.fill(0)
    bands[:, 0] = 1 - rate * degree
    bands[col + 1 < width, 1] = rate
    bands[row + 1 < height, width] = rate


def exact(height, width, rate, steps):
    """Evolve a superposition of discrete cosine modes directly in FP64."""
    y = (np.arange(height) + .5) * np.pi / height
    x = (np.arange(width) + .5) * np.pi / width
    result = np.full((height, width), 20.)
    for ky, kx, amplitude in [(1, 0, 5.), (0, 2, 3.), (3, 4, -2.)]:
        eigenvalue = 4 * (np.sin(ky * np.pi / (2 * height)) ** 2
                          + np.sin(kx * np.pi / (2 * width)) ** 2)
        mode = np.outer(np.cos(ky * y), np.cos(kx * x))
        result += amplitude * (1 - rate * eigenvalue) ** steps * mode
    return result


def main():
    height, width = 23, 17
    n = height * width
    # Two explicit steps return the current state to the same mapped vector.
    with ar.Array((n, width + 1)) as bands, ar.Array(n) as temp, ar.Array(n) as scratch:
        with ar.capture() as graph:
            ar.sbmv(bands, temp, scratch, bandwidth=width)
            ar.sbmv(bands, scratch, temp, bandwidth=width)
        try:
            for rate in (.125, .1875):
                pack_step(bands.numpy(), height, width, rate)
                current = temp.numpy().reshape(height, width)
                current[:] = exact(height, width, rate, 0)
                initial_mean = current.mean(dtype=np.float64)
                contrast = current.std(dtype=np.float64)
                steps = 0
                for checkpoint in (2, 16, 64):
                    for _ in range((checkpoint - steps) // 2):
                        graph.replay()
                    ar.synchronize()
                    steps = checkpoint
                    expected = exact(height, width, rate, steps)
                    np.testing.assert_allclose(current, expected, rtol=0, atol=8.e-5)
                    np.testing.assert_allclose(current.mean(dtype=np.float64), initial_mean,
                                               rtol=0, atol=1.e-5)
                    spread = current.std(dtype=np.float64)
                    if not spread < contrast:
                        raise AssertionError('temperature contrast did not decrease')
                    contrast = spread
                error = np.max(np.abs(current - expected))
                print(f'Heat diffusion, rate {rate}, {steps} steps, '
                      f'max error {error:.3g}, final standard deviation {contrast:.4f}')
        finally:
            graph.close()


if __name__ == '__main__':
    main()
