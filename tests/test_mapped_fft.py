"""Compare mapped and captured hipFFT operations against NumPy."""
import unittest

import numpy as np

import aurora_array as ar
from aurora_fft import fft


class MappedFFT(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(144)

    def test_complex(self):
        for shape, dimensions in [((1,), 1), ((3, 7, 64), 1), ((16, 32), 2), ((3, 4, 8, 16), 2),
                                  ((4, 8, 16), 3), ((3, 4, 8, 16), 3)]:
            with ar.Array(shape, np.complex64) as x, ar.Array(shape, np.complex64) as y:
                x.numpy()[:] = self.rng.normal(size=shape) + 1j * self.rng.normal(size=shape)
                axes = tuple(range(-dimensions, 0))
                ref = np.fft.fftn(x.numpy().astype(np.complex128), axes=axes)
                fft(x, y, dimensions=dimensions)
                np.testing.assert_allclose(np.from_dlpack(y), ref, atol=3.e-5, rtol=3.e-5)
                fft(y, y, inverse=True, dimensions=dimensions)
                ar.synchronize()
                np.testing.assert_allclose(y.numpy() / np.prod(shape[-dimensions:]), x.numpy(),
                                           atol=3.e-6, rtol=3.e-6)

    def test_real_replay(self):
        for shape, dims in [((3, 1), 1), ((3, 5, 128), 1), ((8, 32), 2), ((3, 8, 32), 2), ((5, 8, 1), 2),
                            ((4, 8, 16), 3), ((2, 4, 8, 16), 3), ((3, 8, 4, 1), 3)]:
            bins = (*shape[:-1], shape[-1] // 2 + 1)
            with ar.Array(shape) as x, ar.Array(bins, np.complex64) as f, ar.Array(shape) as y:
                with ar.capture() as graph:
                    fft(x, f, dimensions=dims)
                    fft(f, y, inverse=True, dimensions=dims)
                    ar.scal(1 / np.prod(shape[-dims:]), y)
                f.close()
                for _ in range(3):
                    x.numpy()[:] = self.rng.normal(size=shape)
                    graph.replay()
                    np.testing.assert_allclose(np.from_dlpack(y), x.numpy(), atol=3.e-6, rtol=3.e-6)
                graph.close()

    def test_spectral_gram(self):
        for batch in [(), (3,)]:
            shape = (*batch, 7, 128)
            with ar.Array(shape, np.complex64) as x, ar.Array(shape, np.complex64) as spectra, \
                    ar.Array((*batch, 7, 7), np.complex64) as gram:
                with ar.capture() as graph:
                    fft(x, spectra)
                    ar.gemm(spectra, spectra, gram, adjoint_b=True,
                            alpha=(1 + 0.25j) / 128, beta=-0.5j)
                spectra.close()
                gram.numpy().fill(1)
                for _ in range(3):
                    x.numpy()[:] = self.rng.normal(size=shape) + 1j * self.rng.normal(size=shape)
                    z = x.numpy().astype(np.complex128)
                    ref = (1 + 0.25j) * (z @ z.conj().swapaxes(-1, -2)) - 0.5j * gram.numpy()
                    graph.replay()
                    np.testing.assert_allclose(np.from_dlpack(gram), ref, atol=6.e-5, rtol=4.e-6)
                graph.close()
                with self.assertRaisesRegex(ValueError, 'adjoint'):
                    ar.gemm(x, x, gram, transpose_b=True, adjoint_b=True)

    def test_complex_vectors(self):
        shape = (3, 5, 71)
        with ar.Array(shape, np.complex64) as x, ar.Array(shape, np.complex64) as y:
            with ar.capture() as graph:
                ar.scal(.5 + .75j, x)
                ar.axpy(-.25j, x, y)
            self.addCleanup(graph.close)
            for _ in range(3):
                for buf in (x, y):
                    buf.numpy()[:] = self.rng.normal(size=shape) + 1j * self.rng.normal(size=shape)
                a = x.numpy().astype(np.complex128) * (.5 + .75j)
                b = y.numpy().astype(np.complex128) - .25j * a
                graph.replay()
                ar.synchronize()
                np.testing.assert_allclose(x.numpy(), a, atol=5e-7)
                np.testing.assert_allclose(y.numpy(), b, atol=5e-7)
                np.testing.assert_allclose(ar.dot(x, y), (a * b).sum(), atol=5e-5, rtol=3e-6)
                np.testing.assert_allclose(ar.dot(x, y, conjugate=True), np.vdot(a, b),
                                           atol=5e-5, rtol=3e-6)
                np.testing.assert_allclose(ar.nrm2(x), np.linalg.norm(a), rtol=3e-6)

    def test_invalid(self):
        with ar.Array(5) as x, ar.Array(3, np.complex64) as f:
            with self.assertRaisesRegex(ValueError, 'powers'):
                fft(x, f)
            with self.assertRaisesRegex(ValueError, '2D'):
                fft(x, f, dimensions=2)
            with self.assertRaises(TypeError):
                fft(x, f, inverse=True)
            with ar.Array(4, np.complex64) as other, self.assertRaises(ValueError):
                fft(f, other)


if __name__ == '__main__':
    unittest.main()
