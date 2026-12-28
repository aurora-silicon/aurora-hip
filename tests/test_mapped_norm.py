"""Capture a chain of normalization passes and verify all saved statistics."""
import unittest

import numpy as np

import aurora_array as ar
from aurora_norm import normalize


class Norm(unittest.TestCase):
    def array(self, shape):
        return self.enterContext(ar.Array(shape))

    def test_graph(self):
        shape = (7, 3, 103)
        x, temp, out = (self.array(shape) for _ in range(3))
        weight, bias = self.array(shape[1:]), self.array(shape[1:])
        gain = self.array(103)
        inv, mean, rms = self.array(7), self.array(7), self.array(21)
        rng = np.random.default_rng(672)
        with ar.capture() as graph:
            normalize(x, weight, temp, inv, bias=bias, mean=mean)
            normalize(temp, gain, out, rms, eps=.003)
        self.addCleanup(graph.close)
        temp.close()
        for _ in range(3):
            for a in (x, weight, bias, gain):
                a.numpy()[:] = rng.normal(size=a.shape)
            x.numpy()[0].fill(.25)
            data = x.numpy().astype(np.float64)
            mu = data.mean((1, 2))
            r = (data.var((1, 2)) + 1.e-5) ** -.5
            y = (data - mu[:, None, None]) * r[:, None, None] * weight.numpy() + bias.numpy()
            s = ((y * y).mean(2) + .003) ** -.5
            expected = y * s[:, :, None] * gain.numpy()
            graph.replay()
            for a, ref in ((mean, mu), (inv, r), (rms, s.ravel()), (out, expected)):
                np.testing.assert_allclose(np.from_dlpack(a), ref, atol=4.e-6, rtol=5.e-6)

    def test_more_rows_than_workgroups(self):
        # Groups zero and one must reset shared reductions for a second row.
        rows = 65537
        x, out = self.array((rows, 4)), self.array((rows, 4))
        mean, inv = self.array(rows), self.array(rows)
        weight, bias = self.array(4), self.array(4)
        weight.numpy().fill(1)
        bias.numpy().fill(0)
        center = np.arange(rows, dtype=np.float32) + 131072
        deviation = np.array([-3, -1, 1, 3], dtype=np.float32) * .03125
        data = center[:, None] + deviation
        data[-2:] = center[-2:, None] - 2 * deviation
        x.numpy()[:] = data
        normalize(x, weight, out, inv, bias=bias, mean=mean)
        ar.synchronize()
        np.testing.assert_array_equal(mean.numpy(), center)
        delta = data.astype(np.float64) - center[:, None]
        expected = (np.mean(delta ** 2, axis=1) + 1.e-5) ** -.5
        np.testing.assert_allclose(inv.numpy(), expected, rtol=1.e-6)
        np.testing.assert_allclose(out.numpy(), delta * expected[:, None], rtol=1.e-6)

    def test_invalid(self):
        x, w, y, r = map(self.array, ((3, 7), 7, (3, 7), 3))
        for args in ((x, w, x, r), (x, r, y, w), (x, w, y, w)):
            with self.assertRaises(ValueError):
                normalize(*args)
        with self.assertRaises(ValueError):
            normalize(x, w, y, r, mean=r)
        with self.assertRaises(ValueError):
            normalize(x, w, y, r, eps=0)


if __name__ == '__main__':
    unittest.main()
