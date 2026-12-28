"""Independent signed nibble and quantization checks for packed GPU projection."""
import unittest

import numpy as np

import aurora_array as ar
from aurora_decode import pack_q4, linear_q4


class Projection(unittest.TestCase):
    def array(self, host):
        buf = self.enterContext(ar.Array(host.shape, host.dtype))
        buf.numpy()[:] = host
        return buf

    def test_format(self):
        weights = np.array([-7, -6, -1, 0, 1, 2, 6, 7, -3], np.float32)[:, None]
        words, scales = pack_q4(weights)
        np.testing.assert_array_equal(words[:, 0], [0x76210FA9, 13])
        np.testing.assert_array_equal(scales, 1)
        for bad in (weights.astype(np.float64), weights[:0], weights.ravel(), weights * np.nan):
            with self.assertRaises(ValueError):
                pack_q4(bad)

    def test_replay(self):
        rng = np.random.default_rng(410)
        for inner, cols in ((1, 1), (7, 65), (32, 64), (33, 127), (259, 257)):
            a = rng.normal(size=(inner, cols)).astype(np.float32)
            a[:32, 0] = 0
            words, scales = pack_q4(a)
            p, s = self.array(words), self.array(scales)
            x = self.array(np.ones((3, inner), np.float32))
            y = self.array(np.full((3, cols), np.nan, np.float32))
            with ar.capture() as graph:
                linear_q4(x, p, s, y)
                linear_q4(x, p, s, y, beta=-.25)
            self.addCleanup(graph.close)
            for i in range(2):
                if i:
                    # All sixteen codes are legal, including the extra negative
                    # code that symmetric quantization never produces.
                    p.numpy()[:] = rng.integers(2**32, size=p.shape, dtype=np.uint32)
                    s.numpy()[:] = rng.uniform(.01, .4, size=s.shape)
                x.numpy()[:] = rng.normal(size=x.shape)
                graph.replay()
                ar.synchronize()
                r = np.arange(inner)
                codes = (p.numpy()[r//8].astype(np.int64) >> ((r % 8) * 4)[:, None]) & 15
                weight = np.where(codes < 8, codes, codes - 16) * s.numpy()[r//32]
                if not i:
                    self.assertTrue(np.all(np.abs(weight - a) <= .50001 * scales[r//32]))
                ref = .75 * (x.numpy().astype(np.float64) @ weight)
                np.testing.assert_allclose(y.numpy(), ref, atol=2.e-5, rtol=1.e-5)

    def test_wide_projection(self):
        # Several thousand inputs exercise accumulation across a long row.
        # Use powers of two and small integers so every partial is exact.
        inner, cols = 4099, 1025
        rng = np.random.default_rng(902)
        src = rng.integers(-8, 9, (3, inner), dtype=np.int32).astype(np.float32)
        weights = rng.integers(-7, 8, (inner, cols), dtype=np.int8).astype(np.float32)
        weights[::32] = 7
        weights *= np.exp2((np.arange(inner) // 32 % 4) - 3)[:, None]
        words, scales = pack_q4(weights)
        x, p, s = map(self.array, (src, words, scales))
        y = self.array(np.full((3, cols), np.nan, np.float32))
        linear_q4(x, p, s, y)
        ar.synchronize()
        np.testing.assert_array_equal(y.numpy(), src.astype(np.float64) @ weights)

    def test_invalid(self):
        x = self.array(np.ones((2, 33), np.float32))
        p, s = map(self.array, pack_q4(np.ones((33, 33), np.float32)))
        y = self.array(x.numpy())
        for args in ((x, p, s, x), (x, p, s, s), (x, p, self.array(np.ones((1, 33), np.float32)), y), (x, p, s, y, np.inf)):
            with self.assertRaises(ValueError):
                linear_q4(*args[:4], beta=args[-1] if len(args) == 5 else 0)
        with self.assertRaises(TypeError):
            linear_q4(x, s, s, y)


if __name__ == '__main__':
    unittest.main()
