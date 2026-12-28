"""Mapped Philox fills, graph replay, and comparison with CPU transforms."""
import unittest

import numpy as np

import aurora_array as ar
from aurora_rand import Generator


class MappedRand(unittest.TestCase):
    def array(self, shape, dtype=np.float32):
        return self.enterContext(ar.Array(shape, dtype))

    def test_words(self):
        signed = self.array((2, 2), np.int32)
        unsigned = self.array(4, np.uint32)
        known = [0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8]
        with Generator() as g:
            self.assertIs(g.words(signed), signed)
            g.set_offset(0)
            g.words(unsigned)
        ar.synchronize()
        np.testing.assert_array_equal(unsigned.numpy(), known)
        np.testing.assert_array_equal(signed.numpy().view(np.uint32).ravel(), known)

    def test_distributions(self):
        seed, offset = 0xdead1234abcd0001, (1 << 34) - 3
        shape = (9, 114)
        raw = self.array(shape, np.uint32)
        u, normal, lognormal = (self.array(shape) for _ in range(3))
        with Generator(seed, offset) as g:
            g.words(raw)
            g.set_seed(seed)
            self.assertIs(g.uniform(u), u)
            g.set_offset(offset)
            self.assertIs(g.normal(normal, -0.25, 0.75), normal)
            g.set_offset(offset)
            self.assertIs(g.lognormal(lognormal, -0.25, 0.75), lognormal)
        ar.synchronize()
        uniforms = ((raw.numpy() >> 8).astype(np.float64) + 1) / 2**24
        np.testing.assert_array_equal(u.numpy(), uniforms)
        pairs = uniforms.reshape(-1, 2)
        radius = 0.75 * np.sqrt(-2 * np.log(pairs[:, 0]))
        angle = 2 * np.pi * pairs[:, 1]
        expected = np.stack((radius * np.cos(angle), radius * np.sin(angle)), axis=1)
        expected = expected.reshape(shape) - 0.25
        np.testing.assert_allclose(normal.numpy(), expected, atol=5e-5)
        np.testing.assert_allclose(lognormal.numpy(), np.exp(expected), rtol=5e-5)

    def test_graph(self):
        tmp, result, following = self.array(34), self.array(34), self.array(34)
        reference = self.array(68)
        with Generator(123, 5) as g:
            g.uniform(reference)
            g.set_offset(5)
            with ar.capture() as graph:
                g.uniform(tmp)
                ar.copy(tmp, result)
                ar.scal(2, result)
            self.addCleanup(graph.close)
            g.uniform(following)
        tmp.close()
        ar.synchronize()
        np.testing.assert_array_equal(following.numpy(), reference.numpy()[34:])
        for _ in range(2):
            result.numpy().fill(-1)
            graph.replay()
            ar.synchronize()
            np.testing.assert_array_equal(result.numpy(), 2 * reference.numpy()[:34])

    def test_invalid_and_exhausted(self):
        g = self.enterContext(Generator())
        odd = self.array(3)
        x = self.array(4)
        word = self.array(1, np.int32)
        for bad in (-1, 2**64):
            with self.assertRaises(ValueError):
                g.set_seed(bad)
            with self.assertRaises(ValueError):
                g.set_offset(bad)
        with self.assertRaises(TypeError):
            g.words(x)
        with self.assertRaises(TypeError):
            g.uniform(word)
        for fill in (g.normal, g.lognormal):
            with self.assertRaises(ValueError):
                fill(odd)
            for mu, sigma in [(np.nan, 0), (0, -1), (0, np.inf), (1e50, 1)]:
                with self.assertRaises(ValueError):
                    fill(x, mu, sigma)
        g.set_offset(2**64 - 1)
        g.words(word)
        with self.assertRaises(RuntimeError):
            g.words(word)
        g.set_offset(0)
        g.lognormal(x, 0, 0)
        ar.synchronize()
        np.testing.assert_array_equal(x.numpy(), 1)
        g.close()
        g.close()
        with self.assertRaisesRegex(RuntimeError, 'closed'):
            g.uniform(x)


if __name__ == '__main__':
    unittest.main()
