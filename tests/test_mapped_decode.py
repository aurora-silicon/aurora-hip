"""Compare independent sequence cursors and sliding attention with FP64 history."""
import unittest

import numpy as np

import aurora_array as ar
from aurora_decode import decode, greedy


class Decode(unittest.TestCase):
    def array(self, shape, dtype=np.float32):
        return self.enterContext(ar.Array(shape, dtype))

    def buffers(self, batch, heads, kv, capacity, width):
        q = self.array((batch, heads, width))
        k = self.array((batch, kv, width))
        kc = self.array((batch, kv, capacity, width))
        return q, k, self.array(k.shape), kc, self.array(kc.shape), self.array(batch, np.int32), self.array(q.shape)

    def test_sliding(self):
        rng = np.random.default_rng(303)
        for capacity, width, pairs in ((1, 7, 0), (67, 65, 17), (131, 256, 128)):
            q, k, v, kc, vc, pos, out = self.buffers(2, 6, 2, capacity, width)
            pos.numpy().fill(0)
            kc.numpy().fill(np.nan)
            vc.numpy().fill(np.nan)
            freq = self.array(pairs) if pairs else None
            omega = np.geomspace(1, 1.e-4, pairs).astype(np.float32)
            if pairs:
                freq.numpy()[:] = omega
            with ar.capture() as graph:
                decode(q, k, v, kc, vc, pos, out, frequencies=freq)
            self.addCleanup(graph.close)
            histories = [[], []]
            for step in range(capacity + 5):
                if step == 1:
                    pos.numpy()[1] = -1
                if step == 3:
                    pos.numpy()[1] = 1
                for buf in q, k, v:
                    buf.numpy()[:] = rng.normal(size=buf.shape)
                graph.replay()
                ar.synchronize()
                for lane, hist in enumerate(histories):
                    if lane and step in (1, 2):
                        self.assertEqual(pos.numpy()[lane], -1)
                        np.testing.assert_array_equal(out.numpy()[lane], 0)
                        continue
                    def rotate(buf):
                        a = buf.numpy()[lane].astype(np.float64)
                        phase = np.exp(1j * (len(hist) * omega).astype(np.float64))
                        z = (a[:, :2*pairs:2] + 1j * a[:, 1:2*pairs:2]) * phase
                        a[:, :2*pairs:2], a[:, 1:2*pairs:2] = z.real, z.imag
                        return a
                    query, key = rotate(q), rotate(k)
                    hist.append((key, v.numpy()[lane].copy()))
                    self.assertEqual(pos.numpy()[lane], len(hist))
                    if step < 4 or step % 31 == 0 or step >= capacity - 2:
                        keys, vals = (np.stack(a, 1).repeat(3, axis=0)
                                      for a in zip(*hist[-capacity:]))
                        scores = (query[:, None] * keys).sum(-1) / np.sqrt(width)
                        p = np.exp(scores - scores.max(-1, keepdims=True))
                        ref = (p[..., None] * vals).sum(1) / p.sum(1, keepdims=True)
                        np.testing.assert_allclose(out.numpy()[lane], ref, atol=5.e-6, rtol=3.e-5)
            pos.numpy()[:] = [0, 2**31 - 1]
            graph.replay()
            ar.synchronize()
            np.testing.assert_array_equal(pos.numpy(), [1, 2**31 - 1])
            np.testing.assert_array_equal(out.numpy()[1], 0)
            np.testing.assert_array_equal(out.numpy()[0], v.numpy()[0].repeat(3, axis=0))

    def test_queued(self):
        args = self.buffers(3, 4, 1, 7, 13)
        q, k, v, kc, vc, pos, out = args
        q.numpy().fill(1)
        k.numpy().fill(-1)
        v.numpy().fill(3)
        pos.numpy().fill(0)
        with self.assertRaisesRegex(RuntimeError, 'hipDeviceSynchronize'):
            with ar.capture():
                ar.synchronize()
        with ar.capture() as graph:
            decode(*args, scale=0)
        self.addCleanup(graph.close)
        for _ in range(23):
            graph.replay()
        ar.synchronize()
        np.testing.assert_array_equal(pos.numpy(), 23)
        np.testing.assert_allclose(out.numpy(), 3, rtol=2.e-7)
        np.testing.assert_array_equal(vc.numpy(), 3)

    def test_greedy(self):
        logits, embeds = self.array((5, 259)), self.array((259, 137))
        pos, ids = self.array(5, np.int32), self.array((5, 3), np.int32)
        dst = self.array((5, 137))
        logits.numpy().fill(-np.inf)
        logits.numpy()[0, [127, 128]] = -2
        logits.numpy()[1, 258] = np.inf
        logits.numpy()[2].fill(np.nan)
        embeds.numpy()[:] = np.arange(259)[:, None]
        pos.numpy()[:] = [1, 3, 2, -1, 4]
        ids.numpy().fill(-1)
        dst.numpy().fill(-1)
        greedy(logits, embeds, pos, ids, dst)
        ar.synchronize()
        ref = np.full((5, 3), -1)
        ref[[0, 1, 2], [0, 2, 1]] = [127, 258, 0]
        np.testing.assert_array_equal(ids.numpy(), ref)
        np.testing.assert_array_equal(dst.numpy(), np.repeat([[127], [258], [0], [-1], [-1]], 137, 1))
        with self.assertRaises(ValueError):
            greedy(logits, embeds, pos, ids, logits)

    def test_invalid(self):
        args = self.buffers(1, 4, 2, 8, 16)
        with self.assertRaises(ValueError):
            decode(*args, frequencies=self.array(9))
        with self.assertRaises(ValueError):
            decode(*args[:-1], args[0])
        with self.assertRaises(ValueError):
            decode(*self.buffers(2, 5, 2, 9, 8))
        with self.assertRaises(ValueError):
            decode(*self.buffers(1, 2, 2, 1, 257))


if __name__ == '__main__':
    unittest.main()
