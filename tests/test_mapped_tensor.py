"""Reference checks for broadcast operations and captured attention."""
import unittest
from unittest.mock import patch

import numpy as np

import aurora_array as ar
from aurora_tensor import binary, softmax, softmax_backward, attention, attention_backward


class Tensor(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(151)

    def array(self, shape):
        return self.enterContext(ar.Array(shape))

    def fill(self, a):
        a.numpy()[:] = self.rng.normal(size=a.shape)
        return a.numpy().astype(np.float64)

    def check(self, a, ref):
        np.testing.assert_allclose(np.from_dlpack(a), ref, atol=3.e-6, rtol=1.e-5)

    def test_binary(self):
        a = self.array((2, 3, 5, 7))
        b = self.array((3, 1, 7))
        c = self.array(a.shape)
        x, y = self.fill(a), self.fill(b)
        for op, fn in [('add', np.add), ('mul', np.multiply), ('min', np.minimum), ('max', np.maximum)]:
            old = self.fill(c)
            self.assertIs(binary(a, b, c, op, alpha=-.5, other=2, beta=.25), c)
            self.check(c, fn(-.5 * x, 2 * y) + .25 * old)
        binary(a, b, a, 'mul')
        self.check(a, x * y)

    def test_softmax(self):
        shape = (2, 3, 257)
        x, y, dy, dx = (self.array(shape) for _ in range(4))
        v, grad = self.fill(x), self.fill(dy)
        v -= v.max(-1, keepdims=True)
        logp = v - np.log(np.exp(v).sum(-1, keepdims=True))
        p = np.exp(logp)
        for log in (False, True):
            softmax(x, y, log=log)
            softmax_backward(dy, y, dx, log=log)
            self.check(y, logp if log else p)
            self.check(dx, grad - p * grad.sum(-1, keepdims=True) if log else
                       p * (grad - (p * grad).sum(-1, keepdims=True)))

    def test_attention(self):
        for batch, scale in [((), None), ((6,), .37)]:
            q, k, v, p, y = (self.array(batch + shape) for shape in
                             ((11, 7), (17, 7), (17, 9), (11, 17), (11, 9)))
            dq, dk, dv, ds, dy = (self.array(t.shape) for t in (q, k, v, p, y))
            mask = self.array((11, 17))
            with ar.capture() as graph:
                attention(q, k, v, p, y, bias=mask, scale=scale)
                attention_backward(dy, q, k, v, p, dq, dk, dv, ds, scale=scale)
            self.addCleanup(graph.close)
            for causal in (False, True):
                a, b, c, g = map(self.fill, (q, k, v, dy))
                bias = self.fill(mask)
                if causal:
                    bias[np.triu_indices(11, k=1, m=17)] = -np.inf
                    mask.numpy()[:] = bias
                with patch.object(ar.Array, 'numpy', side_effect=AssertionError('host access')):
                    graph.replay()
                factor = .37 if scale else 7 ** -.5
                scores = (a @ b.swapaxes(-1, -2)) * factor + bias
                prob = np.exp(scores - scores.max(-1, keepdims=True))
                prob /= prob.sum(-1, keepdims=True)
                dp = g @ c.swapaxes(-1, -2)
                grad = prob * (dp - (prob * dp).sum(-1, keepdims=True))
                self.check(p, prob)
                self.check(y, prob @ c)
                self.check(ds, grad)
                self.check(dq, factor * (grad @ b))
                self.check(dk, factor * (grad.swapaxes(-1, -2) @ a))
                self.check(dv, prob.swapaxes(-1, -2) @ g)

    def test_invalid(self):
        x, y, z = (self.array((3, 3)) for _ in range(3))
        with self.assertRaises(ValueError):
            attention(x, x, x, y, z, bias=self.array(4))
        with self.assertRaises(ValueError):
            attention(x, x, x, z, z)
        with self.assertRaises(ValueError):
            attention_backward(y, x, x, x, z, y, y, y, y)
        with self.assertRaises(ValueError):
            attention(x, x, x, y, z, scale=np.inf)
        with self.assertRaises(TypeError):
            binary(x, self.enterContext(ar.Array(3, np.int32)), z)


if __name__ == '__main__':
    unittest.main()
