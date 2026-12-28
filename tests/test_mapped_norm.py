"""Capture a chain of normalization passes and verify all saved statistics."""
import math
import unittest

import numpy as np

import aurora_array as ar
from aurora_norm import activate, activate_backward, lrn, lrn_backward, normalize, normalize_backward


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

    def test_backward_graph(self):
        rng = np.random.default_rng(327)
        shape = (2, 5, 3, 57)
        x, y, dy, dx = (self.array(shape) for _ in range(4))
        w, bias, dw, db = (self.array(shape[2:]) for _ in range(4))
        inv, mean = self.array(10), self.array(10)
        for layer in (False, True):
            with ar.capture() as graph:
                normalize(x, w, y, inv, **({'bias': bias, 'mean': mean} if layer else {}))
                grads = normalize_backward(dy, x, w, inv, dx, dw,
                                           **({'mean': mean, 'db': db} if layer else {}))
            self.addCleanup(graph.close)
            self.assertEqual(grads, (dx, dw, db) if layer else (dx, dw))
            for _ in range(2):
                for a in (x, dy, w, bias):
                    a.numpy()[:] = rng.normal(size=a.shape)
                data = x.numpy().astype(np.float64).reshape(10, -1)
                grad = dy.numpy().astype(np.float64).reshape(10, -1)
                if layer:
                    data -= data.mean(1, keepdims=True)
                r = (np.mean(data ** 2, axis=1, keepdims=True) + 1.e-5) ** -.5
                z = data * r
                weighted = grad * w.numpy().ravel()
                projected = weighted - z * (weighted * z).mean(1, keepdims=True)
                if layer:
                    projected -= weighted.mean(1, keepdims=True)
                refs = [(dx, projected * r), (dw, (grad * z).sum(0))]
                if layer:
                    refs.append((db, grad.sum(0)))
                graph.replay()
                ar.synchronize()
                for arr, expected in refs:
                    np.testing.assert_allclose(arr.numpy(), expected.reshape(arr.shape),
                                               rtol=8.e-6, atol=8.e-6)

    def test_lrn_inference(self):
        x, out = self.array((2, 3, 5, 7)), self.array((2, 3, 5, 7))
        x.numpy()[:] = np.linspace(-3, 3, x.numpy().size).reshape(x.shape)
        data = x.numpy().astype(np.float64)
        # All three channels lie inside every five-wide window.
        denom = 1 + (1.e-4 / 5) * np.sum(data ** 2, axis=1, keepdims=True)
        self.assertIs(lrn(x, out), out)
        ar.synchronize()
        np.testing.assert_allclose(out.numpy(), data * denom ** -.75, rtol=3.e-6, atol=1.e-6)

    def test_lrn_graph(self):
        shape = (2, 7, 3, 13)
        x, y, dy, dx = (self.array(shape) for _ in range(4))
        rng = np.random.default_rng(947)
        channels = np.arange(shape[1])
        for width in (1, 5, 17):
            saved = self.array(shape)
            opts = dict(window=width, alpha=.375, beta=.625, k=1.25)
            with ar.capture() as graph:
                self.assertIs(lrn(x, y, saved, **opts), y)
                self.assertIs(lrn_backward(dy, x, y, dx, saved, **opts), dx)
            self.addCleanup(graph.close)
            saved.close()
            # Compute all channel neighborhoods with a dense matrix. Its
            # transpose scatters contributions from outputs to input channels.
            neighbors = np.abs(channels[:, None] - channels) <= width // 2
            coeff = opts['alpha'] / width
            for _ in range(2):
                x.numpy()[:] = rng.normal(size=shape)
                dy.numpy()[:] = rng.normal(size=shape)
                y.numpy().fill(np.nan)
                dx.numpy().fill(np.nan)
                values, grad = (a.numpy().astype(np.float64) for a in (x, dy))
                denom = opts['k'] + coeff * np.einsum('ij,njhw->nihw', neighbors, values ** 2)
                factor = denom ** -opts['beta']
                expected = values * factor
                cross = np.einsum('ij,nihw->njhw', neighbors, grad * expected / denom)
                derivative = grad * factor - (2 * coeff * opts['beta']) * values * cross
                graph.replay()
                ar.synchronize()
                np.testing.assert_allclose(y.numpy(), expected, rtol=6.e-6, atol=2.e-6)
                np.testing.assert_allclose(dx.numpy(), derivative, rtol=8.e-6, atol=3.e-6)

    def test_lrn_invalid(self):
        shape = (2, 3, 4, 5)
        x, y, dy, dx, saved = (self.array(shape) for _ in range(5))
        wrong = self.array((2, 3, 5, 4))
        flat = self.array(120)
        integer = self.enterContext(ar.Array(shape, np.int32))
        for opts in ({'window': 0}, {'window': 4}, {'window': -1}, {'window': 2**32 + 1},
                     {'alpha': -1}, {'beta': -1}, {'k': 0}, {'k': 1.e-60},
                     {'alpha': np.nan}, {'beta': np.inf}, {'k': 1.e50}):
            with self.assertRaises(ValueError):
                lrn(x, y, **opts)
        for args in ((x, x), (x, y, x), (x, y, y), (x, y, wrong), (x, wrong), (flat, saved)):
            with self.assertRaises(ValueError):
                lrn(*args)
        with self.assertRaises(TypeError):
            lrn(x, y, integer)
        for args in ((dy, x, y, dx, dx), (dy, x, y, dy, saved), (dy, x, y, dx, x),
                     (dy, x, y, dx, wrong), (wrong, x, y, dx, saved)):
            with self.assertRaises(ValueError):
                lrn_backward(*args)
        with self.assertRaises(TypeError):
            lrn_backward(dy, x, y, dx, None)
        with self.assertRaises(TypeError):
            lrn_backward(integer, x, y, dx, saved)

    def test_activation_graph(self):
        shape = (5, 57)
        x, y, dy, dx = (self.array(shape) for _ in range(4))
        rng = np.random.default_rng(743)
        for mode in ('silu', 'gelu', 'gelu_tanh', 'relu'):
            with ar.capture() as graph:
                self.assertIs(activate(x, y, mode), y)
                self.assertIs(activate_backward(dy, x, y, dx, mode), dx)
            self.addCleanup(graph.close)
            for _ in range(2):
                x.numpy()[:] = rng.uniform(-6, 6, size=shape)
                x.numpy()[0, :3] = [-20, 0, 20]
                dy.numpy()[:] = rng.normal(size=shape)
                v = x.numpy().astype(np.float64)
                if mode == 'silu':
                    gate = 1 / (1 + np.exp(-v))
                    slope = gate * (1 + v * (1 - gate))
                elif mode == 'gelu':
                    gate = .5 * np.vectorize(math.erfc)(-v / np.sqrt(2))
                    slope = gate + v * np.exp(-.5 * v ** 2) / np.sqrt(2 * np.pi)
                elif mode == 'gelu_tanh':
                    k = np.sqrt(2 / np.pi)
                    t = np.tanh(k * (v + .044715 * v ** 3))
                    gate = (1 + t) / 2
                    slope = gate + .5 * v * (1 - t ** 2) * k * (1 + .134145 * v ** 2)
                else:
                    gate = slope = v > 0
                graph.replay()
                ar.synchronize()
                np.testing.assert_allclose(y.numpy(), v * gate, atol=3.e-6, rtol=3.e-6)
                np.testing.assert_allclose(dx.numpy(), dy.numpy() * slope, atol=5.e-6, rtol=5.e-6)

    def test_backward_invalid(self):
        x, y, dy, dx = (self.array((2, 5)) for _ in range(4))
        w, dw, db = (self.array(5) for _ in range(3))
        inv, mean = self.array(2), self.array(2)
        for opts in ({'mean': mean}, {'db': db}, {'mean': w, 'db': db},
                     {'mean': mean, 'db': dw}, {'mean': mean, 'db': inv}):
            with self.assertRaises(ValueError):
                normalize_backward(dy, x, w, inv, dx, dw, **opts)
        for args in ((w, x, w, inv, dx, dw), (dy, x, w, inv, x, dw),
                     (dy, x, w, inv, dx, w), (dy, x, w, inv, dx, inv)):
            with self.assertRaises(ValueError):
                normalize_backward(*args)
        wrong = self.enterContext(ar.Array(x.shape, np.int32))
        with self.assertRaises(TypeError):
            normalize_backward(wrong, x, w, inv, dx, dw)
        with self.assertRaises(TypeError):
            activate(x, wrong)
        with self.assertRaises(ValueError):
            activate(x, y, 'unknown')
        with self.assertRaises(ValueError):
            activate_backward(dy, x, w, dx)
        with self.assertRaises(ValueError):
            activate(x, w)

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
