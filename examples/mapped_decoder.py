"""One replayable, GPU-resident training step for a causal decoder block."""
from contextlib import ExitStack

import numpy as np

import aurora_array as ar
from aurora_norm import normalize, normalize_backward, activate, activate_backward
from aurora_tensor import attention, attention_backward, binary


def initialize(rng, width, hidden):
    def matrix(m, n):
        return rng.normal(0, .5 / np.sqrt(m), (m, n)).astype(np.float32)
    return dict(pre=np.ones(width, np.float32), query=matrix(width, width),
                key=matrix(width, width), value=matrix(width, width), merge=matrix(width, width),
                post=np.ones(width, np.float32), shift=np.zeros(width, np.float32),
                gate=matrix(width, hidden), up=matrix(width, hidden), down=matrix(hidden, width))


class Decoder:
    """Own all buffers for one fixed-shape sequence, including gradients."""
    def __init__(self, scope, length, weights, rate):
        width, hidden = weights['gate'].shape
        tokens = (length, width)
        expanded = (length, hidden)
        scores = (length, length)

        def array(shape):
            return scope.enter_context(ar.Array(shape))

        self.input, self.target, self.output, self.dx = (array(tokens) for _ in range(4))
        self.weights = {k: array(v.shape) for k, v in weights.items()}
        self.grad = {k: array(v.shape) for k, v in weights.items()}
        for key, host in weights.items():
            self.weights[key].numpy()[:] = host
        mask = array(scores)
        mask.numpy()[:] = np.triu(np.full(scores, -np.inf, np.float32), 1)
        w, g = self.weights, self.grad
        x, y = self.input, self.output
        factor = 2. / (length * width)
        # All allocations precede capture. The graph retains scratch storage.
        pre, q, k, v, heads, skip, post = (array(tokens) for _ in range(7))
        inv, mean, stdinv = (array(length) for _ in range(3))
        gate, act, up, product = (array(expanded) for _ in range(4))
        prob, ds = array(scores), array(scores)
        dy, dpost, dskip, dheads, dq, dk, dv, dpre = (array(tokens) for _ in range(8))
        dproduct, dup, dact, dgate = (array(expanded) for _ in range(4))

        def project_grad(name, src, dout, din, accumulate=False):
            ar.gemm(src, dout, g[name], transpose_a=True)
            ar.gemm(dout, w[name], din, transpose_b=True, beta=int(accumulate))

        with ar.capture() as self.graph:
            normalize(x, w['pre'], pre, inv)
            for name, dst in (('query', q), ('key', k), ('value', v)):
                ar.gemm(pre, w[name], dst)
            attention(q, k, v, prob, heads, bias=mask)
            ar.copy(x, skip)
            ar.gemm(heads, w['merge'], skip, beta=1)
            normalize(skip, w['post'], post, stdinv, bias=w['shift'], mean=mean)
            ar.gemm(post, w['gate'], gate)
            activate(gate, act)
            ar.gemm(post, w['up'], up)
            binary(act, up, product, 'mul')
            ar.copy(skip, y)
            ar.gemm(product, w['down'], y, beta=1)

            # Differentiate mean squared error, including both residual paths.
            binary(y, self.target, dy, alpha=factor, other=-factor)
            project_grad('down', product, dy, dproduct)
            binary(dproduct, act, dup, 'mul')
            binary(dproduct, up, dact, 'mul')
            activate_backward(dact, gate, act, dgate)
            project_grad('gate', post, dgate, dpost)
            project_grad('up', post, dup, dpost, True)
            normalize_backward(dpost, skip, w['post'], stdinv, dskip, g['post'],
                               mean=mean, db=g['shift'])
            ar.axpy(1, dy, dskip)
            project_grad('merge', heads, dskip, dheads)
            attention_backward(dheads, q, k, v, prob, dq, dk, dv, ds)
            project_grad('query', pre, dq, dpre)
            project_grad('key', pre, dk, dpre, True)
            project_grad('value', pre, dv, dpre, True)
            normalize_backward(dpre, x, w['pre'], inv, self.dx, g['pre'])
            ar.axpy(1, dskip, self.dx)
            # Update only after the last read of every original weight.
            for name, param in w.items():
                ar.axpy(-rate, g[name], param)
        scope.callback(self.graph.close)


def reference(x, target, w):
    """Double precision CPU oracle. Return output, input and parameter gradients."""
    g = {}
    inv = (np.mean(x * x, axis=1, keepdims=True) + 1.e-5) ** -.5
    z = x * inv
    pre = z * w['pre']
    q, k, v = (pre @ w[name] for name in ('query', 'key', 'value'))
    scale = x.shape[1] ** -.5
    logits = (q @ k.T) * scale
    logits[np.triu_indices(len(x), 1)] = -np.inf
    p = np.exp(logits - logits.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    heads = p @ v
    skip = x + heads @ w['merge']
    r = (skip.var(axis=1, keepdims=True) + 1.e-5) ** -.5
    normal = (skip - skip.mean(axis=1, keepdims=True)) * r
    post = normal * w['post'] + w['shift']
    gate, up = post @ w['gate'], post @ w['up']
    sigmoid = 1 / (1 + np.exp(-gate))
    act = gate * sigmoid
    y = skip + (act * up) @ w['down']

    dy = 2 * (y - target) / y.size
    g['down'] = (act * up).T @ dy
    dproduct = dy @ w['down'].T
    dgate = dproduct * up * sigmoid * (1 + gate * (1 - sigmoid))
    dup = dproduct * act
    g['gate'], g['up'] = post.T @ dgate, post.T @ dup
    dpost = dgate @ w['gate'].T + dup @ w['up'].T
    g['post'], g['shift'] = (dpost * normal).sum(0), dpost.sum(0)
    dn = dpost * w['post']
    dskip = dy + r * (dn - dn.mean(1, keepdims=True) - normal * (dn * normal).mean(1, keepdims=True))
    g['merge'] = heads.T @ dskip
    dh = dskip @ w['merge'].T
    dp = dh @ v.T
    ds = p * (dp - (p * dp).sum(1, keepdims=True))
    dq, dk, dv = scale * ds @ k, scale * ds.T @ q, p.T @ dh
    dpre = np.zeros_like(pre)
    for name, grad in (('query', dq), ('key', dk), ('value', dv)):
        g[name] = pre.T @ grad
        dpre += grad @ w[name].T
    g['pre'] = (dpre * z).sum(0)
    dz = dpre * w['pre']
    dx = dskip + inv * (dz - z * (dz * z).mean(1, keepdims=True))
    return y, dx, g


def main():
    rng = np.random.default_rng(47)
    length, width, hidden, steps, rate = 23, 12, 29, 24, .5
    initial = initialize(rng, width, hidden)
    weights = {k: v.astype(np.float64) for k, v in initial.items()}
    x = rng.normal(size=(length, width)).astype(np.float32).astype(np.float64)
    target = (x + x.cumsum(0) / np.arange(1, length + 1)[:, None]).astype(np.float32).astype(np.float64)
    errors = []
    worst = 0.

    def compare(buf, expected):
        nonlocal worst
        np.testing.assert_allclose(buf.numpy(), expected, rtol=5.e-5, atol=1.e-5)
        worst = max(worst, np.abs(buf.numpy() - expected).max())

    with ExitStack() as scope:
        decoder = Decoder(scope, length, initial, rate)
        decoder.input.numpy()[:] = x
        decoder.target.numpy()[:] = target
        for _ in range(steps):
            decoder.graph.replay()
            y, dx, grads = reference(x, target, weights)
            ar.synchronize()
            compare(decoder.output, y)
            compare(decoder.dx, dx)
            for name in weights:
                compare(decoder.grad[name], grads[name])
                weights[name] -= rate * grads[name]
                compare(decoder.weights[name], weights[name])
            errors.append(np.mean((decoder.output.numpy() - target) ** 2))
    if errors[-1] >= .5 * errors[0]:
        raise AssertionError(errors)
    print(f'Mapped decoder {steps} graph replays, training MSE {errors[0]:.7f} to '
          f'{errors[-1]:.7f}, max difference {worst:.3g}')


if __name__ == '__main__':
    main()
