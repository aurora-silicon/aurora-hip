"""One replayable, GPU-resident training step for a causal decoder block."""
from contextlib import ExitStack

import numpy as np

import aurora_array as ar
from aurora_norm import normalize, normalize_backward, activate, activate_backward
from aurora_tensor import attention, attention_backward, binary, split_heads, merge_heads


def initialize(rng, width, hidden, groups=1):
    if groups < 1 or width % groups:
        raise ValueError("invalid query group size")
    def matrix(m, n):
        return rng.normal(0, .5 / np.sqrt(m), (m, n)).astype(np.float32)
    return dict(pre=np.ones(width, np.float32), query=matrix(width, width),
                key=matrix(width, width // groups), value=matrix(width, width // groups), merge=matrix(width, width),
                post=np.ones(width, np.float32), shift=np.zeros(width, np.float32),
                gate=matrix(width, hidden), up=matrix(width, hidden), down=matrix(hidden, width))


def positions(length, depth):
    pairs = np.arange(depth // 2)
    return np.outer(np.arange(length), 10000. ** (-2 * pairs / depth)).astype(np.float32)


class Decoder:
    """Own all buffers for one fixed-shape sequence, including gradients."""
    def __init__(self, scope, length, weights, rate, heads=1, rotary=False):
        width, hidden = weights['gate'].shape
        tokens = (length, width)
        expanded = (length, hidden)
        if heads < 1 or width % heads or (rotary and width // heads < 2):
            raise ValueError('invalid attention head dimensions')
        depth = width // heads
        split = (heads, length, depth)
        kv_width = weights['key'].shape[1]
        if kv_width < depth or kv_width % depth or width % kv_width:
            raise ValueError('invalid number of shared heads')
        kv_split = (kv_width // depth, length, depth)
        scores = (heads, length, length)
        angles = None

        def array(shape):
            return scope.enter_context(ar.Array(shape))

        self.input, self.target, self.output, self.dx = (array(tokens) for _ in range(4))
        self.weights = {k: array(v.shape) for k, v in weights.items()}
        self.grad = {k: array(v.shape) for k, v in weights.items()}
        for key, host in weights.items():
            self.weights[key].numpy()[:] = host
        if rotary:
            angles = array((length, depth // 2))
            angles.numpy()[:] = positions(length, depth)
        mask = array((length, length))
        mask.numpy()[:] = np.triu(np.full(mask.shape, -np.inf, np.float32), 1)
        w, g = self.weights, self.grad
        x, y = self.input, self.output
        factor = 2. / (length * width)
        # All allocations precede capture. The graph retains scratch storage.
        pre, packed, context, skip, post = (array(tokens) for _ in range(5))
        q, attended = array(split), array(split)
        k, v, dk, dv = (array(kv_split) for _ in range(4))
        kv_packed = array((length, kv_width))
        inv, mean, stdinv = (array(length) for _ in range(3))
        gate, act, up, product = (array(expanded) for _ in range(4))
        prob, ds = array(scores), array(scores)
        dy, dpost, dskip, dcontext, dpre = (array(tokens) for _ in range(5))
        dheads, dq = array(split), array(split)
        dproduct, dup, dact, dgate = (array(expanded) for _ in range(4))

        def project_grad(name, src, dout, din, accumulate=False):
            ar.gemm(src, dout, g[name], transpose_a=True)
            ar.gemm(dout, w[name], din, transpose_b=True, beta=int(accumulate))

        with ar.capture() as self.graph:
            normalize(x, w['pre'], pre, inv)
            for name, dst in (('query', q), ('key', k), ('value', v)):
                tmp = packed if name == 'query' else kv_packed
                ar.gemm(pre, w[name], tmp)
                split_heads(tmp, dst, None if name == 'value' else angles)
            attention(q, k, v, prob, attended, bias=mask, enable_gqa=True)
            merge_heads(attended, context)
            ar.copy(x, skip)
            ar.gemm(context, w['merge'], skip, beta=1)
            normalize(skip, w['post'], post, stdinv, bias=w['shift'], mean=mean)
            ar.gemm(post, w['gate'], gate)
            activate(gate, act)
            ar.gemm(post, w['up'], up)
            binary(act, up, product, 'mul')
            ar.copy(skip, y)
            ar.gemm(product, w['down'], y, beta=1)

            self.forward_end = self.graph.position()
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
            project_grad('merge', context, dskip, dcontext)
            split_heads(dcontext, dheads)
            attention_backward(dheads, q, k, v, prob, dq, dk, dv, ds, enable_gqa=True)
            for name, grad in (('query', dq), ('key', dk), ('value', dv)):
                tmp = packed if name == 'query' else kv_packed
                merge_heads(grad, tmp, None if name == 'value' else angles)
                project_grad(name, pre, tmp, dpre, name != 'query')
            normalize_backward(dpre, x, w['pre'], inv, self.dx, g['pre'])
            ar.axpy(1, dskip, self.dx)
            # Update only after the last read of every original weight.
            for name, param in w.items():
                ar.axpy(-rate, g[name], param)
        scope.callback(self.graph.close)


def reference(x, target, w, heads=1, rotary=False, window=None):
    """Double precision CPU oracle. Return output, input and parameter gradients."""
    g = {}
    inv = (np.mean(x * x, axis=1, keepdims=True) + 1.e-5) ** -.5
    z = x * inv
    pre = z * w['pre']
    depth = x.shape[1] // heads
    def split(a):
        return a.reshape(len(x), -1, depth).transpose(1, 0, 2)
    def pack(a):
        return a.transpose(1, 0, 2).reshape(len(x), -1)
    def rotate(a, sign=1):
        if not rotary:
            return a
        phase = np.exp(sign * 1j * positions(len(x), depth).astype(np.float64))
        end = 2 * (depth // 2)
        result = a.copy()
        pairs = (a[..., :end:2] + 1j * a[..., 1:end:2]) * phase
        result[..., :end:2], result[..., 1:end:2] = pairs.real, pairs.imag
        return result
    q, k = (rotate(split(pre @ w[name])) for name in ('query', 'key'))
    v = split(pre @ w['value'])
    scale = depth ** -.5
    groups = heads // len(k)
    k, v = np.repeat(k, groups, axis=0), np.repeat(v, groups, axis=0)
    logits = (q @ k.swapaxes(1, 2)) * scale
    logits[:, np.triu(np.ones((len(x), len(x)), bool), 1)] = -np.inf
    if window is not None:
        logits[:, np.tri(len(x), k=-window, dtype=bool)] = -np.inf
    p = np.exp(logits - logits.max(axis=-1, keepdims=True))
    p /= p.sum(axis=-1, keepdims=True)
    context = pack(p @ v)
    skip = x + context @ w['merge']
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
    g['merge'] = context.T @ dskip
    dh = split(dskip @ w['merge'].T)
    dp = dh @ v.swapaxes(1, 2)
    ds = p * (dp - (p * dp).sum(-1, keepdims=True))
    dq = pack(rotate(scale * ds @ k, -1))
    def reduce_heads(a):
        return a.reshape(-1, groups, len(x), depth).sum(1)
    dk = pack(rotate(reduce_heads(scale * ds.swapaxes(1, 2) @ q), -1))
    dv = pack(reduce_heads(p.swapaxes(1, 2) @ dh))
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
    length, width, hidden, steps, rate = 23, 32, 47, 24, .5
    initial = initialize(rng, width, hidden, groups=2)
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
        decoder = Decoder(scope, length, initial, rate, heads=4, rotary=True)
        decoder.input.numpy()[:] = x
        decoder.target.numpy()[:] = target
        # Reuse the recorded forward pass for inference. The clone shares
        # the same buffers, so skipped gradients and weights must stay intact.
        inference = decoder.graph.clone()
        scope.callback(inference.close)
        inference.set_enabled(slice(decoder.forward_end, None), False)
        decoder.dx.numpy().fill(np.nan)
        inference.replay()
        ar.synchronize()
        compare(decoder.output, reference(x, target, weights, heads=4, rotary=True)[0])
        np.testing.assert_array_equal(np.isnan(decoder.dx.numpy()), True)
        for name, value in initial.items():
            np.testing.assert_array_equal(decoder.weights[name].numpy(), value)
        for _ in range(steps):
            decoder.graph.replay()
            y, dx, grads = reference(x, target, weights, heads=4, rotary=True)
            ar.synchronize()
            compare(decoder.output, y)
            compare(decoder.dx, dx)
            for name in weights:
                compare(decoder.grad[name], grads[name])
                weights[name] -= rate * grads[name]
                compare(decoder.weights[name], weights[name])
            errors.append(np.mean((decoder.output.numpy() - target) ** 2))
        # Restart and submit every update before the first host read. This
        # catches dependencies that only held because the oracle synchronized.
        for name, host in initial.items():
            decoder.weights[name].numpy()[:] = host
        for _ in range(steps):
            decoder.graph.replay()
        ar.synchronize()
        compare(decoder.output, y)
        compare(decoder.dx, dx)
        for name, value in weights.items():
            compare(decoder.grad[name], grads[name])
            compare(decoder.weights[name], value)
    if errors[-1] >= .5 * errors[0]:
        raise AssertionError(errors)
    print(f'Mapped decoder {steps} checked + {steps} queued replays, training MSE {errors[0]:.7f} to '
          f'{errors[-1]:.7f}, max difference {worst:.3g}')


if __name__ == '__main__':
    main()
