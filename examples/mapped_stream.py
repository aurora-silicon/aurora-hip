"""Replay a complete decoder block one token at a time against dense attention."""
from contextlib import ExitStack

import numpy as np

import aurora_array as ar
from aurora_decode import decode, greedy
from aurora_norm import normalize, activate
from aurora_tensor import binary
from mapped_decoder import initialize, positions, reference


def main(generate=False):
    batch, steps, capacity = 2, 141, 67
    width, hidden, heads, kv = 32, 53, 4, 2
    depth = width // heads
    rng = np.random.default_rng(432)
    weights = initialize(rng, width, hidden, heads // kv)
    inputs = rng.normal(size=(steps, batch, width)).astype(np.float32)
    outputs = np.empty_like(inputs)
    with ExitStack() as scope:
        def array(shape, dtype=np.float32):
            return scope.enter_context(ar.Array(shape, dtype))

        w = {name: array(a.shape) for name, a in weights.items()}
        for name, a in weights.items():
            w[name].numpy()[:] = a
        freq = array(depth // 2)
        freq.numpy()[:] = positions(2, depth)[1]
        cursor = array(batch, np.int32)
        cursor.numpy().fill(0)
        keys, values = (array((batch, kv, capacity, depth)) for _ in range(2))
        x, pre, q, context, skip, post, y = (array((batch, width)) for _ in range(7))
        k, v = (array((batch, kv * depth)) for _ in range(2))
        inv, mean, stdinv = (array(batch) for _ in range(3))
        gate, act, up, product = (array((batch, hidden)) for _ in range(4))
        if generate:
            vocab = 257
            embedding = array((vocab, width))
            projection = array((width, vocab))
            logits = array((batch, vocab))
            history = array((batch, steps), np.int32)
            embedding.numpy()[:] = rng.normal(size=embedding.shape)
            projection.numpy()[:] = rng.normal(size=projection.shape)
            history.numpy().fill(-1)
            x.numpy()[:] = inputs[0]
        with ar.capture() as graph:
            normalize(x, w['pre'], pre, inv)
            for name, dst in (('query', q), ('key', k), ('value', v)):
                ar.gemm(pre, w[name], dst)
            decode(q, k, v, keys, values, cursor, context, frequencies=freq)
            ar.copy(x, skip)
            ar.gemm(context, w['merge'], skip, beta=1)
            normalize(skip, w['post'], post, stdinv, bias=w['shift'], mean=mean)
            ar.gemm(post, w['gate'], gate)
            activate(gate, act)
            ar.gemm(post, w['up'], up)
            binary(act, up, product, 'mul')
            ar.copy(skip, y)
            ar.gemm(product, w['down'], y, beta=1)
            if generate:
                ar.gemm(y, projection, logits)
                greedy(logits, embedding, cursor, history, x)
        scope.callback(graph.close)
        if generate:
            for _ in range(steps):
                graph.replay()
            ar.synchronize()
            ids = history.numpy().copy()
            assert np.all((ids >= 0) & (ids < vocab))
            # Rebuild every input from the emitted prefix. Matching every
            # decision from the initial seed checks the entire recurrence.
            inputs[1:] = embedding.numpy()[ids[:, :-1].T]
            np.testing.assert_array_equal(x.numpy(), embedding.numpy()[ids[:, -1]])
            head = projection.numpy().copy()
        else:
            for t, token in enumerate(inputs):
                x.numpy()[:] = token
                graph.replay()
                ar.synchronize()
                outputs[t] = y.numpy()
        np.testing.assert_array_equal(cursor.numpy(), steps)
    expected = np.stack([reference(seq, np.zeros_like(seq), weights, heads, True, capacity)[0]
                         for seq in inputs.astype(np.float64).transpose(1, 0, 2)], axis=1)
    if generate:
        np.testing.assert_array_equal(ids, (expected @ head).argmax(-1).T)
        print(f'Greedy decoder: {ids.size} matching tokens, {len(np.unique(ids))} distinct IDs')
        return
    np.testing.assert_allclose(outputs, expected, rtol=1.e-5, atol=3.e-6)
    print(f'Incremental decoder: {batch} x {steps} tokens, {capacity} slots, '
          f'max error {np.max(np.abs(outputs - expected)):.3g}')


if __name__ == '__main__':
    main()
    main(generate=True)
