"""Single-token, batched grouped-query attention with a mapped circular KV cache."""
import ctypes as c
import math

import numpy as np

from aurora_array import _bind, _context, _storage, _P, _F, _I


def decode(q, k, v, keys, values, positions, out, *, frequencies=None, scale=None):
    """Append one token per active sequence, attend and advance its device cursor.

    Q and out are (batch, heads, width), K and V are (batch, kv_heads, width).
    Projections may also be row-major matrices with heads and width packed.
    The caches are (batch, kv_heads, capacity, width). Supply int32 positions
    initialized to zero. Negative or exhausted positions pause that sequence.
    """
    query, key, val, kc, vc, pos, dst = map(_storage, (q, k, v, keys, values, positions, out))
    if pos.dtype != np.int32 or any(t.dtype != np.float32 for t in (query, key, val, kc, vc, dst)):
        raise TypeError('expected float32 data and int32 positions')
    if len(query.shape) not in (2, 3) or len(kc.shape) != 4:
        raise ValueError('expected packed or split projections and rank-four caches')
    batch, kv, capacity, width = kc.shape
    if len(query.shape) == 2:
        heads = query.shape[1] // width
        qshape, kshape = (batch, heads * width), (batch, kv * width)
    else:
        heads = query.shape[1]
        qshape, kshape = (batch, heads, width), (batch, kv, width)
    if (heads % kv or width > 256 or batch * heads > 65535 or pos.shape != (batch,)
            or query.shape != qshape or dst.shape != qshape or key.shape != kshape
            or val.shape != kshape or vc.shape != kc.shape):
        raise ValueError('incompatible decode shapes')
    table, pairs = None, 0
    inputs = [query, key, val]
    if frequencies is not None:
        f = _storage(frequencies)
        if f.dtype != np.float32 or len(f.shape) != 1 or f.size > width // 2:
            raise ValueError('expected a float32 frequency per rotated pair')
        inputs.append(f)
        table, pairs = f.ptr, f.size
    outputs = {kc, vc, pos, dst}
    if len(outputs) != 4 or outputs.intersection(inputs):
        raise ValueError('output, caches and positions must be disjoint')
    factor = _F(width ** -.5 if scale is None else scale).value
    if not math.isfinite(factor):
        raise ValueError('scale must be finite')
    ctx = _context()
    if not hasattr(ctx, 'decode'):
        lib = c.CDLL(str(ctx.directory / 'libaurora_miopen.so'))
        ctx.decode = _bind(lib, 'auroraDecode', *([_P] * 8), *([_I] * 6), _F, _P)
    ctx.decode(query.ptr, key.ptr, val.ptr, kc.ptr, vc.ptr, pos.ptr, table, dst.ptr,
               batch, heads, kv, capacity, width, pairs, factor,
               ctx.capture._stream if ctx.capture else None)
    return out


def greedy(logits, embeddings, positions, history, out):
    """Write each row's argmax at position - 1 and gather its next input.

    Call after decode. Positions outside [1, history width] leave both outputs
    unchanged. The lowest index wins ties. Ignore NaNs and use 0 for all NaNs.
    """
    scores, table, pos, tokens, dst = map(_storage, (logits, embeddings, positions, history, out))
    if (pos.dtype != np.int32 or tokens.dtype != np.int32
            or any(t.dtype != np.float32 for t in (scores, table, dst))):
        raise TypeError('expected float32 data and int32 positions and history')
    if any(len(t.shape) != 2 for t in (scores, table, tokens, dst)):
        raise ValueError('expected matrices')
    batch, vocab = scores.shape
    width, steps = table.shape[1], tokens.shape[1]
    if (table.shape[0] != vocab or pos.shape != (batch,) or tokens.shape[0] != batch
            or dst.shape != (batch, width) or batch > 65535):
        raise ValueError('incompatible greedy shapes')
    if dst in (table, scores) or tokens is pos:
        raise ValueError('outputs must be disjoint from inputs')
    ctx = _context()
    if not hasattr(ctx, 'greedy'):
        lib = c.CDLL(str(ctx.directory / 'libaurora_miopen.so'))
        ctx.greedy = _bind(lib, 'auroraGreedy', *([_P] * 5), *([_I] * 4), _P)
    ctx.greedy(scores.ptr, table.ptr, pos.ptr, tokens.ptr, dst.ptr, batch, vocab, width,
               steps, ctx.capture._stream if ctx.capture else None)
    return out
