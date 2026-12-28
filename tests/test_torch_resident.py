"""Strict resident inference checks and an opt-in interleaved Transformer benchmark."""
import argparse
from functools import wraps
import gc
import math
import statistics
import time
from unittest.mock import patch
import weakref

import torch
from torch.nn import functional as F

import aurora_backend as ab
from aurora_torch import AuroraDeviceTensor, _backend, has_half, to_aurora, to_cpu


def weights(d):
    def linear(n, m):
        return torch.randn(m, n) / math.sqrt(n), torch.randn(m) * .02

    def norm():
        return torch.rand(d) + .5, torch.randn(d) * .1

    return norm(), linear(d, 3*d), linear(d, d), norm(), linear(d, 4*d), linear(4*d, d)


def upload(layers):
    return [[tuple(map(to_aurora, pair)) for pair in layer] for layer in layers]


def transformer(x, layers, heads, *, bounced=False, causal=True, probabilities=True):
    # The control calls the existing CPU-returning backend for each layer,
    # including its GPU attention implementation and CPU residual adds.
    linear = ab._linear if bounced else F.linear
    norm = ab.layer_norm if bounced else F.layer_norm
    attention = ab._attention if bounced else F.scaled_dot_product_attention
    gelu = ab._gelu if bounced else F.gelu
    softmax = ab._softmax if bounced else torch.softmax
    batch, length, d = x.shape
    for ln1, qkv, proj, ln2, up, down in layers:
        packed = linear(norm(x, (d,), *ln1), *qkv)
        q, k, v = packed.view(batch, length, 3, heads, d // heads).permute(2, 0, 3, 1, 4).unbind()
        values = attention(q, k, v, is_causal=causal)
        x = x + linear(values.transpose(1, 2).contiguous().view(batch, length, d), *proj)
        x = x + linear(gelu(linear(norm(x, (d,), *ln2), *up)), *down)
    return softmax(x, -1) if probabilities else x


def check_resident(y):
    assert isinstance(y, AuroraDeviceTensor)
    stats = ab.transfer_stats()
    assert stats['gpu_ops'] > 0, stats
    for key in ('h2d_calls', 'h2d_bytes', 'd2h_calls', 'd2h_bytes', 'cpu_fallbacks'):
        assert stats[key] == 0, stats
    return stats


def check_close(result, ref, tol=1.e-4):
    assert result.shape == ref.shape and result.dtype == ref.dtype
    error = (result - ref).abs().max().item()
    assert error < tol, error
    return error


def check(fn, *args, tol=1.e-4):
    ref = fn(*args)
    device = list(map(to_aurora, args))
    ab.reset_transfer_stats()
    out = fn(*device)
    check_resident(out)
    result = to_cpu(out)
    stats = ab.transfer_stats()
    assert stats['d2h_calls'] == 1 and stats['d2h_bytes'] == result.nbytes, stats
    return check_close(result, ref, tol)


def strict(test):
    @wraps(test)
    def run():
        previous = ab.strict_resident(True)
        try:
            test()
        finally:
            ab.strict_resident(previous)
    return run


@strict
def test_networks():
    layers = [weights(64) for _ in range(2)]
    x = torch.randn(2, 17, 64)
    resident = upload(layers)
    src = to_aurora(x)
    for causal in (False, True):
        ref = transformer(x, layers, 4, causal=causal)
        ab.reset_transfer_stats()
        # Catch bridge copies independently of the public statistics.
        with patch.object(_backend(), '_copy', side_effect=AssertionError('unexpected hipMemcpy')):
            y = transformer(src, resident, 4, causal=causal)
        stats = check_resident(y)
        error = check_close(to_cpu(y), ref)
        print(f'Transformer causal={causal} max error {error:.3g}, {stats}')

    def cnn(x, w, b, proj, bias):
        y = F.relu(F.conv2d(x, w, b, padding=1))
        return F.linear(F.max_pool2d(y, 2).flatten(1), proj, bias)

    error = check(cnn, torch.randn(2, 3, 12, 10), torch.randn(8, 3, 3, 3) * .1,
                  torch.randn(8), torch.randn(7, 8 * 6 * 5) * .1, torch.randn(7))
    print(f'Conv2D chain max error {error:.3g}')
    check(lambda x: F.avg_pool2d(x, 3, 2, 1, count_include_pad=False), torch.randn(2, 3, 9, 7))
    check(lambda x: F.max_pool2d(x, 2, return_indices=True)[1], torch.randn(2, 3, 9, 7))
    check(lambda x: F.layer_norm(x, (3, 5)), torch.randn(4, 3, 5))
    check(lambda x: F.silu(F.gelu(x, approximate='tanh')).sigmoid().tanh().softmax(1),
          torch.randn(2, 5, 7))
    check(lambda q, k, v: F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True),
          torch.randn(2, 6, 3, 5), torch.randn(2, 2, 4, 5), torch.randn(2, 2, 4, 7))


@strict
def test_layouts():
    x = torch.randn(4, 6, 10)[1:, :, 1::2].transpose(1, 2)
    ab.reset_transfer_stats()
    a = to_aurora(x)
    assert ab.transfer_stats()['h2d_calls'] == 1
    assert ab.transfer_stats()['h2d_bytes'] == (1 + 2 * 60 + 4 * 2 + 5 * 10) * x.element_size()
    assert (a.shape, a.stride(), a.storage_offset()) == (x.shape, x.stride(), x.storage_offset())
    ab.reset_transfer_stats()
    b = a[1:, 1:4].transpose(0, 2).unsqueeze(0).expand(3, -1, -1, -1)
    assert b._owner() is a._owner() and not any(ab.transfer_stats().values())
    check_close(to_cpu(b), x[1:, 1:4].transpose(0, 2).unsqueeze(0).expand(3, -1, -1, -1))
    try:
        a.as_strided((5000,), (1,))
    except (ValueError, RuntimeError):
        pass
    else:
        raise AssertionError('invalid as_strided view accepted')
    check(lambda t: t.transpose(0, 2).reshape(10, 9), x)
    check(lambda t: t.unsqueeze(0).squeeze(0).permute(1, 2, 0).contiguous(), x)
    check(lambda a, b: a @ b, torch.randn(2, 1, 7, 5), torch.randn(3, 5, 9))
    check(lambda a, b: torch.bmm(a, b.expand(3, -1, -1)), x, torch.randn(1, 6, 7))
    check(lambda a, b: torch.mv(a.t(), b), torch.randn(9, 3), torch.randn(9))
    check(lambda a, b, c: torch.addmm(a, b, c, beta=.3, alpha=-.75),
          torch.randn(8), torch.randn(5, 7), torch.randn(7, 8))
    check(lambda a, b: ((a - b) * (b + 2.) / (b + 1.)) / 3,
          torch.randn(2, 1, 5), torch.rand(3, 5))
    check(lambda x: 2. / (x + 1.), torch.rand(4, 8))
    check(lambda x: torch.fft.irfft(torch.fft.rfft(x)), torch.randn(3, 64))
    if has_half():
        for dtype in (torch.float16, torch.bfloat16):
            check(lambda a, b: a @ b.t(), torch.randn(11, 17).to(dtype),
                  torch.randn(8, 17).to(dtype), tol=.01 if dtype == torch.float16 else .07)
            check(lambda a: a[:, 1::2].contiguous(), torch.randn(4, 9).to(dtype))


@strict
def test_lifetime():
    # Drop inputs and intermediates while GPU work is still queued. A live
    # alias must retain the allocation through the context manager's exit.
    host = torch.randn(32, 32)
    rt = _backend()
    with patch.object(rt, 'free_async', wraps=rt.free_async) as release:
        with to_aurora(host) as a:
            alias = a.t()
            owner = weakref.ref(a._owner())
            ptr = owner().ptr
        assert owner() is not None
        release.assert_not_called()
        ab.reset_transfer_stats()
        result = alias @ alias.t()
        del alias, a
        gc.collect()
        assert owner() is None
        release.assert_called_once_with(ptr, None)
    for _ in range(12):
        result = result * .5 + 1.
    check_resident(result)
    check_close(to_cpu(result), (host.t() @ host - 2) / 4096 + 2)
    with to_aurora(host) as x:
        ab.reset_transfer_stats()
        for fn in (torch.sin, lambda a: a + host):
            try:
                fn(x)
            except RuntimeError as exc:
                assert 'strict resident' in str(exc)
            else:
                raise AssertionError('strict mode allowed a fallback')
        assert not any(ab.transfer_stats().values())
        previous = ab.strict_resident(False)
        try:
            check_close(torch.sin(x), host.sin())
            stats = ab.transfer_stats()
            assert stats['cpu_fallbacks'] == stats['d2h_calls'] == 1
        finally:
            ab.strict_resident(previous)


def benchmark(repeats):
    x = torch.randn(4, 128, 512)
    layers = [weights(512) for _ in range(4)]
    ref = transformer(x, layers, 8)
    resident = upload(layers)

    def run(bounced):
        ab.reset_transfer_stats()
        start = time.perf_counter()
        if bounced:
            result = transformer(x, layers, 8, bounced=True)
        else:
            result = to_cpu(transformer(to_aurora(x), resident, 8))
        elapsed = (time.perf_counter() - start) * 1.e3
        stats = ab.transfer_stats()
        if not bounced:
            assert stats['h2d_calls'] == stats['d2h_calls'] == 1 and not stats['cpu_fallbacks'], stats
        error = check_close(result, ref)
        print(f'{"bounced" if bounced else "resident"} {elapsed:.2f} ms, max error {error:.3g}, {stats}')
        return elapsed

    print('4 layers, B=4 S=128 D=512 H=8, FP32, causal, input upload and output readback included')
    print('Warmup')
    run(True)
    run(False)
    times = {True: [], False: []}
    for i in range(repeats):
        for bounced in (True, False) if i % 2 == 0 else (False, True):
            times[bounced].append(run(bounced))
    control, candidate = (statistics.median(times[k]) for k in (True, False))
    print(f'Medians of {repeats}: bounced {control:.2f} ms, resident {candidate:.2f} ms, '
          f'speedup {control / candidate:.3f}x')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--benchmark', type=int, default=0, metavar='REPEATS')
    options = parser.parse_args()
    torch.manual_seed(27)
    test_networks()
    with torch.inference_mode():
        test_networks()
        test_layouts()
    test_layouts()
    test_lifetime()
    print('Resident checks passed')
    if options.benchmark:
        ab.strict_resident(True)
        benchmark(options.benchmark)
