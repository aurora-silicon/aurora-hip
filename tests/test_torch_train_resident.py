"""FP32 resident training parity and an opt-in interleaved training benchmark."""
import argparse
from contextlib import contextmanager
from copy import deepcopy
import statistics
import time
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils._pytree import tree_flatten, tree_map

import aurora_backend as ab
from aurora_array import synchronize
from aurora_torch import AuroraDeviceTensor, _backend, to_aurora, to_cpu
from test_torch_resident import check_close, check_resident, strict, transformer, weights


@contextmanager
def no_transfers():
    ab.reset_transfer_stats()
    with patch.object(_backend(), '_copy', side_effect=AssertionError('unexpected hipMemcpy')):
        yield


def upload_module(model):
    device = deepcopy(model)
    for layer in device.modules():
        for name, param in layer.named_parameters(recurse=False):
            setattr(layer, name, nn.Parameter(to_aurora(param)))
    return device


def compare(device, host):
    assert isinstance(device, AuroraDeviceTensor)
    return check_close(to_cpu(device), host.detach())


def compare_parameters(device, host):
    error = 0.
    for p, ref in zip(device, host, strict=True):
        assert p.is_leaf and p.requires_grad
        error = max(error, compare(p.grad, ref.grad), compare(p, ref))
    return error


def step(forward, x, target, optimizer):
    optimizer.zero_grad(set_to_none=False)
    x.grad = None
    y = forward(x)
    loss = F.mse_loss(y, target)
    loss.backward()
    optimizer.step()
    return loss, y


def train(model, x, target, optimizer, steps, *, compile_model=False):
    device = upload_module(model)
    src, labels = to_aurora(x, requires_grad=True), to_aurora(target)
    x.requires_grad_()
    host_opt, dev_opt = optimizer(model.parameters()), optimizer(device.parameters())
    run = device
    if compile_model:
        ab.register_compile_backend()
        ab.register_compile_backend()
        run = torch.compile(device, backend='aurora', fullgraph=True)
    worst = 0.
    for _ in range(steps):
        ref_loss, ref_y = step(model, x, target, host_opt)
        with no_transfers():
            loss, y = step(run, src, labels, dev_opt)
        stats = check_resident(loss)
        worst = max(worst, compare(loss, ref_loss), compare(y, ref_y), compare(src.grad, x.grad),
                    compare_parameters(device.parameters(), model.parameters()))
        for p, ref in zip(device.parameters(), model.parameters(), strict=True):
            state = dev_opt.state[p]
            assert state.keys() == host_opt.state[ref].keys()
            for name, value in state.items():
                if name == 'step':  # AdamW's non-capturable CPU scalar counter.
                    assert value.item() == host_opt.state[ref][name].item()
                else:
                    worst = max(worst, compare(value, host_opt.state[ref][name]))
    print(f'{type(dev_opt).__name__} steps={steps} compiled={compile_model} max error {worst:.3g}, {stats}')


def momentum(params):
    return torch.optim.SGD(params, lr=.02, momentum=.9)


@strict
def test_mlp():
    for optimizer in (momentum, torch.optim.AdamW):
        model = nn.Sequential(nn.Linear(32, 48), nn.GELU(), nn.Linear(48, 11))
        train(model, torch.randn(17, 32), torch.randn(17, 11), optimizer, 5)


@strict
def test_compile():
    model = nn.Sequential(nn.Linear(16, 24), nn.GELU(), nn.Linear(24, 8))
    train(model, torch.randn(3, 7, 16), torch.randn(3, 7, 8), momentum, 3, compile_model=True)

    def attention(x):
        return F.scaled_dot_product_attention(query=x[:, 0], key=x[:, 1], value=x[:, 2],
                                              is_causal=True)

    x = torch.randn(3, 3, 2, 7, 5, requires_grad=True)
    ref = attention(x)
    ref.sum().backward()
    src = to_aurora(x, requires_grad=True)
    run = torch.compile(attention, backend='aurora', fullgraph=True)
    with no_transfers():
        out = run(src)
        out.sum().backward()
    check_resident(out)
    compare(out, ref)
    compare(src.grad, x.grad)


@strict
def test_conv():
    model = nn.Sequential(nn.Conv2d(3, 5, 3, padding=1), nn.ReLU(), nn.Flatten(), nn.Linear(5*8*9, 7))
    train(model, torch.randn(4, 3, 8, 9), torch.randn(4, 7), momentum, 2)


@strict
def test_gradients():
    # Exercise reductions across partial tiles, batched transposes, both GELU
    # modes, broadcast gradients and a non-final softmax axis.
    def objective(x, y, b):
        z = torch.bmm(x, y.transpose(1, 2))
        z = F.silu(z / (b + 2)).tanh() + F.gelu(z, approximate='tanh').sigmoid()
        return ((z.softmax(1) * b).sum((0, 2), keepdim=True).square().mean()
                + z.log_softmax(-1).mean((1, 2)).sum())

    inputs = [torch.randn(3, 137, 5), torch.randn(3, 9, 5), torch.rand(9)]
    device = [to_aurora(t, requires_grad=True) for t in inputs]
    ref = objective(*(t.requires_grad_() for t in inputs))
    ref.backward()
    with no_transfers():
        loss = objective(*device)
        loss.backward()
    check_resident(loss)
    compare(loss, ref)
    compare_parameters(device, inputs)

    for shapes in (((5,), (5, 3)), ((2, 1, 3, 4), (3, 4, 5))):
        inputs = [torch.randn(shape, requires_grad=True) for shape in shapes]
        device = [to_aurora(t, requires_grad=True) for t in inputs]
        ref = torch.matmul(*inputs).square().mean()
        ref.backward()
        with no_transfers():
            loss = torch.matmul(*device).square().mean()
            loss.backward()
        check_resident(loss)
        compare(loss, ref)
        compare_parameters(device, inputs)

    a, b = torch.randn(3, 7), torch.randn(7, 3)
    dst, src = to_aurora(a), to_aurora(b)
    with no_transfers():
        dst.t().copy_(src)
        dst.mul_(.5).add_(1)
    check_resident(dst)
    compare(dst, b.t() * .5 + 1)


def transformer_pair(depth, batch, length, d, heads, *, bounced):
    layers = [weights(d) for _ in range(depth)]
    x, target = torch.randn(batch, length, d), torch.randn(batch, length, d)
    resident = tree_map(lambda p: nn.Parameter(to_aurora(p)), layers)
    host = tree_map(nn.Parameter, layers)

    def build(params, src, labels, bridge):
        def forward(t):
            return transformer(t, params, heads, bounced=bridge, probabilities=False)

        flat = tree_flatten(params)[0]
        opt = momentum(flat)
        return lambda: step(forward, src, labels, opt), flat, src

    return (build(host, x.requires_grad_(), target, bounced),
            build(resident, to_aurora(x, requires_grad=True), to_aurora(target), False))


@strict
def test_transformer():
    (cpu, host, x), (run, device, src) = transformer_pair(2, 2, 17, 64, 4, bounced=False)
    ref_loss, ref_y = cpu()
    with no_transfers():
        loss, y = run()
    stats = check_resident(loss)
    worst = max(compare(loss, ref_loss), compare(y, ref_y), compare(src.grad, x.grad),
                compare_parameters(device, host))
    print(f'Causal Transformer max error {worst:.3g}, {stats}')


def benchmark(repeats):
    print('4 layers, B=4 S=128 D=512 H=8, causal FP32, MSE, SGD with momentum')
    control, candidate = transformer_pair(4, 4, 128, 512, 8, bounced=True)
    paths = (control[0], candidate[0])
    times = [[], []]
    for i in range(repeats + 1):
        losses = [None, None]
        for j in (0, 1) if i % 2 == 0 else (1, 0):
            ab.reset_transfer_stats()
            synchronize()
            start = time.perf_counter()
            loss, y = paths[j]()
            synchronize()
            ms = (time.perf_counter() - start) * 1000
            stats = ab.transfer_stats()
            if j:
                check_resident(loss)
            else:
                assert stats['h2d_calls'] and stats['d2h_calls'], stats
            if i:
                times[j].append(ms)
            losses[j] = loss
            print(f'{"resident" if j else "bounced"} step {i} {ms:.2f} ms, {stats}')
            del y
        compare(losses[1], losses[0])
    worst = compare_parameters(candidate[1], control[1])
    control_ms, resident_ms = map(statistics.median, times)
    print(f'Medians of {repeats} after warmup: bounced {control_ms:.2f} ms, '
          f'resident {resident_ms:.2f} ms, speedup {control_ms / resident_ms:.3f}x, '
          f'final parameter and gradient max error {worst:.3g}')
    # Emit the same microsecond sample rows as tools/compare.hip for
    # aurora-bench, only after all parity and transfer assertions pass.
    for label, samples in zip(('bounced_step_us', 'resident_step_us'), times):
        print(label, *(f'{ms * 1000:.2f}' for ms in samples))
    print('verified')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--benchmark', type=int, default=0, metavar='REPEATS')
    options = parser.parse_args()
    torch.manual_seed(53)
    test_mlp()
    test_conv()
    test_transformer()
    test_gradients()
    test_compile()
    print('Resident training checks passed')
    if options.benchmark:
        ab.strict_resident(True)
        benchmark(options.benchmark)
