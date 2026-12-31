"""Gradient clipping stacks adjacent norm views without sharing their storage."""

import pytest
import torch

try:
    import torch_aurora as au
except ImportError:
    au = None

pytestmark = pytest.mark.skipif(
    not hasattr(au, "is_available") or not au.is_available(), reason="requires Aurora HIP"
)
needs_train = pytest.mark.skipif(
    not hasattr(au, "chunked_cross_entropy"), reason="requires libaurora_train"
)


def copies_saved():
    return torch.ops.aurora._cat_copies_saved()


@needs_train
@pytest.mark.parametrize("count", [12 * 9 + 3, 22 * 7 * 2], ids=["125m-pretrain", "1b-lora"])
def test_clip_grad_norm(count):
    # Match the FP32 master gradient list lengths, including multiple 64-item
    # norm batches. Use small stand-ins so the full clip can run in CI.
    grads = torch.arange(count * 8, dtype=torch.float32).reshape(count, 8) % 11 - 5
    device_grads = grads.to("aurora")
    params = [torch.nn.Parameter(p) for p in torch.empty_like(device_grads).unbind()]
    for p, g in zip(params, device_grads.unbind()):
        p.grad = g
    ref = torch.linalg.vector_norm(grads)
    before = copies_saved()
    fallbacks = au.cpu_fallback_count()
    total = torch.nn.utils.clip_grad_norm_(params, 1.0)
    assert copies_saved() - before == count - 1
    torch.testing.assert_close(total.cpu(), ref)
    torch.testing.assert_close(device_grads.cpu(), grads / (ref + 1e-6))
    assert au.cpu_fallback_count() == fallbacks


@needs_train
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_foreach_stack_owns_result(dtype):
    rows = torch.arange(75, dtype=dtype).reshape(15, 5) % 7
    device = rows.to("aurora")
    grads = [device[0, :0], *device[:, ::2].unbind()]
    norms = torch._foreach_norm(grads, 2.0)
    before = copies_saved()
    packed = torch.stack(norms)
    assert copies_saved() - before == len(grads) - 1
    expected = torch.linalg.vector_norm(rows[:, ::2].float(), dim=1).to(dtype)
    norms[1].fill_(101)
    torch.testing.assert_close(packed.cpu(), torch.cat([rows.new_zeros(1), expected]))
    packed[2].fill_(102)
    torch.testing.assert_close(norms[2].cpu(), expected[1])


@pytest.mark.parametrize(
    "indices,saved",
    [
        ([3], 0),
        ([1, 3, 5, 7], 0),  # stride two
        ([4, 3, 2, 1], 0),
        ([2, 2, 2], 0),
        ([3, 4, 5, 2, 3, 3, 4], 4),  # three separate runs, including a repeated view
    ],
)
def test_scalar_order_and_offsets(indices, saved):
    cpu = torch.arange(10, dtype=torch.float32)
    x = cpu.to("aurora")
    before = copies_saved()
    result = torch.stack([x[i] for i in indices], dim=-1)
    assert copies_saved() - before == saved
    torch.testing.assert_close(result.cpu(), cpu[indices])


def test_storage_boundaries_and_mixed_list():
    x = torch.arange(10, dtype=torch.float32).to("aurora")
    y = torch.arange(10, 20, dtype=torch.float32).to("aurora")
    half = y.half()
    inputs = [x[1], x[2], y[3], y[4], half[5], x[6], x[7]]
    for t in inputs:
        t.requires_grad_()
    before = copies_saved()
    result = torch.stack(inputs)
    assert copies_saved() - before == 3
    torch.testing.assert_close(result.cpu(), torch.tensor([1., 2., 13., 14., 15., 6., 7.]))
    # Every input retains its own gradient edge despite the wider source read.
    grads = torch.autograd.grad(result, inputs, x[:len(inputs)])
    for i, (t, grad) in enumerate(zip(inputs, grads)):
        torch.testing.assert_close(grad.cpu(), torch.tensor(i, dtype=t.dtype))


def test_cat_strides_empty_and_out_overlap():
    x = torch.arange(12, dtype=torch.float32).to("aurora")
    # Two noncontiguous vectors with consecutive starting offsets are not scalars.
    parts = [x[:6:2], x[1:7:2], x[:0], x[6:7], x[7:8]]
    before = copies_saved()
    result = torch.cat(parts)
    assert copies_saved() - before == 1
    torch.testing.assert_close(result.cpu(), torch.tensor([0., 2., 4., 1., 3., 5., 6., 7.]))
    parts = [x[i:i + 1] for i in range(4)]
    dst = torch.full((8,), -1., device="aurora")
    before = copies_saved()
    torch.cat(parts, out=dst[::2])
    assert copies_saved() == before
    torch.testing.assert_close(dst.cpu(), torch.tensor([0., -1., 1., -1., 2., -1., 3., -1.]))
    with pytest.raises(RuntimeError, match="overlap|single memory location"):
        torch.cat(parts, out=x[2:6])


@needs_train
def test_adapter_norm_replay():
    # Exercise unequal, non-integer partial sums across the 64-item batch
    # boundary. A small change in a clipping factor can flip a BF16 rounding
    # decision after AdamW and change the next rollout's gradients.
    gen = torch.Generator().manual_seed(3042)
    widths = (1025, 16 * 2048, 16 * 5632, 16 * 11264, 16 * 16384, 32769)
    rows = [torch.randn(widths[i % len(widths)], generator=gen) for i in range(70)]
    grads = [g.to("aurora") for g in rows]
    ref = torch.stack([g.double().norm() for g in rows]).float()
    observed = torch.stack([torch.stack(torch._foreach_norm(grads)) for _ in range(12)]).cpu()
    torch.testing.assert_close(observed[0], ref, rtol=2e-6, atol=0)
    assert torch.equal(observed, observed[0].expand_as(observed))
