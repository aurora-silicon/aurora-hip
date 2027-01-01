"""Dense and strided operations used by rotate_half and its gradient."""

import pytest
import torch

au = pytest.importorskip("torch_aurora")
pytestmark = pytest.mark.skipif(not au.is_available(), reason="requires Aurora")


@pytest.mark.parametrize("n,offset", [(32767, 0), (32768, 0), (32769, 0), (65536, 1)])
def test_neg_and_fill(n, offset):
    x = torch.tensor([0., -0., 7., -8., float("inf"), -float("inf")]).repeat(n // 6 + 1)[:n]
    buf = torch.full((offset + n + 1,), 7., device="aurora")
    y = buf[offset:offset + n]
    y.copy_(x)
    assert torch.equal((-y).cpu().view(torch.int32), (-x).view(torch.int32))
    y.neg_()
    assert torch.equal(y.cpu().view(torch.int32), (-x).view(torch.int32))
    for value in (-2.25, -0., 0.):
        y.fill_(value)
        assert torch.equal(y.cpu().view(torch.int32), x.fill_(value).view(torch.int32))
        assert buf[-1].item() == 7. and (not offset or buf[0].item() == 7.)


@pytest.mark.parametrize("transpose", [False, True])
def test_rotate_half(transpose):
    def rotate(x):
        a, b = x[..., :64], x[..., 64:]
        return torch.cat((-b, a), -1)

    cpu = torch.randn(2, 129, 8, 128)
    x = cpu.to("aurora")
    if transpose:
        cpu = cpu.transpose(1, 2)
        x = x.transpose(1, 2)
    x.requires_grad_()
    out = rotate(x)
    assert torch.equal(out.cpu(), rotate(cpu))
    dy = torch.randn_like(cpu)
    out.backward(dy.to("aurora"))
    assert torch.equal(x.grad.cpu(), -rotate(dy))


def test_neg_fill_replay():
    x = torch.ones(32768, device="aurora")
    y = torch.empty_like(x)
    y.fill_(3.)
    -x
    graph = au.Graph()
    with au.graph(graph):
        y.fill_(-4.)
        z = -x
    for v in [2., -3.]:
        x.fill_(v)
        y.zero_()
        graph.replay()
        assert torch.equal(z.cpu(), -x.cpu())
        assert torch.equal(y.cpu(), torch.full((32768,), -4.))
