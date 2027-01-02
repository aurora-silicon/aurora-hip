"""Frozen LM-head chunked CE parity, replay and workspace checks."""

import importlib.util

import pytest
import torch
import torch.nn.functional as F

try:
    import torch_aurora as au
except ImportError:
    au = None

pytestmark = pytest.mark.skipif(
    not hasattr(au, "chunked_cross_entropy") or not au.is_available(),
    reason="Requires torch_aurora with libaurora_train and an Aurora device",
)
needs_training_pkg = pytest.mark.skipif(
    importlib.util.find_spec("aurora_training") is None,
    reason="requires aurora-training",
)

DISABLE = "AURORA_HIP_DISABLE_CE_PRECOMPUTE"


@pytest.fixture(autouse=True)
def enable_fast_path(monkeypatch):
    monkeypatch.delenv(DISABLE, raising=False)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("smooth,ignore", [(0.0, -100), (0.15, 0)])
def test_frozen_parity_and_retained_graph(dtype, smooth, ignore):
    rng = torch.Generator().manual_seed(144)
    x = torch.randn(13, 19, generator=rng).to(dtype)
    w = torch.randn(61, 13, generator=rng).to(dtype)
    ids = torch.randint(1, 61, (38,), generator=rng)
    ids[::6] = ignore
    h = x.to("aurora").t().requires_grad_()
    weight = w.to("aurora")
    targets = ids.to("aurora")[::2]

    # Match the projection rounding, then differentiate CE and the projection
    # in FP32 to avoid reproducing low-precision gradient scaling in the oracle.
    z = (x.t().float() @ w.float().t()).to(dtype).float().requires_grad_()
    ref = F.cross_entropy(z, ids[::2], ignore_index=ignore, label_smoothing=smooth)
    (dz,) = torch.autograd.grad(ref, z)
    expected = dz @ w.float()
    tol = {torch.float32: 2e-5, torch.float16: 1e-3, torch.bfloat16: 8e-3}[dtype]
    before = au.cpu_fallback_count()
    loss = au.chunked_cross_entropy(h, weight, targets, ignore, smooth, 6)
    assert loss.dtype == torch.float32 and loss.ndim == 0
    torch.testing.assert_close(loss.cpu(), ref, atol=tol, rtol=tol)
    for scale in (0.0, -1.75, 0.375):
        (dx,) = torch.autograd.grad(loss, h, torch.full_like(loss, scale), retain_graph=True)
        assert dx.dtype == dtype
        torch.testing.assert_close(dx.cpu().float(), expected * scale, atol=tol, rtol=tol)
        assert dx.cpu()[ids[::2] == ignore].count_nonzero() == 0
    assert weight.grad is None
    assert au.cpu_fallback_count() == before


def test_fp16_unscaled_overflow_and_tiny_upstream():
    # The sum gradient is 90,000. It overflows half, while its mean fits.
    # At 2^-26 even the upstream scalar itself would round to zero in half.
    h = torch.zeros(5, 1, device="aurora", dtype=torch.float16, requires_grad=True)
    w = torch.tensor([[-60000], [60000], [60000], [60000]], dtype=torch.float16).to("aurora")
    ids = torch.tensor([0, -100, 0, 0, 0]).to("aurora")
    loss = au.chunked_cross_entropy(h, w, ids, chunk_size=2)
    for scale in (1.0, 2.0**-26):
        (dx,) = torch.autograd.grad(loss, h, torch.full_like(loss, scale), retain_graph=True)
        expected = torch.full((5, 1), 22500.0 * scale, dtype=torch.float16)
        expected[1] = 0
        torch.testing.assert_close(dx.cpu(), expected, atol=0, rtol=0)


def test_fp16_tiny_softmax_tail():
    # exp(-18) rounds to zero in half but its contribution to dX is visible.
    h = torch.tensor([[1.0, 0.0]], dtype=torch.float16).to("aurora").requires_grad_()
    w = torch.tensor([[0.0, 0.0], [-18.0, 60000.0]], dtype=torch.float16).to("aurora")
    loss = au.chunked_cross_entropy(h, w, torch.tensor([0]).to("aurora"))
    loss.backward()
    expected = torch.exp(torch.tensor(-18.0)) * 60000.0
    torch.testing.assert_close(h.grad.cpu()[0, 1].float(), expected, atol=0, rtol=0.002)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_autocast_fp32_master_and_large_scale(dtype):
    h = torch.zeros(2, 3, device="aurora", requires_grad=True)
    w = torch.tensor([[0.0, 0.125, 0.25], [0.25, 0.0, -0.25]]).to("aurora")
    ids = torch.tensor([0, 1]).to("aurora")
    with torch.amp.autocast("aurora", dtype=dtype):
        loss = au.chunked_cross_entropy(h, w, ids, chunk_size=1)
    assert loss.dtype == torch.float32
    loss.backward(torch.full_like(loss, 2.0**18))
    row = torch.tensor([0.25, -0.125, -0.5]) * 2.0**16
    torch.testing.assert_close(h.grad.cpu(), torch.stack([row, -row]))


@pytest.mark.parametrize("rows", [0, 9])
def test_no_valid_tokens(rows):
    h = torch.ones(rows, 7, device="aurora", requires_grad=True)
    w = torch.ones(17, 7, device="aurora")
    ids = torch.full((rows,), -100, dtype=torch.long, device="aurora")
    loss = au.chunked_cross_entropy(h, w, ids, label_smoothing=0.1, chunk_size=4)
    assert torch.isnan(loss.cpu())
    for scale in (1.0, float("nan")):
        (dx,) = torch.autograd.grad(loss, h, torch.full_like(loss, scale), retain_graph=True)
        torch.testing.assert_close(dx.cpu(), torch.zeros(rows, 7))


@pytest.mark.parametrize("train_hidden", [False, True])
def test_trainable_head(train_hidden):
    rng = torch.Generator().manual_seed(498)
    x = torch.randn(15, 7, generator=rng, requires_grad=train_hidden)
    w = torch.randn(31, 7, generator=rng, requires_grad=True)
    ids = torch.arange(15)
    ids[1::4] = -100
    ref = F.cross_entropy(x @ w.t(), ids, label_smoothing=0.05)
    (ref * -0.75).backward()
    h = x.detach().to("aurora").requires_grad_(train_hidden)
    weight = w.detach().to("aurora").requires_grad_()
    loss = au.chunked_cross_entropy(h, weight, ids.to("aurora"), -100, 0.05, 4)
    (loss * -0.75).backward()
    torch.testing.assert_close(loss.cpu(), ref)
    torch.testing.assert_close(weight.grad.cpu(), w.grad)
    if train_hidden:
        torch.testing.assert_close(h.grad.cpu(), x.grad)
    else:
        assert h.grad is None


def test_frozen_backward_has_no_logits_workspace(monkeypatch):
    rows, width, vocab, chunk = 129, 32, 4096, 32
    h = torch.randn(rows, width, device="aurora", dtype=torch.bfloat16, requires_grad=True)
    weight = torch.randn(vocab, width, device="aurora", dtype=h.dtype)
    ids = torch.arange(rows, device="aurora")
    chunk_bytes = chunk * vocab * h.element_size()

    def run(disable):
        monkeypatch.setenv(DISABLE, str(int(disable)))
        loss = au.chunked_cross_entropy(h, weight, ids, chunk_size=chunk)
        base = au.memory_allocated()
        au.reset_peak_memory_stats()
        (dx,) = torch.autograd.grad(loss, h)
        return loss.detach().cpu(), dx.cpu(), au.max_memory_allocated() - base

    count = torch.ops.aurora._ce_precompute_count
    before = count()
    fast, dx, peak = run(False)
    assert count() == before + 1
    control, control_dx, control_peak = run(True)
    torch.testing.assert_close(fast, control)
    torch.testing.assert_close(dx, control_dx, rtol=0.03, atol=0.001)
    # Positive control catches an ineffective toggle or an unobserved allocator.
    assert peak < chunk_bytes <= control_peak
    with torch.no_grad():
        monkeypatch.delenv(DISABLE)
        assert not au.chunked_cross_entropy(h, weight, ids, chunk_size=chunk).requires_grad
    assert count() == before + 1


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_frozen_graph_reloads_mask_and_scale(dtype):
    h = torch.randn(17, 16, device="aurora", dtype=dtype, requires_grad=True)
    w = torch.randn(64, 16, device="aurora", dtype=dtype)
    ids = torch.arange(17, device="aurora")
    grad = torch.ones((), device="aurora")

    def step():
        loss = au.chunked_cross_entropy(h, w, ids, label_smoothing=0.1, chunk_size=5)
        return loss, torch.autograd.grad(loss, h, grad)[0]

    step()
    graph = au.Graph()
    with au.graph(graph):
        captured = step()
    for ignored, scale in ((3, -2.0), (17, 1.0), (4, 0.375)):
        labels = torch.arange(17)
        labels[:ignored] = -100
        ids.copy_(labels)
        h.detach().copy_(torch.randn_like(h))
        grad.fill_(scale)
        graph.replay()
        actual = [t.cpu() for t in captured]
        for got, want in zip(actual, step()):
            torch.testing.assert_close(got, want.cpu(), rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize("chunk,hit", [(32, True), (16, False)])
@pytest.mark.parametrize("ignored", [False, True])
def test_pretrain_workspace_bound_and_scaling(monkeypatch, chunk, hit, ignored):
    torch.manual_seed(440)
    h = torch.randn(80, 32, device="aurora", dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(128, 32, device="aurora", dtype=h.dtype, requires_grad=True)
    ids = torch.arange(80)
    ids[::1 if ignored else 5] = -100
    targets = ids.to("aurora")
    count = torch.ops.aurora._ce_precompute_count
    before = count()
    for enabled in ("0", "1"):
        monkeypatch.setenv("AURORA_HIP_TRAIN_CE_PRECOMPUTE", enabled)
        loss = au.chunked_cross_entropy(h, w, targets, chunk_size=chunk)
        actual = [loss.detach().cpu()]
        for scale in (-1.5, 0.0, 2.0):
            grads = torch.autograd.grad(loss, (h, w), torch.full_like(loss, scale), retain_graph=True)
            actual.extend(g.cpu().float() for g in grads)
        if enabled == "0":
            reference = actual
        else:
            torch.testing.assert_close(actual[0], reference[0], equal_nan=True)
            for got, ref in zip(actual[1:], reference[1:], strict=True):
                assert (got - ref).norm() <= 0.015 * ref.norm()
    assert count() - before == int(hit)


@needs_training_pkg
@pytest.mark.parametrize("prefix,kept", [((5, 7), 4), ((0, 0), 8), ((9, 9), 8)])
def test_sft_host_labels_preserve_next_token_boundary(prefix, kept):
    from torch_aurora.hf_patch import _causal_loss_rows

    torch.manual_seed(734)
    x = torch.randn(2, 9, 32, device="aurora", requires_grad=True)
    w = torch.randn(64, 32, device="aurora")
    labels = torch.randint(0, 64, (2, 9))
    for row, skip in enumerate(prefix):
        labels[row, :skip] = -17

    def compute(ids, rows):
        h, targets = _causal_loss_rows(x, ids, -17)
        assert h.shape == (2 * rows, 32)
        loss = au.chunked_cross_entropy(h, w, targets.to("aurora"), -17, 0.0, 5)
        return loss.detach().cpu(), torch.autograd.grad(loss, x)[0].cpu()

    actual = compute(labels, kept)
    reference = compute(labels.to("aurora"), 8)
    torch.testing.assert_close(actual, reference, equal_nan=True)


@needs_training_pkg
def test_prompt_trim_keeps_full_gemm_tiles():
    from torch_aurora.hf_patch import _causal_loss_rows

    x = torch.randn(2, 256, 8)
    labels = torch.arange(512).view(2, 256)
    labels[0, :140] = -100
    labels[1, :150] = -100
    h, ids = _causal_loss_rows(x, labels, -100)
    assert h.shape == (256, 8)
    assert torch.equal(h.view(2, 128, 8), x[:, 127:255])
    assert torch.equal(ids.view(2, 128), labels[:, 128:])


@needs_training_pkg
@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("ignored", [False, True])
def test_shift_preserves_device_tiles(batch, ignored):
    from torch_aurora.hf_patch import _causal_loss_rows

    torch.manual_seed(333)
    x = torch.randn(batch, 256, 128, device="aurora", requires_grad=True)
    w = torch.randn(128, 128, device="aurora") * 0.0625
    labels = torch.randint(0, 128, (batch, 256))
    labels[:, :256 if ignored else 42] = -17
    ids = labels.to("aurora")
    before = au.cpu_fallback_count()

    def calc(frozen):
        h, targets = _causal_loss_rows(x, ids, -17, frozen=frozen)
        assert targets.numel() == batch * (256 if frozen else 255)
        loss = au.chunked_cross_entropy(h, w, targets, -17, 0.0, 256)
        dx = torch.autograd.grad(loss, x)[0]
        assert dx[:, -1].cpu().count_nonzero() == 0
        return loss.detach().cpu(), dx.cpu()

    torch.testing.assert_close(calc(True), calc(False), equal_nan=True)
    assert au.cpu_fallback_count() == before


@needs_training_pkg
@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("ignored", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_trainable_device_shift(batch, ignored, dtype):
    from torch_aurora.hf_patch import _causal_loss_rows

    torch.manual_seed(77)
    # A missing final token cannot contribute even through 0 * NaN in dWeight.
    source = torch.randn(batch, 256, 256, dtype=dtype)
    source[:, -1] = float("nan")
    x = source.to("aurora").requires_grad_()
    w = (torch.randn(128, 256, dtype=dtype) / 32).to("aurora").requires_grad_()
    labels = torch.randint(0, 128, (batch, 256))
    labels[:, :256 if ignored else 21] = -17
    ids = labels.to("aurora")
    before = au.cpu_fallback_count()
    h, targets = _causal_loss_rows(x, ids, -17, frozen=False)
    assert h.shape == (256 * batch, 256)
    assert h.view_as(x)[:, -1].cpu().count_nonzero() == 0
    torch.testing.assert_close(x.cpu(), source, equal_nan=True)
    torch.testing.assert_close(targets.cpu().view_as(labels), F.pad(labels[:, 1:], (0, 1), value=-17))

    def calc(hidden, y):
        loss = au.chunked_cross_entropy(hidden, w, y, -17, 0.0, 256)
        dx, dw = torch.autograd.grad(loss, (x, w))
        assert dx[:, -1].cpu().count_nonzero() == 0
        assert torch.isfinite(dw.cpu()).all()
        return loss.detach().cpu(), dx.cpu().float(), dw.cpu().float()

    got = calc(h, targets)
    ref = calc(x[:, :-1].reshape(-1, 256), ids[:, 1:].reshape(-1))
    torch.testing.assert_close(got[0], ref[0], atol=2e-5, rtol=1e-5, equal_nan=True)
    for a, b in zip(got[1:], ref[1:], strict=True):
        assert (a - b).norm() <= (2e-5 if dtype == torch.float32 else 0.015) * b.norm()
    assert au.cpu_fallback_count() == before


@pytest.mark.parametrize("chunk", [16, 128])
@pytest.mark.parametrize("ignored", [False, True])
def test_trainable_logits_retain_exact_gradients(monkeypatch, chunk, ignored):
    torch.manual_seed(334)
    h = torch.randn(83, 32, device="aurora", dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(128, 32, device="aurora", dtype=h.dtype, requires_grad=True)
    ids = torch.arange(83)
    ids[::1 if ignored else 5] = -100
    labels = ids.to("aurora")
    before = au.cpu_fallback_count()
    monkeypatch.delenv("AURORA_HIP_TRAIN_CE_PRECOMPUTE", raising=False)

    def run(enabled):
        monkeypatch.setenv("AURORA_HIP_TRAIN_CE_LOGITS", enabled)
        shapes = []

        def pack(tensor):
            shapes.append(tuple(tensor.shape))
            return tensor

        with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
            loss = au.chunked_cross_entropy(h, w, labels, label_smoothing=0.1, chunk_size=chunk)
        assert ((83, 128) in shapes) == (enabled == "1")
        results = [loss.detach().cpu()]
        for scale in (-1.5, 0.0, 2.0):
            grads = torch.autograd.grad(loss, (h, w), torch.full_like(loss, scale), retain_graph=True)
            results.extend(g.cpu() for g in grads)
        return results

    torch.testing.assert_close(run("1"), run("0"), rtol=0, atol=0, equal_nan=True)
    assert au.cpu_fallback_count() == before


def test_trainable_logits_cache_cap_and_priority(monkeypatch):
    monkeypatch.setenv("AURORA_HIP_TRAIN_CE_LOGITS", "1")
    monkeypatch.delenv("AURORA_HIP_TRAIN_CE_PRECOMPUTE", raising=False)

    def cached(rows, vocab):
        h = torch.randn(rows, 16, device="aurora", dtype=torch.bfloat16, requires_grad=True)
        w = torch.randn(vocab, 16, device="aurora", dtype=h.dtype, requires_grad=True)
        labels = torch.arange(rows, device="aurora") % vocab
        shapes = []

        def pack(tensor):
            shapes.append(tuple(tensor.shape))
            return tensor

        with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
            au.chunked_cross_entropy(h, w, labels, chunk_size=128)
        return (rows, vocab) in shapes

    monkeypatch.delenv("AURORA_HIP_TRAIN_CE_WIDE", raising=False)
    assert not cached(1025, 65536)
    monkeypatch.setenv("AURORA_HIP_TRAIN_CE_WIDE", "1")
    assert cached(1025, 65536)
    assert not cached(4097, 65536)
    monkeypatch.delenv("AURORA_HIP_TRAIN_CE_LOGITS")
    assert not cached(1025, 65536)
    monkeypatch.setenv("AURORA_HIP_TRAIN_CE_LOGITS", "1")
    assert cached(128, 256)
    monkeypatch.setenv("AURORA_HIP_TRAIN_CE_PRECOMPUTE", "1")
    assert not cached(128, 256)


def test_trainable_logits_graph_reloads_projection(monkeypatch):
    monkeypatch.setenv("AURORA_HIP_TRAIN_CE_LOGITS", "1")
    monkeypatch.delenv("AURORA_HIP_TRAIN_CE_PRECOMPUTE", raising=False)
    h = torch.randn(17, 16, device="aurora", dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(64, 16, device="aurora", dtype=h.dtype, requires_grad=True)
    labels = torch.arange(17, device="aurora")
    grad = torch.ones((), device="aurora")

    def step():
        loss = au.chunked_cross_entropy(h, w, labels, label_smoothing=0.1, chunk_size=5)
        return loss, *torch.autograd.grad(loss, (h, w), grad)

    step()
    graph = au.Graph()
    with au.graph(graph):
        captured = step()
    monkeypatch.delenv("AURORA_HIP_TRAIN_CE_LOGITS")
    for scale in (-2.0, 0.375):
        h.detach().copy_(torch.randn_like(h))
        w.detach().copy_(torch.randn_like(w))
        grad.fill_(scale)
        graph.replay()
        actual = [t.cpu() for t in captured]
        for got, want in zip(actual, step(), strict=True):
            torch.testing.assert_close(got, want.cpu(), rtol=0, atol=0)
