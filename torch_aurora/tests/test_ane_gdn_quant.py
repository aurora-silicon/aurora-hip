"""Run with PYTHONPATH=<cmake-build> python -m unittest torch_aurora/tests/test_ane_gdn_quant.py.

Comprehensive verification of:
  - Vulkan external interop capabilities
  - ANE device info, analytical split solver, calibration cache, surface pack/unpack
  - AneSharedSurface, AneLinear, AneMultiLinear, AneSwiGLU, AneGeGLU, AneGeluMLP
  - AneFrozenLoraLinear forward + autograd backward (dX, dA, dB)
  - patch_model_ane / unpatch_model_ane (including shared_surfaces pooling)
  - patch_hf(ane=True) / unpatch_hf (inference + lora modes, MoE expert skipping, grad symmetry)
  - patch_hf(gdn=True) / unpatch_hf (inference fast path + autograd preservation)
  - Gated DeltaNet ops: gdn_causal_conv1d, gdn_gated_rmsnorm, gdn_step, gdn_prefill
  - state_codec_encode / state_codec_decode & lora_add
  - Affine Q4/Q8 quantize/dequantize/linear, INT8 symmetric & linear_int8_act
  - moe_sorted_grouped_gemm & moe_affine_grouped_gemm
  - NVFP4 block-16 & WHT-256 hardened NVFP4 ops (quantize, dequantize, linear_nvfp4)
"""

from __future__ import annotations

import copy
import math
import unittest
from unittest.mock import patch

import torch
import torch.nn as nn
import torch.nn.functional as F

import torch_aurora as au
from torch_aurora import ane as ane_mod
from torch_aurora import gdn as gdn_mod

_E2M1_MAGS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _has_binding(name: str) -> bool:
    return hasattr(au._C, name)


def _cpu_e4m3fn_decode(byte_val: int) -> float:
    b = int(byte_val) & 0xFF
    sign = -1.0 if (b & 0x80) else 1.0
    exp = (b >> 3) & 0xF
    mant = b & 0x7
    if exp == 0xF and mant == 0x7:
        return float("nan")
    if exp == 0:
        return sign * (mant / 8.0) * (2.0**-6)
    return sign * (1.0 + mant / 8.0) * (2.0 ** (exp - 7))


def _cpu_nvfp4_dequant(packed_u32: torch.Tensor, scales_u8: torch.Tensor) -> torch.Tensor:
    packed = packed_u32.cpu().to(torch.int64) & 0xFFFFFFFF
    scales = scales_u8.cpu().to(torch.uint8)
    rows, packed_cols = packed.shape
    cols = packed_cols * 8
    out = torch.empty((rows, cols), dtype=torch.float32)
    lut = torch.tensor(
        [_E2M1_MAGS[i] for i in range(8)] + [-_E2M1_MAGS[i] for i in range(8)],
        dtype=torch.float32,
    )
    for r in range(rows):
        for w in range(packed_cols):
            word = int(packed[r, w].item())
            block = (w * 8) // 16
            sc = _cpu_e4m3fn_decode(int(scales[r, block].item()))
            for j in range(8):
                nibble = (word >> (4 * j)) & 0xF
                out[r, w * 8 + j] = float(lut[nibble].item()) * sc
    return out


def _cpu_wht_256(x: torch.Tensor) -> torch.Tensor:
    """Orthonormal 256-point Walsh-Hadamard transform (scale 1/16, self-inverse)."""
    orig_shape = x.shape
    y = x.float().reshape(-1, 256).clone()
    h = 1
    while h < 256:
        y = y.view(-1, 256 // (2 * h), 2, h)
        a = y[:, :, 0, :].clone()
        b = y[:, :, 1, :].clone()
        y[:, :, 0, :] = a + b
        y[:, :, 1, :] = a - b
        y = y.view(-1, 256)
        h *= 2
    return (y / 16.0).reshape(orig_shape)


def _cpu_gdn_causal_conv1d(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    state_in: torch.Tensor | None = None,
    apply_silu: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    seq_len, channels = x.shape
    k = weight.shape[1]
    xf = x.float()
    wf = weight.float()
    if state_in is None:
        si = torch.zeros((k - 1, channels), dtype=torch.float32)
    else:
        si = state_in.float()
    buf = torch.cat([si, xf], dim=0)
    out = torch.zeros((seq_len, channels), dtype=torch.float32)
    for t in range(seq_len):
        for j in range(k):
            out[t] += buf[t + j] * wf[:, j]
    if bias is not None:
        out = out + bias.float()
    if apply_silu:
        out = F.silu(out)
    state_out = buf[seq_len : seq_len + k - 1].clone()
    return out, state_out


def _cpu_gdn_recurrence(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    decay: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
    scale: float = 0.0,
    l2_norm_qk: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    seq_len, num_k_heads, dk = q.shape
    num_heads, dv = v.shape[1], v.shape[2]
    gqa = num_heads // num_k_heads
    sc = (1.0 / math.sqrt(dk)) if scale <= 0.0 else float(scale)
    st = state.float().clone()
    out = torch.empty((seq_len, num_heads, dv), dtype=torch.float32)
    qf = q.float()
    kf = k.float()
    vf = v.float()
    df = decay.float()
    bf = beta.float()
    for t in range(seq_len):
        for h in range(num_heads):
            hk = h // gqa
            qt = qf[t, hk]
            kt = kf[t, hk]
            if l2_norm_qk:
                qt = qt / torch.sqrt((qt * qt).sum() + 1e-6)
                kt = kt / torch.sqrt((kt * kt).sum() + 1e-6)
            st[h] = st[h] * df[t, h]
            kv_pred = torch.matmul(kt, st[h])
            delta = bf[t, h] * (vf[t, h] - kv_pred)
            st[h] = st[h] + torch.outer(kt, delta)
            out[t, h] = torch.matmul(qt * sc, st[h])
    return out, st


def _cpu_affine_dequant(
    packed_u32: torch.Tensor,
    scales: torch.Tensor,
    biases: torch.Tensor,
    bits: int,
    group_size: int,
) -> torch.Tensor:
    packed = packed_u32.cpu().to(torch.int64) & 0xFFFFFFFF
    rows = packed.shape[0]
    vals_per_word = 32 // bits
    mask = (1 << bits) - 1
    cols = packed.shape[1] * vals_per_word
    out = torch.empty((rows, cols), dtype=torch.float32)
    sc = scales.cpu().float()
    bi = biases.cpu().float()
    for w in range(packed.shape[1]):
        word = packed[:, w]
        for j in range(vals_per_word):
            c = w * vals_per_word + j
            g = c // group_size
            code = ((word >> (bits * j)) & mask).float()
            out[:, c] = code * sc[:, g] + bi[:, g]
    return out


# Lightweight mock HF modules for patch_hf testing without downloading checkpoints.
class Qwen3RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        var = hidden_states.float().pow(2).mean(-1, keepdim=True)
        out = hidden_states.float() * torch.rsqrt(var + self.variance_epsilon)
        return (out * self.weight.float()).to(hidden_states.dtype)


class Qwen3MLP(nn.Module):
    def __init__(self, hidden: int, ff: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, ff, bias=False)
        self.up_proj = nn.Linear(hidden, ff, bias=False)
        self.down_proj = nn.Linear(ff, hidden, bias=False)
        self.act_fn = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class Qwen3Attention(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.k_proj = nn.Linear(hidden, hidden, bias=False)
        self.v_proj = nn.Linear(hidden, hidden, bias=False)
        self.o_proj = nn.Linear(hidden, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        return self.o_proj(q + k + v)


class Qwen3MoeExperts(nn.Module):
    def __init__(self, hidden: int, ff: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, ff, bias=False)
        self.up_proj = nn.Linear(hidden, ff, bias=False)
        self.down_proj = nn.Linear(ff, hidden, bias=False)


class Qwen3MoeSparseMoeBlock(nn.Module):
    def __init__(self, hidden: int, ff: int):
        super().__init__()
        self.experts = Qwen3MoeExperts(hidden, ff)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e = self.experts
        return e.down_proj(F.silu(e.gate_proj(x)) * e.up_proj(x))


class Qwen3_5RMSNormGated(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, hidden_states: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        x_f = hidden_states.float()
        var = x_f.pow(2).mean(-1, keepdim=True)
        normed = x_f * torch.rsqrt(var + self.eps) * self.weight.float()
        return (normed * F.silu(gate.float())).to(hidden_states.dtype)


class Qwen3_5GatedDeltaNet(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.conv1d = nn.Conv1d(hidden, hidden, kernel_size=4, groups=hidden, bias=False)
        self.norm = Qwen3_5RMSNormGated(hidden)
        self.out_proj = nn.Linear(hidden, hidden, bias=False)

    def forward(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        return self.out_proj(self.norm(x, gate))


class _MockLayer(nn.Module):
    def __init__(self, hidden: int, ff: int, with_moe: bool = False, with_gdn: bool = False):
        super().__init__()
        self.norm = Qwen3RMSNorm(hidden)
        self.attn = Qwen3Attention(hidden)
        self.mlp = Qwen3MLP(hidden, ff)
        if with_moe:
            self.moe = Qwen3MoeSparseMoeBlock(hidden, ff)
        if with_gdn:
            self.linear_attn = Qwen3_5GatedDeltaNet(hidden)


class _MockBackbone(nn.Module):
    def __init__(
        self, hidden: int, ff: int, num_layers: int = 2, with_moe: bool = False, with_gdn: bool = False
    ):
        super().__init__()
        self.layers = nn.ModuleList(
            [_MockLayer(hidden, ff, with_moe=with_moe, with_gdn=with_gdn) for _ in range(num_layers)]
        )


class Qwen3ForCausalLM(nn.Module):
    def __init__(
        self, hidden: int = 32, ff: int = 64, num_layers: int = 2, with_moe: bool = False, with_gdn: bool = False
    ):
        super().__init__()
        self.model = _MockBackbone(hidden, ff, num_layers=num_layers, with_moe=with_moe, with_gdn=with_gdn)
        self.lm_head = nn.Linear(hidden, 64, bias=False)


class AneGdnQuantTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        assert au.is_available(), "Aurora device must be available"

    def setUp(self):
        torch.manual_seed(2026)
        au.empty_cache()

    def test_interop_caps_and_ane_device_info(self):
        caps = au.interop_caps()
        for key in (
            "has_dma_buf",
            "has_external_semaphore_fd",
            "has_sync_file_import",
            "has_sync_file_export",
            "has_external_memory_host",
            "has_coop_mat_16x16x16",
        ):
            self.assertIn(key, caps)
            self.assertIsInstance(caps[key], bool)

        info = au.ane_device_info()
        for key in (
            "available",
            "compiled_with_lily_ane",
            "device_path",
            "abi_version",
            "chip_family",
            "tile_count",
            "supports_dma_buf_sync",
            "supports_external_surfaces",
            "drops_replay_snapshot",
        ):
            self.assertIn(key, info)
        self.assertEqual(bool(info["available"]), au.ane_available())

    def test_ane_analytical_split_and_calibration_cache(self):
        if not _has_binding("ane_default_channel_share"):
            self.skipTest("built without libaurora_ane")
        ch = ane_mod.ane_default_channel_share(17, True)
        tok = ane_mod.ane_default_token_share(17, True)
        self.assertGreaterEqual(ch, 0.0)
        self.assertLessEqual(ch, 1.0)
        self.assertGreaterEqual(tok, 0.0)
        self.assertLessEqual(tok, 1.0)

        dec = ane_mod.ane_solve_two_point_split(
            gpu_only_ns=1000.0,
            low_point={"share": 0.2, "ane_ns": 300.0, "gpu_ns": 800.0, "combined_ns": 850.0},
            high_point={"share": 0.5, "ane_ns": 750.0, "gpu_ns": 500.0, "combined_ns": 820.0},
            min_gain=0.02,
        )
        for key in ("ane_share", "contention_factor", "predicted_gain", "use_ane"):
            self.assertIn(key, dec)
        self.assertGreaterEqual(dec["ane_share"], 0.0)
        self.assertLessEqual(dec["ane_share"], 1.0)

        aligned = au._C.ane_align_split_units(1000, 0.33, 64)
        self.assertEqual(aligned % 64, 0)
        self.assertGreaterEqual(aligned, 0)
        self.assertLessEqual(aligned, 1000)

        # Safe no-op even without ANE hardware.
        au.ane_clear_calibration_cache()

    def test_ane_surface_pack_unpack(self):
        if not _has_binding("ane_pack_surface"):
            self.skipTest("built without libaurora_ane")
        m, c = 19, 32
        stride = au._C.ane_surface_row_stride_bytes(m)
        alloc = au._C.ane_surface_alloc_bytes(c, m)
        self.assertEqual(stride % 64, 0)
        self.assertGreaterEqual(alloc, c * stride)

        for dtype, tol in ((torch.float32, 2e-2), (torch.float16, 2e-3), (torch.bfloat16, 2e-2)):
            src_cpu = torch.randn((m, c), dtype=dtype)
            src = src_cpu.to("aurora")
            surf = ane_mod.ane_pack_surface(src, row_stride_bytes=stride)
            self.assertGreaterEqual(surf.nbytes, c * stride)
            # Also verify caller-allocated ANE page-aligned surface buffer.
            surf_alloc = torch.empty((alloc,), device="aurora", dtype=torch.uint8)
            ane_mod.ane_pack_surface(src, dst=surf_alloc, row_stride_bytes=stride)

            dst = torch.empty((m, c), device="aurora", dtype=dtype)
            ane_mod.ane_unpack_surface(surf, dst=dst, row_stride_bytes=stride, accumulate=False)
            self.assertTrue(
                torch.allclose(dst.cpu().float(), src_cpu.float(), atol=tol, rtol=tol),
                f"surface roundtrip failed for {dtype}",
            )

            # Accumulate path: dst += unpacked(surf)
            base_cpu = torch.randn((m, c), dtype=dtype)
            dst_acc = base_cpu.to("aurora")
            ane_mod.ane_unpack_surface(surf, dst=dst_acc, row_stride_bytes=stride, accumulate=True)
            expected = base_cpu.float() + src_cpu.float()
            self.assertTrue(
                torch.allclose(dst_acc.cpu().float(), expected, atol=tol * 2, rtol=tol * 2),
                f"surface accumulate failed for {dtype}",
            )

    def test_ane_linear_fallback_and_hw(self):
        in_f, out_f = 32, 48
        w = torch.randn((out_f, in_f), dtype=torch.float32)
        b = torch.randn((out_f,), dtype=torch.float32)
        mod = au.AneLinear(in_f, out_f, w, b, chunk_m=64, min_tokens=32).to("aurora")

        # Below min_tokens: always exercises GPU fallback cleanly.
        x_small_cpu = torch.randn((2, 4, in_f), dtype=torch.float32)
        y_small = mod(x_small_cpu.to("aurora")).cpu()
        ref_small = F.linear(x_small_cpu, w, b)
        self.assertTrue(torch.allclose(y_small, ref_small, atol=1e-4, rtol=1e-4))

        # Larger batch: exercises ANE if available, else GPU fallback.
        x_big_cpu = torch.randn((64, in_f), dtype=torch.float16)
        y_big = mod(x_big_cpu.to("aurora")).cpu()
        ref_big = F.linear(x_big_cpu.float(), w, b)
        tol = 0.25 if mod.uses_ane else 5e-3
        self.assertTrue(torch.allclose(y_big.float(), ref_big, atol=tol, rtol=tol))

        # cached_split_decision returns None or well-formed dict.
        dec = mod.cached_split_decision(64, torch.float16)
        if dec is not None:
            for key in ("ane_share", "contention_factor", "predicted_gain", "use_ane"):
                self.assertIn(key, dec)

        # Round-trip to nn.Linear
        lin = mod.to_linear()
        self.assertIsInstance(lin, nn.Linear)
        self.assertEqual(lin.in_features, in_f)
        self.assertEqual(lin.out_features, out_f)
        au.ane_clear_calibration_cache()

    def test_ane_shared_surface_hardware(self):
        info = au.ane_device_info()
        if not (au.ane_available() and info.get("supports_external_surfaces")):
            self.skipTest("ANE external shared surfaces unavailable on this host")
        in_f, out_f, chunk_m = 64, 64, 64
        in_bytes = au._C.ane_surface_alloc_bytes(in_f, chunk_m)
        out_bytes = au._C.ane_surface_alloc_bytes(out_f, chunk_m)
        si = au.AneSharedSurface(in_bytes)
        so = au.AneSharedSurface(out_bytes)
        self.assertGreaterEqual(si.size_bytes, in_bytes)
        self.assertGreaterEqual(so.size_bytes, out_bytes)

        w1 = torch.randn((out_f, in_f), dtype=torch.float16)
        w2 = torch.randn((out_f, in_f), dtype=torch.float16)
        l1 = au.AneLinear(
            in_f, out_f, w1, quant="int8", chunk_m=chunk_m, min_tokens=1,
            shared_input=si, shared_output=so,
        ).to("aurora")
        l2 = au.AneLinear(
            in_f, out_f, w2, quant="int8", chunk_m=chunk_m, min_tokens=1,
            shared_input=si, shared_output=so,
        ).to("aurora")
        # Drop Python local references to prove C++ keep_alive + shared_ptr keep surfaces alive.
        del si, so
        x = torch.randn((64, in_f), dtype=torch.float16, device="aurora")
        y1 = l1(x)
        y2 = l2(x)
        self.assertEqual(tuple(y1.shape), (64, out_f))
        self.assertEqual(tuple(y2.shape), (64, out_f))

    def test_ane_multi_linear_fallback_and_hw(self):
        in_f = 32
        outs_f = [16, 24, 32]
        ws = [torch.randn((o, in_f), dtype=torch.float32) for o in outs_f]
        bs = [torch.randn((o,), dtype=torch.float32) for o in outs_f]

        mod = au.AneMultiLinear(
            in_f, outs_f, bias=True, chunk_m=64, min_tokens=32, weights=ws, biases=bs
        ).to("aurora")
        self.assertEqual(mod.output_count, 3)

        # Fallback path (small M)
        x_small = torch.randn((2, 5, in_f), dtype=torch.float32)
        ys_small = mod(x_small.to("aurora"))
        self.assertIsInstance(ys_small, tuple)
        self.assertEqual(len(ys_small), 3)
        for y, w, b in zip(ys_small, ws, bs):
            ref = F.linear(x_small, w, b)
            self.assertTrue(torch.allclose(y.cpu(), ref, atol=1e-4, rtol=1e-4))

        # Autocast dtype casting check
        with au.amp.autocast(enabled=True, dtype=torch.float16):
            ys_ac = mod(x_small.to("aurora"))
        for y in ys_ac:
            self.assertEqual(y.dtype, torch.float16)

        # Larger M (exercises ANE when available, else GPU fallback)
        x_big = torch.randn((64, in_f), dtype=torch.float16)
        with torch.no_grad():
            ys_big = mod(x_big.to("aurora"))
        tol = 0.25 if mod.uses_ane else 5e-3
        for y, w, b in zip(ys_big, ws, bs):
            ref = F.linear(x_big.float(), w, b)
            self.assertTrue(torch.allclose(y.cpu().float(), ref, atol=tol, rtol=tol))

        # Chunked path (tokens > chunk_m) under no_grad so ANE path runs when available
        mod_chunked = au.AneMultiLinear(
            in_f, outs_f, bias=True, chunk_m=32, min_tokens=1, weights=ws, biases=bs
        ).to("aurora")
        x_chunked = torch.randn((80, in_f), dtype=torch.float16)
        with torch.no_grad():
            ys_chunked = mod_chunked(x_chunked.to("aurora"))
        tol_chunked = 0.25 if mod_chunked.uses_ane else 5e-3
        for y, w, b in zip(ys_chunked, ws, bs):
            self.assertEqual(tuple(y.shape), (80, w.shape[0]))
            ref = F.linear(x_chunked.float(), w, b)
            self.assertTrue(
                torch.allclose(y.cpu().float(), ref, atol=tol_chunked, rtol=tol_chunked)
            )

        # Deterministic spy verification of the tokens > chunk_m ANE chunking loop
        # (runs on both ANE and non-ANE hosts).
        class _SpyMultiHandle:
            def __init__(self, weights_dev, biases_dev):
                self.weights_dev = weights_dev
                self.biases_dev = biases_dev
                self.kick_rows: list[int] = []
                self.finish_rows: list[int] = []
                self._last_x = None

            def kick(self, x_chunk):
                self.kick_rows.append(int(x_chunk.shape[0]))
                self._last_x = x_chunk

            def finish(self, outs, dtype, m, accumulate=False):
                self.finish_rows.append(int(m))
                results = []
                for idx, (w_d, b_d) in enumerate(zip(self.weights_dev, self.biases_dev)):
                    y = F.linear(self._last_x, w_d.to(dtype), b_d.to(dtype))
                    if outs is not None:
                        if accumulate:
                            outs[idx].add_(y)
                        else:
                            outs[idx].copy_(y)
                        results.append(outs[idx])
                    else:
                        results.append(y)
                return results

        mod_spy = au.AneMultiLinear(
            in_f, outs_f, bias=True, chunk_m=32, min_tokens=1,
            weights=ws, biases=bs, compile_now=False,
        ).to("aurora")
        spy = _SpyMultiHandle(
            [w.to("aurora") for w in ws],
            [b.to("aurora") for b in bs],
        )
        mod_spy._handle = spy
        with torch.no_grad():
            ys_spy = mod_spy(x_chunked.to("aurora"))
        self.assertEqual(spy.kick_rows, [32, 32, 16])
        self.assertEqual(spy.finish_rows, [32, 32, 16])
        for y, w, b in zip(ys_spy, ws, bs):
            self.assertEqual(tuple(y.shape), (80, w.shape[0]))
            ref = F.linear(x_chunked.float(), w, b)
            self.assertTrue(torch.allclose(y.cpu().float(), ref, atol=5e-3, rtol=5e-3))

        # Autograd guard: requires_grad on input and weights must keep backward intact
        # even when an ANE handle is attached.
        mod_grad = au.AneMultiLinear(
            in_f, outs_f, bias=True, chunk_m=32, min_tokens=1, weights=ws, biases=bs
        ).to("aurora")
        spy_grad = _SpyMultiHandle(
            [w.to("aurora") for w in ws],
            [b.to("aurora") for b in bs],
        )
        if not mod_grad.uses_ane:
            mod_grad._handle = spy_grad
        x_grad_cpu = torch.randn((40, in_f), dtype=torch.float32, requires_grad=True)
        ws_ref = [w.detach().clone().requires_grad_(True) for w in ws]
        bs_ref = [b.detach().clone().requires_grad_(True) for b in bs]
        x_grad_dev = x_grad_cpu.detach().to("aurora").requires_grad_(True)
        ys_grad = mod_grad(x_grad_dev)
        self.assertEqual(spy_grad.kick_rows, [])
        loss = sum(y.sum() for y in ys_grad)
        loss.backward()
        ref_loss = sum(F.linear(x_grad_cpu, w, b).sum() for w, b in zip(ws_ref, bs_ref))
        ref_loss.backward()
        self.assertIsNotNone(x_grad_dev.grad)
        self.assertTrue(
            torch.allclose(x_grad_dev.grad.cpu(), x_grad_cpu.grad, atol=1e-4, rtol=1e-4)
        )
        for w_param, w_ref in zip(mod_grad.weights, ws_ref):
            self.assertIsNotNone(w_param.grad)
            self.assertTrue(torch.allclose(w_param.grad.cpu(), w_ref.grad, atol=1e-4, rtol=1e-4))
        for b_param, b_ref in zip(mod_grad.biases, bs_ref):
            self.assertIsNotNone(b_param.grad)
            self.assertTrue(torch.allclose(b_param.grad.cpu(), b_ref.grad, atol=1e-4, rtol=1e-4))

    def test_ane_subgraph_mlps(self):
        hidden, ff = 32, 64
        gate = torch.randn((ff, hidden), dtype=torch.float32) * 0.2
        up = torch.randn((ff, hidden), dtype=torch.float32) * 0.2
        down = torch.randn((hidden, ff), dtype=torch.float32) * 0.2
        x_cpu = torch.randn((8, hidden), dtype=torch.float32)
        x = x_cpu.to("aurora")

        swiglu = au.AneSwiGLU(gate, up, down, chunk_m=64, min_tokens=32).to("aurora")
        y_swi = swiglu(x).cpu()
        ref_swi = F.linear(F.silu(F.linear(x_cpu, gate)) * F.linear(x_cpu, up), down)
        self.assertTrue(torch.allclose(y_swi, ref_swi, atol=1e-4, rtol=1e-4))

        geglu = au.AneGeGLU(gate, up, down, chunk_m=64, min_tokens=32).to("aurora")
        y_ge = geglu(x).cpu()
        ref_ge = F.linear(F.gelu(F.linear(x_cpu, gate)) * F.linear(x_cpu, up), down)
        self.assertTrue(torch.allclose(y_ge, ref_ge, atol=1e-4, rtol=1e-4))

        gelu = au.AneGeluMLP(up, down, chunk_m=64, min_tokens=32).to("aurora")
        y_g = gelu(x).cpu()
        ref_g = F.linear(F.gelu(F.linear(x_cpu, up)), down)
        self.assertTrue(torch.allclose(y_g, ref_g, atol=1e-4, rtol=1e-4))

    def test_ane_frozen_lora_forward_and_backward(self):
        in_f, out_f, r = 32, 48, 8
        w = torch.randn((out_f, in_f), dtype=torch.float32) * 0.2
        b = torch.randn((out_f,), dtype=torch.float32) * 0.1
        mod = au.AneFrozenLoraLinear(
            in_f, out_f, w, b, r=r, lora_alpha=16.0, chunk_m=64, min_tokens=32
        ).to("aurora")
        with torch.no_grad():
            mod.lora_B.copy_(torch.randn_like(mod.lora_B) * 0.1)

        a_cpu = mod.lora_A.detach().cpu().clone().requires_grad_(True)
        b_cpu = mod.lora_B.detach().cpu().clone().requires_grad_(True)
        x_cpu = torch.randn((16, in_f), dtype=torch.float32, requires_grad=True)
        x_dev = x_cpu.detach().to("aurora").requires_grad_(True)

        y_dev = mod(x_dev)
        dy_cpu = torch.randn_like(y_dev.detach().cpu())
        y_dev.backward(dy_cpu.to("aurora"))

        scale = 16.0 / r
        y_ref = F.linear(x_cpu, w, b) + F.linear(F.linear(x_cpu, a_cpu), b_cpu) * scale
        y_ref.backward(dy_cpu)

        self.assertTrue(torch.allclose(y_dev.detach().cpu(), y_ref.detach(), atol=1e-4, rtol=1e-4))
        self.assertTrue(torch.allclose(x_dev.grad.cpu(), x_cpu.grad, atol=1e-4, rtol=1e-4))
        self.assertTrue(torch.allclose(mod.lora_A.grad.cpu(), a_cpu.grad, atol=1e-4, rtol=1e-4))
        self.assertTrue(torch.allclose(mod.lora_B.grad.cpu(), b_cpu.grad, atol=1e-4, rtol=1e-4))

    def test_patch_model_ane_and_hf_patch_ane(self):
        model = Qwen3ForCausalLM(hidden=32, ff=64, num_layers=2, with_moe=True).to("aurora")
        orig_grad_flags = {name: p.requires_grad for name, p in model.named_parameters()}
        summary_no_ane = au.patch_hf(model, rms_norm=True, rope=False, swiglu=False, chunked_ce=False, moe=False)
        self.assertNotIn("ane", summary_no_ane)
        self.assertNotIn("gdn_norms", summary_no_ane)
        au.unpatch_hf(model)

        # Inference mode: MoE experts must be skipped, non-MoE linears replaced.
        summary_inf = au.patch_hf(
            model, rms_norm=False, rope=False, swiglu=False, chunked_ce=False, moe=False,
            ane=True, ane_mode="inference", ane_shared_surfaces=True,
        )
        self.assertGreater(summary_inf["ane"], 0)
        for layer in model.model.layers:
            self.assertIsInstance(layer.attn.q_proj, au.AneLinear)
            self.assertIsInstance(layer.mlp.gate_proj, au.AneLinear)
            self.assertIsInstance(layer.moe.experts.gate_proj, nn.Linear)
        if au.ane_available() and au.ane_device_info().get("supports_external_surfaces"):
            l0 = model.model.layers[0].attn.q_proj
            l1 = model.model.layers[1].attn.q_proj
            self.assertIsNotNone(l0._shared_input)
            self.assertIs(l0._shared_input, l1._shared_input)
        unpatch_inf = au.unpatch_hf(model)
        self.assertEqual(unpatch_inf["ane"], summary_inf["ane"])
        for name, p in model.named_parameters():
            self.assertEqual(p.requires_grad, orig_grad_flags[name])

        # LoRA mode: restores original requires_grad symmetry on unpatch.
        summary_lora = au.patch_hf(
            model, rms_norm=False, rope=False, swiglu=False, chunked_ce=False, moe=False,
            ane=True, ane_mode="lora", ane_lora_r=4,
        )
        self.assertEqual(summary_lora["ane"], summary_inf["ane"])
        self.assertIsInstance(model.model.layers[0].attn.q_proj, au.AneFrozenLoraLinear)
        au.unpatch_hf(model)
        self.assertIsInstance(model.model.layers[0].attn.q_proj, nn.Linear)
        for name, p in model.named_parameters():
            self.assertEqual(p.requires_grad, orig_grad_flags[name])

        # Direct patch_model_ane / unpatch_model_ane
        pm_summary, restores = au.patch_model_ane(model.model, mode="inference", shared_surfaces=True)
        self.assertIn("shared_surfaces", pm_summary)
        self.assertGreater(pm_summary["replaced"], 0)
        restored = au.unpatch_model_ane(restores)
        self.assertEqual(restored, pm_summary["replaced"])

    def test_patch_hf_gdn(self):
        if not _has_binding("gdn_gated_rmsnorm"):
            self.skipTest("built without libaurora_gdn")
        model = Qwen3ForCausalLM(hidden=32, ff=64, num_layers=2, with_gdn=True).to("aurora")
        # Default gdn=False must not add gdn_norms key.
        s_off = au.patch_hf(model, rms_norm=False, rope=False, swiglu=False, chunked_ce=False, moe=False)
        self.assertNotIn("gdn_norms", s_off)
        au.unpatch_hf(model)

        s_on = au.patch_hf(
            model, rms_norm=False, rope=False, swiglu=False, chunked_ce=False, moe=False, gdn=True
        )
        self.assertEqual(s_on["gdn_norms"], 2)

        x_cpu = torch.randn((4, 32), dtype=torch.float32)
        z_cpu = torch.randn((4, 32), dtype=torch.float32)
        norm_mod = model.model.layers[0].linear_attn.norm
        ref = copy.deepcopy(norm_mod).cpu()
        # Inference path uses gdn_gated_rmsnorm.
        with torch.no_grad():
            y_dev = norm_mod(x_cpu.to("aurora"), z_cpu.to("aurora"))
        y_ref = ref(x_cpu, z_cpu)
        self.assertTrue(torch.allclose(y_dev.cpu(), y_ref, atol=1e-4, rtol=1e-4))

        # Verify patched inference call actually invokes gdn_gated_rmsnorm.
        real_op = au.gdn_gated_rmsnorm
        with patch.object(au, "gdn_gated_rmsnorm", wraps=real_op) as spy:
            au.unpatch_hf(model)
            au.patch_hf(
                model, rms_norm=False, rope=False, swiglu=False, chunked_ce=False, moe=False, gdn=True
            )
            with torch.no_grad():
                _ = norm_mod(x_cpu.to("aurora"), z_cpu.to("aurora"))
            self.assertEqual(spy.call_count, 1)

            # Grad-enabled path must preserve autograd by falling back to original forward.
            xg = x_cpu.clone().to("aurora").requires_grad_(True)
            zg = z_cpu.clone().to("aurora").requires_grad_(True)
            yg = norm_mod(xg, zg)
            self.assertTrue(yg.requires_grad)
            self.assertEqual(spy.call_count, 1)
            yg.sum().backward()
            self.assertIsNotNone(xg.grad)
            self.assertIsNotNone(zg.grad)

        u = au.unpatch_hf(model)
        self.assertEqual(u["gdn_norms"], 2)

        # Negative tests: unsupported GatedRMSNorm attributes must not be patched.
        for label, attr, val in (
            ("bias", "bias", nn.Parameter(torch.zeros(32))),
            ("norm_before_gate", "norm_before_gate", False),
            ("activation", "activation", "gelu"),
        ):
            bad_norm = Qwen3_5RMSNormGated(32).to("aurora")
            if isinstance(val, nn.Parameter):
                setattr(bad_norm, attr, nn.Parameter(val.detach().to("aurora")))
            else:
                setattr(bad_norm, attr, val)
            s_bad = au.patch_hf(
                bad_norm,
                rms_norm=False,
                rope=False,
                swiglu=False,
                chunked_ce=False,
                moe=False,
                gdn=True,
            )
            self.assertEqual(s_bad["gdn_norms"], 0, f"unexpectedly patched norm with {label}={val}")
            au.unpatch_hf(bad_norm)

        # Calling a patched norm with extra kwargs must fall back cleanly.
        class _KwargsGatedRMSNorm(Qwen3_5RMSNormGated):
            def forward(
                self, hidden_states: torch.Tensor, gate: torch.Tensor, scale: float = 1.0
            ) -> torch.Tensor:
                return super().forward(hidden_states, gate) * scale

        kw_block = Qwen3_5GatedDeltaNet(32).to("aurora")
        kw_block.norm = _KwargsGatedRMSNorm(32).to("aurora")
        kw_ref = copy.deepcopy(kw_block.norm).cpu()
        with patch.object(au, "gdn_gated_rmsnorm", wraps=real_op) as spy_kw:
            s_kw = au.patch_hf(
                kw_block,
                rms_norm=False,
                rope=False,
                swiglu=False,
                chunked_ce=False,
                moe=False,
                gdn=True,
            )
            self.assertEqual(s_kw["gdn_norms"], 1)
            with torch.no_grad():
                y_kw = kw_block.norm(x_cpu.to("aurora"), z_cpu.to("aurora"), scale=2.0)
            self.assertEqual(spy_kw.call_count, 0)
            self.assertTrue(
                torch.allclose(y_kw.cpu(), kw_ref(x_cpu, z_cpu, scale=2.0), atol=1e-4, rtol=1e-4)
            )
            au.unpatch_hf(kw_block)

    def test_gdn_causal_conv1d(self):
        if not _has_binding("gdn_causal_conv1d"):
            self.skipTest("built without libaurora_gdn")
        seq_len, channels, k = 12, 32, 4
        for apply_silu in (True, False):
            x_cpu = torch.randn((seq_len, channels), dtype=torch.float32)
            w_cpu = torch.randn((channels, k), dtype=torch.float32)
            b_cpu = torch.randn((channels,), dtype=torch.float32)
            si_cpu = torch.randn((k - 1, channels), dtype=torch.float32)
            so_dev = torch.empty((k - 1, channels), device="aurora", dtype=torch.float32)
            y_dev = au.gdn_causal_conv1d(
                x_cpu.to("aurora"),
                w_cpu.to("aurora"),
                bias=b_cpu.to("aurora"),
                state_in=si_cpu.to("aurora"),
                state_out=so_dev,
                apply_silu=apply_silu,
            )
            y_ref, so_ref = _cpu_gdn_causal_conv1d(x_cpu, w_cpu, b_cpu, si_cpu, apply_silu)
            self.assertTrue(torch.allclose(y_dev.cpu(), y_ref, atol=1e-4, rtol=1e-4))
            self.assertTrue(torch.allclose(so_dev.cpu(), so_ref, atol=1e-4, rtol=1e-4))

    def test_gdn_gated_rmsnorm(self):
        if not _has_binding("gdn_gated_rmsnorm"):
            self.skipTest("built without libaurora_gdn")
        rows, dim = 16, 64
        w_cpu = torch.randn((dim,), dtype=torch.float32)
        for dtype, tol in ((torch.float32, 1e-4), (torch.float16, 5e-3), (torch.bfloat16, 2e-2)):
            x_cpu = torch.randn((rows, dim), dtype=dtype)
            z_cpu = torch.randn((rows, dim), dtype=dtype)
            y_dev = au.gdn_gated_rmsnorm(
                x_cpu.to("aurora"), z_cpu.to("aurora"), w_cpu.to("aurora"), eps=1e-6
            )
            xf = x_cpu.float()
            var = xf.pow(2).mean(-1, keepdim=True)
            ref = xf * torch.rsqrt(var + 1e-6) * w_cpu * F.silu(z_cpu.float())
            self.assertTrue(torch.allclose(y_dev.cpu().float(), ref, atol=tol, rtol=tol))

    def test_gdn_step_and_prefill(self):
        if not (_has_binding("gdn_step") and _has_binding("gdn_prefill")):
            self.skipTest("built without libaurora_gdn")
        num_k_heads, num_heads, dk, dv, seq_len = 2, 4, 16, 16, 6
        for l2_norm in (True, False):
            q_cpu = torch.randn((seq_len, num_k_heads, dk), dtype=torch.float32) * 0.5
            k_cpu = torch.randn((seq_len, num_k_heads, dk), dtype=torch.float32) * 0.5
            v_cpu = torch.randn((seq_len, num_heads, dv), dtype=torch.float32) * 0.5
            decay_cpu = torch.sigmoid(torch.randn((seq_len, num_heads), dtype=torch.float32))
            beta_cpu = torch.sigmoid(torch.randn((seq_len, num_heads), dtype=torch.float32))
            s0_cpu = torch.randn((num_heads, dk, dv), dtype=torch.float32) * 0.1

            out_ref, s_ref = _cpu_gdn_recurrence(
                q_cpu, k_cpu, v_cpu, decay_cpu, beta_cpu, s0_cpu, scale=0.0, l2_norm_qk=l2_norm
            )

            # Multi-step prefill
            s_prefill = s0_cpu.to("aurora")
            out_prefill = au.gdn_prefill(
                q_cpu.to("aurora"),
                k_cpu.to("aurora"),
                v_cpu.to("aurora"),
                decay_cpu.to("aurora"),
                beta_cpu.to("aurora"),
                s_prefill,
                scale=0.0,
                l2_norm_qk=l2_norm,
            )
            self.assertTrue(torch.allclose(out_prefill.cpu(), out_ref, atol=1e-4, rtol=1e-4))
            self.assertTrue(torch.allclose(s_prefill.cpu(), s_ref, atol=1e-4, rtol=1e-4))

            # Sequential single-step decode matches prefill and CPU reference
            s_step = s0_cpu.to("aurora")
            outs_step = []
            for t in range(seq_len):
                ot = au.gdn_step(
                    q_cpu[t].to("aurora"),
                    k_cpu[t].to("aurora"),
                    v_cpu[t].to("aurora"),
                    decay_cpu[t].to("aurora"),
                    beta_cpu[t].to("aurora"),
                    s_step,
                    scale=0.0,
                    l2_norm_qk=l2_norm,
                )
                outs_step.append(ot.cpu())
            self.assertTrue(torch.allclose(torch.stack(outs_step), out_ref, atol=1e-4, rtol=1e-4))
            self.assertTrue(torch.allclose(s_step.cpu(), s_ref, atol=1e-4, rtol=1e-4))

    def test_state_codec_roundtrip(self):
        if not (_has_binding("state_codec_encode") and _has_binding("state_codec_decode")):
            self.skipTest("built without libaurora_gdn")
        src_cpu = torch.randn((8, 128), dtype=torch.float32) * 2.0
        codes, scales = au.state_codec_encode(src_cpu.to("aurora"))
        self.assertEqual(tuple(codes.shape), (8, 128))
        self.assertEqual(codes.dtype, torch.int8)
        self.assertEqual(tuple(scales.shape), (8, 4))
        dec = au.state_codec_decode(codes, scales).cpu()
        max_err = (dec - src_cpu).abs().max().item()
        self.assertLess(max_err, 0.15)

    def test_lora_add(self):
        if not _has_binding("lora_add"):
            self.skipTest("built without libaurora_gdn")
        m, in_dim, out_dim, rank, y_stride, col_off = 12, 32, 24, 8, 64, 16
        scale = 1.5
        x_cpu = torch.randn((m, in_dim), dtype=torch.float32)
        a_cpu = torch.randn((rank, in_dim), dtype=torch.float32) * 0.2
        b_cpu = torch.randn((out_dim, rank), dtype=torch.float32) * 0.2
        y0_cpu = torch.randn((m, y_stride), dtype=torch.float32)

        y_ref = y0_cpu.clone()
        y_ref[:, col_off : col_off + out_dim] += scale * ((x_cpu @ a_cpu.T) @ b_cpu.T)

        y_dev = y0_cpu.to("aurora")
        au.lora_add(
            x_cpu.to("aurora"),
            a_cpu.to("aurora"),
            b_cpu.to("aurora"),
            y_dev,
            y_col_offset=col_off,
            scale=scale,
        )
        self.assertTrue(torch.allclose(y_dev.cpu(), y_ref, atol=1e-4, rtol=1e-4))

        # Explicit scratch buffer path
        y_dev2 = y0_cpu.to("aurora")
        scratch = torch.empty((m * rank,), device="aurora", dtype=torch.float32)
        au.lora_add(
            x_cpu.to("aurora"),
            a_cpu.to("aurora"),
            b_cpu.to("aurora"),
            y_dev2,
            y_col_offset=col_off,
            scale=scale,
            scratch=scratch,
        )
        self.assertTrue(torch.allclose(y_dev2.cpu(), y_ref, atol=1e-4, rtol=1e-4))

    def test_affine_quant_and_linear(self):
        if not _has_binding("affine_quantize"):
            self.skipTest("built without libaurora_quant")
        m, n, k = 12, 32, 128
        x_cpu = torch.randn((m, k), dtype=torch.float32) * 0.5
        w_cpu = torch.randn((n, k), dtype=torch.float32) * 0.5
        b_cpu = torch.randn((n,), dtype=torch.float32) * 0.1
        for bits in (4, 8):
            for gs in (32, 64):
                wp, ws, wb = au.affine_quantize(w_cpu.to("aurora"), bits=bits, group_size=gs)
                wdq_dev = au.affine_dequantize(
                    wp, ws, wb, dtype=torch.float32, bits=bits, group_size=gs
                ).cpu()
                wdq_ref = _cpu_affine_dequant(wp, ws, wb, bits, gs)
                self.assertTrue(torch.allclose(wdq_dev, wdq_ref, atol=1e-4, rtol=1e-4))

                y_dev = au.linear_affine(
                    x_cpu.to("aurora"),
                    wp,
                    ws,
                    wb,
                    out_bias=b_cpu.to("aurora"),
                    bits=bits,
                    group_size=gs,
                ).cpu()
                y_ref = F.linear(x_cpu, wdq_ref, b_cpu)
                self.assertTrue(
                    torch.allclose(y_dev, y_ref, atol=2e-2, rtol=2e-2),
                    f"linear_affine mismatch for bits={bits} gs={gs}",
                )

    def test_int8_symmetric_and_linear(self):
        if not _has_binding("quantize_int8_symmetric"):
            self.skipTest("built without libaurora_quant")
        m, n, k, gs = 16, 32, 64, 32
        x_cpu = torch.randn((m, k), dtype=torch.float32) * 0.5
        w_cpu = torch.randn((n, k), dtype=torch.float32) * 0.5
        b_cpu = torch.randn((n,), dtype=torch.float32) * 0.1
        w_i8, w_sc = au.quantize_int8_symmetric(w_cpu.to("aurora"), group_size=gs)
        self.assertEqual(w_i8.dtype, torch.int8)
        self.assertEqual(tuple(w_sc.shape), (n, k // gs))

        w_dq = w_i8.cpu().float() * w_sc.cpu().repeat_interleave(gs, dim=1)
        self.assertLess((w_dq - w_cpu).abs().max().item(), 0.05)

        y_dev = au.linear_int8_act(
            x_cpu.to("aurora"), w_i8, w_sc, out_bias=b_cpu.to("aurora"), group_size=gs
        ).cpu()
        y_ref = F.linear(x_cpu, w_dq, b_cpu)
        self.assertTrue(torch.allclose(y_dev, y_ref, atol=0.1, rtol=0.05))

    def test_moe_sorted_grouped_gemm(self):
        if not _has_binding("moe_sorted_grouped_gemm"):
            self.skipTest("built without libaurora_quant")
        # Include empty expert, small-M bucket (<= 16), and wide-M bucket (> 16).
        counts = [0, 5, 24, 12]
        offsets = torch.tensor([0, 0, 5, 29, 41], dtype=torch.int32)
        total = int(offsets[-1].item())
        e_count, k, n = len(counts), 64, 32
        a_cpu = torch.randn((total, k), dtype=torch.float32) * 0.5
        b_cpu = torch.randn((e_count, n, k), dtype=torch.float32) * 0.5
        c0_cpu = torch.randn((total, n), dtype=torch.float32) * 0.2
        alpha, beta = 1.25, 0.5

        c_ref = c0_cpu.clone()
        for e in range(e_count):
            s, t = int(offsets[e].item()), int(offsets[e + 1].item())
            if t > s:
                c_ref[s:t] = alpha * (a_cpu[s:t] @ b_cpu[e].T) + beta * c0_cpu[s:t]

        c_dev = c0_cpu.to("aurora")
        au.moe_sorted_grouped_gemm(
            a_cpu.to("aurora"),
            b_cpu.to("aurora"),
            offsets.to("aurora"),
            alpha=alpha,
            beta=beta,
            small_threshold=16,
            c=c_dev,
        )
        self.assertTrue(torch.allclose(c_dev.cpu(), c_ref, atol=1e-3, rtol=1e-3))

    def test_moe_affine_grouped_gemm(self):
        if not _has_binding("moe_affine_grouped_gemm"):
            self.skipTest("built without libaurora_quant")
        offsets = torch.tensor([0, 4, 20], dtype=torch.int32)
        total = int(offsets[-1].item())
        e_count, k, n = 2, 128, 32
        a_cpu = torch.randn((total, k), dtype=torch.float32) * 0.5
        b_cpu = torch.randn((e_count, n, k), dtype=torch.float32) * 0.5

        for bits in (4, 8):
            gs = 64
            wps, wss, wbs, b_dq = [], [], [], []
            for e in range(e_count):
                wp, ws, wb = au.affine_quantize(b_cpu[e].to("aurora"), bits=bits, group_size=gs)
                wps.append(wp)
                wss.append(ws)
                wbs.append(wb)
                b_dq.append(_cpu_affine_dequant(wp, ws, wb, bits, gs))
            wp_all = torch.stack(wps, dim=0).contiguous()
            ws_all = torch.stack(wss, dim=0).contiguous()
            wb_all = torch.stack(wbs, dim=0).contiguous()

            c_dev = au.moe_affine_grouped_gemm(
                a_cpu.to("aurora"),
                wp_all,
                ws_all,
                wb_all,
                offsets.to("aurora"),
                bits=bits,
                group_size=gs,
            ).cpu()
            c_ref = torch.empty_like(c_dev)
            for e in range(e_count):
                s, t = int(offsets[e].item()), int(offsets[e + 1].item())
                c_ref[s:t] = a_cpu[s:t] @ b_dq[e].T
            self.assertTrue(
                torch.allclose(c_dev, c_ref, atol=2e-2, rtol=2e-2),
                f"moe_affine_grouped_gemm mismatch for bits={bits}",
            )

    def test_nvfp4_quantize_dequantize_and_linear(self):
        for name in ("nvfp4_quantize", "nvfp4_dequantize", "linear_nvfp4"):
            if not _has_binding(name):
                self.skipTest(f"built without {name}")
        rows, cols = 16, 64
        for dtype, q_tol in ((torch.float32, 0.25), (torch.float16, 0.25), (torch.bfloat16, 0.35)):
            src_cpu = torch.randn((rows, cols), dtype=dtype) * 2.0
            packed, scales = au.nvfp4_quantize(src_cpu.to("aurora"))
            self.assertEqual(tuple(packed.shape), (rows, cols // 8))
            self.assertEqual(tuple(scales.shape), (rows, cols // 16))
            self.assertEqual(scales.dtype, torch.uint8)

            dq_dev = au.nvfp4_dequantize(packed, scales, dtype=dtype).cpu()
            dq_ref = _cpu_nvfp4_dequant(packed, scales)
            self.assertTrue(
                torch.allclose(dq_dev.float(), dq_ref, atol=5e-2, rtol=5e-2),
                f"nvfp4_dequantize mismatch vs CPU ref for {dtype}",
            )
            # Check quantization error stays bounded relative to row magnitudes.
            rel_err = (dq_dev.float() - src_cpu.float()).norm() / src_cpu.float().norm().clamp_min(1e-6)
            self.assertLess(rel_err.item(), q_tol)

        # Non-finite input must emit 0x7F NaN sentinel scale byte.
        bad_cpu = torch.zeros((1, 16), dtype=torch.float32)
        bad_cpu[0, 5] = float("nan")
        _, bad_scales = au.nvfp4_quantize(bad_cpu.to("aurora"))
        self.assertEqual(int(bad_scales.cpu().item()), 0x7F)

        # linear_nvfp4 vs X @ dequant(W)^T + bias across fp32/fp16/bf16
        m, n, k = 12, 32, 64
        for dtype, tol in ((torch.float32, 2e-2), (torch.float16, 5e-2), (torch.bfloat16, 0.1)):
            x_cpu = torch.randn((m, k), dtype=dtype) * 0.5
            w_cpu = torch.randn((n, k), dtype=dtype) * 0.5
            b_cpu = torch.randn((n,), dtype=dtype) * 0.1
            wp, ws = au.nvfp4_quantize(w_cpu.to("aurora"))
            w_dq = _cpu_nvfp4_dequant(wp, ws)
            y_dev = au.linear_nvfp4(x_cpu.to("aurora"), wp, ws, bias=b_cpu.to("aurora")).cpu()
            self.assertEqual(y_dev.dtype, dtype)
            y_ref = F.linear(x_cpu.float(), w_dq, b_cpu.float())
            self.assertTrue(
                torch.allclose(y_dev.float(), y_ref, atol=tol, rtol=tol),
                f"linear_nvfp4 mismatch for {dtype}",
            )

    def test_nvfp4_wht_quantize_dequantize(self):
        for name in ("nvfp4_wht_quantize", "nvfp4_wht_dequantize"):
            if not _has_binding(name):
                self.skipTest(f"built without {name}")
        rows, cols = 4, 256
        src_cpu = torch.randn((rows, cols), dtype=torch.float32)
        # Inject channel outliers to verify WHT spreads outliers before quantization.
        src_cpu[:, 3] = 25.0
        packed, scales = au.nvfp4_wht_quantize(src_cpu.to("aurora"))
        self.assertEqual(tuple(packed.shape), (rows, cols // 8))
        self.assertEqual(tuple(scales.shape), (rows, cols // 16))
        self.assertEqual(scales.dtype, torch.uint8)

        dq_dev = au.nvfp4_wht_dequantize(packed, scales, dtype=torch.float32).cpu()
        dq_ref = _cpu_wht_256(_cpu_nvfp4_dequant(packed, scales))
        self.assertTrue(torch.allclose(dq_dev, dq_ref, atol=1e-3, rtol=1e-3))

        # Check end-to-end WHT-NVFP4 reconstruction beats severe quantization collapse.
        rel_err = (dq_dev - src_cpu).norm() / src_cpu.norm()
        self.assertLess(rel_err.item(), 0.2)

        # Direct gdn submodule re-exports match top-level exports.
        self.assertIs(au.nvfp4_quantize, gdn_mod.nvfp4_quantize)
        self.assertIs(au.nvfp4_dequantize, gdn_mod.nvfp4_dequantize)
        self.assertIs(au.linear_nvfp4, gdn_mod.linear_nvfp4)
        self.assertIs(au.nvfp4_wht_quantize, gdn_mod.nvfp4_wht_quantize)
        self.assertIs(au.nvfp4_wht_dequantize, gdn_mod.nvfp4_wht_dequantize)


if __name__ == "__main__":
    unittest.main()
