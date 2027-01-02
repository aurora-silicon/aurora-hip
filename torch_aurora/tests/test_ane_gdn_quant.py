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
import importlib.util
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

    def test_ane_frozen_lora_chunk_m_defaults(self):
        in_f, out_f = 32, 48
        w = torch.randn((out_f, in_f), dtype=torch.float32) * 0.2
        mod_default = au.AneFrozenLoraLinear(in_f, out_f, w, r=4)
        self.assertEqual(mod_default.chunk_m, 256)

        lin = nn.Linear(in_f, out_f, bias=False)
        mod_from = au.AneFrozenLoraLinear.from_linear(lin, r=4)
        self.assertEqual(mod_from.chunk_m, 256)

        mod_512 = au.AneFrozenLoraLinear(in_f, out_f, w, r=4, chunk_m=512)
        self.assertEqual(mod_512.chunk_m, 512)

        mod_64 = au.AneFrozenLoraLinear(in_f, out_f, w, r=4, chunk_m=64)
        self.assertEqual(mod_64.chunk_m, 64)

    @unittest.skipIf(importlib.util.find_spec("aurora_training") is None, "requires aurora-training")
    def test_patch_model_ane_chunk_m_defaults(self):
        model = Qwen3ForCausalLM(hidden=32, ff=64, num_layers=1)
        _, restores = au.patch_model_ane(model.model, mode="lora", lora_r=4)
        self.assertEqual(model.model.layers[0].attn.q_proj.chunk_m, 256)
        au.unpatch_model_ane(restores)

        _, restores_512 = au.patch_model_ane(model.model, mode="lora", lora_r=4, chunk_m=512)
        self.assertEqual(model.model.layers[0].attn.q_proj.chunk_m, 512)
        au.unpatch_model_ane(restores_512)

    def test_ane_frozen_lora_overlapped_spy_and_parity(self):
        """Deterministic overlapped kick/finish parity across M vs chunk_m and split modes."""
        in_f, out_f, r, chunk_m = 32, 48, 8, 64

        class _SpyToken:
            def __init__(self, direction: str, tokens: int, ane_rows: int):
                self.direction = direction
                self.tokens = tokens
                self.ane_rows = ane_rows
                self.active = True
                self.kicked_ane = ane_rows > 0

        class _SpyFrozenSplitHandle:
            def __init__(self, w_ref: torch.Tensor, b_ref: torch.Tensor | None, chunk_m_: int):
                self.w_ref = w_ref.detach().clone()
                self.b_ref = b_ref.detach().clone() if b_ref is not None else None
                self.chunk_m = chunk_m_
                self.in_features = int(w_ref.shape[1])
                self.out_features = int(w_ref.shape[0])
                self.min_ane_tokens = 1
                self.events: list[tuple[Any, ...]] = []
                self.pending: _SpyToken | None = None

            def _resolve_ane_rows(
                self, tokens: int, policy: str, share: float, has_gpu_weights: bool
            ) -> int:
                if policy == "gpu_only":
                    return 0
                if not has_gpu_weights or policy == "full_ane":
                    return tokens
                eff = 0.75 if policy == "auto" else share
                if eff <= 0.0:
                    return 0
                if eff >= 1.0:
                    return tokens
                if tokens >= 2 * self.chunk_m:
                    chunks = max(1, int(tokens * eff) // self.chunk_m)
                    return min(tokens, chunks * self.chunk_m)
                return max(1, min(tokens - 1, int(tokens * eff)))

            def kick_forward(self, x, gpu_weights=None, gpu_bias=None, policy="auto", explicit_ane_share=0.0):
                assert self.pending is None, "overlapping kick without finish/abort"
                tokens = int(x.shape[0])
                ane_rows = self._resolve_ane_rows(tokens, policy, explicit_ane_share, gpu_weights is not None)
                tok = _SpyToken("fwd", tokens, ane_rows)
                self.pending = tok
                self.events.append(("kick_fwd", tokens, ane_rows))
                return tok

            def finish_forward(self, token, x, gpu_weights=None, gpu_bias=None, out=None, accumulate=False):
                assert token is self.pending and token.active
                token.active = False
                self.pending = None
                tokens = int(x.shape[0])
                ane_rows = token.ane_rows
                self.events.append(("finish_fwd", tokens, ane_rows, bool(accumulate)))
                w_use = (gpu_weights if gpu_weights is not None else self.w_ref.to(x.device)).to(x.dtype)
                gpu_b = (
                    gpu_bias.to(x.dtype)
                    if gpu_bias is not None
                    else (self.b_ref.to(device=x.device, dtype=x.dtype) if self.b_ref is not None else None)
                )
                baked_b = (
                    self.b_ref.to(device=x.device, dtype=x.dtype) if self.b_ref is not None else None
                )
                if out is None:
                    assert not accumulate
                    out = torch.zeros((tokens, self.out_features), device=x.device, dtype=x.dtype)
                else:
                    assert out.dtype == x.dtype, f"finish_forward out dtype {out.dtype} != x dtype {x.dtype}"
                # GPU slice [ane_rows..tokens) with beta=accumulate and live gpu_bias
                if ane_rows < tokens:
                    gpu_part = F.linear(x[ane_rows:], w_use, gpu_b)
                    if accumulate:
                        out[ane_rows:].add_(gpu_part)
                    else:
                        out[ane_rows:].copy_(gpu_part)
                # ANE chunks [0..ane_rows) in chunk_m slices with statically baked-in bias
                for start in range(0, ane_rows, self.chunk_m):
                    end = min(start + self.chunk_m, ane_rows)
                    ane_part = F.linear(x[start:end], self.w_ref.to(device=x.device, dtype=x.dtype), baked_b)
                    if accumulate:
                        out[start:end].add_(ane_part)
                    else:
                        out[start:end].copy_(ane_part)
                return out

            def kick_backward_input(self, dy, gpu_weights=None, policy="auto", explicit_ane_share=0.0):
                assert self.pending is None, "overlapping kick without finish/abort"
                tokens = int(dy.shape[0])
                ane_rows = self._resolve_ane_rows(tokens, policy, explicit_ane_share, gpu_weights is not None)
                tok = _SpyToken("bwd", tokens, ane_rows)
                self.pending = tok
                self.events.append(("kick_bwd", tokens, ane_rows))
                return tok

            def finish_backward_input(self, token, dy, gpu_weights=None, out=None, accumulate=False):
                assert token is self.pending and token.active
                token.active = False
                self.pending = None
                tokens = int(dy.shape[0])
                ane_rows = token.ane_rows
                self.events.append(("finish_bwd", tokens, ane_rows, bool(accumulate)))
                w_use = (gpu_weights if gpu_weights is not None else self.w_ref.to(dy.device)).to(dy.dtype)
                if out is None:
                    assert not accumulate
                    out = torch.zeros((tokens, self.in_features), device=dy.device, dtype=dy.dtype)
                else:
                    assert out.dtype == dy.dtype, f"finish_backward_input out dtype {out.dtype} != dy dtype {dy.dtype}"
                if ane_rows < tokens:
                    gpu_dx = torch.matmul(dy[ane_rows:], w_use)
                    if accumulate:
                        out[ane_rows:].add_(gpu_dx)
                    else:
                        out[ane_rows:].copy_(gpu_dx)
                for start in range(0, ane_rows, self.chunk_m):
                    end = min(start + self.chunk_m, ane_rows)
                    ane_dx = torch.matmul(dy[start:end], self.w_ref.to(device=dy.device, dtype=dy.dtype))
                    if accumulate:
                        out[start:end].add_(ane_dx)
                    else:
                        out[start:end].copy_(ane_dx)
                return out

            def abort_split(self, token):
                if token is not None and token.active:
                    token.active = False
                    if self.pending is token:
                        self.pending = None
                    self.events.append(("abort", token.direction, token.tokens, token.ane_rows))

        # Matrix of (shape, split_spec, expected_ane_rows, with_bias) with frozen bias
        # (requires_grad=False) exercising the overlapped ANE+GPU split path.
        cases = [
            ((40, in_f), "gpu_only", 0, True),     # M < chunk_m, aneRows == 0
            ((40, in_f), "full_ane", 40, True),    # M < chunk_m, aneRows == m
            ((40, in_f), 0.5, 20, False),          # M < chunk_m, mixed split, no bias
            ((64, in_f), "gpu_only", 0, True),     # M == chunk_m, aneRows == 0
            ((64, in_f), "full_ane", 64, True),    # M == chunk_m, aneRows == m
            ((64, in_f), 0.5, 32, True),           # M == chunk_m, mixed split
            ((160, in_f), "gpu_only", 0, True),    # M > chunk_m, aneRows == 0
            ((160, in_f), "full_ane", 160, True),  # M > chunk_m, multi-chunk aneRows == m
            ((160, in_f), 0.75, 64, True),         # M > chunk_m, mixed split
            ((2, 80, in_f), "auto", 64, True),     # 3D [B, S, K] M > chunk_m, mixed split
        ]
        for shape, split_spec, exp_ane_rows, with_bias in cases:
            w = torch.randn((out_f, in_f), dtype=torch.float32) * 0.2
            b = torch.randn((out_f,), dtype=torch.float32) * 0.1 if with_bias else None
            mod = au.AneFrozenLoraLinear(
                in_f, out_f, w, b, r=r, lora_alpha=16.0, split=split_spec,
                chunk_m=chunk_m, min_tokens=1,
            ).to("aurora")
            with torch.no_grad():
                mod.lora_B.copy_(torch.randn_like(mod.lora_B) * 0.15)
            # Frozen bias (requires_grad=False) stays on the overlapped ANE+GPU split path.
            if with_bias:
                self.assertFalse(mod.bias.requires_grad)
            spy = _SpyFrozenSplitHandle(w, b, chunk_m)
            mod._handle = spy

            a_cpu = mod.lora_A.detach().cpu().clone().requires_grad_(True)
            b_cpu = mod.lora_B.detach().cpu().clone().requires_grad_(True)
            bias_cpu = b.detach().clone() if with_bias else None
            x_cpu = torch.randn(shape, dtype=torch.float32, requires_grad=True)
            x_dev = x_cpu.detach().to("aurora").requires_grad_(True)

            y_dev = mod(x_dev)
            dy_cpu = torch.randn_like(y_dev.detach().cpu())
            y_dev.backward(dy_cpu.to("aurora"))

            scale = 16.0 / r
            y_ref = F.linear(x_cpu, w, bias_cpu) + F.linear(F.linear(x_cpu, a_cpu), b_cpu) * scale
            y_ref.backward(dy_cpu)

            tokens = x_cpu.numel() // in_f
            self.assertEqual(
                spy.events,
                [
                    ("kick_fwd", tokens, exp_ane_rows),
                    ("finish_fwd", tokens, exp_ane_rows, True),
                    ("kick_bwd", tokens, exp_ane_rows),
                    ("finish_bwd", tokens, exp_ane_rows, True),
                ],
                f"unexpected overlap timeline for shape={shape}, split={split_spec}",
            )
            self.assertTrue(torch.allclose(y_dev.detach().cpu(), y_ref.detach(), atol=1e-4, rtol=1e-4))
            self.assertTrue(torch.allclose(x_dev.grad.cpu(), x_cpu.grad, atol=1e-4, rtol=1e-4))
            self.assertTrue(torch.allclose(mod.lora_A.grad.cpu(), a_cpu.grad, atol=1e-4, rtol=1e-4))
            self.assertTrue(torch.allclose(mod.lora_B.grad.cpu(), b_cpu.grad, atol=1e-4, rtol=1e-4))

        # Verify trainable bias (requires_grad=True) forces GPU-only routing so ANE rows
        # never serve stale baked bias while GPU rows serve updated bias after optimizer.step().
        w_tb = torch.randn((out_f, in_f), dtype=torch.float32) * 0.2
        b_tb = torch.randn((out_f,), dtype=torch.float32) * 0.1
        mod_tb = au.AneFrozenLoraLinear(
            in_f, out_f, w_tb, b_tb, r=r, lora_alpha=16.0, split=0.5,
            chunk_m=chunk_m, min_tokens=1,
        ).to("aurora")
        with torch.no_grad():
            mod_tb.lora_B.copy_(torch.randn_like(mod_tb.lora_B) * 0.15)
        mod_tb.bias = nn.Parameter(b_tb.detach().to("aurora").clone())
        spy_tb = _SpyFrozenSplitHandle(w_tb, b_tb, chunk_m)
        mod_tb._handle = spy_tb

        a_tb_ref = nn.Parameter(mod_tb.lora_A.detach().cpu().clone())
        b_tb_ref = nn.Parameter(mod_tb.lora_B.detach().cpu().clone())
        bias_tb_ref = nn.Parameter(b_tb.detach().clone())
        # The random gradient sums 64 tokens. Keep the adapter update
        # small enough that cancellation cannot hide a stale bias.
        opt_dev = torch.optim.SGD([mod_tb.lora_A, mod_tb.lora_B, mod_tb.bias], lr=0.01)
        opt_ref = torch.optim.SGD([a_tb_ref, b_tb_ref, bias_tb_ref], lr=0.01)
        scale = 16.0 / r
        for step in range(2):
            opt_dev.zero_grad()
            opt_ref.zero_grad()
            spy_tb.events.clear()
            x_tb_cpu = torch.randn((64, in_f), dtype=torch.float32, requires_grad=True)
            x_tb_dev = x_tb_cpu.detach().to("aurora").requires_grad_(True)
            y_tb_dev = mod_tb(x_tb_dev)
            dy_tb = torch.randn_like(y_tb_dev.detach().cpu())
            y_tb_dev.backward(dy_tb.to("aurora"))

            y_tb_ref = (
                F.linear(x_tb_cpu, w_tb, bias_tb_ref)
                + F.linear(F.linear(x_tb_cpu, a_tb_ref), b_tb_ref) * scale
            )
            y_tb_ref.backward(dy_tb)

            self.assertEqual(
                spy_tb.events,
                [
                    ("kick_fwd", 64, 0),
                    ("finish_fwd", 64, 0, True),
                    ("kick_bwd", 64, 0),
                    ("finish_bwd", 64, 0, True),
                ],
                f"trainable bias step {step} must force gpu_only (ane_rows=0)",
            )
            y_tb_dev_cpu = y_tb_dev.detach().cpu()
            self.assertTrue(
                torch.allclose(y_tb_dev_cpu, y_tb_ref.detach(), atol=1e-4, rtol=1e-4),
                f"trainable bias step {step} forward mismatch",
            )
            if step:
                delta = bias_tb_ref.detach() - b_tb
                self.assertGreater(delta.abs().max().item(), 1e-2)
                torch.testing.assert_close(mod_tb.bias.detach().cpu(), bias_tb_ref.detach(),
                                           atol=1e-4, rtol=1e-4)
                stale = y_tb_ref.detach() - delta
                self.assertFalse(torch.allclose(y_tb_dev_cpu, stale, atol=1e-4, rtol=1e-4))
            self.assertTrue(torch.allclose(x_tb_dev.grad.cpu(), x_tb_cpu.grad, atol=1e-4, rtol=1e-4))
            self.assertTrue(torch.allclose(mod_tb.lora_A.grad.cpu(), a_tb_ref.grad, atol=1e-4, rtol=1e-4))
            self.assertTrue(torch.allclose(mod_tb.lora_B.grad.cpu(), b_tb_ref.grad, atol=1e-4, rtol=1e-4))
            self.assertIsNotNone(mod_tb.bias.grad)
            self.assertTrue(torch.allclose(mod_tb.bias.grad.cpu(), bias_tb_ref.grad, atol=1e-4, rtol=1e-4))
            opt_dev.step()
            opt_ref.step()

        # Verify keep_gpu_weight=False still routes to ANE when tokens < min_tokens.
        w_ngw = torch.randn((out_f, in_f), dtype=torch.float32) * 0.2
        b_ngw = torch.randn((out_f,), dtype=torch.float32) * 0.1
        mod_ngw = au.AneFrozenLoraLinear(
            in_f, out_f, w_ngw, b_ngw, r=r, lora_alpha=16.0, split="auto",
            chunk_m=chunk_m, min_tokens=64, keep_gpu_weight=False,
        ).to("aurora")
        with torch.no_grad():
            mod_ngw.lora_B.copy_(torch.randn_like(mod_ngw.lora_B) * 0.15)
        mod_ngw.weight = None
        mod_ngw.bias = None
        spy_ngw = _SpyFrozenSplitHandle(w_ngw, b_ngw, chunk_m)
        mod_ngw._handle = spy_ngw

        a_ngw_cpu = mod_ngw.lora_A.detach().cpu().clone().requires_grad_(True)
        b_ngw_cpu = mod_ngw.lora_B.detach().cpu().clone().requires_grad_(True)
        x_ngw_cpu = torch.randn((16, in_f), dtype=torch.float32, requires_grad=True)
        x_ngw_dev = x_ngw_cpu.detach().to("aurora").requires_grad_(True)
        y_ngw_dev = mod_ngw(x_ngw_dev)
        dy_ngw = torch.randn_like(y_ngw_dev.detach().cpu())
        y_ngw_dev.backward(dy_ngw.to("aurora"))

        y_ngw_ref = F.linear(x_ngw_cpu, w_ngw, b_ngw) + F.linear(F.linear(x_ngw_cpu, a_ngw_cpu), b_ngw_cpu) * scale
        y_ngw_ref.backward(dy_ngw)
        self.assertEqual(
            spy_ngw.events,
            [
                ("kick_fwd", 16, 16),
                ("finish_fwd", 16, 16, True),
                ("kick_bwd", 16, 16),
                ("finish_bwd", 16, 16, True),
            ],
        )
        self.assertTrue(torch.allclose(y_ngw_dev.detach().cpu(), y_ngw_ref.detach(), atol=1e-4, rtol=1e-4))
        self.assertTrue(torch.allclose(x_ngw_dev.grad.cpu(), x_ngw_cpu.grad, atol=1e-4, rtol=1e-4))
        self.assertTrue(torch.allclose(mod_ngw.lora_A.grad.cpu(), a_ngw_cpu.grad, atol=1e-4, rtol=1e-4))
        self.assertTrue(torch.allclose(mod_ngw.lora_B.grad.cpu(), b_ngw_cpu.grad, atol=1e-4, rtol=1e-4))

        # Verify _AneFrozenLoraFn.backward stays safe and exact under a mismatched autocast context
        # (forward in float32, backward inside autocast(bfloat16)).
        w_ac = torch.randn((out_f, in_f), dtype=torch.float32) * 0.2
        b_ac = torch.randn((out_f,), dtype=torch.float32) * 0.1
        mod_ac = au.AneFrozenLoraLinear(
            in_f, out_f, w_ac, b_ac, r=r, lora_alpha=16.0, split=0.5,
            chunk_m=chunk_m, min_tokens=1,
        ).to("aurora")
        with torch.no_grad():
            mod_ac.lora_B.copy_(torch.randn_like(mod_ac.lora_B) * 0.15)
        spy_ac = _SpyFrozenSplitHandle(w_ac, b_ac, chunk_m)
        mod_ac._handle = spy_ac

        a_ac_cpu = mod_ac.lora_A.detach().cpu().clone().requires_grad_(True)
        b_ac_cpu = mod_ac.lora_B.detach().cpu().clone().requires_grad_(True)
        x_ac_cpu = torch.randn((64, in_f), dtype=torch.float32, requires_grad=True)
        x_ac_dev = x_ac_cpu.detach().to("aurora").requires_grad_(True)
        y_ac_dev = mod_ac(x_ac_dev)
        dy_ac = torch.randn_like(y_ac_dev.detach().cpu())
        with au.amp.autocast(enabled=True, dtype=torch.bfloat16):
            y_ac_dev.backward(dy_ac.to("aurora"))

        y_ac_ref = F.linear(x_ac_cpu, w_ac, b_ac) + F.linear(F.linear(x_ac_cpu, a_ac_cpu), b_ac_cpu) * scale
        y_ac_ref.backward(dy_ac)
        self.assertEqual(x_ac_dev.grad.dtype, torch.float32)
        self.assertEqual(mod_ac.lora_A.grad.dtype, torch.float32)
        self.assertEqual(mod_ac.lora_B.grad.dtype, torch.float32)
        self.assertTrue(torch.allclose(x_ac_dev.grad.cpu(), x_ac_cpu.grad, atol=1e-4, rtol=1e-4))
        self.assertTrue(torch.allclose(mod_ac.lora_A.grad.cpu(), a_ac_cpu.grad, atol=1e-4, rtol=1e-4))
        self.assertTrue(torch.allclose(mod_ac.lora_B.grad.cpu(), b_ac_cpu.grad, atol=1e-4, rtol=1e-4))

        # Verify x.requires_grad=False skips ANE backward kick while computing dA/dB on split path.
        w = torch.randn((out_f, in_f), dtype=torch.float32) * 0.2
        b = torch.randn((out_f,), dtype=torch.float32) * 0.1
        mod_nograd_x = au.AneFrozenLoraLinear(
            in_f, out_f, w, b, r=r, lora_alpha=16.0, split=0.5, chunk_m=chunk_m, min_tokens=1
        ).to("aurora")
        with torch.no_grad():
            mod_nograd_x.lora_B.copy_(torch.randn_like(mod_nograd_x.lora_B) * 0.15)
        spy_ng = _SpyFrozenSplitHandle(w, b, chunk_m)
        mod_nograd_x._handle = spy_ng

        x_ng_cpu = torch.randn((64, in_f), dtype=torch.float32, requires_grad=False)
        a_ng_cpu = mod_nograd_x.lora_A.detach().cpu().clone().requires_grad_(True)
        b_ng_cpu = mod_nograd_x.lora_B.detach().cpu().clone().requires_grad_(True)
        y_ng = mod_nograd_x(x_ng_cpu.to("aurora"))
        dy_ng = torch.randn_like(y_ng.detach().cpu())
        y_ng.backward(dy_ng.to("aurora"))

        y_ng_ref = F.linear(x_ng_cpu, w, b) + F.linear(F.linear(x_ng_cpu, a_ng_cpu), b_ng_cpu) * (16.0 / r)
        y_ng_ref.backward(dy_ng)
        self.assertEqual(
            spy_ng.events,
            [("kick_fwd", 64, 32), ("finish_fwd", 64, 32, True)],
        )
        self.assertTrue(torch.allclose(mod_nograd_x.lora_A.grad.cpu(), a_ng_cpu.grad, atol=1e-4, rtol=1e-4))
        self.assertTrue(torch.allclose(mod_nograd_x.lora_B.grad.cpu(), b_ng_cpu.grad, atol=1e-4, rtol=1e-4))

        # Verify lora_dropout > 0 keeps exact autograd with separate lx branch.
        mod_drop = au.AneFrozenLoraLinear(
            in_f, out_f, w, b, r=r, lora_alpha=16.0, lora_dropout=0.25,
            split=0.5, chunk_m=chunk_m, min_tokens=1,
        ).to("aurora").train()
        with torch.no_grad():
            mod_drop.lora_B.copy_(torch.randn_like(mod_drop.lora_B) * 0.15)
        spy_drop = _SpyFrozenSplitHandle(w, b, chunk_m)
        mod_drop._handle = spy_drop
        # Deterministic mask via fixed dropout scaling surrogate so CPU & Aurora share mask.
        class _MaskDrop(nn.Module):
            def __init__(self, m: torch.Tensor):
                super().__init__()
                self.mask = m

            def forward(self, t: torch.Tensor) -> torch.Tensor:
                return t * self.mask

        mask_cpu = (torch.rand((64, in_f)) > 0.25).float() / 0.75
        mask_dev = mask_cpu.to("aurora")
        mod_drop.lora_dropout = _MaskDrop(mask_dev)

        x_dr_cpu = torch.randn((64, in_f), dtype=torch.float32, requires_grad=True)
        a_dr_cpu = mod_drop.lora_A.detach().cpu().clone().requires_grad_(True)
        b_dr_cpu = mod_drop.lora_B.detach().cpu().clone().requires_grad_(True)
        x_dr_dev = x_dr_cpu.detach().to("aurora").requires_grad_(True)
        y_dr = mod_drop(x_dr_dev)
        dy_dr = torch.randn_like(y_dr.detach().cpu())
        y_dr.backward(dy_dr.to("aurora"))

        y_dr_ref = F.linear(x_dr_cpu, w, b) + F.linear(F.linear(x_dr_cpu * mask_cpu, a_dr_cpu), b_dr_cpu) * (16.0 / r)
        y_dr_ref.backward(dy_dr)
        self.assertEqual(
            spy_drop.events,
            [
                ("kick_fwd", 64, 32),
                ("finish_fwd", 64, 32, True),
                ("kick_bwd", 64, 32),
                ("finish_bwd", 64, 32, False),
            ],
        )
        self.assertTrue(torch.allclose(y_dr.detach().cpu(), y_dr_ref.detach(), atol=1e-4, rtol=1e-4))
        self.assertTrue(torch.allclose(x_dr_dev.grad.cpu(), x_dr_cpu.grad, atol=1e-4, rtol=1e-4))
        self.assertTrue(torch.allclose(mod_drop.lora_A.grad.cpu(), a_dr_cpu.grad, atol=1e-4, rtol=1e-4))
        self.assertTrue(torch.allclose(mod_drop.lora_B.grad.cpu(), b_dr_cpu.grad, atol=1e-4, rtol=1e-4))

        # Verify abort_split drains pending kick cleanly if an error happens mid-overlap.
        mod_err = au.AneFrozenLoraLinear(
            in_f, out_f, w, b, r=r, split=0.5, chunk_m=chunk_m, min_tokens=1
        ).to("aurora")
        spy_err = _SpyFrozenSplitHandle(w, b, chunk_m)
        mod_err._handle = spy_err
        with patch.object(F, "linear", side_effect=RuntimeError("injected LoRA failure")):
            with self.assertRaisesRegex(RuntimeError, "injected LoRA failure"):
                _ = mod_err(torch.randn((64, in_f), device="aurora"))
        self.assertIsNone(spy_err.pending)
        self.assertEqual(
            spy_err.events,
            [("kick_fwd", 64, 32), ("abort", "fwd", 64, 32)],
        )

    def test_ane_frozen_lora_overlapped_real_handle_parity(self):
        """End-to-end C++ AneFrozenLinear kick/finish overlapped parity on Aurora."""
        if not _has_binding("AneFrozenLinear"):
            self.skipTest("built without libaurora_ane")
        in_f, out_f, r, chunk_m = 64, 64, 8, 64
        for dtype, tol_gpu, tol_ane in (
            (torch.float32, 2e-4, 0.08),
            (torch.float16, 2e-2, 0.12),
            (torch.bfloat16, 6e-2, 0.15),
        ):
            w_cpu = torch.randn((out_f, in_f), dtype=dtype) * 0.15
            b_cpu = torch.randn((out_f,), dtype=dtype) * 0.05
            for split_spec in ("gpu_only", "full_ane", 0.5, "auto"):
                for tokens in (32, 64, 160):
                    mod = au.AneFrozenLoraLinear(
                        in_f, out_f, w_cpu, b_cpu, r=r, lora_alpha=16.0,
                        quant="fp16", split=split_spec, chunk_m=chunk_m, min_tokens=32,
                    ).to("aurora")
                    # Ensure C++ AneFrozenLinear handle is exercised even on non-ANE hosts
                    # (its C++ GPU fallback runs kick_forward/finish_forward with beta=1.0).
                    if mod._handle is None:
                        mod._handle = au._C.AneFrozenLinear(
                            chunk_m, w_cpu.contiguous(), b_cpu.contiguous(), "fp16", True, 32
                        )
                    with torch.no_grad():
                        mod.lora_B.copy_(torch.randn_like(mod.lora_B) * 0.1)

                    # Frozen bias (requires_grad=False) exercises the overlapped ANE+GPU split path.
                    a_ref = mod.lora_A.detach().cpu().float().clone().requires_grad_(True)
                    b_ref = mod.lora_B.detach().cpu().float().clone().requires_grad_(True)
                    x_cpu = torch.randn((tokens, in_f), dtype=dtype) * 0.5
                    x_ref = x_cpu.float().clone().requires_grad_(True)
                    x_dev = x_cpu.detach().to("aurora").requires_grad_(True)

                    y_dev = mod(x_dev)
                    dy_cpu = torch.randn((tokens, out_f), dtype=dtype) * 0.5
                    y_dev.backward(dy_cpu.to("aurora"))

                    scale = 16.0 / r
                    y_ref = (
                        F.linear(x_ref, w_cpu.float(), b_cpu.float())
                        + F.linear(F.linear(x_ref, a_ref), b_ref) * scale
                    )
                    y_ref.backward(dy_cpu.float())

                    use_ane_tol = mod._handle.has_forward_ane and split_spec != "gpu_only"
                    tol = tol_ane if use_ane_tol else tol_gpu
                    self.assertTrue(
                        torch.allclose(y_dev.detach().cpu().float(), y_ref.detach(), atol=tol, rtol=tol),
                        f"fwd mismatch dtype={dtype} split={split_spec} M={tokens}",
                    )
                    self.assertTrue(
                        torch.allclose(x_dev.grad.cpu().float(), x_ref.grad, atol=tol, rtol=tol),
                        f"dx mismatch dtype={dtype} split={split_spec} M={tokens}",
                    )
                    self.assertTrue(
                        torch.allclose(mod.lora_A.grad.cpu().float(), a_ref.grad, atol=tol, rtol=tol),
                        f"dA mismatch dtype={dtype} split={split_spec} M={tokens}",
                    )
                    self.assertTrue(
                        torch.allclose(mod.lora_B.grad.cpu().float(), b_ref.grad, atol=tol, rtol=tol),
                        f"dB mismatch dtype={dtype} split={split_spec} M={tokens}",
                    )

        # Real-handle trainable bias: must force GPU-only and stay consistent after optimizer.step().
        w_cpu = torch.randn((out_f, in_f), dtype=torch.float32) * 0.15
        b_cpu = torch.randn((out_f,), dtype=torch.float32) * 0.05
        mod_tb = au.AneFrozenLoraLinear(
            in_f, out_f, w_cpu, b_cpu, r=r, lora_alpha=16.0,
            quant="fp16", split=0.5, chunk_m=chunk_m, min_tokens=32,
        ).to("aurora")
        if mod_tb._handle is None:
            mod_tb._handle = au._C.AneFrozenLinear(
                chunk_m, w_cpu.contiguous(), b_cpu.contiguous(), "fp16", True, 32
            )
        with torch.no_grad():
            mod_tb.lora_B.copy_(torch.randn_like(mod_tb.lora_B) * 0.1)
        mod_tb.bias = nn.Parameter(b_cpu.detach().to("aurora").clone())
        a_ref = nn.Parameter(mod_tb.lora_A.detach().cpu().clone())
        b_ref = nn.Parameter(mod_tb.lora_B.detach().cpu().clone())
        bias_ref = nn.Parameter(b_cpu.detach().clone())
        opt_dev = torch.optim.SGD([mod_tb.lora_A, mod_tb.lora_B, mod_tb.bias], lr=0.2)
        opt_ref = torch.optim.SGD([a_ref, b_ref, bias_ref], lr=0.2)
        scale = 16.0 / r
        for step in range(2):
            opt_dev.zero_grad()
            opt_ref.zero_grad()
            x_cpu = torch.randn((64, in_f), dtype=torch.float32, requires_grad=True)
            x_dev = x_cpu.detach().to("aurora").requires_grad_(True)
            y_dev = mod_tb(x_dev)
            dy_cpu = torch.randn((64, out_f), dtype=torch.float32) * 0.5
            y_dev.backward(dy_cpu.to("aurora"))
            y_ref = F.linear(x_cpu, w_cpu, bias_ref) + F.linear(F.linear(x_cpu, a_ref), b_ref) * scale
            y_ref.backward(dy_cpu)
            self.assertTrue(
                torch.allclose(y_dev.detach().cpu(), y_ref.detach(), atol=2e-4, rtol=2e-4),
                f"real-handle trainable bias fwd mismatch on step {step}",
            )
            self.assertTrue(torch.allclose(mod_tb.bias.grad.cpu(), bias_ref.grad, atol=2e-4, rtol=2e-4))
            opt_dev.step()
            opt_ref.step()

        # Real-handle backward under a mismatched autocast context (forward FP32, backward BF16).
        mod_ac = au.AneFrozenLoraLinear(
            in_f, out_f, w_cpu, b_cpu, r=r, lora_alpha=16.0,
            quant="fp16", split=0.5, chunk_m=chunk_m, min_tokens=32,
        ).to("aurora")
        if mod_ac._handle is None:
            mod_ac._handle = au._C.AneFrozenLinear(
                chunk_m, w_cpu.contiguous(), b_cpu.contiguous(), "fp16", True, 32
            )
        with torch.no_grad():
            mod_ac.lora_B.copy_(torch.randn_like(mod_ac.lora_B) * 0.1)
        x_ac_cpu = torch.randn((64, in_f), dtype=torch.float32, requires_grad=True)
        a_ac_ref = mod_ac.lora_A.detach().cpu().clone().requires_grad_(True)
        b_ac_ref = mod_ac.lora_B.detach().cpu().clone().requires_grad_(True)
        x_ac_dev = x_ac_cpu.detach().to("aurora").requires_grad_(True)
        y_ac_dev = mod_ac(x_ac_dev)
        dy_ac = torch.randn((64, out_f), dtype=torch.float32) * 0.5
        with au.amp.autocast(enabled=True, dtype=torch.bfloat16):
            y_ac_dev.backward(dy_ac.to("aurora"))
        y_ac_ref = F.linear(x_ac_cpu, w_cpu, b_cpu) + F.linear(F.linear(x_ac_cpu, a_ac_ref), b_ac_ref) * scale
        y_ac_ref.backward(dy_ac)
        tol_ac = 0.08 if mod_ac._handle.has_forward_ane else 2e-4
        self.assertEqual(x_ac_dev.grad.dtype, torch.float32)
        self.assertTrue(torch.allclose(x_ac_dev.grad.cpu(), x_ac_cpu.grad, atol=tol_ac, rtol=tol_ac))
        self.assertTrue(torch.allclose(mod_ac.lora_A.grad.cpu(), a_ac_ref.grad, atol=tol_ac, rtol=tol_ac))
        self.assertTrue(torch.allclose(mod_ac.lora_B.grad.cpu(), b_ac_ref.grad, atol=tol_ac, rtol=tol_ac))

        # Real-handle keep_gpu_weight=False with tokens < min_tokens (when ANE is available).
        mod_ngw = au.AneFrozenLoraLinear(
            in_f, out_f, w_cpu, b_cpu, r=r, lora_alpha=16.0,
            quant="fp16", split="auto", chunk_m=chunk_m, min_tokens=64,
            keep_gpu_weight=False,
        ).to("aurora")
        if mod_ngw._handle is not None and mod_ngw._handle.has_forward_ane:
            self.assertIsNone(mod_ngw.weight)
            with torch.no_grad():
                mod_ngw.lora_B.copy_(torch.randn_like(mod_ngw.lora_B) * 0.1)
            x_sm_cpu = torch.randn((16, in_f), dtype=torch.float32, requires_grad=True)
            a_sm_ref = mod_ngw.lora_A.detach().cpu().clone().requires_grad_(True)
            b_sm_ref = mod_ngw.lora_B.detach().cpu().clone().requires_grad_(True)
            x_sm_dev = x_sm_cpu.detach().to("aurora").requires_grad_(True)
            y_sm_dev = mod_ngw(x_sm_dev)
            dy_sm = torch.randn((16, out_f), dtype=torch.float32) * 0.5
            y_sm_dev.backward(dy_sm.to("aurora"))
            y_sm_ref = F.linear(x_sm_cpu, w_cpu, b_cpu) + F.linear(F.linear(x_sm_cpu, a_sm_ref), b_sm_ref) * scale
            y_sm_ref.backward(dy_sm)
            self.assertTrue(torch.allclose(y_sm_dev.detach().cpu(), y_sm_ref.detach(), atol=0.08, rtol=0.08))
            self.assertTrue(torch.allclose(x_sm_dev.grad.cpu(), x_sm_cpu.grad, atol=0.08, rtol=0.08))

        # Direct C++ AneSplitToken lifecycle + abort_split check.
        w_cpu = torch.randn((out_f, in_f), dtype=torch.float32) * 0.1
        fl = au._C.AneFrozenLinear(chunk_m, w_cpu, None, "fp16", True, 32)
        x_dev = torch.randn((64, in_f), device="aurora", dtype=torch.float32)
        w_dev = w_cpu.to("aurora")
        tok = fl.kick_forward(x_dev, gpu_weights=w_dev, policy="auto")
        self.assertTrue(tok.active)
        self.assertEqual(tok.tokens, 64)
        fl.abort_split(tok)
        self.assertFalse(tok.active)
        # Re-using an aborted token must raise cleanly.
        with self.assertRaises(RuntimeError):
            fl.finish_forward(tok, x_dev, gpu_weights=w_dev)

    @unittest.skipIf(importlib.util.find_spec("aurora_training") is None, "requires aurora-training")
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

    @unittest.skipIf(importlib.util.find_spec("aurora_training") is None, "requires aurora-training")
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
