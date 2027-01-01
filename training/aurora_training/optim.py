"""Blockwise 8-bit AdamW optimizer for Aurora HIP (``device="aurora"``).

Reduces optimizer state memory by ~4x compared to standard FP32 ``AdamW``
(from 8 bytes/param to ~2.03 bytes/param at ``block_size=256``):

- First moment ``m`` is quantized per-block into symmetric centered ``uint8``
  (``0..254`` mapped around exact zero ``127``) with one FP32 scale per block.
- Second moment ``v >= 0`` is quantized per-block in ``sqrt(v)`` domain into
  ``uint8`` (``0..255``) with one FP32 scale per block, providing uniform
  resolution directly in AdamW's ``sqrt(v)`` denominator.

When the native C++ kernel ``_C.adamw_8bit_step`` (``auroraAdamW8bitStep``) is
available, steps dispatch directly to it; otherwise a zero-fallback GPU
PyTorch implementation executes entirely on ``device="aurora"`` (or CPU/CUDA).
"""

from __future__ import annotations

import math
import sys
from typing import Any, Callable, Iterable

import torch
from torch.optim import Optimizer


def _get_native_8bit_kernel():
    ta = sys.modules.get("torch_aurora")
    if ta is not None:
        c_mod = getattr(ta, "_C", None)
        if c_mod is not None and hasattr(c_mod, "adamw_8bit_step"):
            return getattr(c_mod, "adamw_8bit_step")
    return None


class AdamW8bit(Optimizer):
    """Blockwise 8-bit quantized AdamW optimizer.

    Args:
        params: Iterable of parameters or param-group dicts.
        lr: Learning rate (default: ``1e-3``).
        betas: Exponential decay rates for first and second moments.
        eps: Numerical stability epsilon added to the denominator.
        weight_decay: Decoupled weight decay coefficient.
        block_size: Elements per quantization block (default: ``256``).
        min_8bit_size: Minimum parameter element count to quantize; smaller
            tensors stay in FP32 (default: ``0``, quantize all parameters).
    """

    def __init__(
        self,
        params: Iterable[Any],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-2,
        block_size: int = 256,
        min_8bit_size: int = 0,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if eps < 0.0:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta1 parameter: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta2 parameter: {betas[1]}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        if block_size <= 0:
            raise ValueError(f"Invalid block_size: {block_size}")
        if min_8bit_size < 0:
            raise ValueError(f"Invalid min_8bit_size: {min_8bit_size}")

        defaults = {
            "lr": float(lr),
            "betas": (float(betas[0]), float(betas[1])),
            "eps": float(eps),
            "weight_decay": float(weight_decay),
            "block_size": int(block_size),
            "min_8bit_size": int(min_8bit_size),
        }
        super().__init__(params, defaults)

    def state_memory_bytes(self) -> int:
        """Return total bytes currently allocated by optimizer state tensors."""
        total = 0
        for state in self.state.values():
            for val in state.values():
                if isinstance(val, torch.Tensor):
                    total += val.numel() * val.element_size()
        return total

    @torch.no_grad()
    def step(self, closure: Callable[[], torch.Tensor] | None = None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        native_kernel = _get_native_8bit_kernel()

        for group in self.param_groups:
            lr: float = float(group["lr"])
            beta1, beta2 = group["betas"]
            eps: float = float(group["eps"])
            weight_decay: float = float(group["weight_decay"])
            block_size: int = int(group["block_size"])
            min_8bit_size: int = int(group["min_8bit_size"])

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError("AdamW8bit does not support sparse gradients")
                n = p.numel()
                if n == 0:
                    continue

                state = self.state[p]
                use_8bit = n >= min_8bit_size
                use_native = (
                    native_kernel is not None
                    and p.device.type == "aurora"
                    and block_size == 256
                )

                if len(state) == 0:
                    state["step"] = 0
                    if use_8bit:
                        n_blocks = (n + block_size - 1) // block_size
                        if use_native:
                            state["exp_avg_q"] = torch.zeros(
                                n, dtype=torch.uint8, device=p.device
                            )
                            state["exp_avg_scale"] = torch.zeros(
                                n_blocks, dtype=torch.float32, device=p.device
                            )
                            state["exp_avg_sq_q"] = torch.zeros(
                                n, dtype=torch.uint8, device=p.device
                            )
                            state["exp_avg_sq_scale"] = torch.zeros(
                                n_blocks, dtype=torch.float32, device=p.device
                            )
                            state["native_8bit"] = True
                        else:
                            state["exp_avg_q"] = torch.full(
                                (n_blocks, block_size),
                                127,
                                dtype=torch.uint8,
                                device=p.device,
                            )
                            state["exp_avg_scale"] = torch.zeros(
                                (n_blocks, 1),
                                dtype=torch.float32,
                                device=p.device,
                            )
                            state["exp_avg_sq_q"] = torch.zeros(
                                (n_blocks, block_size),
                                dtype=torch.uint8,
                                device=p.device,
                            )
                            state["exp_avg_sq_scale"] = torch.zeros(
                                (n_blocks, 1),
                                dtype=torch.float32,
                                device=p.device,
                            )
                    else:
                        state["exp_avg"] = torch.zeros(
                            p.shape, dtype=torch.float32, device=p.device
                        )
                        state["exp_avg_sq"] = torch.zeros(
                            p.shape, dtype=torch.float32, device=p.device
                        )

                state["step"] += 1
                step_num: int = int(state["step"])
                bc1 = 1.0 - beta1**step_num
                bc2 = 1.0 - beta2**step_num

                if not use_8bit:
                    _fp32_adamw_step(
                        p,
                        grad,
                        state["exp_avg"],
                        state["exp_avg_sq"],
                        lr,
                        beta1,
                        beta2,
                        eps,
                        weight_decay,
                        bc1,
                        bc2,
                    )
                    continue

                # Dispatch to native auroraAdamW8bitStep when present in _C.
                if (
                    use_native
                    and p.is_contiguous()
                    and grad.is_contiguous()
                    and state.get("native_8bit", False)
                ):
                    native_kernel(
                        p,
                        grad,
                        state["exp_avg_q"],
                        state["exp_avg_scale"],
                        state["exp_avg_sq_q"],
                        state["exp_avg_sq_scale"],
                        lr,
                        beta1,
                        beta2,
                        eps,
                        weight_decay,
                        bc1,
                        bc2,
                        block_size,
                    )
                    continue

                _blockwise_8bit_adamw_step(
                    p,
                    grad,
                    state["exp_avg_q"],
                    state["exp_avg_scale"],
                    state["exp_avg_sq_q"],
                    state["exp_avg_sq_scale"],
                    lr,
                    beta1,
                    beta2,
                    eps,
                    weight_decay,
                    bc1,
                    bc2,
                    block_size,
                )

        return loss


def _fp32_adamw_step(
    p: torch.Tensor,
    grad: torch.Tensor,
    exp_avg: torch.Tensor,
    exp_avg_sq: torch.Tensor,
    lr: float,
    beta1: float,
    beta2: float,
    eps: float,
    weight_decay: float,
    bc1: float,
    bc2: float,
) -> None:
    g_f = grad.to(torch.float32)
    exp_avg.mul_(beta1).add_(g_f, alpha=1.0 - beta1)
    exp_avg_sq.mul_(beta2).addcmul_(g_f, g_f, value=1.0 - beta2)
    denom = (exp_avg_sq.sqrt() / math.sqrt(bc2)).add_(eps)
    step_size = lr / bc1

    if p.dtype == torch.float32:
        if weight_decay != 0.0:
            p.mul_(1.0 - lr * weight_decay)
        p.addcdiv_(exp_avg, denom, value=-step_size)
    else:
        p_f = p.to(torch.float32)
        if weight_decay != 0.0:
            p_f.mul_(1.0 - lr * weight_decay)
        p_f.addcdiv_(exp_avg, denom, value=-step_size)
        p.copy_(p_f)


def _blockwise_8bit_adamw_step(
    p: torch.Tensor,
    grad: torch.Tensor,
    m_q: torch.Tensor,
    m_scale: torch.Tensor,
    v_q: torch.Tensor,
    v_scale: torch.Tensor,
    lr: float,
    beta1: float,
    beta2: float,
    eps: float,
    weight_decay: float,
    bc1: float,
    bc2: float,
    block_size: int,
) -> None:
    n = p.numel()
    n_blocks = m_q.shape[0]
    padded_n = n_blocks * block_size

    if padded_n == n:
        g_blk = grad.reshape(n_blocks, block_size).to(torch.float32)
    else:
        g_pad = torch.zeros(padded_n, dtype=torch.float32, device=p.device)
        g_pad[:n].copy_(grad.reshape(-1))
        g_blk = g_pad.view(n_blocks, block_size)

    # 1. Dequantize blockwise uint8 states into FP32 on GPU.
    m = (m_q.to(torch.float32) - 127.0) * m_scale
    v_sqrt = v_q.to(torch.float32) * v_scale
    v = v_sqrt * v_sqrt

    # 2. Standard AdamW moment updates in FP32.
    m.mul_(beta1).add_(g_blk, alpha=1.0 - beta1)
    v.mul_(beta2).addcmul_(g_blk, g_blk, value=1.0 - beta2)

    # 3. Decoupled weight decay and parameter update.
    v_sqrt_new = v.sqrt()
    denom = (v_sqrt_new / math.sqrt(bc2)).add_(eps)
    step_size = lr / bc1

    m_flat = m.reshape(-1)[:n]
    denom_flat = denom.reshape(-1)[:n]
    p_flat = p.reshape(-1)

    if p.dtype == torch.float32:
        if weight_decay != 0.0:
            p_flat.mul_(1.0 - lr * weight_decay)
        p_flat.addcdiv_(m_flat, denom_flat, value=-step_size)
    else:
        p_f = p_flat.to(torch.float32)
        if weight_decay != 0.0:
            p_f.mul_(1.0 - lr * weight_decay)
        p_f.addcdiv_(m_flat, denom_flat, value=-step_size)
        p_flat.copy_(p_f)

    # 4. Re-quantize moments back to per-block uint8 + FP32 scale.
    m_absmax = m.abs().amax(dim=1, keepdim=True)
    m_inv = torch.where(
        m_absmax > 0.0,
        127.0 / m_absmax.clamp_min(1e-30),
        torch.zeros_like(m_absmax),
    )
    m_q.copy_((m * m_inv + 127.0).round().clamp(0.0, 254.0).to(torch.uint8))
    m_scale.copy_(m_absmax * (1.0 / 127.0))

    v_max = v_sqrt_new.amax(dim=1, keepdim=True)
    v_inv = torch.where(
        v_max > 0.0,
        255.0 / v_max.clamp_min(1e-30),
        torch.zeros_like(v_max),
    )
    v_q.copy_((v_sqrt_new * v_inv).round().clamp(0.0, 255.0).to(torch.uint8))
    v_scale.copy_(v_max * (1.0 / 255.0))
