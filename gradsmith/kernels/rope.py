"""Rotary position embedding, HF Llama ``rotate_half`` convention.

For head dim D, half = D/2, pairs (i, i+half), tables cos/sin of shape [S, D] (or [B, S, D]):
    y_i      = x_i·cos_i      − x_{i+h}·sin_i
    y_{i+h}  = x_{i+h}·cos_{i+h} + x_i·sin_{i+h}

The backward is the transpose of that linear map:
    dx_i     = dy_i·cos_i     + dy_{i+h}·sin_{i+h}
    dx_{i+h} = dy_{i+h}·cos_{i+h} − dy_i·sin_i
With HF tables (cos/sin halves equal) this is exactly rotation by −θ.

Input layout is [B, H, S, D] by default, or [B, S, H, D] with ``seq_dim=1``; any strides with a
unit last-dim stride work. One program handles one (b, s) position and BLOCK_H heads.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _rope_kernel(
    X, COS, SIN, Y,
    sx_b, sx_h, sx_s, sy_b, sy_h, sy_s, sc_b, sc_s,
    S, H,
    HALF: tl.constexpr, BLOCK_HALF: tl.constexpr, BLOCK_H: tl.constexpr, BACKWARD: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    b = pid // S
    s = pid % S
    heads = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    d = tl.arange(0, BLOCK_HALF)
    dmask = d < HALF
    cbase = b * sc_b + s * sc_s
    c1 = tl.load(COS + cbase + d, mask=dmask, other=0.0).to(tl.float32)
    c2 = tl.load(COS + cbase + HALF + d, mask=dmask, other=0.0).to(tl.float32)
    s1 = tl.load(SIN + cbase + d, mask=dmask, other=0.0).to(tl.float32)
    s2 = tl.load(SIN + cbase + HALF + d, mask=dmask, other=0.0).to(tl.float32)
    mask = (heads[:, None] < H) & dmask[None, :]
    xptr = X + b * sx_b + s * sx_s + heads[:, None].to(tl.int64) * sx_h + d[None, :]
    x1 = tl.load(xptr, mask=mask, other=0.0).to(tl.float32)
    x2 = tl.load(xptr + HALF, mask=mask, other=0.0).to(tl.float32)
    if BACKWARD:
        y1 = x1 * c1[None, :] + x2 * s2[None, :]
        y2 = x2 * c2[None, :] - x1 * s1[None, :]
    else:
        y1 = x1 * c1[None, :] - x2 * s1[None, :]
        y2 = x2 * c2[None, :] + x1 * s2[None, :]
    yptr = Y + b * sy_b + s * sy_s + heads[:, None].to(tl.int64) * sy_h + d[None, :]
    tl.store(yptr, y1.to(Y.dtype.element_ty), mask=mask)
    tl.store(yptr + HALF, y2.to(Y.dtype.element_ty), mask=mask)


def _apply(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, seq_dim: int, backward: bool):
    assert x.dim() == 4 and seq_dim in (1, 2)
    if x.stride(-1) != 1:
        x = x.contiguous()
    if seq_dim == 2:
        B, H, S, D = x.shape
        sx_b, sx_h, sx_s = x.stride(0), x.stride(1), x.stride(2)
    else:
        B, S, H, D = x.shape
        sx_b, sx_s, sx_h = x.stride(0), x.stride(1), x.stride(2)
    assert D % 2 == 0, "rope needs an even head dim"
    assert cos.shape == sin.shape and cos.shape[-2:] == (S, D)
    if cos.stride(-1) != 1 or cos.stride() != sin.stride():
        cos, sin = cos.contiguous(), sin.contiguous()
    sc_b = cos.stride(0) if cos.dim() == 3 and cos.shape[0] > 1 else 0
    sc_s = cos.stride(-2)
    y = torch.empty_like(x)
    if seq_dim == 2:
        sy_b, sy_h, sy_s = y.stride(0), y.stride(1), y.stride(2)
    else:
        sy_b, sy_s, sy_h = y.stride(0), y.stride(1), y.stride(2)
    half = D // 2
    block_half = triton.next_power_of_2(half)
    block_h = min(triton.next_power_of_2(H), max(1, 2048 // block_half))
    grid = (B * S, triton.cdiv(H, block_h))
    _rope_kernel[grid](
        x, cos, sin, y,
        sx_b, sx_h, sx_s, sy_b, sy_h, sy_s, sc_b, sc_s,
        S, H,
        HALF=half, BLOCK_HALF=block_half, BLOCK_H=block_h, BACKWARD=backward, num_warps=4,
    )
    return y


def rope_fwd(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, seq_dim: int = 2) -> torch.Tensor:
    return _apply(x, cos, sin, seq_dim, backward=False)


def rope_bwd(dy: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, seq_dim: int = 2) -> torch.Tensor:
    return _apply(dy, cos, sin, seq_dim, backward=True)
