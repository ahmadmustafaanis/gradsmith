"""Fused SwiGLU forward/backward: out = silu(a)·b.

    σ = sigmoid(a), silu(a) = a·σ, silu'(a) = σ·(1 + a·(1 − σ))
    da = dout · b · silu'(a)
    db = dout · silu(a)

One elementwise kernel each way, fp32 math. The backward recomputes σ from ``a``.
Accuracy details (each found by a Hypothesis sweep against eager PyTorch):
  * σ uses libdevice's accurate expf and round-to-nearest division: tl.exp is
    ex2.approx(a·log2 e), whose rounded product loses ~|a|·u (8 ulps at a ≈ −10), and Triton's
    fp32 `/` is an approximate division.
  * 1 − σ(a) is computed as σ(−a), not as 1 − σ: for large a the subtraction cancels and
    a·(1 − σ) in silu' would carry an absolute error of ~|a|·u.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

BLOCK = 1024


@triton.jit
def _swiglu_fwd_kernel(A, B, OUT, numel, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    a = tl.load(A + offs, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(B + offs, mask=mask, other=0.0).to(tl.float32)
    sig = tl.math.div_rn(1.0, 1.0 + libdevice.exp(-a))
    tl.store(OUT + offs, (a * sig * b).to(OUT.dtype.element_ty), mask=mask)


@triton.jit
def _swiglu_bwd_kernel(A, B, DOUT, DA, DB, numel, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    a = tl.load(A + offs, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(B + offs, mask=mask, other=0.0).to(tl.float32)
    do = tl.load(DOUT + offs, mask=mask, other=0.0).to(tl.float32)
    sig = tl.math.div_rn(1.0, 1.0 + libdevice.exp(-a))
    sig_neg = tl.math.div_rn(1.0, 1.0 + libdevice.exp(a))  # = 1 − σ(a), without cancellation
    silu = a * sig
    dsilu = sig * (1.0 + a * sig_neg)
    tl.store(DA + offs, (do * b * dsilu).to(DA.dtype.element_ty), mask=mask)
    tl.store(DB + offs, (do * silu).to(DB.dtype.element_ty), mask=mask)


def _c(t):
    return t if t.is_contiguous() else t.contiguous()


def swiglu_fwd(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    assert a.shape == b.shape and a.dtype == b.dtype
    a, b = _c(a), _c(b)
    out = torch.empty_like(a)
    n = a.numel()
    _swiglu_fwd_kernel[(triton.cdiv(n, BLOCK),)](a, b, out, n, BLOCK=BLOCK, num_warps=4)
    return out


def swiglu_bwd(dout: torch.Tensor, a: torch.Tensor, b: torch.Tensor):
    """Returns (da, db)."""
    a, b, dout = _c(a), _c(b), _c(dout)
    da, db = torch.empty_like(a), torch.empty_like(b)
    n = a.numel()
    _swiglu_bwd_kernel[(triton.cdiv(n, BLOCK),)](a, b, dout, da, db, n, BLOCK=BLOCK, num_warps=4)
    return da, db
