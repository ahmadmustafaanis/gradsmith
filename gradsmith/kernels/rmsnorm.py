"""Fused RMSNorm (and residual-add + RMSNorm) forward/backward in Triton.

Math (matches the Lean rule and the Python core), per row x ∈ ℝⁿ, eps > 0:
    r  = (mean(x²) + eps)^(-1/2)
    y  = x · r · w
    g  = w ⊙ dy
    dx = r·g − (r³/n)·x·Σ(g ⊙ x)
    dw = Σ_rows dy ⊙ x · r

The residual variant computes h = x + res (stored, it is the next residual stream),
y = rmsnorm(h); its backward adds the incoming gradient of h (``dh_out``) to dh, and
dx = dres = dh.

All math is in fp32 regardless of storage dtype. r uses round-to-nearest sqrt and division
(Triton's defaults are approximate): dx cancels inside r·g − r³·x·c/n, which magnifies any
error in r² (found by a Hypothesis sweep at n = 1, where dx ≈ r·g·eps/(x²+eps)). The forward saves only ``rstd`` (fp32, one
per row); the backward recomputes everything else.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


def _launch_cfg(n: int) -> tuple[int, int]:
    block = triton.next_power_of_2(n)
    if block > 65536:
        raise ValueError(f"rmsnorm: hidden size {n} too large for a single-row tile")
    warps = 4 if block <= 1024 else 8 if block <= 4096 else 16
    return block, warps


@triton.jit
def _rmsnorm_fwd_kernel(
    X, RES, H, W, Y, RSTD,
    stride_x, stride_res, stride_h, stride_y,
    N, eps,
    HAS_RES: tl.constexpr, BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(X + row * stride_x + cols, mask=mask, other=0.0)
    if HAS_RES:
        res = tl.load(RES + row * stride_res + cols, mask=mask, other=0.0)
        h = x + res  # add in storage dtype, like eager; the rounded sum is the residual stream
        tl.store(H + row * stride_h + cols, h, mask=mask)
        x = h
    x = x.to(tl.float32)
    w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
    ms = tl.sum(x * x, axis=0) / N
    r = tl.math.div_rn(1.0, tl.sqrt_rn(ms + eps))  # IEEE-rounded: dx cancels in 1 − r²x²
    tl.store(RSTD + row, r)
    y = x * r * w
    tl.store(Y + row * stride_y + cols, y.to(Y.dtype.element_ty), mask=mask)


@triton.jit
def _rmsnorm_bwd_kernel(
    DY, X, W, RSTD, DHOUT, DX, DW_PART,
    stride_dy, stride_x, stride_dh, stride_dx,
    M, N, rows_per_prog,
    HAS_DHOUT: tl.constexpr, BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
    dw_acc = tl.zeros([BLOCK_N], dtype=tl.float32)
    row_start = pid * rows_per_prog
    row_end = tl.minimum(row_start + rows_per_prog, M)
    for row in range(row_start, row_end):
        row64 = row.to(tl.int64)
        x = tl.load(X + row64 * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(DY + row64 * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)
        r = tl.load(RSTD + row)
        g = w * dy
        c = tl.sum(g * x, axis=0)
        dx = r * g - (r * r * r / N) * x * c
        if HAS_DHOUT:
            dx += tl.load(DHOUT + row64 * stride_dh + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(DX + row64 * stride_dx + cols, dx.to(DX.dtype.element_ty), mask=mask)
        dw_acc += dy * x * r
    tl.store(DW_PART + pid * N + cols, dw_acc, mask=mask)


def _rows(t: torch.Tensor) -> torch.Tensor:
    t2 = t.reshape(-1, t.shape[-1])
    if t2.stride(-1) != 1:
        t2 = t2.contiguous()
    return t2


def rmsnorm_fwd(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6):
    """y = x·r·w over the last dim. Returns (y, rstd[rows] fp32)."""
    assert eps > 0
    n = x.shape[-1]
    x2 = _rows(x)
    m = x2.shape[0]
    y = torch.empty((m, n), dtype=x.dtype, device=x.device)
    rstd = torch.empty((m,), dtype=torch.float32, device=x.device)
    block, warps = _launch_cfg(n)
    _rmsnorm_fwd_kernel[(m,)](
        x2, x2, x2, w, y, rstd,
        x2.stride(0), 0, 0, y.stride(0),
        n, eps, HAS_RES=False, BLOCK_N=block, num_warps=warps,
    )
    return y.view(x.shape), rstd


def add_rmsnorm_fwd(x: torch.Tensor, res: torch.Tensor, w: torch.Tensor, eps: float = 1e-6):
    """h = x + res; y = rmsnorm(h). Returns (y, h, rstd)."""
    assert eps > 0 and x.shape == res.shape and x.dtype == res.dtype
    n = x.shape[-1]
    x2, r2 = _rows(x), _rows(res)
    m = x2.shape[0]
    y = torch.empty((m, n), dtype=x.dtype, device=x.device)
    h = torch.empty((m, n), dtype=x.dtype, device=x.device)
    rstd = torch.empty((m,), dtype=torch.float32, device=x.device)
    block, warps = _launch_cfg(n)
    _rmsnorm_fwd_kernel[(m,)](
        x2, r2, h, w, y, rstd,
        x2.stride(0), r2.stride(0), h.stride(0), y.stride(0),
        n, eps, HAS_RES=True, BLOCK_N=block, num_warps=warps,
    )
    return y.view(x.shape), h.view(x.shape), rstd


_SM_COUNT: dict[int, int] = {}


def _num_progs(m: int, device: torch.device) -> int:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    if idx not in _SM_COUNT:
        _SM_COUNT[idx] = torch.cuda.get_device_properties(idx).multi_processor_count
    return max(1, min(m, 4 * _SM_COUNT[idx]))


def _rmsnorm_bwd_impl(dy, x, w, rstd, dh_out):
    n = x.shape[-1]
    x2, dy2 = _rows(x), _rows(dy)
    m = x2.shape[0]
    dx = torch.empty((m, n), dtype=x.dtype, device=x.device)
    progs = _num_progs(m, x.device)
    rows_per_prog = triton.cdiv(m, progs)
    progs = triton.cdiv(m, rows_per_prog)
    dw_part = torch.empty((progs, n), dtype=torch.float32, device=x.device)
    block, warps = _launch_cfg(n)
    dh2 = _rows(dh_out) if dh_out is not None else dy2
    _rmsnorm_bwd_kernel[(progs,)](
        dy2, x2, w, rstd, dh2, dx, dw_part,
        dy2.stride(0), x2.stride(0), dh2.stride(0), dx.stride(0),
        m, n, rows_per_prog,
        HAS_DHOUT=dh_out is not None, BLOCK_N=block, num_warps=warps,
    )
    dw = dw_part.sum(0).to(w.dtype)
    return dx.view(x.shape), dw


def rmsnorm_bwd(dy: torch.Tensor, x: torch.Tensor, w: torch.Tensor, rstd: torch.Tensor):
    """Returns (dx, dw)."""
    return _rmsnorm_bwd_impl(dy, x, w, rstd, None)


def add_rmsnorm_bwd(dy, h, w, rstd, dh_out=None):
    """Backward of (y, h) = add_rmsnorm(x, res, w).

    ``dy`` is the gradient of y, ``dh_out`` the gradient flowing into h from the residual path
    (may be None). Returns (dx, dres, dw); dx and dres are the same tensor.
    """
    dh, dw = _rmsnorm_bwd_impl(dy, h, w, rstd, dh_out)
    return dh, dh, dw
