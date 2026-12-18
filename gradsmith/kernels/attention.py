"""Causal flash-style attention, forward and backward, with GQA.

Layouts: q [B, H, S, D], k/v [B, Hkv, S, D] with Hkv | H (query head h uses kv head
h // (H/Hkv)). Any strides with a unit last-dim stride. D must be a power of two ≥ 16.

Forward: online softmax over kv blocks (base-2 exponent), saves only O and the natural-log
logsumexp L [B, H, S] (fp32).

Backward (P is recomputed from Q, K and L, never stored):
    Δ  = rowsum(dO ⊙ O)
    dV = Pᵀ dO
    dP = dO Vᵀ
    dS = P ⊙ (dP − Δ)
    dQ = dS K / √d
    dK = dSᵀ Q / √d
GQA: dK/dV of a kv head are summed over its query-head group inside one program (no atomics,
deterministic). Two kernels: one per kv block for dK/dV, one per q block for dQ.

fp32 inputs use IEEE fp32 dots (no TF32); bf16/fp16 use tensor cores with fp32 accumulation,
and P / dS are cast to the input dtype before their GEMMs, as FlashAttention-2 does.
"""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453


@triton.jit
def _dot(a, b, acc, IEEE: tl.constexpr):
    if IEEE:
        return tl.dot(a, b, acc, input_precision="ieee")
    else:
        return tl.dot(a, b, acc)


@triton.jit
def _attn_fwd_kernel(
    Q, K, V, O, LSE,
    sq_b, sq_h, sq_s, sk_b, sk_h, sk_s, sv_b, sv_h, sv_s, so_b, so_h, so_s,
    H, S, GROUP, qk_scale,
    D: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, IEEE: tl.constexpr,
):
    start_m = tl.num_programs(0) - 1 - tl.program_id(0)  # heaviest causal blocks first
    bh = tl.program_id(1)
    b = (bh // H).to(tl.int64)
    h = bh % H
    hk = h // GROUP
    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, D)
    m_valid = offs_m < S

    q = tl.load(Q + b * sq_b + h * sq_h + offs_m[:, None] * sq_s + offs_d[None, :],
                mask=m_valid[:, None], other=0.0)
    k_base = K + b * sk_b + hk * sk_h
    v_base = V + b * sv_b + hk * sv_h

    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, D], dtype=tl.float32)

    # Blocks strictly below the diagonal: no mask needed (all keys < first query of the block).
    hi_full = start_m * BLOCK_M
    for start_n in range(0, hi_full, BLOCK_N):
        kn = start_n + offs_n
        kT = tl.load(k_base + kn[None, :] * sk_s + offs_d[:, None])
        s = _dot(q, kT, tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32), IEEE) * qk_scale
        m_new = tl.maximum(m_i, tl.max(s, 1))
        p = tl.math.exp2(s - m_new[:, None])
        alpha = tl.math.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(v_base + kn[:, None] * sv_s + offs_d[None, :])
        acc = _dot(p.to(v.dtype), v, acc * alpha[:, None], IEEE)
        m_i = m_new

    # Diagonal blocks: causal + sequence-bound mask.
    hi = tl.minimum(hi_full + BLOCK_M, S)
    for start_n in range(hi_full, hi, BLOCK_N):
        kn = start_n + offs_n
        n_valid = kn < S
        kT = tl.load(k_base + kn[None, :] * sk_s + offs_d[:, None], mask=n_valid[None, :], other=0.0)
        s = _dot(q, kT, tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32), IEEE) * qk_scale
        keep = (offs_m[:, None] >= kn[None, :]) & n_valid[None, :]
        s = tl.where(keep, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        p = tl.math.exp2(s - m_new[:, None])
        alpha = tl.math.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(v_base + kn[:, None] * sv_s + offs_d[None, :], mask=n_valid[:, None], other=0.0)
        acc = _dot(p.to(v.dtype), v, acc * alpha[:, None], IEEE)
        m_i = m_new

    acc = acc / l_i[:, None]
    lse = (m_i + tl.math.log2(l_i)) * 0.6931471805599453
    tl.store(LSE + (b * H + h) * S + offs_m, lse, mask=m_valid)
    tl.store(O + b * so_b + h * so_h + offs_m[:, None] * so_s + offs_d[None, :],
             acc.to(O.dtype.element_ty), mask=m_valid[:, None])


@triton.jit
def _attn_bwd_delta_kernel(
    O, DO, DELTA, so_b, so_h, so_s, sdo_b, sdo_h, sdo_s, H, S,
    D: tl.constexpr, BLOCK_M: tl.constexpr,
):
    start_m = tl.program_id(0)
    bh = tl.program_id(1)
    b = (bh // H).to(tl.int64)
    h = bh % H
    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, D)
    mask = offs_m < S
    o = tl.load(O + b * so_b + h * so_h + offs_m[:, None] * so_s + offs_d[None, :],
                mask=mask[:, None], other=0.0).to(tl.float32)
    do = tl.load(DO + b * sdo_b + h * sdo_h + offs_m[:, None] * sdo_s + offs_d[None, :],
                 mask=mask[:, None], other=0.0).to(tl.float32)
    tl.store(DELTA + (b * H + h) * S + offs_m, tl.sum(o * do, 1), mask=mask)


@triton.jit
def _dkdv_step(dk, dv, k, v, q_base, do_base, LSE, DELTA, row_base, start_m,
               offs_m0, offs_n, offs_d, sq_s, sdo_s, S, qk_scale, MASK: tl.constexpr, IEEE: tl.constexpr):
    # Rows past S load as q = dO = 0, L = Δ = 0, so they add exactly 0 to dK and dV even unmasked.
    offs_m = start_m + offs_m0
    m_valid = offs_m < S
    qT = tl.load(q_base + offs_m[None, :] * sq_s + offs_d[:, None], mask=m_valid[None, :], other=0.0)
    lse = tl.load(LSE + row_base + offs_m, mask=m_valid, other=0.0)
    sT = _dot(k, qT, tl.zeros([k.shape[0], qT.shape[1]], dtype=tl.float32), IEEE) * qk_scale
    pT = tl.math.exp2(sT - lse[None, :] * 1.4426950408889634)
    if MASK:
        pT = tl.where((offs_m[None, :] >= offs_n[:, None]) & m_valid[None, :], pT, 0.0)
    do = tl.load(do_base + offs_m[:, None] * sdo_s + offs_d[None, :], mask=m_valid[:, None], other=0.0)
    dv = _dot(pT.to(do.dtype), do, dv, IEEE)
    delta = tl.load(DELTA + row_base + offs_m, mask=m_valid, other=0.0)
    dpT = _dot(v, tl.trans(do), tl.zeros([k.shape[0], qT.shape[1]], dtype=tl.float32), IEEE)
    dsT = pT * (dpT - delta[None, :])
    dk = _dot(dsT.to(qT.dtype), tl.trans(qT), dk, IEEE)
    return dk, dv


@triton.jit
def _dq_step(dq, q, do, lse, delta, k_base, v_base, start_n, offs_m, offs_n0, offs_d, sk_s, sv_s, S,
             qk_scale, MASK: tl.constexpr, IEEE: tl.constexpr):
    offs_n = start_n + offs_n0
    if MASK:
        n_valid = offs_n < S
        kT = tl.load(k_base + offs_n[None, :] * sk_s + offs_d[:, None], mask=n_valid[None, :], other=0.0)
        vT = tl.load(v_base + offs_n[None, :] * sv_s + offs_d[:, None], mask=n_valid[None, :], other=0.0)
    else:
        kT = tl.load(k_base + offs_n[None, :] * sk_s + offs_d[:, None])
        vT = tl.load(v_base + offs_n[None, :] * sv_s + offs_d[:, None])
    s = _dot(q, kT, tl.zeros([q.shape[0], kT.shape[1]], dtype=tl.float32), IEEE) * qk_scale
    p = tl.math.exp2(s - lse[:, None] * 1.4426950408889634)
    if MASK:
        p = tl.where((offs_m[:, None] >= offs_n[None, :]) & n_valid[None, :], p, 0.0)
    dp = _dot(do, vT, tl.zeros([q.shape[0], kT.shape[1]], dtype=tl.float32), IEEE)
    ds = p * (dp - delta[:, None])
    return _dot(ds.to(kT.dtype), tl.trans(kT), dq, IEEE)


@triton.jit
def _attn_bwd_dkdv_kernel(
    Q, K, V, DO, LSE, DELTA, DK, DV,
    sq_b, sq_h, sq_s, sk_b, sk_h, sk_s, sv_b, sv_h, sv_s, sdo_b, sdo_h, sdo_s,
    sdk_b, sdk_h, sdk_s, sdv_b, sdv_h, sdv_s,
    H, HKV, S, GROUP, sm_scale,
    D: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, IEEE: tl.constexpr,
):
    start_n = tl.program_id(0) * BLOCK_N
    bhk = tl.program_id(1)
    b = (bhk // HKV).to(tl.int64)
    hk = bhk % HKV
    offs_n = start_n + tl.arange(0, BLOCK_N)
    offs_m0 = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, D)
    n_valid = offs_n < S
    k = tl.load(K + b * sk_b + hk * sk_h + offs_n[:, None] * sk_s + offs_d[None, :],
                mask=n_valid[:, None], other=0.0)
    v = tl.load(V + b * sv_b + hk * sv_h + offs_n[:, None] * sv_s + offs_d[None, :],
                mask=n_valid[:, None], other=0.0)
    dk = tl.zeros([BLOCK_N, D], dtype=tl.float32)
    dv = tl.zeros([BLOCK_N, D], dtype=tl.float32)
    qk_scale = sm_scale * 1.4426950408889634
    lo = (start_n // BLOCK_M) * BLOCK_M  # earliest query block that can see this kv block
    for g in range(0, GROUP):
        h = hk * GROUP + g
        q_base = Q + b * sq_b + h * sq_h
        do_base = DO + b * sdo_b + h * sdo_h
        row_base = (b * H + h) * S
        # q blocks straddling the diagonal need the causal mask; later ones see all of this kv block
        hi_mask = tl.minimum(tl.cdiv(start_n + BLOCK_N, BLOCK_M) * BLOCK_M, S)
        for start_m in range(lo, hi_mask, BLOCK_M):
            dk, dv = _dkdv_step(dk, dv, k, v, q_base, do_base, LSE, DELTA, row_base, start_m,
                                offs_m0, offs_n, offs_d, sq_s, sdo_s, S, qk_scale, True, IEEE)
        for start_m in range(hi_mask, S, BLOCK_M):
            dk, dv = _dkdv_step(dk, dv, k, v, q_base, do_base, LSE, DELTA, row_base, start_m,
                                offs_m0, offs_n, offs_d, sq_s, sdo_s, S, qk_scale, False, IEEE)
    dk = dk * sm_scale
    tl.store(DK + b * sdk_b + hk * sdk_h + offs_n[:, None] * sdk_s + offs_d[None, :],
             dk.to(DK.dtype.element_ty), mask=n_valid[:, None])
    tl.store(DV + b * sdv_b + hk * sdv_h + offs_n[:, None] * sdv_s + offs_d[None, :],
             dv.to(DV.dtype.element_ty), mask=n_valid[:, None])


@triton.jit
def _attn_bwd_dq_kernel(
    Q, K, V, DO, LSE, DELTA, DQ,
    sq_b, sq_h, sq_s, sk_b, sk_h, sk_s, sv_b, sv_h, sv_s, sdo_b, sdo_h, sdo_s, sdq_b, sdq_h, sdq_s,
    H, S, GROUP, sm_scale,
    D: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, IEEE: tl.constexpr,
):
    start_m = tl.num_programs(0) - 1 - tl.program_id(0)  # heaviest causal blocks first
    bh = tl.program_id(1)
    b = (bh // H).to(tl.int64)
    h = bh % H
    hk = h // GROUP
    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n0 = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, D)
    m_valid = offs_m < S
    q = tl.load(Q + b * sq_b + h * sq_h + offs_m[:, None] * sq_s + offs_d[None, :],
                mask=m_valid[:, None], other=0.0)
    do = tl.load(DO + b * sdo_b + h * sdo_h + offs_m[:, None] * sdo_s + offs_d[None, :],
                 mask=m_valid[:, None], other=0.0)
    row_base = (b * H + h) * S
    lse = tl.load(LSE + row_base + offs_m, mask=m_valid, other=0.0)
    delta = tl.load(DELTA + row_base + offs_m, mask=m_valid, other=0.0)
    k_base = K + b * sk_b + hk * sk_h
    v_base = V + b * sv_b + hk * sv_h
    qk_scale = sm_scale * 1.4426950408889634
    dq = tl.zeros([BLOCK_M, D], dtype=tl.float32)
    # kv blocks wholly below the diagonal need no mask
    hi_full = (start_m * BLOCK_M // BLOCK_N) * BLOCK_N
    for start_n in range(0, hi_full, BLOCK_N):
        dq = _dq_step(dq, q, do, lse, delta, k_base, v_base, start_n, offs_m, offs_n0, offs_d,
                      sk_s, sv_s, S, qk_scale, False, IEEE)
    hi = tl.minimum((start_m + 1) * BLOCK_M, S)
    for start_n in range(hi_full, hi, BLOCK_N):
        dq = _dq_step(dq, q, do, lse, delta, k_base, v_base, start_n, offs_m, offs_n0, offs_d,
                      sk_s, sv_s, S, qk_scale, True, IEEE)
    dq = dq * sm_scale
    tl.store(DQ + b * sdq_b + h * sdq_h + offs_m[:, None] * sdq_s + offs_d[None, :],
             dq.to(DQ.dtype.element_ty), mask=m_valid[:, None])


# (BLOCK_M, BLOCK_N, num_warps, num_stages). Picked by a sweep on an RTX A6000 (sm_86, ~100 KB
# shared memory) at B=4, H=32/8, S=2048 (re-sweep for other GPUs).
def _fwd_cfg(d: int, dtype: torch.dtype):
    if dtype == torch.float32:
        return (32, 32, 4, 2)
    return (64, 32, 4, 3) if d <= 64 else (128, 32, 4, 2)


def _bwd_cfg(d: int, dtype: torch.dtype):
    """Returns (dK/dV kernel cfg, dQ kernel cfg)."""
    if dtype == torch.float32:
        return ((32, 32, 4, 2), (64, 32, 4, 1)) if d <= 64 else ((32, 32, 4, 2), (32, 32, 4, 2))
    if d <= 64:
        return (64, 64, 4, 2), (64, 32, 4, 2)
    return (64, 64, 8, 2), (128, 64, 8, 2)


def _check(q, k, v):
    assert q.dim() == 4 and k.shape == v.shape and q.shape[0] == k.shape[0]
    assert q.shape[2] == k.shape[2] and q.shape[3] == k.shape[3], "self-attention: Sq == Sk"
    B, H, S, D = q.shape
    HKV = k.shape[1]
    assert H % HKV == 0, "n_kv_heads must divide n_heads"
    assert D >= 16 and D & (D - 1) == 0, "head dim must be a power of two >= 16"
    for t in (q, k, v):
        assert t.stride(-1) == 1, "last dim must be contiguous"
    return B, H, HKV, S, D


def _s(t):
    return t.stride(0), t.stride(1), t.stride(2)


def attention_fwd(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float | None = None):
    """Causal attention. Returns (o [B,H,S,D], lse [B,H,S] fp32, natural log)."""
    B, H, HKV, S, D = _check(q, k, v)
    scale = 1.0 / math.sqrt(D) if scale is None else scale
    o = torch.empty((B, H, S, D), dtype=q.dtype, device=q.device)
    lse = torch.empty((B, H, S), dtype=torch.float32, device=q.device)
    bm, bn, warps, stages = _fwd_cfg(D, q.dtype)
    grid = (triton.cdiv(S, bm), B * H)
    _attn_fwd_kernel[grid](
        q, k, v, o, lse, *_s(q), *_s(k), *_s(v), *_s(o),
        H, S, H // HKV, scale * LOG2E,
        D=D, BLOCK_M=bm, BLOCK_N=bn, IEEE=q.dtype == torch.float32,
        num_warps=warps, num_stages=stages,
    )
    return o, lse


def attention_bwd(do, q, k, v, o, lse, scale: float | None = None):
    """Returns (dq, dk, dv); dk/dv have the kv-head shape [B, Hkv, S, D]."""
    B, H, HKV, S, D = _check(q, k, v)
    scale = 1.0 / math.sqrt(D) if scale is None else scale
    if do.stride(-1) != 1:
        do = do.contiguous()
    delta = torch.empty((B, H, S), dtype=torch.float32, device=q.device)
    _attn_bwd_delta_kernel[(triton.cdiv(S, 64), B * H)](
        o, do, delta, *_s(o), *_s(do), H, S, D=D, BLOCK_M=64, num_warps=4,
    )
    dq = torch.empty((B, H, S, D), dtype=q.dtype, device=q.device)
    dk = torch.empty((B, HKV, S, D), dtype=k.dtype, device=q.device)
    dv = torch.empty((B, HKV, S, D), dtype=v.dtype, device=q.device)
    ieee = q.dtype == torch.float32
    (bm1, bn1, w1, st1), (bm2, bn2, w2, st2) = _bwd_cfg(D, q.dtype)
    _attn_bwd_dkdv_kernel[(triton.cdiv(S, bn1), B * HKV)](
        q, k, v, do, lse, delta, dk, dv,
        *_s(q), *_s(k), *_s(v), *_s(do), *_s(dk), *_s(dv),
        H, HKV, S, H // HKV, scale,
        D=D, BLOCK_M=bm1, BLOCK_N=bn1, IEEE=ieee, num_warps=w1, num_stages=st1,
    )
    _attn_bwd_dq_kernel[(triton.cdiv(S, bm2), B * H)](
        q, k, v, do, lse, delta, dq,
        *_s(q), *_s(k), *_s(v), *_s(do), *_s(dq),
        H, S, H // HKV, scale,
        D=D, BLOCK_M=bm2, BLOCK_N=bn2, IEEE=ieee, num_warps=w2, num_stages=st2,
    )
    return dq, dk, dv
