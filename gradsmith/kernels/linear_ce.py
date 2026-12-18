"""Fused linear + cross-entropy (mean over N tokens) that never materializes [N × vocab].

    logits = h Wᵀ                         h [N, Dm], W [V, Dm]
    loss   = (1/n) Σ_{i valid} (lse_i − logits_i[t_i])      n = #{i : t_i != ignore_index}
    dlogits = valid_i · (softmax(logits) − onehot(t)) / n   (torch's reduction="mean" semantics)
    dh = dlogits W,  dW = dlogitsᵀ h

Tokens are processed in chunks of C rows. Per chunk: the logits GEMM runs on cuBLAS, then one
Triton kernel per row computes logsumexp (fp32, online), the row loss, and overwrites the
logits buffer in place with dlogits; then two cuBLAS GEMMs give dh for the chunk and add the
chunk's share of dW. Peak extra memory is C × V logits plus an fp32 dW accumulator when more
than one chunk is needed.

Accuracy note (bf16/fp16): with more than one chunk, each chunk's dW product leaves cuBLAS
already rounded to the weight dtype and is then summed in fp32, so dW carries one rounding per
chunk partial instead of eager's single rounding. With the default 256 MB chunk budget this is
a handful of chunks at real sizes; removing it needs a bf16-in/fp32-out GEMM, which torch 2.6
does not expose. fp32 accumulates with addmm_ and has no such term.

Because the gradient falls out of the forward pass for free, ``linear_ce_fwd`` returns
(loss, dh, dW) for an upstream gradient of 1, and ``linear_ce_bwd`` scales them by the real
upstream gradient of the loss.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _ce_rows_kernel(
    LOGITS, stride_l, TARGET, LOSS, V, INV_N, IGNORE,
    COMPUTE_GRAD: tl.constexpr, BLOCK_V: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    base = LOGITS + row * stride_l
    offs0 = tl.arange(0, BLOCK_V)
    m_vec = tl.full([BLOCK_V], float("-inf"), dtype=tl.float32)
    l_vec = tl.zeros([BLOCK_V], dtype=tl.float32)
    for start in range(0, V, BLOCK_V):
        offs = start + offs0
        x = tl.load(base + offs, mask=offs < V, other=float("-inf")).to(tl.float32)
        m_new = tl.maximum(m_vec, x)
        # lanes that have seen no valid entry yet keep (m=-inf, l=0) instead of NaN
        l_vec = tl.where(m_new == float("-inf"), 0.0,
                         l_vec * tl.exp(m_vec - m_new) + tl.exp(x - m_new))
        m_vec = m_new
    m = tl.max(m_vec, 0)
    # Keep lse = m + log_sum split: forming m + log_sum first would round it to ulp(|m|), and
    # loss = lse − x_t and p_t − 1 cancel exactly that when the target is (nearly) the max.
    log_sum = tl.log(tl.sum(l_vec * tl.exp(m_vec - m), 0))
    t_raw = tl.load(TARGET + row).to(tl.int64)
    valid = t_raw != IGNORE
    t = tl.where(valid, t_raw, 0)
    xt = tl.load(base + t).to(tl.float32)
    tl.store(LOSS + row, tl.where(valid, (m - xt) + log_sum, 0.0))
    # 1/n_valid lives in device memory, so no host sync is needed to count the valid rows
    inv_n = tl.where(valid, tl.load(INV_N), 0.0)
    if COMPUTE_GRAD:
        for start in range(0, V, BLOCK_V):
            offs = start + offs0
            mask = offs < V
            x = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
            g = (tl.exp((x - m) - log_sum) - tl.where(offs == t, 1.0, 0.0)) * inv_n
            tl.store(base + offs, g.to(LOGITS.dtype.element_ty), mask=mask)


def _chunk_rows(n: int, v: int, elem: int, budget_bytes: int) -> int:
    return max(1, min(n, budget_bytes // max(1, v * elem)))


def linear_ce_fwd(
    h: torch.Tensor,
    w: torch.Tensor,
    targets: torch.Tensor,
    compute_grad: bool = True,
    chunk_bytes: int = 256 << 20,
    ignore_index: int = -100,
):
    """Returns (loss fp32 scalar, dh, dW) — dh, dW are None when ``compute_grad`` is False."""
    assert h.dim() == 2 and w.dim() == 2 and h.shape[1] == w.shape[1] and h.dtype == w.dtype
    N, _ = h.shape
    V = w.shape[0]
    assert targets.shape == (N,)
    targets = targets.contiguous()
    h = h.contiguous()
    w = w.contiguous()
    C = _chunk_rows(N, V, h.element_size(), chunk_bytes)
    n_chunks = triton.cdiv(N, C)
    loss_rows = torch.empty((N,), dtype=torch.float32, device=h.device)
    # like torch: all-ignored gives 0/0 = nan
    inv_n = 1.0 / (targets != ignore_index).sum().to(torch.float32).reshape(1)
    # The gradient scale is rounded to the dtype dlogits are stored in (as eager's bf16 nll grad
    # is). Then the target entry -(1 - p_t)·c rounds back to about -c and every row of dlogits
    # still sums to ~0. With an exact fp32 1/n, that entry rounds the same way in every row, so
    # all rows share a row-sum error, which puts a bias along the mean embedding into every row
    # of dh (3× eager's gradient error on GPT-2; see test_linear_ce_no_coherent_bias).
    # The loss keeps the exact 1/n.
    inv_n_grad = inv_n.to(h.dtype).to(torch.float32)
    logits_buf = torch.empty((C, V), dtype=h.dtype, device=h.device)
    dh = dw = dw_acc = None
    if compute_grad:
        dh = torch.empty_like(h)
        if n_chunks > 1:
            dw_acc = torch.zeros(w.shape, dtype=torch.float32, device=h.device)
    block_v = min(4096, triton.next_power_of_2(V))
    wT = w.t()
    for c in range(n_chunks):
        s, e = c * C, min(N, (c + 1) * C)
        logits = logits_buf[: e - s]
        torch.matmul(h[s:e], wT, out=logits)
        _ce_rows_kernel[(e - s,)](
            logits, logits.stride(0), targets[s:e], loss_rows[s:e], V, inv_n_grad, ignore_index,
            COMPUTE_GRAD=compute_grad, BLOCK_V=block_v, num_warps=8,
        )
        if compute_grad:
            torch.matmul(logits, w, out=dh[s:e])
            if n_chunks == 1:
                dw = logits.t() @ h[s:e]
            elif h.dtype == torch.float32:
                dw_acc.addmm_(logits.t(), h[s:e])
            else:
                dw_acc += logits.t() @ h[s:e]
    del logits_buf, logits  # release the chunk buffer before the final cast
    if dw_acc is not None:
        dw = dw_acc.to(w.dtype)
        del dw_acc
    loss = loss_rows.sum() * inv_n[0]
    return loss, dh, dw


def linear_ce_bwd(dloss, dh: torch.Tensor, dw: torch.Tensor):
    """Scale the unit-upstream gradients from ``linear_ce_fwd`` by d(loss)."""
    if isinstance(dloss, (int, float)) and dloss == 1:
        return dh, dw
    return dh * dloss, dw * dloss
