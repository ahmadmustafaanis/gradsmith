"""Fused linear + cross-entropy vs fp64 autograd and eager torch."""

import pytest
import torch
import torch.nn.functional as F
from hypothesis import example, given, settings
from hypothesis import strategies as st

from gradsmith.kernels import linear_ce_bwd, linear_ce_fwd
from kernel_check import DTYPES, HYP_MULT, check, leaf, make, r64, ref_leaf


@settings(max_examples=30 * HYP_MULT, deadline=None)
@given(n=st.sampled_from([1, 5, 37, 300]), dm=st.sampled_from([32, 96, 257]),
       v=st.sampled_from([10, 1000, 5003, 32000]), wscale=st.sampled_from([0.05, 1.0, 50.0]),
       chunked=st.booleans(), dtype=st.sampled_from(DTYPES), seed=st.integers(0, 2**31 - 1))
@example(n=300, dm=257, v=32000, wscale=50.0, chunked=True, dtype=torch.bfloat16, seed=0)
def test_linear_ce(n, dm, v, wscale, chunked, dtype, seed):
    # wscale=50 with dm=257 gives logits of order 1e3–1e4 ("large logits")
    gen = torch.Generator().manual_seed(seed)
    h, w = make((n, dm), dtype, 1.0, gen), make((v, dm), dtype, wscale, gen)
    t = torch.randint(0, v, (n,), generator=gen).cuda()
    # chunked: ~4 rows of logits per chunk, so several chunks and the fp32 dW accumulator are used
    chunk_bytes = 4 * v * h.element_size() if chunked else 256 << 20

    loss, dh, dw = linear_ce_fwd(h, w, t, chunk_bytes=chunk_bytes)
    dh, dw = linear_ce_bwd(1.0, dh, dw)

    he, we = leaf(h), leaf(w)
    le = F.cross_entropy(he @ we.t(), t)
    le.backward()

    h64, w64 = ref_leaf(h), ref_leaf(w)
    l64 = F.cross_entropy(h64 @ w64.t(), t.cpu())
    l64.backward()

    # Natural magnitudes: logits carry fp32 GEMM error ~ u·Σ|h||W| (same cuBLAS GEMM for eager and
    # kernel), which shifts the loss directly and every softmax entry by that relative amount;
    # dh = (P − Y)W/N and dW = (P − Y)ᵀh/N are sums of terms |P − Y|·|W| / |P − Y|·|h|.
    ha, wa = h64.detach().abs(), w64.detach().abs()
    cond = 1.0 + (ha @ wa.t()).max().item()
    g = (torch.softmax(h64.detach() @ w64.detach().t(), -1) - F.one_hot(t.cpu(), v)).abs() / n
    # In bf16 both eager and the kernel store the logits in bf16, and cuBLAS GEMMs of different
    # sizes (full batch vs a chunk) can round a logit x to different neighbours. That is storage
    # noise, not kernel error, so allow one bf16 rounding of the stored logits (u·max|x|): it
    # moves the loss by ≤ u·max|x| and each softmax entry by ≤ 2·p·u·max|x|, hence dh/dW by
    # ≤ 2·u·max|x|·(P|W|)/N and 2·u·max|x|·(Pᵀ|h|)/N.
    if dtype == torch.float32:
        rl = rh = rw = 0.0
    else:
        logits64 = h64.detach() @ w64.detach().t()
        ux = 2.0**-8 * logits64.abs().max().item()
        p = torch.softmax(logits64, -1)
        rl, rh, rw = ux, 2 * ux * (p @ wa).max().item() / n, 2 * ux * (p.t() @ ha).max().item() / n
        # Several chunks: each chunk's dW partial is emitted by cuBLAS in bf16 before the fp32
        # sum (documented in linear_ce.py), i.e. one bf16 rounding per partial.
        rows = max(1, chunk_bytes // (v * h.element_size()))
        if rows < n:
            gs = (p - F.one_hot(t.cpu(), v)) / n
            parts = sum((gs[i:i + rows].t() @ h64.detach()[i:i + rows]).abs() for i in range(0, n, rows))
            rw += 2.0**-8 * parts.max().item()
    check("linear_ce", "loss", dtype, loss, le, l64, natural=cond, stored_floor=rl)
    check("linear_ce", "dh", dtype, dh, he.grad, h64.grad, natural=(g @ wa).max().item() * cond, stored_floor=rh)
    check("linear_ce", "dW", dtype, dw, we.grad, w64.grad, natural=(g.t() @ ha).max().item() * cond, stored_floor=rw)


def test_linear_ce_loss_only_and_upstream_scale():
    torch.manual_seed(0)
    h, w = torch.randn(64, 48, device="cuda"), torch.randn(777, 48, device="cuda")
    t = torch.randint(0, 777, (64,), device="cuda")
    loss0, dh0, dw0 = linear_ce_fwd(h, w, t, compute_grad=False)
    assert dh0 is None and dw0 is None
    loss, dh, dw = linear_ce_fwd(h, w, t)
    torch.testing.assert_close(loss0, loss)
    dh3, dw3 = linear_ce_bwd(torch.tensor(3.0, device="cuda"), dh, dw)
    torch.testing.assert_close(dh3, 3 * dh)
    torch.testing.assert_close(dw3, 3 * dw)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_linear_ce_no_coherent_bias(dtype):
    """Each row of dlogits = (softmax − onehot)/n sums to 0, so dh has no component along the mean
    embedding W̄. Rounding the stored dlogits must not break that the same way in every row: real
    vocabularies (GPT-2) share a large W̄, and a same-sign row-sum error adds a bias along W̄ to
    every row of dh that backprop then amplifies (found on GPT-2: 3× eager's gradient error,
    because 1/n was applied in fp32 before rounding).

    Measured as the common (mean-over-rows) part of the dh error. Bound: 2× eager's plus the
    unavoidable floor. With p_t ≪ 2⁻⁹ (random targets) the stored target entry −c(1 − p_t)
    rounds to −c in every row, for the kernel and eager alike, losing c·p_t·W_t per row. Eager's
    own bias is smaller only because its rounded log-probabilities happen to bias p upwards.
    """
    torch.manual_seed(0)
    n, d, v = 4096, 64, 8192
    wbar = torch.randn(d) * 4
    w = (torch.randn(v, d) * 0.5 + wbar).to(dtype).cuda()
    h = (torch.randn(n, d) * 0.3).to(dtype).cuda()
    t = torch.randint(0, v, (n,), device="cuda")
    t[:5] = -100
    _, dh, _ = linear_ce_fwd(h, w, t)
    he = leaf(h)
    F.cross_entropy(he @ w.t(), t).backward()
    hx = h.double().requires_grad_()
    logits = hx @ w.double().t()
    F.cross_entropy(logits, t).backward()
    bias = lambda g: (g.double() - hx.grad).mean(0).norm().item()  # noqa: E731
    valid = t != -100
    c = torch.tensor(1.0 / valid.sum().item(), dtype=dtype).double().item()
    p_t = torch.softmax(logits.detach(), -1).gather(1, t.clamp_min(0)[:, None])[:, 0]
    floor = (c * (p_t * valid)[:, None] * w.double()[t.clamp_min(0)]).mean(0).norm().item()
    assert bias(dh) <= 2 * bias(he.grad) + 2 * floor, (
        f"coherent dh bias {bias(dh):.2e} vs eager {bias(he.grad):.2e}, one-rounding floor {floor:.2e}")
