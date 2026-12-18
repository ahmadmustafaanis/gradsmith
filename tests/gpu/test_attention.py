"""Causal flash attention (GQA) kernel vs fp64 autograd and eager torch SDPA."""

import math

import torch
import torch.nn.functional as F
from hypothesis import example, given, settings
from hypothesis import strategies as st

from gradsmith.kernels import attention_bwd, attention_fwd
from kernel_check import DTYPES, HYP_MULT, check, leaf, make, r64, ref_leaf


def ref_attention(q, k, v):
    g = q.shape[1] // k.shape[1]
    k, v = k.repeat_interleave(g, 1), v.repeat_interleave(g, 1)
    s = q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])
    S = q.shape[2]
    mask = torch.ones(S, S, dtype=torch.bool, device=q.device).tril()
    p = s.masked_fill(~mask, float("-inf")).softmax(-1)
    return p @ v


def eager_attention(q, k, v):
    """What HF Llama's sdpa path does: repeat kv heads, then SDPA (flash / mem-efficient)."""
    g = q.shape[1] // k.shape[1]
    return F.scaled_dot_product_attention(q, k.repeat_interleave(g, 1), v.repeat_interleave(g, 1), is_causal=True)


@settings(max_examples=40 * HYP_MULT, deadline=None)
@given(b=st.sampled_from([1, 2]), hkv=st.sampled_from([1, 2, 3]), ratio=st.sampled_from([1, 2, 4]),
       s=st.sampled_from([1, 7, 63, 64, 65, 130, 257]), d=st.sampled_from([64, 128]),
       scale=st.sampled_from([1.0, 3.0]), dtype=st.sampled_from(DTYPES), seed=st.integers(0, 2**31 - 1))
@example(b=1, hkv=1, ratio=1, s=1, d=64, scale=1.0, dtype=torch.bfloat16, seed=0)
@example(b=2, hkv=2, ratio=4, s=513, d=128, scale=3.0, dtype=torch.bfloat16, seed=1)
@example(b=1, hkv=2, ratio=2, s=300, d=128, scale=1.0, dtype=torch.float32, seed=2)
def test_attention(b, hkv, ratio, s, d, scale, dtype, seed):
    gen = torch.Generator().manual_seed(seed)
    h = hkv * ratio
    q, k = make((b, h, s, d), dtype, scale, gen), make((b, hkv, s, d), dtype, scale, gen)
    v, do = make((b, hkv, s, d), dtype, 1.0, gen), make((b, h, s, d), dtype, 1.0, gen)

    o, lse = attention_fwd(q, k, v)
    dq, dk, dv = attention_bwd(do, q, k, v, o, lse)

    qe, ke, ve = leaf(q), leaf(k), leaf(v)
    oe = eager_attention(qe, ke, ve)
    oe.backward(do)

    q64, k64, v64 = ref_leaf(q), ref_leaf(k), ref_leaf(v)
    o64 = ref_attention(q64, k64, v64)
    o64.backward(r64(do))

    # Natural magnitudes: an fp32 score s = q·k/√d carries error ~ u·Σ|q||k|/√d, which moves
    # every output by that relative amount; dQ/dK also cancel inside dS = P⊙(dP − Δ).
    qa, ka = q64.detach().abs(), k64.detach().abs().repeat_interleave(ratio, 1)
    cond = 1.0 + (qa @ ka.transpose(-1, -2)).max().item() / math.sqrt(d)
    dp_max = (r64(do).abs() @ v64.detach().abs().repeat_interleave(ratio, 1).transpose(-1, -2)).max().item()
    nat_dq = max(q64.grad.abs().max().item(), dp_max * ka.max().item() / math.sqrt(d)) * cond
    nat_dk = max(k64.grad.abs().max().item(), dp_max * qa.max().item() / math.sqrt(d)) * cond
    check("attention", "o", dtype, o, oe, o64, natural=o64.abs().max().item() * cond)
    check("attention", "dq", dtype, dq, qe.grad, q64.grad, natural=nat_dq)
    check("attention", "dk", dtype, dk, ke.grad, k64.grad, natural=nat_dk)
    check("attention", "dv", dtype, dv, ve.grad, v64.grad, natural=v64.grad.abs().max().item() * cond)


def test_attention_lse():
    torch.manual_seed(0)
    q, k, v = (torch.randn(1, 4, 100, 64, dtype=torch.float64) for _ in range(3))
    _, lse = attention_fwd(q.float().cuda(), k.float().cuda(), v.float().cuda())
    s = q @ k.transpose(-1, -2) / 8.0
    s = s.masked_fill(~torch.ones(100, 100, dtype=torch.bool).tril(), float("-inf"))
    torch.testing.assert_close(r64(lse), s.logsumexp(-1), rtol=0, atol=1e-5)
