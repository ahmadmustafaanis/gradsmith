"""RoPE kernel (HF rotate_half convention) vs fp64 autograd and eager torch."""

import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from gradsmith.kernels import rope_bwd, rope_fwd
from kernel_check import DTYPES, HYP_MULT, check, leaf, make, r64, ref_leaf


def rotate_half(x):
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


def tables(seq, d, start, dtype, base=10000.0):
    """HF Llama tables: cat(freqs, freqs), computed in fp32 then cast, like HF."""
    inv = 1.0 / (base ** (torch.arange(0, d, 2, dtype=torch.float32, device="cuda") / d))
    pos = torch.arange(start, start + seq, dtype=torch.float32, device="cuda")
    emb = torch.cat([torch.outer(pos, inv)] * 2, dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


@settings(max_examples=40 * HYP_MULT, deadline=None)
@given(b=st.sampled_from([1, 2]), h=st.sampled_from([1, 3, 8, 32]), s=st.sampled_from([1, 7, 64, 130]),
       d=st.sampled_from([64, 128, 96, 6]), start=st.sampled_from([0, 4093, 100_000]),
       seq_dim=st.sampled_from([1, 2]), dtype=st.sampled_from(DTYPES), seed=st.integers(0, 2**31 - 1))
def test_rope(b, h, s, d, start, seq_dim, dtype, seed):
    gen = torch.Generator().manual_seed(seed)
    shape = (b, h, s, d) if seq_dim == 2 else (b, s, h, d)
    x, dy = make(shape, dtype, 1.0, gen), make(shape, dtype, 1.0, gen)
    cos, sin = tables(s, d, start, dtype)

    y = rope_fwd(x, cos, sin, seq_dim=seq_dim)
    dx = rope_bwd(dy, cos, sin, seq_dim=seq_dim)

    c, sn = (cos[None, None], sin[None, None]) if seq_dim == 2 else (cos[None, :, None], sin[None, :, None])
    xe = leaf(x)
    ye = xe * c + rotate_half(xe) * sn
    ye.backward(dy)

    x64 = ref_leaf(x)
    y64 = x64 * r64(c) + rotate_half(x64) * r64(sn)
    y64.backward(r64(dy))

    check("rope", "y", dtype, y, ye, y64)
    check("rope", "dx", dtype, dx, xe.grad, x64.grad)


def test_rope_transposed_layout_and_batched_tables():
    """Non-contiguous input (a [B,S,H,D] tensor viewed as [B,H,S,D]) and per-batch tables."""
    torch.manual_seed(0)
    x = torch.randn(2, 37, 4, 64, device="cuda").transpose(1, 2)  # [B,H,S,D], strided
    pos = torch.tensor([[0] * 37, list(range(500, 537))], device="cuda", dtype=torch.float32)
    inv = 1.0 / (10000 ** (torch.arange(0, 64, 2, device="cuda") / 64))
    emb = torch.cat([pos[..., None] * inv] * 2, -1)  # [B,S,D]
    cos, sin = emb.cos(), emb.sin()
    y = rope_fwd(x, cos, sin)
    ref = x * cos[:, None] + rotate_half(x) * sin[:, None]
    torch.testing.assert_close(y, ref, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(rope_bwd(y, cos, sin), x, rtol=1e-5, atol=1e-5)  # orthogonal
