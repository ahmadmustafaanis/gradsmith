"""SwiGLU kernel vs fp64 autograd and eager torch."""

import torch
import torch.nn.functional as F
from hypothesis import given, settings
from hypothesis import strategies as st

from gradsmith.kernels import swiglu_bwd, swiglu_fwd
from kernel_check import DTYPES, HYP_MULT, check, leaf, make, r64, ref_leaf


@settings(max_examples=30 * HYP_MULT, deadline=None)
@given(rows=st.sampled_from([1, 5, 64, 333]), f=st.sampled_from([1, 11, 160, 1000, 2752, 11008]),
       scale=st.sampled_from([0.1, 1.0, 8.0, 40.0]), dtype=st.sampled_from(DTYPES),
       seed=st.integers(0, 2**31 - 1))
def test_swiglu(rows, f, scale, dtype, seed):
    g = torch.Generator().manual_seed(seed)
    a, b, dout = make((rows, f), dtype, scale, g), make((rows, f), dtype, 1.0, g), make((rows, f), dtype, 1.0, g)

    out = swiglu_fwd(a, b)
    da, db = swiglu_bwd(dout, a, b)

    ae, be = leaf(a), leaf(b)
    oe = F.silu(ae) * be
    oe.backward(dout)

    a64, b64 = ref_leaf(a), ref_leaf(b)
    o64 = a64 * torch.sigmoid(a64) * b64
    o64.backward(r64(dout))

    check("swiglu", "out", dtype, out, oe, o64)
    # silu'(a) = σ(1 + a·σ(−a)) crosses zero at a ≈ −1.28, so da cancels; its terms have
    # magnitude |dout·b|·σ·(1 + |a|·σ(−a)).
    a_ = a64.detach()
    nat_da = (r64(dout).abs() * r64(b).abs() * torch.sigmoid(a_) * (1 + a_.abs() * torch.sigmoid(-a_))).max().item()
    check("swiglu", "da", dtype, da, ae.grad, a64.grad, natural=nat_da)
    check("swiglu", "db", dtype, db, be.grad, b64.grad)
