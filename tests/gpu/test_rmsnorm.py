"""RMSNorm and residual-add + RMSNorm kernels vs fp64 autograd and eager torch."""

import torch
import torch.nn.functional as F
from hypothesis import given, settings
from hypothesis import strategies as st

from gradsmith.kernels import add_rmsnorm_bwd, add_rmsnorm_fwd, rmsnorm_bwd, rmsnorm_fwd
from kernel_check import DTYPES, HYP_MULT, check, leaf, make, r64, ref_leaf

SETTINGS = settings(max_examples=30 * HYP_MULT, deadline=None)
ROWS = st.sampled_from([1, 3, 17, 64, 257])
HIDDEN = st.sampled_from([1, 7, 96, 257, 768, 1000, 4096, 5120])
SCALE = st.sampled_from([1e-4, 1.0, 100.0])  # 1e-4: near-zero rows where eps dominates


def ref_rmsnorm(x, w, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def naturals(x64, w64, dy64, eps, dh64=None):
    """Magnitudes of the cancelling terms: dx = r·g − (r³/n)·x·Σ(g⊙x) has terms r·|g| and
    (r³/n)·|x|·Σ|g⊙x|; dw = Σ_rows dy⊙x·r has terms |dy⊙x·r|."""
    x, w, dy = x64.detach(), w64.detach(), dy64
    n = x.shape[-1]
    r = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    g = w * dy
    terms = r * g.abs() + r.pow(3) / n * x.abs() * (g * x).abs().sum(-1, keepdim=True)
    nat_dx = terms.max().item() + (dh64.abs().max().item() if dh64 is not None else 0.0)
    nat_dw = (dy * x * r).abs().reshape(-1, n).sum(0).max().item()
    return nat_dx, nat_dw


@SETTINGS
@given(rows=ROWS, n=HIDDEN, scale=SCALE, dtype=st.sampled_from(DTYPES),
       eps=st.sampled_from([1e-6, 1e-5]), seed=st.integers(0, 2**31 - 1))
def test_rmsnorm(rows, n, scale, dtype, eps, seed):
    g = torch.Generator().manual_seed(seed)
    x, w, dy = make((2, rows, n), dtype, scale, g), make((n,), dtype, 1.0, g) + 1, make((2, rows, n), dtype, 1.0, g)

    y, rstd = rmsnorm_fwd(x, w, eps)
    dx, dw = rmsnorm_bwd(dy, x, w, rstd)

    xe, we = leaf(x), leaf(w)
    ye = F.rms_norm(xe, (n,), we, eps)
    ye.backward(dy)

    x64, w64 = ref_leaf(x), ref_leaf(w)
    y64 = ref_rmsnorm(x64, w64, eps)
    y64.backward(r64(dy))

    nat_dx, nat_dw = naturals(x64, w64, r64(dy), eps)
    check("rmsnorm", "y", dtype, y, ye, y64)
    check("rmsnorm", "dx", dtype, dx, xe.grad, x64.grad, natural=nat_dx)
    check("rmsnorm", "dw", dtype, dw, we.grad, w64.grad, natural=nat_dw)


@SETTINGS
@given(rows=ROWS, n=HIDDEN, scale=SCALE, dtype=st.sampled_from(DTYPES),
       has_dh=st.booleans(), seed=st.integers(0, 2**31 - 1))
def test_add_rmsnorm(rows, n, scale, dtype, has_dh, seed):
    eps = 1e-6
    g = torch.Generator().manual_seed(seed)
    x, res = make((rows, n), dtype, scale, g), make((rows, n), dtype, scale, g)
    w, dy = make((n,), dtype, 1.0, g), make((rows, n), dtype, 1.0, g)
    dh_out = make((rows, n), dtype, 1.0, g) if has_dh else None

    y, h, rstd = add_rmsnorm_fwd(x, res, w, eps)
    dx, dres, dw = add_rmsnorm_bwd(dy, h, w, rstd, dh_out)

    xe, re, we = leaf(x), leaf(res), leaf(w)
    he = xe + re
    ye = F.rms_norm(he, (n,), we, eps)
    torch.autograd.backward([ye, he] if has_dh else [ye], [dy, dh_out] if has_dh else [dy])

    x64, res64, w64 = ref_leaf(x), ref_leaf(res), ref_leaf(w)
    h64 = x64 + res64
    # h is an output stored in `dtype` and is what the norm reads (as in eager); treat that
    # rounding as part of the op (straight-through) so only each implementation's own
    # arithmetic is compared.
    hq64 = h64 + (r64(h64.to(dtype)) - h64).detach()
    y64 = ref_rmsnorm(hq64, w64, eps)
    grads = [r64(dy)] + ([r64(dh_out)] if has_dh else [])
    torch.autograd.backward([y64] + ([h64] if has_dh else []), grads)

    nat_dx, nat_dw = naturals(hq64, w64, r64(dy), eps, r64(dh_out) if has_dh else None)
    check("add_rmsnorm", "h", dtype, h, he, h64)
    check("add_rmsnorm", "y", dtype, y, ye, y64)
    check("add_rmsnorm", "dx", dtype, dx, xe.grad, x64.grad, natural=nat_dx)
    check("add_rmsnorm", "dres", dtype, dres, re.grad, res64.grad, natural=nat_dx)
    check("add_rmsnorm", "dw", dtype, dw, we.grad, w64.grad, natural=nat_dw)
