"""CPU stand-ins for ``gradsmith.kernels`` with the same signatures, input checks and outputs.

They let the CPU suite run the code that ``kernels="triton"`` generates, in float64, against
autograd, which tests the wiring: argument order, saved state, shapes and the mask fallback.
Each backward uses autograd on a re-run of the stand-in forward, so it shares no formula with
the rule under test. The Triton kernels themselves are tested in tests/gpu.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

CALLS: dict[str, int] = {}


def _count(name):
    CALLS[name] = CALLS.get(name, 0) + 1


def _vjp(f, inputs, cot):
    leaves = [t.detach().requires_grad_() for t in inputs]
    with torch.enable_grad():
        out = f(*leaves)
        return torch.autograd.grad(out, leaves, cot)


def _rms(x, w, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def rmsnorm_fwd(x, w, eps=1e-6):
    assert eps > 0 and w.shape == (x.shape[-1],)
    _count("rmsnorm_fwd")
    rstd = torch.rsqrt(x.pow(2).mean(-1) + eps).reshape(-1)
    return _rms(x, w, eps), rstd


def rmsnorm_bwd(dy, x, w, rstd):
    _count("rmsnorm_bwd")
    eps = (1.0 / rstd.reshape(x.shape[:-1]) ** 2 - x.pow(2).mean(-1)).mean().item()
    return _vjp(lambda a, b: _rms(a, b, eps), (x, w), dy)


def swiglu_fwd(a, b):
    assert a.shape == b.shape and a.dtype == b.dtype
    _count("swiglu_fwd")
    return F.silu(a) * b


def swiglu_bwd(dout, a, b):
    _count("swiglu_bwd")
    return _vjp(lambda x, y: F.silu(x) * y, (a, b), dout)


def _rope(x, cos, sin, seq_dim):
    assert x.dim() == 4 and seq_dim in (1, 2) and cos.dim() in (2, 3), "kernel takes [S, D] or [B, S, D] tables"
    S, D = x.shape[seq_dim], x.shape[-1]
    assert cos.shape == sin.shape and cos.shape[-2:] == (S, D)
    lead = cos.shape[0] if cos.dim() == 3 else 1
    shape = (lead, 1, S, D) if seq_dim == 2 else (lead, S, 1, D)
    c, s = cos.reshape(shape), sin.reshape(shape)
    h = D // 2
    return x * c + torch.cat((-x[..., h:], x[..., :h]), -1) * s


def rope_fwd(x, cos, sin, seq_dim=2):
    _count("rope_fwd")
    return _rope(x, cos, sin, seq_dim)


def rope_bwd(dy, cos, sin, seq_dim=2):
    _count("rope_bwd")
    return _vjp(lambda x: _rope(x, cos, sin, seq_dim), (torch.zeros_like(dy),), dy)[0]


def _check(q, k, v):
    assert q.dim() == 4 and k.shape == v.shape and q.shape[0] == k.shape[0]
    assert q.shape[2] == k.shape[2] and q.shape[3] == k.shape[3]
    D = q.shape[3]
    assert q.shape[1] % k.shape[1] == 0 and D >= 16 and D & (D - 1) == 0
    for t in (q, k, v):
        assert t.stride(-1) == 1, "last dim must be contiguous"


def _attn(q, k, v, scale):
    rep = q.shape[1] // k.shape[1]
    s = (q @ k.repeat_interleave(rep, 1).transpose(-2, -1)) * scale
    T = q.shape[2]
    s = s.masked_fill(torch.ones(T, T, dtype=torch.bool).triu(1), float("-inf"))
    return s


def attention_fwd(q, k, v, scale=None):
    _check(q, k, v)
    _count("attention_fwd")
    return _attention_fwd(q, k, v, scale)


def _attention_fwd(q, k, v, scale):
    s = _attn(q, k, v, scale)
    rep = q.shape[1] // k.shape[1]
    return torch.softmax(s, -1) @ v.repeat_interleave(rep, 1), torch.logsumexp(s, -1)


def attention_bwd(do, q, k, v, o, lse, scale=None):
    _check(q, k, v)
    _count("attention_bwd")
    torch.testing.assert_close(o, _attention_fwd(q, k, v, scale)[0])  # the saved output is O
    rep = q.shape[1] // k.shape[1]
    return _vjp(lambda a, b, c: torch.softmax(_attn(a, b, c, scale), -1) @ c.repeat_interleave(rep, 1), (q, k, v), do)


def _ce(h, w, t, ignore_index):
    return F.cross_entropy(h @ w.t(), t, ignore_index=ignore_index)


def linear_ce_fwd(h, w, targets, compute_grad=True, chunk_bytes=256 << 20, ignore_index=-100):
    assert h.dim() == 2 and w.dim() == 2 and h.shape[1] == w.shape[1] and targets.shape == (h.shape[0],)
    _count("linear_ce_fwd")
    loss = _ce(h, w, targets, ignore_index)
    dh, dw = _vjp(lambda a, b: _ce(a, b, targets, ignore_index), (h, w), torch.ones_like(loss))
    return loss, dh, dw


def linear_ce_bwd(dloss, dh, dw):
    _count("linear_ce_bwd")
    return dh * dloss, dw * dloss
