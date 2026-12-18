"""Layer 1: every rule, in isolation, against autograd (float64) and finite differences."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from gradsmith.examples.tiny_llama import RMSNorm, rope_tables, rotate_half, LlamaConfig

from .helpers import check_against_autograd, check_finite_differences

torch.manual_seed(0)


def P(*shape, positive=False):
    t = torch.randn(*shape, dtype=torch.float64)
    return nn.Parameter(t.abs() + 0.5 if positive else t)


class Fn(nn.Module):
    """Wrap a function of parameters (and optional fixed inputs) as a module."""

    def __init__(self, fn, **params):
        super().__init__()
        self.fn = fn
        for k, v in params.items():
            setattr(self, k, v)

    def forward(self, *xs):
        return self.fn(self, *xs)


CASES = {
    "add_broadcast": (lambda m: m.a + m.b, dict(a=P(3, 4, 5), b=P(4, 1))),
    "sub_alpha": (lambda m: torch.sub(m.a, m.b, alpha=2.5), dict(a=P(3, 4), b=P(4))),
    "add_scalar": (lambda m: m.a + 3.0, dict(a=P(2, 3))),
    "mul_broadcast": (lambda m: m.a * m.b, dict(a=P(2, 1, 5), b=P(3, 5))),
    "mul_scalar": (lambda m: m.a * -1.5, dict(a=P(4))),
    "div_tensor": (lambda m: m.a / m.b, dict(a=P(3, 4), b=P(1, 4, positive=True))),
    "div_scalar": (lambda m: m.a / 7.0, dict(a=P(3))),
    "pow2": (lambda m: m.a.pow(2), dict(a=P(3, 4))),
    "pow3": (lambda m: m.a ** 3, dict(a=P(3, 4))),
    "pow_frac": (lambda m: m.a ** 0.5, dict(a=P(3, 4, positive=True))),
    "rsqrt": (lambda m: torch.rsqrt(m.a), dict(a=P(5, positive=True))),
    "neg": (lambda m: -m.a, dict(a=P(5))),
    "exp": (lambda m: torch.exp(m.a), dict(a=P(5))),
    "sigmoid": (lambda m: torch.sigmoid(m.a), dict(a=P(5))),
    "tanh": (lambda m: torch.tanh(m.a), dict(a=P(5))),
    "silu": (lambda m: F.silu(m.a), dict(a=P(4, 6))),
    "mean_keep": (lambda m: m.a.mean(-1, keepdim=True), dict(a=P(3, 4, 5))),
    "mean_multi": (lambda m: m.a.mean((0, 2)), dict(a=P(3, 4, 5))),
    "sum_dim": (lambda m: m.a.sum(1), dict(a=P(3, 4, 5))),
    "view": (lambda m: m.a.view(6, 10), dict(a=P(3, 4, 5))),
    "transpose": (lambda m: m.a.transpose(0, 2) * m.b, dict(a=P(3, 4, 5), b=P(5, 4, 3))),
    "permute": (lambda m: m.a.permute(2, 0, 1) * m.b, dict(a=P(3, 4, 5), b=P(5, 3, 4))),
    "unsqueeze_expand": (lambda m: m.a.unsqueeze(1).expand(3, 4, 5), dict(a=P(3, 5))),
    "slice_step": (lambda m: m.a[:, 1:7:2], dict(a=P(3, 8))),
    "slice_neg": (lambda m: m.a[..., -3:], dict(a=P(2, 3, 8))),
    "clone": (lambda m: m.a.clone() * m.b, dict(a=P(3, 4), b=P(3, 4))),
    "clone_contiguous": (lambda m: m.a.transpose(0, 1).contiguous().clone() * m.b, dict(a=P(3, 4), b=P(4, 3))),
    "cat": (lambda m: torch.cat([m.a, -m.b, m.a], dim=1), dict(a=P(2, 3), b=P(2, 4))),
    "layernorm": (lambda m: F.layer_norm(m.x, (6,), m.w, m.b, 1e-5), dict(x=P(2, 3, 6), w=P(6), b=P(6))),
    "layernorm_noaffine": (lambda m: F.layer_norm(m.x, (6,)) * m.s, dict(x=P(3, 6), s=P(6))),
    "gelu": (lambda m: F.gelu(m.a), dict(a=P(4, 6))),
    "gelu_tanh": (lambda m: F.gelu(m.a, approximate="tanh"), dict(a=P(4, 6))),
    "bmm": (lambda m: torch.bmm(m.a, m.b), dict(a=P(3, 4, 5), b=P(3, 5, 2))),
    "repeat": (lambda m: m.a.repeat(2, 1, 3) * m.b, dict(a=P(4, 2), b=P(2, 4, 6))),
    "topk_values": (lambda m: torch.topk(m.a, 2, dim=-1).values * m.b, dict(a=P(3, 6), b=P(3, 2))),
    "scatter": (lambda m: torch.full_like(m.a, -3.0).scatter(1, torch.topk(m.a, 2, dim=1).indices, m.b).sigmoid(),
                dict(a=P(3, 6), b=P(3, 2))),
    "split": (lambda m: (lambda u, v: u * v)(*m.a.split(3, dim=-1)), dict(a=P(2, 6))),
    "chunk": (lambda m: (lambda u, v: u - 2 * v)(*m.a.chunk(2, dim=0)), dict(a=P(4, 3))),
    "complex_rope": (lambda m: torch.view_as_real(torch.view_as_complex(m.a.reshape(2, 3, 2, 2))
                                                  * torch.polar(torch.ones(3, 2, dtype=torch.float64),
                                                                torch.arange(6, dtype=torch.float64).reshape(3, 2))).flatten(2),
                     dict(a=P(2, 3, 4))),
    "cast_copy": (lambda m: m.a.to(torch.float64, copy=True) * m.b, dict(a=P(3, 4), b=P(3, 4))),
    "linear": (lambda m, x: F.linear(x, m.w), dict(w=P(7, 5))),
    "linear_bias": (lambda m, x: F.linear(x, m.w, m.b), dict(w=P(7, 5), b=P(7))),
    "linear_chain": (lambda m, x: F.linear(F.linear(x, m.w1), m.w2), dict(w1=P(6, 5), w2=P(3, 6))),
}
X5 = (torch.randn(2, 4, 5, dtype=torch.float64),)
INPUTS = {"linear": X5, "linear_bias": X5, "linear_chain": X5}


@pytest.mark.parametrize("name", sorted(CASES))
@pytest.mark.parametrize("fuse", [True, False])
def test_primitive(name, fuse):
    fn, params = CASES[name]
    m = Fn(fn, **{k: nn.Parameter(v.detach().clone()) for k, v in params.items()})
    inputs = INPUTS.get(name, ())
    check_against_autograd(m, inputs, fuse=fuse)
    check_finite_differences(m, inputs, fuse=fuse)


def test_embedding_repeated_indices():
    m = Fn(lambda m, idx: m.e(idx) * m.s, e=nn.Embedding(11, 4), s=P(4))
    idx = torch.tensor([[1, 1, 3], [3, 1, 10]])
    check_against_autograd(m, (idx,))
    check_finite_differences(m, (idx,))


def test_tied_weights_accumulate():
    class Tied(nn.Module):
        def __init__(self):
            super().__init__()
            self.e = nn.Embedding(9, 4)

        def forward(self, idx):
            return F.linear(self.e(idx), self.e.weight)

    idx = torch.tensor([[0, 3, 8]])
    check_against_autograd(Tied(), (idx,))


@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("hq,hk", [(2, 2), (4, 2), (4, 1)])
@pytest.mark.parametrize("scale", [None, 0.37])
def test_attention(causal, hq, hk, scale):
    T, D = 5, 8
    m = Fn(
        lambda m: F.scaled_dot_product_attention(m.q, m.k, m.v, is_causal=causal, scale=scale, enable_gqa=hq != hk),
        q=P(2, hq, T, D),
        k=P(2, hk, T, D),
        v=P(2, hk, T, D),
    )
    check_against_autograd(m, ())
    check_finite_differences(m, ())


def test_attention_cross_lengths():
    m = Fn(lambda m: F.scaled_dot_product_attention(m.q, m.k, m.v), q=P(1, 2, 3, 4), k=P(1, 2, 6, 4), v=P(1, 2, 6, 4))
    check_against_autograd(m, ())


def test_attention_seq_len_one():
    m = Fn(lambda m: F.scaled_dot_product_attention(m.q, m.k, m.v, is_causal=True), q=P(1, 1, 1, 4), k=P(1, 1, 1, 4), v=P(1, 1, 1, 4))
    check_against_autograd(m, ())


@pytest.mark.parametrize("ignore", [False, True])
def test_cross_entropy(ignore):
    m = Fn(lambda m, t: F.cross_entropy(m.x, t), x=P(6, 9))
    t = torch.tensor([0, 8, 3, 3, 1, 2])
    if ignore:
        t[[1, 4]] = -100
    check_against_autograd(m, (t,))
    check_finite_differences(m, (t,))


def test_cross_entropy_extreme_logits():
    m = Fn(lambda m, t: F.cross_entropy(m.x * 1e4, t), x=P(4, 5))
    check_against_autograd(m, (torch.tensor([0, 1, 2, 4]),), rtol=1e-9)


# ---------------------------------------------------------------- fused (raised) ops


def _raised(cm):
    return {n.op for n in cm.graph.nodes}


def test_rmsnorm_raised_and_correct():
    m = Fn(lambda m: m.n(m.x), n=RMSNorm(6, 1e-5), x=P(2, 3, 6))
    cm = check_against_autograd(m, ())
    assert _raised(cm) == {"rmsnorm"}
    check_finite_differences(m, ())


def test_rmsnorm_other_operand_order():
    m = Fn(lambda m: m.w * (torch.rsqrt((m.x ** 2).mean(-1, keepdim=True) + 1e-6) * m.x), w=P(6), x=P(3, 6))
    cm = check_against_autograd(m, ())
    assert _raised(cm) == {"rmsnorm"}


def test_rmsnorm_near_zero_rows():
    x = torch.randn(3, 6, dtype=torch.float64)
    x[1] = 1e-9
    m = Fn(lambda m: m.n(m.x), n=RMSNorm(6, 1e-5), x=nn.Parameter(x))
    check_against_autograd(m, ())


def test_rmsnorm_not_raised_when_intermediate_escapes():
    """If the rsqrt factor is also used elsewhere, fusing would change semantics: must not raise."""

    def fn(m):
        r = torch.rsqrt(m.x.pow(2).mean(-1, keepdim=True) + 1e-5)
        return (m.x * r * m.w).sum() + r.sum()

    m = Fn(fn, x=P(3, 6), w=P(6))
    cm = check_against_autograd(m, ())
    assert "rmsnorm" not in _raised(cm)


def test_rope_raised_and_correct():
    cfg = LlamaConfig(dim=32, n_heads=2, max_seq_len=8)
    cos, sin = rope_tables(cfg, torch.float64)

    class R(nn.Module):
        def __init__(self):
            super().__init__()
            self.q = P(2, 2, 8, 16)
            self.register_buffer("cos", cos)
            self.register_buffer("sin", sin)

        def forward(self):
            return self.q * self.cos + rotate_half(self.q) * self.sin

    cm = check_against_autograd(R(), ())
    assert _raised(cm) == {"rope"}
    check_finite_differences(R(), ())


def test_swiglu_raised_and_correct():
    m = Fn(lambda m: m.b * F.silu(m.a), a=P(3, 7), b=P(3, 7))
    cm = check_against_autograd(m, ())
    assert _raised(cm) == {"swiglu"}
    check_finite_differences(m, ())




@pytest.mark.parametrize("kind", ["bool", "additive"])
def test_attention_explicit_mask(kind):
    T = 6
    allowed = torch.ones(T, T, dtype=torch.bool).tril() & ~torch.ones(T, T, dtype=torch.bool).tril(-3)  # sliding window 3
    mask = allowed if kind == "bool" else torch.zeros(T, T, dtype=torch.float64).masked_fill(~allowed, float("-inf"))

    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.q, self.k, self.v = P(1, 2, T, 4), P(1, 2, T, 4), P(1, 2, T, 4)
            self.register_buffer("mask", mask)

        def forward(self):
            return F.scaled_dot_product_attention(self.q, self.k, self.v, attn_mask=self.mask)

    check_against_autograd(M(), ())
    check_finite_differences(M(), ())


def test_missing_rule_on_gradient_path_is_refused():
    """An op with no rule may only run where no gradient flows; otherwise compile must fail loudly."""
    import gradsmith
    from gradsmith.ir import IRError

    m = Fn(lambda m: torch.cumsum(m.a, 0), a=P(4))
    with pytest.raises(IRError, match="no differentiation rule for aten.cumsum"):
        gradsmith.compile(m.double(), ())


def test_missing_rule_off_gradient_path_is_fine():
    m = Fn(lambda m, t: m.a * torch.cumsum(t, 0), a=P(4))
    check_against_autograd(m, (torch.arange(4, dtype=torch.float64),))


def test_cast_roundtrip_through_float32():
    """Casts are the identity over ℝ; in floats the fp32 hop limits agreement to fp32 precision."""
    m = Fn(lambda m: (m.a.float() * 2).double() * m.b, a=P(3, 4), b=P(3, 4))
    cm = check_against_autograd(m, (), rtol=1e-6, atol=1e-7)
    assert "cast" in {n.op for n in cm.graph.nodes}
