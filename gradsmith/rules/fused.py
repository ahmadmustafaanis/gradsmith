"""Architecture-level ops recovered by ``gradsmith.raise_patterns``.

Their VJPs are written in closed form rather than composed from primitive VJPs. That is where the
algebraic savings come from, and each one corresponds to a single Lean theorem.
"""

from __future__ import annotations

from ..ir import IRError
from .base import VJP, Rule, register, sum_to


@register
class RMSNorm(Rule):
    """y = x · r · w with r = (mean(x², -1) + eps)^(-1/2).

    g' = w ⊙ g;  dx = r·g' − (r³/n)·x·Σ(g' ⊙ x);  dw = Σ_rows g ⊙ x · r
    """

    op = "rmsnorm"
    lean_theorem = "Gradsmith.Rules.rmsnorm_isVJP"

    def _r(self, c, name):
        return f"{name} = torch.rsqrt({c.a(0)}.pow(2).mean(-1, keepdim=True) + {c.attrs['eps']!r})"

    def fwd(self, c):
        return [self._r(c, c.t("r")), f"{c.out} = {c.a(0)} * {c.t('r')} * {c.a(1)}", f"del {c.t('r')}"]

    def vjp(self, c, g, need):
        x, w = c.a(0), c.a(1)
        n = c.shape(0)[-1]
        r, gw = c.t("br"), c.t("bgw")
        lines = [self._r(c, r), f"{gw} = {g} * {w}"]
        dx = f"{r} * {gw} - ({r} ** 3 / {float(n)!r}) * {x} * ({gw} * {x}).sum(-1, keepdim=True)"
        dw = sum_to(f"{g} * {x} * {r}", c.shape(0), c.shape(1))
        return VJP(lines, [(c.ref(0), dx), (c.ref(1), dw)])


def _rotate_half(x: str, h: int) -> str:
    return f"torch.cat((-{x}[..., {h}:], {x}[..., :{h}]), dim=-1)"


def _rotate_half_T(x: str, h: int) -> str:
    # adjoint of rotate_half: (a, b) -> (-b, a) has transpose (c, d) -> (d, -c)
    return f"torch.cat(({x}[..., {h}:], -{x}[..., :{h}]), dim=-1)"


@register
class RoPE(Rule):
    """y = x ⊙ cos + rotate_half(x) ⊙ sin;   dx = g ⊙ cos + rotate_halfᵀ(g ⊙ sin).

    Exact for any cos/sin tables; with standard tables this is rotation by −θ.
    """

    op = "rope"
    lean_theorem = "Gradsmith.Rules.rope_isVJP"

    def diff_args(self, c):
        return [c.ref(0)]

    def fwd(self, c):
        x, cos, sin = c.a(0), c.a(1), c.a(2)
        h = c.shape(0)[-1] // 2
        return [f"{c.out} = {x} * {cos} + {_rotate_half(x, h)} * {sin}"]

    def vjp(self, c, g, need):
        h = c.shape(0)[-1] // 2
        cos, sin = c.a(1), c.a(2)
        gs = c.t("bgs")
        dx = f"{sum_to(f'{g} * {cos}', c.out_shape, c.shape(0))} + {sum_to(_rotate_half_T(gs, h), c.out_shape, c.shape(0))}"
        return VJP([f"{gs} = {g} * {sin}"], [(c.ref(0), dx)])


@register
class SwiGLU(Rule):
    """y = silu(a) ⊙ b;   da = g ⊙ b ⊙ σ(a)(1 + a(1 − σ(a))),  db = g ⊙ silu(a)."""

    op = "swiglu"
    lean_theorem = "Gradsmith.Rules.swigluP_isVJP"

    def fwd(self, c):
        a, b = c.a(0), c.a(1)
        if c.shape(0) != c.shape(1):
            raise IRError(f"{c.out}: swiglu operands must have equal shapes")
        return [f"{c.out} = {a} * torch.sigmoid({a}) * {b}"]

    def vjp(self, c, g, need):
        a, b = c.a(0), c.a(1)
        s = c.t("bs")
        return VJP(
            [f"{s} = torch.sigmoid({a})"],
            [(c.ref(0), f"{g} * {b} * {s} * (1.0 + {a} * (1.0 - {s}))"), (c.ref(1), f"{g} * {a} * {s}")],
        )
