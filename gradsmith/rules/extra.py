"""Rules added for nanoGPT, Llama 3, Llama 4 and Mistral."""

from __future__ import annotations

import math

from ..ir import IRError
from .base import VJP, Rule, code, norm_dim, register, sum_to

_FLOAT_INDEPENDENT = {  # float outputs that do not depend on input *values*
    "aten.full_like.default", "aten.ones_like.default", "aten.zeros_like.default", "aten.empty_like.default",
    "aten.new_ones.default", "aten.new_zeros.default", "aten.new_full.default", "aten.new_empty.default",
}


@register
class Aten(Rule):
    """Any ATen op without a rule, called as-is. Only legal where no gradient flows through it."""

    op = "aten"
    passthrough = True

    def diff_args(self, c):
        return []

    def check(self, c, rg: set[str]) -> None:
        out = c.graph.values[c.out]
        if not out.is_float or c.attrs["target"] in _FLOAT_INDEPENDENT:
            return
        hit = [r.name for r in c.node.refs() if r.name in rg]
        if hit:
            raise IRError(f"no differentiation rule for {c.attrs['target']}, but the gradient must flow through it "
                          f"(from %{hit[0]} to %{c.out})")

    def fwd(self, c):
        args = ", ".join(code(a) for a in c.node.args)
        kw = "".join(f", {k}={code(v)}" for k, v in c.attrs["kwargs"].items())
        call = f"torch.ops.{c.attrs['target']}({args}{kw})"
        if c.attrs["item"] is not None:
            call += f"[{c.attrs['item']}]"
        return [f"{c.out} = {call}"]


@register
class Cast(Rule):
    op = "cast"
    lean_theorem = "Gradsmith.isVJP_id"  # over the reals a dtype change is the identity

    def diff_args(self, c):
        return [c.ref(0)]

    def fwd(self, c):
        if "like" in c.attrs:
            return [f"{c.out} = {c.a(0)}.to({code(c.attrs['like'])}.dtype)"]
        dt = c.attrs.get("dtype")
        return [f"{c.out} = {c.a(0)}.to({code(dt)})" if dt is not None else f"{c.out} = {c.a(0)}.clone()"]

    def vjp(self, c, g, need):
        return VJP([], [(c.ref(0), f"{g}.to({c.a(0)}.dtype)")])


@register
class Bmm(Rule):
    op = "bmm"
    lean_theorem = "Gradsmith.Rules.bmm_isVJP"

    def fwd(self, c):
        return [f"{c.out} = torch.bmm({c.a(0)}, {c.a(1)})"]

    def vjp(self, c, g, need):
        a, b = c.a(0), c.a(1)
        return VJP([], [(c.ref(0), f"torch.bmm({g}, {b}.transpose(1, 2))"), (c.ref(1), f"torch.bmm({a}.transpose(1, 2), {g})")])


@register
class Repeat(Rule):
    op = "repeat"
    lean_theorem = "Gradsmith.Ten.isVJP_gather"

    def fwd(self, c):
        return [f"{c.out} = {c.a(0)}.repeat({c.attrs['repeats']!r})"]

    def vjp(self, c, g, need):
        reps = c.attrs["repeats"]
        xs = (1,) * (len(reps) - len(c.shape(0))) + tuple(c.shape(0))
        inter = [v for r, s in zip(reps, xs) for v in (r, s)]
        dims = list(range(0, 2 * len(reps), 2))
        return VJP([], [(c.ref(0), f"{g}.reshape({inter!r}).sum({dims!r}).reshape({c.shape(0)!r})")])


@register
class Gather(Rule):
    op = "gather"
    lean_theorem = "Gradsmith.Ten.isVJP_gather"

    def diff_args(self, c):
        return [c.ref(0)]

    def fwd(self, c):
        return [f"{c.out} = torch.gather({c.a(0)}, {c.attrs['dim']}, {c.a(1)})"]

    def vjp(self, c, g, need):
        return VJP([], [(c.ref(0), f"torch.zeros_like({c.a(0)}).scatter_add({c.attrs['dim']}, {c.a(1)}, {g})")])


@register
class Scatter(Rule):
    """out = self with out[idx] = src (torch.scatter, unique indices)."""

    op = "scatter"
    lean_theorem = "Gradsmith.Rules.scatterSrc_isVJP"

    def diff_args(self, c):
        return [c.ref(0), c.ref(2)]

    def fwd(self, c):
        return [f"{c.out} = torch.scatter({c.a(0)}, {c.attrs['dim']}, {c.a(1)}, {c.a(2)})"]

    def vjp(self, c, g, need):
        d, idx = c.attrs["dim"], c.a(1)
        return VJP([], [(c.ref(0), f"{g}.scatter({d}, {idx}, 0.0)"), (c.ref(2), f"{g}.gather({d}, {idx})")])


@register
class LayerNorm(Rule):
    """y = x̂·w + b, x̂ = (x − μ)·r, r = (var(x) + eps)^(-1/2) over the last dim.

    g' = g⊙w;  dx = r·(g' − mean(g') − x̂·mean(g'⊙x̂));  dw = Σ g⊙x̂;  db = Σ g
    """

    op = "layernorm"
    lean_theorem = "Gradsmith.Rules.layernorm_isVJP"

    def _xhat(self, c, xh, r):
        x = c.a(0)
        return [
            f"{xh} = {x} - {x}.mean(-1, keepdim=True)",
            f"{r} = torch.rsqrt({xh}.pow(2).mean(-1, keepdim=True) + {c.attrs['eps']!r})",
            f"{xh} = {xh} * {r}",
        ]

    def fwd(self, c):
        lines = self._xhat(c, c.t("xh"), c.t("r"))
        y, i = c.t("xh"), 1
        if c.attrs["weight"]:
            y, i = f"{y} * {c.a(i)}", i + 1
        if c.attrs["bias"]:
            y = f"{y} + {c.a(i)}"
        return lines + [f"{c.out} = {y}", f"del {c.t('xh')}, {c.t('r')}"]

    def vjp(self, c, g, need):
        xh, r, gp = c.t("bxh"), c.t("br"), c.t("bgp")
        lines = self._xhat(c, xh, r)
        lines.append(f"{gp} = {g} * {c.a(1)}" if c.attrs["weight"] else f"{gp} = {g}")
        dx = f"{r} * ({gp} - {gp}.mean(-1, keepdim=True) - {xh} * ({gp} * {xh}).mean(-1, keepdim=True))"
        out = [(c.ref(0), dx)]
        i = 1
        if c.attrs["weight"]:
            out.append((c.ref(i), sum_to(f"{g} * {xh}", c.out_shape, c.shape(i))))
            i += 1
        if c.attrs["bias"]:
            out.append((c.ref(i), sum_to(g, c.out_shape, c.shape(i))))
        return VJP(lines, out)


_K_TANH = math.sqrt(2.0 / math.pi)


@register
class Gelu(Rule):
    op = "gelu"
    lean_theorem = "Gradsmith.Rules.gelu_isVJP"

    def lean_for(self, c):
        return "Gradsmith.Rules.geluTanh_isVJP" if c.attrs["approximate"] == "tanh" else self.lean_theorem

    def fwd(self, c):
        x = c.a(0)
        if c.attrs["approximate"] == "tanh":
            return [f"{c.out} = 0.5 * {x} * (1.0 + torch.tanh({_K_TANH!r} * ({x} + 0.044715 * {x} ** 3)))"]
        return [f"{c.out} = 0.5 * {x} * (1.0 + torch.erf({x} * {1 / math.sqrt(2.0)!r}))"]

    def vjp(self, c, g, need):
        x = c.a(0)
        if c.attrs["approximate"] == "tanh":
            t = c.t("bt")
            pre = [f"{t} = torch.tanh({_K_TANH!r} * ({x} + 0.044715 * {x} ** 3))"]
            d = f"{g} * (0.5 * (1.0 + {t}) + 0.5 * {x} * (1.0 - {t} ** 2) * {_K_TANH!r} * (1.0 + {3 * 0.044715!r} * {x} ** 2))"
            return VJP(pre, [(c.ref(0), d)])
        d = (f"{g} * (0.5 * (1.0 + torch.erf({x} * {1 / math.sqrt(2.0)!r})) "
             f"+ {x} * torch.exp(-0.5 * {x} ** 2) * {1 / math.sqrt(2 * math.pi)!r})")
        return VJP([], [(c.ref(0), d)])


@register
class ViewAsComplex(Rule):
    op = "view_as_complex"
    lean_theorem = None  # ℂ ≅ ℝ² relabeling; the Lean model has no complex tensors yet

    def fwd(self, c):
        return [f"{c.out} = torch.view_as_complex({c.a(0)}.contiguous())"]

    def vjp(self, c, g, need):
        return VJP([], [(c.ref(0), f"torch.view_as_real({g})")])


@register
class ViewAsReal(Rule):
    op = "view_as_real"
    lean_theorem = None

    def fwd(self, c):
        return [f"{c.out} = torch.view_as_real({c.a(0)})"]

    def vjp(self, c, g, need):
        return VJP([], [(c.ref(0), f"torch.view_as_complex({g}.contiguous())")])
