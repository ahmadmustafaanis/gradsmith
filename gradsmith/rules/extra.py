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

    bf16/fp16 inputs are computed in fp32 and rounded once, as torch's native layer_norm does.
    With attrs["kernel"] == "aten" (kernels="triton"; there is no Triton LayerNorm kernel) the
    forward and backward call ATen's fused native_layer_norm / native_layer_norm_backward.
    """

    op = "layernorm"
    lean_theorem = "Gradsmith.Rules.layernorm_isVJP"

    def _xhat(self, c, xh, r):
        x = f"{c.a(0)}.float()" if _low(c) else c.a(0)
        return [
            f"{xh} = {x} - {x}.mean(-1, keepdim=True)",
            f"{r} = torch.rsqrt({xh}.pow(2).mean(-1, keepdim=True) + {c.attrs['eps']!r})",
            f"{xh} = {xh} * {r}",
        ]

    def _wb(self, c):
        i, w, b = 1, None, None
        if c.attrs["weight"]:
            w, i = c.a(i), i + 1
        if c.attrs["bias"]:
            b = c.a(i)
        return w, b

    def fwd_temps(self, c):
        return [c.t("mean"), c.t("rstd")] if c.attrs.get("kernel") else []

    def fwd(self, c):
        w, b = self._wb(c)
        D = c.shape(0)[-1]
        if c.attrs.get("kernel"):
            return [f"{c.out}, {c.t('mean')}, {c.t('rstd')} = torch.ops.aten.native_layer_norm({c.a(0)}, [{D}], {w}, {b}, {c.attrs['eps']!r})"]
        lines = self._xhat(c, c.t("xh"), c.t("r"))
        f = (lambda t: f"{t}.float()") if _low(c) else (lambda t: t)
        y = c.t("xh")
        if w is not None:
            y = f"{y} * {f(w)}"
        if b is not None:
            y = f"{y} + {f(b)}"
        if _low(c):
            y = f"({y}).to({c.a(0)}.dtype)"
        return lines + [f"{c.out} = {y}", f"del {c.t('xh')}, {c.t('r')}"]

    def vjp(self, c, g, need):
        w, b = self._wb(c)
        if c.attrs.get("kernel"):
            D = c.shape(0)[-1]
            dx, dw, db = c.t("bdx"), c.t("bdw"), c.t("bdb")
            mask = [True, w is not None, b is not None]
            call = (f"{dx}, {dw}, {db} = torch.ops.aten.native_layer_norm_backward({g}, {c.a(0)}, [{D}], "
                    f"{c.t('mean')}, {c.t('rstd')}, {w}, {b}, {mask!r})")
            out = [(c.ref(0), dx)] + [(c.ref(i + 1), t) for i, t in enumerate([t for t, m in ((dw, w), (db, b)) if m is not None])]
            return VJP([call], out, cleanup=[dx, dw, db])
        xh, r, gp = c.t("bxh"), c.t("br"), c.t("bgp")
        lines = self._xhat(c, xh, r)
        low = _low(c)
        gf = f"{g}.float()" if low else g
        lines.append(f"{gp} = {gf} * {w}.float()" if (w is not None and low) else f"{gp} = {gf} * {w}" if w is not None else f"{gp} = {gf}")
        back = (lambda e, i: f"({e}).to({c.a(i)}.dtype)") if low else (lambda e, i: e)
        dx = back(f"{r} * ({gp} - {gp}.mean(-1, keepdim=True) - {xh} * ({gp} * {xh}).mean(-1, keepdim=True))", 0)
        out = [(c.ref(0), dx)]
        i = 1
        if w is not None:
            out.append((c.ref(i), back(sum_to(f"{gf} * {xh}", c.out_shape, c.shape(i)), i)))
            i += 1
        if b is not None:
            out.append((c.ref(i), back(sum_to(gf, c.out_shape, c.shape(i)), i)))
        return VJP(lines, out)


_K_TANH = math.sqrt(2.0 / math.pi)
_LOW = ("torch.bfloat16", "torch.float16")


def _low(c) -> bool:
    """bf16/fp16 input: torch's native kernel for this op computes in fp32 and rounds once."""
    return str(c.graph.values[c.ref(0).name].dtype) in _LOW


@register
class Gelu(Rule):
    """GELU (erf or tanh form). bf16/fp16 inputs are computed in fp32 and rounded once, like
    torch's native kernel; with attrs["kernel"] == "aten" it calls ATen's gelu / gelu_backward."""

    op = "gelu"
    lean_theorem = "Gradsmith.Rules.gelu_isVJP"

    def lean_for(self, c):
        return "Gradsmith.Rules.geluTanh_isVJP" if c.attrs["approximate"] == "tanh" else self.lean_theorem

    def fwd(self, c):
        x0 = c.a(0)
        if c.attrs.get("kernel"):
            return [f"{c.out} = torch.ops.aten.gelu({x0}, approximate={c.attrs['approximate']!r})"]
        x = f"{c.t('xf')}" if _low(c) else x0
        pre = [f"{x} = {x0}.float()"] if _low(c) else []
        if c.attrs["approximate"] == "tanh":
            y = f"0.5 * {x} * (1.0 + torch.tanh({_K_TANH!r} * ({x} + 0.044715 * {x} ** 3)))"
        else:
            y = f"0.5 * {x} * (1.0 + torch.erf({x} * {1 / math.sqrt(2.0)!r}))"
        if _low(c):
            return pre + [f"{c.out} = ({y}).to({x0}.dtype)", f"del {x}"]
        return [f"{c.out} = {y}"]

    def vjp(self, c, g, need):
        x0 = c.a(0)
        if c.attrs.get("kernel"):
            return VJP([], [(c.ref(0), f"torch.ops.aten.gelu_backward({g}, {x0}, approximate={c.attrs['approximate']!r})")])
        low = _low(c)
        x = c.t("bxf") if low else x0
        gg = f"{g}.float()" if low else g
        pre = [f"{x} = {x0}.float()"] if low else []
        if c.attrs["approximate"] == "tanh":
            t = c.t("bt")
            pre.append(f"{t} = torch.tanh({_K_TANH!r} * ({x} + 0.044715 * {x} ** 3))")
            d = f"{gg} * (0.5 * (1.0 + {t}) + 0.5 * {x} * (1.0 - {t} ** 2) * {_K_TANH!r} * (1.0 + {3 * 0.044715!r} * {x} ** 2))"
        else:
            d = (f"{gg} * (0.5 * (1.0 + torch.erf({x} * {1 / math.sqrt(2.0)!r})) "
                 f"+ {x} * torch.exp(-0.5 * {x} ** 2) * {1 / math.sqrt(2 * math.pi)!r})")
        return VJP(pre, [(c.ref(0), f"({d}).to({x0}.dtype)" if low else d)])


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
