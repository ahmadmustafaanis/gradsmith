"""Rules for the ATen-level ops that torch.export emits.

Conventions (shared with the Lean specs and the Triton kernels):
  linear:     y = x Wᵀ (+ b)            dx = g W,   dW = gᵀ x,   db = Σ g
  embedding:  y = E[idx]                dE = scatter-add of g rows at idx
  attention:  S = QKᵀ·scale (+causal mask), P = softmax(S), O = P V
              dV = Pᵀ g, dP = g Vᵀ, dS = P ⊙ (dP − rowsum(g ⊙ O)), dQ = dS K·scale, dK = dSᵀ Q·scale
              (GQA: K/V heads are shared by a group of Q heads, so their cotangents are summed)
  cross_entropy (mean over non-ignored rows): d logits = (softmax − onehot) / n_valid
"""

from __future__ import annotations

import math

import torch

from ..ir import IRError, Ref
from .base import VJP, Ctx, Rule, assigned, code, norm_dim, register, sum_to

# ---------------------------------------------------------------- elementwise binary


@register
class Add(Rule):
    op = "add"
    lean_theorem = "Gradsmith.Rules.addP_isVJP"

    def fwd(self, c):
        alpha = c.attrs.get("alpha", 1)
        rhs = c.a(1) if alpha == 1 else f"{code(alpha)} * {c.a(1)}"
        return [f"{c.out} = {c.a(0)} + {rhs}"]

    def vjp(self, c, g, need):
        alpha = c.attrs.get("alpha", 1)
        out = []
        if c.is_ref(0):
            out.append((c.ref(0), sum_to(g, c.out_shape, c.shape(0))))
        if c.is_ref(1):
            gb = g if alpha == 1 else f"{code(alpha)} * {g}"
            out.append((c.ref(1), sum_to(gb, c.out_shape, c.shape(1))))
        return VJP([], out)


@register
class Mul(Rule):
    op = "mul"
    lean_theorem = "Gradsmith.Rules.mulP_isVJP"

    def lean_for(self, c):
        if c.graph.values[c.out].dtype.is_complex:
            return None  # the Lean tensors are real; complex products are not modelled
        return self.lean_theorem if c.is_ref(0) and c.is_ref(1) else "Gradsmith.Rules.scale_isVJP"

    def fwd(self, c):
        return [f"{c.out} = {c.a(0)} * {c.a(1)}"]

    def vjp(self, c, g, need):
        # complex: PyTorch's convention gives d_a = g * conj(b)
        cx = c.graph.values[c.out].dtype.is_complex
        other = lambda i: f"{c.a(i)}.conj()" if cx and c.is_ref(i) else c.a(i)  # noqa: E731
        out = []
        if c.is_ref(0):
            out.append((c.ref(0), sum_to(f"{g} * {other(1)}", c.out_shape, c.shape(0))))
        if c.is_ref(1):
            out.append((c.ref(1), sum_to(f"{g} * {other(0)}", c.out_shape, c.shape(1))))
        return VJP([], out)


@register
class Div(Rule):
    op = "div"
    lean_theorem = "Gradsmith.Rules.divP_isVJPAt"

    def fwd(self, c):
        return [f"{c.out} = {c.a(0)} / {c.a(1)}"]

    def vjp(self, c, g, need):
        out = []
        if c.is_ref(0):
            out.append((c.ref(0), sum_to(f"{g} / {c.a(1)}", c.out_shape, c.shape(0))))
        if c.is_ref(1):
            out.append((c.ref(1), sum_to(f"-{g} * {c.out} / {c.a(1)}", c.out_shape, c.shape(1))))
        return VJP([], out)


# ---------------------------------------------------------------- elementwise unary


@register
class Pow(Rule):
    op = "pow"
    lean_theorem = "Gradsmith.Rules.emap_isVJP"

    def lean_for(self, c):
        # emap needs φ differentiable on all of ℝ: true for x^n with n a natural number only
        p = c.attrs["exponent"]
        return self.lean_theorem if float(p).is_integer() and p >= 0 else None

    def fwd(self, c):
        return [f"{c.out} = {c.a(0)} ** {code(c.attrs['exponent'])}"]

    def vjp(self, c, g, need):
        p = c.attrs["exponent"]
        x = c.a(0)
        if p == 1:
            d = g
        elif p == 2:
            d = f"2.0 * {g} * {x}"
        else:
            d = f"{code(float(p))} * {g} * {x} ** {code(float(p) - 1.0)}"
        return VJP([], [(c.ref(0), d)])


def _unary(name, lean, fwd_expr, d_expr):
    cls = type(
        name.capitalize(),
        (Rule,),
        {
            "op": name,
            "lean_theorem": lean,
            "fwd": lambda self, c: [f"{c.out} = {fwd_expr.format(x=c.a(0))}"],
            "vjp": lambda self, c, g, need: VJP([], [(c.ref(0), d_expr.format(x=c.a(0), y=c.out, g=g))]),
        },
    )
    register(cls)


_unary("neg", "Gradsmith.Rules.emap_isVJP", "-{x}", "-{g}")
_unary("rsqrt", "Gradsmith.Rules.rsqrtPos_isVJPAt", "torch.rsqrt({x})", "-0.5 * {g} * {y} ** 3")
_unary("exp", "Gradsmith.Rules.emap_isVJP", "torch.exp({x})", "{g} * {y}")
_unary("sigmoid", "Gradsmith.Rules.emap_isVJP", "torch.sigmoid({x})", "{g} * {y} * (1.0 - {y})")
_unary("tanh", "Gradsmith.Rules.emap_isVJP", "torch.tanh({x})", "{g} * (1.0 - {y} ** 2)")
_unary("identity", "Gradsmith.isVJP_id", "{x}", "{g}")
_unary(
    "silu",
    "Gradsmith.Rules.silu_isVJP",
    "{x} * torch.sigmoid({x})",
    "{g} * torch.sigmoid({x}) * (1.0 + {x} * (1.0 - torch.sigmoid({x})))",
)


# ---------------------------------------------------------------- reductions


class _Reduce(Rule):
    scale_by_count = False

    def _kshape(self, c):
        shape = list(c.shape(0))
        dims = {norm_dim(d, len(shape)) for d in c.attrs["dims"]} or set(range(len(shape)))
        return tuple(1 if i in dims else s for i, s in enumerate(shape)), math.prod(shape[i] for i in dims)

    def vjp(self, c, g, need):
        kshape, count = self._kshape(c)
        gk = g if tuple(c.out_shape) == kshape else f"{g}.reshape({kshape!r})"
        d = f"{gk}.expand({c.shape(0)!r})"
        if self.scale_by_count:
            d = f"{d} / {float(count)!r}"
        return VJP([], [(c.ref(0), d)])


@register
class Mean(_Reduce):
    op = "mean"
    lean_theorem = "Gradsmith.Ten.isVJP_scatter"
    scale_by_count = True

    def fwd(self, c):
        if not c.attrs["dims"]:
            return [f"{c.out} = {c.a(0)}.mean()"]
        return [f"{c.out} = {c.a(0)}.mean({c.attrs['dims']!r}, keepdim={c.attrs['keepdim']})"]


@register
class Sum(_Reduce):
    op = "sum"
    lean_theorem = "Gradsmith.Ten.isVJP_scatter"

    def fwd(self, c):
        if not c.attrs["dims"]:
            return [f"{c.out} = {c.a(0)}.sum()"]
        return [f"{c.out} = {c.a(0)}.sum({c.attrs['dims']!r}, keepdim={c.attrs['keepdim']})"]


# ---------------------------------------------------------------- shape ops (linear isometries)


@register
class Reshape(Rule):
    op = "reshape"
    lean_theorem = "Gradsmith.Ten.isVJP_gather"

    def fwd(self, c):
        return [f"{c.out} = {c.a(0)}.reshape({c.attrs['shape']!r})"]

    def vjp(self, c, g, need):
        return VJP([], [(c.ref(0), f"{g}.reshape({c.shape(0)!r})")])


@register
class Transpose(Rule):
    op = "transpose"
    lean_theorem = "Gradsmith.Ten.isVJP_gather"

    def fwd(self, c):
        return [f"{c.out} = {c.a(0)}.transpose({c.attrs['dim0']}, {c.attrs['dim1']})"]

    def vjp(self, c, g, need):
        return VJP([], [(c.ref(0), f"{g}.transpose({c.attrs['dim0']}, {c.attrs['dim1']})")])


@register
class Permute(Rule):
    op = "permute"
    lean_theorem = "Gradsmith.Ten.isVJP_gather"

    def fwd(self, c):
        return [f"{c.out} = {c.a(0)}.permute({c.attrs['dims']!r})"]

    def vjp(self, c, g, need):
        rank = len(c.shape(0))
        dims = [norm_dim(d, rank) for d in c.attrs["dims"]]
        inv = [dims.index(i) for i in range(rank)]
        return VJP([], [(c.ref(0), f"{g}.permute({inv!r})")])


@register
class Unsqueeze(Rule):
    op = "unsqueeze"
    lean_theorem = "Gradsmith.Ten.isVJP_gather"

    def fwd(self, c):
        return [f"{c.out} = {c.a(0)}.unsqueeze({c.attrs['dim']})"]

    def vjp(self, c, g, need):
        return VJP([], [(c.ref(0), f"{g}.reshape({c.shape(0)!r})")])


@register
class Expand(Rule):
    op = "expand"
    lean_theorem = "Gradsmith.Ten.isVJP_gather"

    def fwd(self, c):
        return [f"{c.out} = {c.a(0)}.expand({c.attrs['shape']!r})"]

    def vjp(self, c, g, need):
        return VJP([], [(c.ref(0), sum_to(g, c.out_shape, c.shape(0)))])


def _slice_bounds(c):
    shape = c.shape(0)
    dim = norm_dim(c.attrs["dim"], len(shape))
    size = shape[dim]
    start, end, step = c.attrs["start"], c.attrs["end"], c.attrs["step"] or 1
    start = 0 if start is None else start
    end = size if end is None else end
    start = min(max(start + size if start < 0 else start, 0), size)
    end = min(max(end + size if end < 0 else end, 0), size)
    return dim, start, end, step


@register
class Slice(Rule):
    op = "slice"
    lean_theorem = "Gradsmith.Ten.isVJP_gather"

    def fwd(self, c):
        dim, start, end, step = _slice_bounds(c)
        idx = ":, " * dim + f"{start}:{end}" + (f":{step}" if step != 1 else "")
        return [f"{c.out} = {c.a(0)}[{idx}]"]

    def vjp(self, c, g, need):
        dim, start, end, step = _slice_bounds(c)
        x = c.a(0)
        return VJP(
            [], [(c.ref(0), f"torch.slice_scatter({x}.new_zeros({c.shape(0)!r}), {g}, {dim}, {start}, {end}, {step})")]
        )


@register
class Cat(Rule):
    op = "cat"
    lean_theorem = "Gradsmith.Ten.isVJP_gather"

    def fwd(self, c):
        return [f"{c.out} = torch.cat({code(c.node.args[0])}, dim={c.attrs['dim']})"]

    def vjp(self, c, g, need):
        dim = norm_dim(c.attrs["dim"], len(c.out_shape))
        out, off = [], 0
        for r in c.node.args[0]:
            n = c.shape(r)[dim]
            out.append((r, f"{g}.narrow({dim}, {off}, {n})"))
            off += n
        return VJP([], out)


# ---------------------------------------------------------------- linear algebra


@register
class Linear(Rule):
    op = "linear"
    lean_theorem = "Gradsmith.Rules.linear_isVJP"

    def fwd(self, c):
        y = f"{c.a(0)} @ {c.a(1)}.T"
        if c.attrs.get("bias"):
            y += f" + {c.a(2)}"
        return [f"{c.out} = {y}"]

    def vjp(self, c, g, need):
        x, w = c.a(0), c.a(1)
        n_out, n_in = c.shape(1)
        out = [(c.ref(0), f"{g} @ {w}")]
        if c.ref(1).name in need:
            out.append((c.ref(1), f"{g}.reshape(-1, {n_out}).T @ {x}.reshape(-1, {n_in})"))
        if c.attrs.get("bias"):
            out.append((c.ref(2), f"{g}.reshape(-1, {n_out}).sum(0)"))
        return VJP([], out)


@register
class Embedding(Rule):
    op = "embedding"
    lean_theorem = "Gradsmith.Rules.embedding_isVJP"

    def diff_args(self, c):
        return [c.ref(0)]  # indices are integers

    def fwd(self, c):
        return [f"{c.out} = {c.a(0)}[{c.a(1)}]"]

    def vjp(self, c, g, need):
        w, idx = c.a(0), c.a(1)
        d = c.shape(0)[1]
        return VJP([], [(c.ref(0), f"{w}.new_zeros({c.shape(0)!r}).index_add_(0, {idx}.reshape(-1), {g}.reshape(-1, {d}))")])


@register
class Attention(Rule):
    """scaled_dot_product_attention without dropout or explicit mask. Backward recomputes P."""

    op = "attention"
    lean_theorem = "Gradsmith.Rules.gqa_isVJP"

    def diff_args(self, c):
        return [c.ref(0), c.ref(1), c.ref(2)]  # the mask is a constant

    def _setup(self, c, t):
        B, Hq, T, D = c.shape(0)
        Hk, S = c.shape(1)[1], c.shape(1)[2]
        if Hq % Hk:
            raise IRError(f"{c.out}: {Hq} query heads not divisible by {Hk} kv heads")
        rep = Hq // Hk
        if rep > 1 and not c.attrs["gqa"]:
            raise IRError(f"{c.out}: head counts differ but enable_gqa=False")
        scale = c.attrs["scale"] if c.attrs["scale"] is not None else 1.0 / math.sqrt(D)
        q, k, v = c.a(0), c.a(1), c.a(2)
        kk = f"{k}.repeat_interleave({rep}, dim=1)" if rep > 1 else k
        vv = f"{v}.repeat_interleave({rep}, dim=1)" if rep > 1 else v
        lines = [
            f"{t('k')} = {kk}",
            f"{t('v')} = {vv}",
            f"{t('S')} = ({q} @ {t('k')}.transpose(-2, -1)) * {scale!r}",
        ]
        if c.attrs.get("mask"):
            m = c.a(3)
            if c.graph.values[c.ref(3).name].dtype == torch.bool:
                lines.append(f"{t('S')} = {t('S')}.masked_fill(~{m}, float('-inf'))")
            else:
                lines.append(f"{t('S')} = {t('S')} + {m}")
        if c.attrs["causal"]:
            lines.append(
                f"{t('S')} = {t('S')}.masked_fill(torch.ones({T}, {S}, dtype=torch.bool, device={q}.device).triu(1), float('-inf'))"
            )
        lines.append(f"{t('P')} = torch.softmax({t('S')}, dim=-1)")
        return lines, (B, Hq, Hk, rep, T, S, D, scale)

    # Triton path (attrs["kernel"], set by gradsmith.kernel_select): causal flash attention.
    # A graph with an explicit mask checks once per mask, at run time, that it is exactly the
    # causal pattern; otherwise both passes take the reference code below.
    def _flag(self, c):
        return f"{c.a(3)}__causal" if c.attrs.get("mask") else None

    def _scale(self, c):
        return c.attrs["scale"] if c.attrs["scale"] is not None else 1.0 / math.sqrt(c.shape(0)[-1])

    def fwd_temps(self, c):
        if c.attrs.get("kernel") != "triton":
            return []
        return [c.t("lse")] + ([self._flag(c)] if self._flag(c) else [])

    def fwd(self, c):
        ref = self._ref_fwd(c)
        if c.attrs.get("kernel") != "triton":
            return ref
        q, k, v = c.a(0), c.a(1), c.a(2)
        call = f"{c.out}, {c.t('lse')} = K.attention_fwd(lastc({q}), lastc({k}), lastc({v}), {self._scale(c)!r})"
        flag = self._flag(c)
        if flag is None:
            return [call]
        T, S = c.shape(0)[2], c.shape(1)[2]
        lines = [f"{flag} = causal_mask_ok({c.a(3)}, {T}, {S})"] if c.attrs.get("check_mask") else []
        return lines + [f"if {flag}:", "    " + call, "else:", f"    {c.t('lse')} = None"] + ["    " + x for x in ref]

    def _ref_fwd(self, c):
        lines, _ = self._setup(c, lambda s: c.t(s))
        lines.append(f"{c.out} = {c.t('P')} @ {c.t('v')}")
        lines.append(f"del {c.t('k')}, {c.t('v')}, {c.t('S')}, {c.t('P')}")
        return lines

    def vjp(self, c, g, need):
        ref = self._ref_vjp(c, g, need)
        if c.attrs.get("kernel") != "triton":
            return ref
        q, k, v = c.a(0), c.a(1), c.a(2)
        dq, dk, dv = c.t("bdq"), c.t("bdk"), c.t("bdv")
        call = (f"{dq}, {dk}, {dv} = K.attention_bwd({g}, lastc({q}), lastc({k}), lastc({v}), "
                f"{c.out}, {c.t('lse')}, {self._scale(c)!r})")
        contribs = [(c.ref(0), dq), (c.ref(1), dk), (c.ref(2), dv)]
        flag = self._flag(c)
        if flag is None:
            return VJP([call], contribs, cleanup=[dq, dk, dv])
        exprs = dict((r.name, e) for r, e in ref.contribs)
        pre = [f"if {flag}:", "    " + call, "else:"] + ["    " + x for x in ref.pre]
        pre += [f"    {t} = {exprs[r.name]}" for r, t in contribs]
        pre.append(f"    del {', '.join(assigned(ref.pre))}")
        return VJP(pre, contribs, cleanup=[dq, dk, dv])

    def _ref_vjp(self, c, g, need):
        b = lambda s: c.t("b" + s)  # noqa: E731
        lines, (B, Hq, Hk, rep, T, S, D, scale) = self._setup(c, b)
        q = c.a(0)
        lines += [
            f"{b('dP')} = {g} @ {b('v')}.transpose(-2, -1)",
            # rowsum(dP ⊙ P) == rowsum(g ⊙ O): use the saved output instead of an extra reduction over S
            f"{b('dS')} = {b('P')} * ({b('dP')} - ({g} * {c.out}).sum(-1, keepdim=True))",
        ]
        dq = f"({b('dS')} @ {b('k')}) * {scale!r}"
        dk = f"({b('dS')}.transpose(-2, -1) @ {q}) * {scale!r}"
        dv = f"{b('P')}.transpose(-2, -1) @ {g}"
        if rep > 1:
            dk = f"({dk}).reshape({B}, {Hk}, {rep}, {S}, {D}).sum(2)"
            dv = f"({dv}).reshape({B}, {Hk}, {rep}, {S}, {D}).sum(2)"
        return VJP(lines, [(c.ref(0), dq), (c.ref(1), dk), (c.ref(2), dv)])


@register
class CrossEntropy(Rule):
    op = "cross_entropy"
    lean_theorem = "Gradsmith.Rules.crossEntropy_isVJP"

    def diff_args(self, c):
        return [c.ref(0)]

    def fwd(self, c):
        x, t = c.a(0), c.a(1)
        if len(c.shape(0)) != 2:
            raise IRError(f"{c.out}: cross_entropy expects [N, C] logits")
        ii = c.attrs["ignore_index"]
        return [
            f"{c.t('valid')} = {t} != {ii}",
            f"{c.t('tgt')} = {t}.masked_fill(~{c.t('valid')}, 0)",
            f"{c.t('nll')} = torch.logsumexp({x}, dim=-1) - {x}.gather(1, {c.t('tgt')}[:, None])[:, 0]",
            f"{c.out} = ({c.t('nll')} * {c.t('valid')}).sum() / {c.t('valid')}.sum()",
        ]

    def vjp(self, c, g, need):
        x, t = c.a(0), c.a(1)
        n_cls = c.shape(0)[1]
        ii = c.attrs["ignore_index"]
        v, tg = c.t("bvalid"), c.t("btgt")
        lines = [f"{v} = ({t} != {ii}).to({x}.dtype)", f"{tg} = {t}.masked_fill({t} == {ii}, 0)"]
        d = f"(torch.softmax({x}, dim=-1) - F.one_hot({tg}, {n_cls}).to({x}.dtype)) * ({g} * {v} / {v}.sum())[:, None]"
        return VJP(lines, [(c.ref(0), d)])
