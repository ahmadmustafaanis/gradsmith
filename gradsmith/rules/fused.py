"""Architecture-level ops recovered by ``gradsmith.raise_patterns``.

Their VJPs are written in closed form rather than composed from primitive VJPs. That is where the
algebraic savings come from, and each one corresponds to a single Lean theorem.
"""

from __future__ import annotations

from ..ir import IRError
from .base import VJP, Rule, register, sum_to


def kernel(c) -> bool:
    """True when ``gradsmith.kernel_select`` assigned this node to a Triton kernel."""
    return c.attrs.get("kernel") == "triton"


@register
class RMSNorm(Rule):
    """y = x · r · w with r = (mean(x², -1) + eps)^(-1/2).

    g' = w ⊙ g;  dx = r·g' − (r³/n)·x·Σ(g' ⊙ x);  dw = Σ_rows g ⊙ x · r

    With attrs["compute"] (Hugging Face's upcasting RMSNorm) x·r is computed in that dtype and
    cast back to x's dtype before the weight, exactly as the source model does.
    With attrs["kernel"] the Triton kernel computes the same formula in fp32 and saves rstd.
    """

    op = "rmsnorm"
    lean_theorem = "Gradsmith.Rules.rmsnorm_isVJP"

    def _xf(self, c):
        cdt = c.attrs.get("compute")
        return f"{c.a(0)}.to({cdt})" if cdt is not None else c.a(0)

    def _r(self, c, name, xf):
        return f"{name} = torch.rsqrt({xf}.pow(2).mean(-1, keepdim=True) + {c.attrs['eps']!r})"

    def fwd_temps(self, c):
        return [c.t("rstd")] if kernel(c) else []

    def fwd(self, c):
        x, w = c.a(0), c.a(1)
        if kernel(c):
            return [f"{c.out}, {c.t('rstd')} = K.rmsnorm_fwd({x}, {w}, {c.attrs['eps']!r})"]
        if c.attrs.get("compute") is None:
            return [self._r(c, c.t("r"), x), f"{c.out} = {x} * {c.t('r')} * {w}", f"del {c.t('r')}"]
        xf = c.t("xf")
        return [
            f"{xf} = {self._xf(c)}",
            self._r(c, c.t("r"), xf),
            f"{c.out} = ({xf} * {c.t('r')}).to({x}.dtype) * {w}",
            f"del {xf}, {c.t('r')}",
        ]

    def vjp(self, c, g, need):
        x, w = c.a(0), c.a(1)
        if kernel(c):
            dx, dw = c.t("bdx"), c.t("bdw")
            return VJP([f"{dx}, {dw} = K.rmsnorm_bwd({g}, {x}, {w}, {c.t('rstd')})"], [(c.ref(0), dx), (c.ref(1), dw)])
        n = c.shape(0)[-1]
        r, gw = c.t("br"), c.t("bgw")
        if c.attrs.get("compute") is None:
            lines = [self._r(c, r, x), f"{gw} = {g} * {w}"]
            dx = f"{r} * {gw} - ({r} ** 3 / {float(n)!r}) * {x} * ({gw} * {x}).sum(-1, keepdim=True)"
            dw = sum_to(f"{g} * {x} * {r}", c.shape(0), c.shape(1))
            return VJP(lines, [(c.ref(0), dx), (c.ref(1), dw)])
        xf, cdt = c.t("bxf"), c.attrs["compute"]
        lines = [f"{xf} = {self._xf(c)}", self._r(c, r, xf), f"{gw} = ({g} * {w}).to({cdt})"]
        dx = f"({r} * {gw} - ({r} ** 3 / {float(n)!r}) * {xf} * ({gw} * {xf}).sum(-1, keepdim=True)).to({x}.dtype)"
        dw = sum_to(f"{g} * ({xf} * {r}).to({x}.dtype)", c.shape(0), c.shape(1))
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

    def _tables(self, c):
        """cos/sin as the kernel wants them: [S, D] or [Bc, S, D] (the head axis squeezed)."""
        sd = c.attrs["seq_dim"]
        S, D = c.shape(0)[sd], c.shape(0)[-1]
        cs = c.shape(1)
        lead = cs[0] if len(cs) == 4 else 1
        shape = (S, D) if lead == 1 else (lead, S, D)
        return [f"{c.a(i)}.reshape({shape!r})" if tuple(cs) != shape else c.a(i) for i in (1, 2)], sd

    def fwd(self, c):
        x, cos, sin = c.a(0), c.a(1), c.a(2)
        if kernel(c):
            (cos, sin), sd = self._tables(c)
            return [f"{c.out} = K.rope_fwd({x}, {cos}, {sin}, seq_dim={sd})"]
        h = c.shape(0)[-1] // 2
        return [f"{c.out} = {x} * {cos} + {_rotate_half(x, h)} * {sin}"]

    def vjp(self, c, g, need):
        if kernel(c):
            (cos, sin), sd = self._tables(c)
            return VJP([], [(c.ref(0), f"K.rope_bwd({g}, {cos}, {sin}, seq_dim={sd})")])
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
        if kernel(c):
            return [f"{c.out} = K.swiglu_fwd({a}, {b})"]
        return [f"{c.out} = {a} * torch.sigmoid({a}) * {b}"]

    def vjp(self, c, g, need):
        a, b = c.a(0), c.a(1)
        if kernel(c):
            da, db = c.t("bda"), c.t("bdb")
            return VJP([f"{da}, {db} = K.swiglu_bwd({g}, {a}, {b})"], [(c.ref(0), da), (c.ref(1), db)])
        s = c.t("bs")
        return VJP(
            [f"{s} = torch.sigmoid({a})"],
            [(c.ref(0), f"{g} * {b} * {s} * (1.0 + {a} * (1.0 - {s}))"), (c.ref(1), f"{g} * {a} * {s}")],
        )


@register
class LinearCrossEntropy(Rule):
    """loss = cross_entropy(h Wᵀ, t), mean over targets != ignore_index; h [..., D], W [V, D].

    Created by ``gradsmith.kernel_select.fuse_linear_ce`` from linear → (cast) → reshape →
    cross_entropy. attrs["logits_dtype"] is the dtype the original graph ran the loss in.
    dlogits = valid·(softmax − onehot)/n;  dh = dlogits W;  dW = dlogitsᵀ h.
    With attrs["kernel"] the Triton kernel never materialises [N, V] logits and produces dh, dW
    during the forward pass (for upstream gradient 1); backward only scales them.
    """

    op = "linear_ce"
    lean_theorem = "Gradsmith.Rules.linearCrossEntropy_isVJP"

    def diff_args(self, c):
        return [c.ref(0), c.ref(1)]

    def fwd_temps(self, c):
        return [c.t("dh"), c.t("dw")] if kernel(c) else []

    def _logits(self, c, name, hh):
        return f"{name} = ({hh} @ {c.a(1)}.T).to({c.attrs['logits_dtype']})"

    def fwd(self, c):
        h, w, t = c.a(0), c.a(1), c.a(2)
        D, ii = c.shape(1)[1], c.attrs["ignore_index"]
        if kernel(c):
            loss = c.t("loss")
            return [
                f"{loss}, {c.t('dh')}, {c.t('dw')} = K.linear_ce_fwd({h}.reshape(-1, {D}), {w}, {t}.reshape(-1), ignore_index={ii!r})",
                f"{c.out} = {loss}.to({c.graph.values[c.out].dtype})",
                f"del {loss}",
            ]
        lg, valid, tgt, nll = c.t("logits"), c.t("valid"), c.t("tgt"), c.t("nll")
        return [
            self._logits(c, lg, f"{h}.reshape(-1, {D})"),
            f"{valid} = {t}.reshape(-1) != {ii!r}",
            f"{tgt} = {t}.reshape(-1).masked_fill(~{valid}, 0)",
            f"{nll} = torch.logsumexp({lg}, dim=-1) - {lg}.gather(1, {tgt}[:, None])[:, 0]",
            f"{c.out} = ({nll} * {valid}).sum() / {valid}.sum()",
            f"del {lg}, {valid}, {tgt}, {nll}",
        ]

    def vjp(self, c, g, need):
        h, w, t = c.a(0), c.a(1), c.a(2)
        if kernel(c):
            dh, dw = c.t("bdh"), c.t("bdw")
            return VJP(
                [f"{dh}, {dw} = K.linear_ce_bwd({g}, {c.t('dh')}, {c.t('dw')})"],
                [(c.ref(0), f"{dh}.reshape({c.shape(0)!r})"), (c.ref(1), dw)],
                cleanup=[dh, dw, c.t("dh"), c.t("dw")],
            )
        V, D, ii, ldt = c.shape(1)[0], c.shape(1)[1], c.attrs["ignore_index"], c.attrs["logits_dtype"]
        hh, lg, v, tg, dl = (c.t(x) for x in ("bhh", "blogits", "bvalid", "btgt", "bdl"))
        lines = [
            f"{hh} = {h}.reshape(-1, {D})",
            self._logits(c, lg, hh),
            f"{v} = ({t}.reshape(-1) != {ii!r}).to({ldt})",
            f"{tg} = {t}.reshape(-1).masked_fill({t}.reshape(-1) == {ii!r}, 0)",
            f"{dl} = ((torch.softmax({lg}, dim=-1) - F.one_hot({tg}, {V}).to({ldt})) * ({g} * {v} / {v}.sum())[:, None]).to({h}.dtype)",
        ]
        return VJP(lines, [(c.ref(0), f"({dl} @ {w}).reshape({c.shape(0)!r})"), (c.ref(1), f"{dl}.T @ {hh}")])
