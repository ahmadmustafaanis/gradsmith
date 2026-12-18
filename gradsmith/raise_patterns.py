"""Recover architecture-level ops (RMSNorm, RoPE, SwiGLU) from the ATen-level graph.

Each matcher checks the exact structure *and* that every intermediate value has no other user,
so a rewrite can never change what the program computes. Anything that does not match stays as
primitive ops, which still have correct (just less fused) rules.
"""

from __future__ import annotations

from .ir import Graph, Node, Ref


class _Matcher:
    def __init__(self, g: Graph):
        self.g = g
        self.defs = g.node_map()
        self.users = g.users()

    def node(self, x, op: str) -> Node | None:
        if isinstance(x, Ref) and x.name in self.defs and self.defs[x.name].op == op:
            return self.defs[x.name]
        return None

    def sole_user(self, n: Node, user: Node) -> bool:
        us = self.users[n.name]
        return len(us) == 1 and us[0] is user and n.name not in self.g.outputs

    def rank(self, r: Ref) -> int:
        return len(self.g.values[r.name].shape)

    def shape(self, r: Ref):
        return self.g.values[r.name].shape


def _both_orders(args):
    a, b = args
    return [(a, b), (b, a)]


def _match_rmsnorm(m: _Matcher, top: Node):
    """mul(mul(x, rsqrt(add(mean(pow(x, 2), [-1], keepdim), eps))), w), any operand order.

    Also the upcasting form used by Hugging Face models, where x enters as cast(x0, f32) and the
    normalised value is cast back to x0's dtype before the weight: then the node is
    rmsnorm(x0, w) with attrs["compute"] = f32, and the reference code reproduces both casts.
    """
    if top.op != "mul":
        return None
    for y_ref, w in _both_orders(top.args):
        if not isinstance(w, Ref):
            continue
        back = m.node(y_ref, "cast")
        inner_ref = back.args[0] if back is not None and "dtype" in back.attrs else y_ref
        inner = m.node(inner_ref, "mul")
        if inner is None:
            continue
        if back is not None and inner_ref is not y_ref:
            if not (m.sole_user(back, top) and m.sole_user(inner, back)):
                continue
        elif not m.sole_user(inner, top):
            continue
        for x, r_ref in _both_orders(inner.args):
            rs = m.node(r_ref, "rsqrt")
            if rs is None or not isinstance(x, Ref) or not m.sole_user(rs, inner):
                continue
            add = m.node(rs.args[0], "add")
            if add is None or not m.sole_user(add, rs) or add.attrs.get("alpha", 1) != 1:
                continue
            mean_ref, eps = add.args
            if isinstance(mean_ref, Ref) is False or not isinstance(eps, float) or eps <= 0:
                continue
            mean = m.node(mean_ref, "mean")
            if mean is None or not m.sole_user(mean, add) or not mean.attrs["keepdim"]:
                continue
            if [d % m.rank(x) for d in mean.attrs["dims"]] != [m.rank(x) - 1]:
                continue
            pw = m.node(mean.args[0], "pow")
            if pw is None or not m.sole_user(pw, mean) or pw.args[0] != x or pw.attrs["exponent"] != 2:
                continue
            if m.shape(w) != (m.shape(x)[-1],):
                continue
            dead = [pw, mean, add, rs, inner]
            attrs = {"eps": eps}
            if inner_ref is not y_ref:  # cast back present: look for the matching upcast of x
                up = m.node(x, "cast")
                users = m.users[up.name] if up is not None else []
                if up is None or "dtype" not in up.attrs or up.name in m.g.outputs:
                    continue
                if sorted(id(u) for u in users) != sorted({id(pw), id(inner)}):
                    continue
                x0 = up.args[0]
                if not isinstance(x0, Ref) or m.g.values[x0.name].dtype != back.attrs["dtype"]:
                    continue
                attrs["compute"] = up.attrs["dtype"]
                dead += [up, back]
                x = x0
            return Node(top.name, "rmsnorm", [x, w], attrs, origin="raised: rmsnorm"), dead
    return None


def _match_rope(m: _Matcher, top: Node):
    """add(mul(x, cos), mul(cat([neg(x[..., h:]), x[..., :h]], -1), sin)), any operand order."""
    if top.op != "add" or top.attrs.get("alpha", 1) != 1:
        return None
    for l_ref, r_ref in _both_orders(top.args):
        lm, rm = m.node(l_ref, "mul"), m.node(r_ref, "mul")
        if lm is None or rm is None or not (m.sole_user(lm, top) and m.sole_user(rm, top)):
            continue
        for cat_ref, sin in _both_orders(rm.args):
            cat = m.node(cat_ref, "cat")
            if cat is None or not m.sole_user(cat, rm) or len(cat.args[0]) != 2:
                continue
            neg = m.node(cat.args[0][0], "neg")
            lo = m.node(cat.args[0][1], "slice")
            if neg is None or lo is None or not m.sole_user(neg, cat) or not m.sole_user(lo, cat):
                continue
            hi = m.node(neg.args[0], "slice")
            if hi is None or not m.sole_user(hi, neg) or hi.args[0] != lo.args[0]:
                continue
            x = lo.args[0]
            rank, D = m.rank(x), m.shape(x)[-1]
            h = D // 2
            if D % 2 or cat.attrs["dim"] % rank != rank - 1:
                continue
            ok_hi = hi.attrs["dim"] % rank == rank - 1 and hi.attrs["start"] == h and (hi.attrs["end"] or D) >= D
            ok_lo = lo.attrs["dim"] % rank == rank - 1 and (lo.attrs["start"] or 0) == 0 and lo.attrs["end"] == h
            if not (ok_hi and ok_lo and hi.attrs["step"] == 1 and lo.attrs["step"] == 1):
                continue
            for xx, cos in _both_orders(lm.args):
                if xx == x and isinstance(cos, Ref) and isinstance(sin, Ref):
                    if m.shape(cos)[-1] != D or m.shape(sin)[-1] != D:
                        continue
                    return Node(top.name, "rope", [x, cos, sin], {}, origin="raised: rope"), [lm, hi, neg, lo, cat, rm]
    return None


def _match_swiglu(m: _Matcher, top: Node):
    """mul(silu(a), b), any operand order, equal shapes."""
    if top.op != "mul":
        return None
    for s_ref, b in _both_orders(top.args):
        s = m.node(s_ref, "silu")
        if s is None or not isinstance(b, Ref) or not m.sole_user(s, top):
            continue
        a = s.args[0]
        if m.shape(a) != m.shape(b):
            continue
        return Node(top.name, "swiglu", [a, b], {}, origin="raised: swiglu"), [s]
    return None


MATCHERS = [_match_rmsnorm, _match_rope, _match_swiglu]


def simplify(g: Graph) -> int:
    """Forward through identity nodes and casts to the same dtype (common in HF code)."""
    alias: dict[str, Ref] = {}
    keep = []
    for n in g.nodes:
        n.args = [_subst(a, alias) for a in n.args]
        same_cast = n.op == "cast" and g.values[n.args[0].name].dtype == g.values[n.name].dtype
        if (n.op == "identity" or same_cast) and n.name not in g.outputs and isinstance(n.args[0], Ref):
            alias[n.name] = n.args[0]
            g.values.pop(n.name)
            continue
        keep.append(n)
    g.nodes = keep
    g.verify()
    return len(alias)


def _subst(a, alias):
    if isinstance(a, Ref):
        return alias.get(a.name, a)
    if isinstance(a, list):
        return [_subst(x, alias) for x in a]
    return a


def raise_patterns(g: Graph) -> dict[str, int]:
    """Rewrite in place. Returns how many of each fused op were recovered."""
    counts: dict[str, int] = {}
    simplify(g)
    changed = True
    while changed:
        changed = False
        m = _Matcher(g)
        for top in g.nodes:
            for matcher in MATCHERS:
                hit = matcher(m, top)
                if hit is None:
                    continue
                new, dead = hit
                dead_names = {d.name for d in dead}
                g.nodes = [new if n is top else n for n in g.nodes if n.name not in dead_names]
                for d in dead_names:
                    g.values.pop(d, None)
                counts[new.op] = counts.get(new.op, 0) + 1
                changed = True
                break
            if changed:
                break
    g.verify()
    return counts
