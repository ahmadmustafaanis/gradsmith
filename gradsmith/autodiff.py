"""Reverse-mode differentiation of a gradsmith IR graph into straight-line backward code.

The algorithm, which ``lean/Gradsmith/Graph.lean`` mirrors:
  1. requires_grad: a value needs a gradient if it is a requested input, or a node with a
     differentiable argument that needs one.
  2. Walk the nodes in reverse. For each node whose output has a cotangent, ask its rule for the
     VJP and add each contribution to the argument's cotangent (fan-out => sum).
  3. A cotangent is freed right after the node that consumes it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .ir import Graph, IRError
from .rules import Ctx, get_rule
from .rules.base import assigned


@dataclass
class Backward:
    lines: list[str]
    grads: dict[str, str]  # input value name -> cotangent variable holding its gradient
    saved: list[str]  # forward values the backward reads
    wrt: list[str]
    outs: list[str]  # outputs that have a cotangent


def adj(name: str) -> str:
    return f"d_{name}"


_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
def requires_grad(g: Graph, wrt: list[str]) -> set[str]:
    rg = set(wrt)
    for n in g.nodes:
        rule, c = get_rule(n.op), Ctx(n, g)
        if getattr(rule, "passthrough", False):
            rule.check(c, rg)  # refuses if a gradient would have to cross an op without a rule
            continue
        if g.values[n.name].is_float and any(r.name in rg for r in rule.diff_args(c)):
            rg.add(n.name)
    return rg


def differentiate(g: Graph, wrt: list[str]) -> Backward:
    for w in wrt:
        if not g.values[w].is_float:
            raise IRError(f"cannot differentiate with respect to non-float input {w}")
    rg = requires_grad(g, wrt)
    outs = [o for o in g.outputs if o in rg]
    if not outs:
        raise IRError("no output depends on the requested inputs")

    lines: list[str] = []
    has_adj = set(outs)
    for n in reversed(g.nodes):
        if n.name not in has_adj:
            continue
        rule = get_rule(n.op)
        c = Ctx(n, g)
        need = {r.name for r in rule.diff_args(c) if r.name in rg}
        if not need:
            continue
        v = rule.vjp(c, adj(n.name), need)
        contribs = [(r, e) for r, e in v.contribs if r.name in need]
        lines.append(f"# {n.name} = {n.op}  ({n.origin})")
        lines.extend(v.pre)
        for r, expr in contribs:
            # like autograd's engine: a gradient always has its input's dtype (mixed-dtype ops,
            # e.g. bf16 * fp32 -> fp32, would otherwise leak the wider dtype upstream)
            in_dt, out_dt = g.values[r.name].dtype, g.values[n.name].dtype
            if n.op != "cast" and in_dt != out_dt:
                expr = f"({expr}).to({in_dt})"
            if r.name in has_adj:
                lines.append(f"{adj(r.name)} = {adj(r.name)} + {expr}")
            else:
                lines.append(f"{adj(r.name)} = {expr}")
                has_adj.add(r.name)
        temps = v.cleanup if v.cleanup is not None else assigned(v.pre)
        lines.append(f"del {', '.join([adj(n.name)] + temps)}")

    forward_names = set(g.values) | {t for n in g.nodes for t in get_rule(n.op).fwd_temps(Ctx(n, g))}
    used = {tok for line in lines if not line.startswith("#") for tok in _IDENT.findall(line)}
    order = g.inputs + [x for n in g.nodes for x in [n.name, *get_rule(n.op).fwd_temps(Ctx(n, g))]]
    saved = [name for name in dict.fromkeys(order) if name in used and name in forward_names]
    grads = {w: adj(w) for w in wrt if w in has_adj}
    return Backward(lines, grads, saved, wrt, outs)
