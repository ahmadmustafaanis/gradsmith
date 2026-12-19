"""Tracing for ``gradsmith.check``: the user's step as an ATen graph, the reference's values,
and which of the user's intermediate tensors are which true forward values and gradients.

* ``trace_user`` exports ``forward_backward`` (functionalised ATen, ``torch.export``) with the
  parameters as graph inputs and ``(loss, grad_0, grad_1, …)`` as outputs.
* ``reference_values`` runs gradsmith's generated forward/backward and records every value it
  assigns: forward values under their IR name, cotangents under ``d_<name>`` (each version of
  an accumulated cotangent: ``d_x``, ``d_x#1``, …; the last one is the total).
* ``align`` matches the user's values to those, numerically, over several random parameter
  draws so that coincidences (zeros, ones, constants) are ruled out.

Alignment is a *proposal*: the Lean mode states each matched pair as an equation and proves it,
so a wrong match can only make a proof fail, never make a wrong backward pass.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field

import torch
from torch.fx import Interpreter


class _Step(torch.nn.Module):
    def __init__(self, fb, model, names):
        super().__init__()
        self.fb, self.model, self.names = fb, model, names

    def forward(self, *inputs):
        params = dict(self.model.named_parameters())
        # detached leaves: autograd has nothing to record, and no no_grad() region in the graph
        loss, grads = self.fb({k: v.detach() for k, v in params.items()}, *inputs)
        return (loss, *[grads[n] for n in self.names])


@dataclass
class UserTrace:
    gm: torch.fx.GraphModule
    names: list[str]  # parameter names, in output order
    param_nodes: dict[str, str]  # param name -> placeholder node name
    input_nodes: list[str]

    def run(self, params: dict[str, torch.Tensor], inputs: tuple) -> dict[str, torch.Tensor]:
        """Every node's value (tensors only)."""
        args = [params[n] for n in self._placeholder_params] + list(inputs)
        env: dict[str, torch.Tensor] = {}

        class Rec(Interpreter):
            def run_node(self, n):
                out = super().run_node(n)
                if isinstance(out, torch.Tensor):
                    env[n.name] = out
                return out

        with torch.no_grad():
            Rec(self.gm).run(*args)
        return env

    @property
    def _placeholder_params(self):
        inv = {v: k for k, v in self.param_nodes.items()}
        return [inv[n.name] for n in self.gm.graph.nodes if n.op == "placeholder" and n.name in inv]


def trace_user(fb, model64, inputs64) -> UserTrace:
    names = [n for n, _ in model64.named_parameters()]
    ep = torch.export.export(_Step(fb, model64, names), inputs64, strict=False).run_decompositions({})
    sig = ep.graph_signature
    param_nodes = {}
    for spec in sig.input_specs:
        if spec.target is not None and spec.target.startswith("model."):
            param_nodes[spec.target.removeprefix("model.")] = spec.arg.name
    inputs = [s.arg.name for s in sig.input_specs if s.kind.name == "USER_INPUT"]
    gm = ep.graph_module
    gm.meta["fb"] = fb
    return UserTrace(gm, names, param_nodes, inputs)


def reference_values(cm, inputs) -> dict[str, torch.Tensor]:
    """Every tensor the generated forward and backward assign, by name (versions: ``x#k``)."""
    rec: dict[str, torch.Tensor] = {}
    count: dict[str, int] = {}
    last: dict[str, int] = {}

    def snap(frame):
        for k, v in frame.f_locals.items():
            if isinstance(v, torch.Tensor) and k not in ("saved",) and id(v) != last.get(k):
                last[k] = id(v)
                i = count.get(k, 0)
                count[k] = i + 1
                rec[k if i == 0 else f"{k}#{i}"] = v

    def tracer(frame, event, arg):
        if frame.f_code.co_filename != "<gradsmith generated>" or frame.f_code.co_name not in ("forward", "backward"):
            return None

        def local(frame, event, arg):
            if event in ("line", "return"):
                snap(frame)
            return local

        return local

    old = sys.gettrace()
    sys.settrace(tracer)
    try:
        cm.value_and_grad(*inputs)
    finally:
        sys.settrace(old)
    return rec


@dataclass
class Alignment:
    """user node name -> reference names it equals (on every trial)."""

    matches: dict[str, list[str]] = field(default_factory=dict)
    forward: set[str] = field(default_factory=set)  # user nodes the loss depends on

    def describe(self, user_node: str) -> str:
        return ", ".join(self.matches.get(user_node, [])) or "?"


def _key(t: torch.Tensor):
    t = t.detach().to(torch.float64)
    return tuple(t.shape), round(t.sum().item(), 6), round(t.abs().sum().item(), 6)


def align(trace: UserTrace, cm, model64, inputs64, *, trials: int = 2, seed: int = 0, rtol: float = 1e-9) -> Alignment:
    gen = torch.Generator().manual_seed(seed)
    base = {n: p.detach().clone() for n, p in model64.named_parameters()}
    cand: dict[str, set[str]] | None = None
    try:
        for t in range(trials):
            params = {n: p + 0.1 * torch.randn(p.shape, generator=gen, dtype=p.dtype) for n, p in base.items()}
            with torch.no_grad():
                for n, p in model64.named_parameters():
                    p.copy_(params[n])
            ref = reference_values(cm, inputs64)
            user = trace.run(params, inputs64)
            buckets: dict = {}
            for k, v in ref.items():
                if v.is_floating_point() and v.numel() > 1:
                    buckets.setdefault(tuple(v.shape), []).append(k)
            now: dict[str, set[str]] = {}
            for u, v in user.items():
                if not v.is_floating_point() or v.numel() <= 1:
                    continue
                hits = {k for k in buckets.get(tuple(v.shape), []) if torch.allclose(v, ref[k], rtol=rtol, atol=1e-12 * max(1.0, ref[k].abs().max().item()))}
                if hits:
                    now[u] = hits
            cand = now if cand is None else {u: cand[u] & now[u] for u in cand.keys() & now.keys() if cand[u] & now[u]}
    finally:
        with torch.no_grad():
            for n, p in model64.named_parameters():
                p.copy_(base[n])
    al = Alignment({u: sorted(v) for u, v in (cand or {}).items()})
    # forward = ancestors of the loss output
    out = next(n for n in trace.gm.graph.nodes if n.op == "output")
    loss = out.args[0][0]
    stack, seen = [loss], set()
    while stack:
        n = stack.pop()
        if n.name in seen:
            continue
        seen.add(n.name)
        stack.extend(a for a in n.all_input_nodes)
    al.forward = seen
    return al


# ------------------------------------------------------------------ bug localisation


@dataclass
class Assign:
    file: str
    line: int
    var: str
    value: torch.Tensor


def user_assignments(fb, params, inputs) -> list[Assign]:
    """Every tensor the user's code binds to a local variable, with the line that bound it."""
    import os

    torch_dir = os.path.dirname(torch.__file__)
    here = os.path.dirname(__file__)
    out: list[Assign] = []
    seen: dict[tuple[int, str], tuple[int, int]] = {}
    prev_line: dict[int, int] = {}

    def snap(frame):
        fid = id(frame)
        line = prev_line.get(fid, frame.f_lineno)
        items = []
        for k, v in list(frame.f_locals.items()):
            if isinstance(v, dict):  # e.g. grads["head.weight"] = ...
                items += [(f"{k}[{kk!r}]", vv) for kk, vv in list(v.items())]
            else:
                items.append((k, v))
        for k, v in items:
            if isinstance(v, torch.Tensor) and v.is_floating_point():
                sig = (id(v), v._version)
                if seen.get((fid, k)) != sig:
                    seen[(fid, k)] = sig
                    out.append(Assign(frame.f_code.co_filename, line, k, v.detach().clone()))

    def tracer(frame, event, arg):
        f = frame.f_code.co_filename
        if f.startswith(torch_dir) or f.startswith(here) or f.startswith("<"):
            return None

        def local(frame, event, arg):
            if event in ("line", "return"):
                snap(frame)
                prev_line[id(frame)] = frame.f_lineno
            return local

        return local

    old = sys.gettrace()
    sys.settrace(tracer)
    try:
        with torch.no_grad():
            fb({k: v.detach().clone() for k, v in params.items()}, *inputs)
    finally:
        sys.settrace(old)
    return out


def locate(trace: UserTrace, al: Alignment, wrong: list[str], params, inputs) -> list[tuple[str, int, str]]:
    """Source lines (file, line, variable) that can contain the bug behind the wrong gradients.

    A node that feeds a correct value (a correct gradient, or a value equal to a true
    cotangent) is taken to be correct; the suspects are the backward ancestors of the first
    wrong gradient that feed nothing correct.
    """
    nodes = {n.name: n for n in trace.gm.graph.nodes}
    out_node = next(n for n in trace.gm.graph.nodes if n.op == "output")
    outs = [a for a in out_node.args[0]]
    grad_out = dict(zip(trace.names, outs[1:]))
    order = {n.name: i for i, n in enumerate(trace.gm.graph.nodes)}

    def ancestors(start) -> set[str]:
        stack, seen = [start], set()
        while stack:
            n = stack.pop()
            if n.name in seen or n.name in al.forward or n.op != "call_function":
                continue
            seen.add(n.name)
            stack.extend(n.all_input_nodes)
        return seen

    bad = sorted((grad_out[w] for w in wrong if isinstance(grad_out.get(w), torch.fx.Node)), key=lambda n: order[n.name])
    if not bad:
        return []
    good: set[str] = set()
    for name, n in grad_out.items():
        if name not in wrong and isinstance(n, torch.fx.Node):
            good |= ancestors(n)
    for m in al.matches:
        if m in nodes and m not in al.forward:
            good |= ancestors(nodes[m])
    suspects = ancestors(bad[0]) - good

    lines_of = LineMap(trace, params, inputs)

    lines: dict[tuple[str, int], str] = {}
    for s in sorted(suspects, key=lambda s: order[s]):
        for a in lines_of(s):
            lines.setdefault((a.file, a.line), a.var)
    return [(f, ln, v) for (f, ln), v in sorted(lines.items(), key=lambda kv: kv[0][1])]



class LineMap:
    """node name -> the user's assignments (file, line, variable) that bound its value.

    A node with no variable of its own (a sub-expression) gets those of its first user that has one.
    """

    def __init__(self, trace: UserTrace, params, inputs):
        self.nodes = {n.name: n for n in trace.gm.graph.nodes}
        self.order = {n.name: i for i, n in enumerate(trace.gm.graph.nodes)}
        self.values = trace.run(params, inputs)
        self.by_shape: dict = {}
        for a in user_assignments(trace.gm.meta["fb"], params, inputs):
            self.by_shape.setdefault(tuple(a.value.shape), []).append(a)

    def __call__(self, name: str, depth: int = 0) -> list[Assign]:
        v = self.values.get(name)
        if v is not None and v.is_floating_point():
            hits = [a for a in self.by_shape.get(tuple(v.shape), []) if torch.allclose(a.value, v, rtol=1e-12, atol=1e-300)]
            if hits:
                return hits
        if depth < 8:
            for u in sorted(self.nodes[name].users, key=lambda n: self.order[n.name]):
                if u.op == "call_function":
                    r = self(u.name, depth + 1)
                    if r:
                        return r
        return []
