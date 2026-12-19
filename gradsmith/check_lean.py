"""``gradsmith.check(..., lean=True)``: prove a hand-written backward pass correct in Lean.

The user's ``forward_backward`` is traced (``check_trace``) and cut into one *segment* per node
of gradsmith's IR for the model (RMSNorm, linear, SwiGLU, residual add, embedding,
cross-entropy, …):

* the segment's forward is the user's traced forward code for that node, read from the node's
  input cells;
* its backward is the user's code for that node: each total gradient the user computes is split
  at its top-level additions, and each summand belongs to the downstream node whose gradient it
  reads. Stashed forward values are re-expressed from the segment's inputs.

A Lean file states, per segment, that the user's forward equals the rule's forward and the
user's backward equals the rule's (proven) VJP, and closes both with ``vjp_eq``. If it compiles,
``Gradsmith.Check.hasGradientAt`` gives: the reverse pass assembled from the user's segment
backwards is the true gradient of the user's loss, at every input, over the reals.

What is proven and what is not:

* proven (Lean): each segment's forward and backward math, and that reverse mode over the
  segments is the gradient;
* by construction, and checked numerically: that the user's code wires the segments together
  that way (each total gradient is literally the sum of its summands, and every cut point equals
  the true gradient numerically);
* not covered: floating point (the numeric check covers it).
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from fractions import Fraction
from math import prod
from pathlib import Path

import torch

from .check_trace import LineMap, align, reference_values, trace_user

LEAN_DIR = Path(__file__).resolve().parents[1] / "lean"


class Unsupported(Exception):
    pass


@dataclass
class SegInfo:
    index: int
    op: str
    node: str  # IR node name
    forward_line: int = 0  # line of its `(by vjp_eq)` in the Lean file
    backward_line: int = 0
    user_lines: list[tuple[str, int]] = field(default_factory=list)
    forward_ok: bool | None = None
    backward_ok: bool | None = None


@dataclass
class LeanReport:
    status: str  # "proven" | "not proven" | "unsupported" | "lean unavailable"
    file: Path | None = None
    segments: list[SegInfo] = field(default_factory=list)
    message: str = ""

    @property
    def proven(self) -> bool:
        return self.status == "proven"

    def __str__(self) -> str:
        head = {
            "proven": f"  lean: PROVEN — {len(self.segments)} segments, the backward pass is the true gradient over ℝ",
            "not proven": "  lean: NOT PROVEN",
            "unsupported": "  lean: not attempted",
            "lean unavailable": "  lean: not run",
        }[self.status]
        lines = [head]
        if self.message:
            lines.append(f"    {self.message}")
        for s in self.segments:
            bad = [w for w, ok in (("forward", s.forward_ok), ("backward", s.backward_ok)) if ok is False]
            if bad:
                import linecache

                lines.append(f"    segment {s.index} ({s.op} {s.node}): {' and '.join(bad)} not proven; your code for it:")
                lines += [f"      {os.path.basename(f)}:{ln}  {linecache.getline(f, ln).strip()}" for f, ln in s.user_lines[:6]]
        if self.file:
            lines.append(f"    Lean file: {self.file}")
        if self.proven:
            lines.append("    (proven: each segment's math and reverse mode over the segments; checked numerically:"
                         " how your code wires the segments together; floating point is not covered)")
        return "\n".join(lines)


# ---------------------------------------------------------------------------------- printing


def num(x) -> str:
    q = Fraction(str(x)) if isinstance(x, float) else Fraction(x)
    if q.denominator == 1:
        return str(q.numerator) if q >= 0 else f"({q.numerator})"
    return f"({q.numerator} / {q.denominator})"


def dim(n: int) -> str:
    return f"I{n}"


def ty(c: tuple[str, ...]) -> str:
    return " × ".join(c)


_ELEMENTWISE = {"aten.add.Tensor", "aten.sub.Tensor", "aten.mul.Tensor", "aten.div.Tensor", "aten.rsub.Scalar",
                "aten.pow.Tensor_Scalar", "aten.rsqrt.default", "aten.sigmoid.default", "aten.silu.default",
                "aten.exp.default", "aten.log.default", "aten.tanh.default", "aten.neg.default", "aten.relu.default",
                "aten.detach.default", "aten.clone.default", "aten.alias.default"}
_UNARY = {"aten.rsqrt.default": "rsqrt", "aten.sigmoid.default": "sigmoid", "aten.silu.default": "silu",
          "aten.exp.default": "exp", "aten.log.default": "log", "aten.tanh.default": "tanh",
          "aten.neg.default": "neg", "aten.relu.default": "relu"}
_IDENT = {"aten.detach.default", "aten.clone.default", "aten.alias.default", "aten.view.default",
          "aten.reshape.default", "aten._unsafe_view.default", "aten.squeeze.dim", "aten.unsqueeze.default",
          "aten.flatten.using_ints"}


class Printer:
    """Translates nodes of the user's ATen graph into Lean terms over canonical shapes.

    Canonical shape: leading dimensions are flattened into one row index (row-major flattening
    keeps the row index, so reshapes that only regroup leading dims are the identity), keepdim
    dimensions are ``Unit``, scalars are ``Unit``.
    """

    def __init__(self, gm, values):
        self.nodes = {n.name: n for n in gm.graph.nodes}
        self.values = values  # concrete values (integer data is printed from these)
        self.dims: set[int] = set()
        self.data: dict[tuple, str] = {}
        self._row: dict[str, bool] = {}

    # -- shapes
    def rowvec(self, n) -> bool:
        if n.name in self._row:
            return self._row[n.name]
        t = str(n.target)
        shp = n.meta["val"].shape
        r = False
        if n.op == "call_function" and len(shp) == 1:
            a = n.args[0] if n.args else None
            if t in ("aten.logsumexp.default", "aten.mean.dim", "aten.sum.dim_IntList", "aten.amax.default"):
                r = isinstance(a, torch.fx.Node) and len(a.meta["val"].shape) >= 2 and list(n.args[1]) in ([-1], [len(a.meta["val"].shape) - 1])
            elif t == "aten.squeeze.dim":
                r = True
            elif t == "aten.index.Tensor":
                r = len(n.args[1]) == 2
            elif t in _ELEMENTWISE or t in _IDENT:
                r = any(self.rowvec(a) for a in n.all_input_nodes)
        self._row[n.name] = r
        return r

    def canon(self, n) -> tuple[str, ...]:
        shp = tuple(n.meta["val"].shape)
        for s in shp:
            self.dims.add(s)
        if len(shp) == 0:
            return ("Unit",)
        if len(shp) == 1:
            return (dim(shp[0]), "Unit") if self.rowvec(n) else (dim(shp[0]),)
        rows = prod(shp[:-1])
        self.dims.add(rows)
        return (dim(rows), "Unit") if shp[-1] == 1 else (dim(rows), dim(shp[-1]))

    def bcast(self, e: str, src: tuple, dst: tuple) -> str:
        if src == dst:
            return e
        if src == ("Unit",):
            return f"(aten.expand_all {e})"
        if len(src) == 2 and len(dst) == 2 and src[0] == dst[0] and src[1] == "Unit":
            return f"(aten.expand_last {e})"
        if len(src) == 1 and len(dst) == 2 and src[0] == dst[1]:
            return f"(aten.expand_first {e})"
        raise Unsupported(f"broadcast {ty(src)} -> {ty(dst)}")

    # -- integer data
    def ints(self, n) -> list[int]:
        v = self.values.get(n.name)
        if v is None or v.is_floating_point():
            raise Unsupported(f"{n.name}: expected integer data")
        return [int(x) for x in v.reshape(-1).tolist()]

    def data_def(self, vals: list[int], codomain: int) -> str:
        key = (tuple(vals), codomain)
        if key not in self.data:
            self.data[key] = f"d{len(self.data)}"
            self.dims.update({len(vals), codomain})
        return self.data[key]

    def data_defs(self) -> list[str]:
        out = []
        for (vals, c), name in self.data.items():
            n = len(vals)
            out.append(f"def {name} : {dim(n)} → {dim(c)} := (![{', '.join(map(str, vals))}] : Fin {n} → Fin {c})")
        return out

    # -- one op
    def op(self, n, a: list) -> str:
        """``a``: Lean terms for the node's tensor args (``None`` for non-tensor args)."""
        t = str(n.target)
        out = self.canon(n)
        args = n.args

        def tc(i):  # canonical shape of tensor arg i
            return self.canon(args[i])

        if t in _IDENT:
            if isinstance(args[0], torch.fx.Node) and tc(0) == out:
                return a[0]
            raise Unsupported(f"{t} changing the row/column layout")
        if t in _UNARY:
            return f"(aten.{_UNARY[t]} {a[0]})"
        if t in ("aten.add.Tensor", "aten.sub.Tensor", "aten.mul.Tensor", "aten.div.Tensor"):
            op = t.split(".")[1]
            x, y = args[0], args[1]
            alpha = n.kwargs.get("alpha", 1)
            if isinstance(x, torch.fx.Node) and isinstance(y, torch.fx.Node):
                ex, ey = self.bcast(a[0], tc(0), out), self.bcast(a[1], tc(1), out)
                if alpha != 1:
                    ey = f"(aten.scale {num(alpha)} {ey})"
                return f"(aten.{op} {ex} {ey})"
            if isinstance(x, torch.fx.Node):
                c = y
                if op == "add":
                    return f"(aten.addc {a[0]} {num(c * alpha)})"
                if op == "sub":
                    return f"(aten.addc {a[0]} {num(-c * alpha)})"
                if op == "mul":
                    return f"(aten.scale {num(c)} {a[0]})"
                return f"(aten.divc {a[0]} {num(c)})"
            raise Unsupported(f"{t} with a scalar first argument")
        if t == "aten.rsub.Scalar":
            return f"(aten.rsubc {num(args[1])} {a[0]})"
        if t == "aten.pow.Tensor_Scalar":
            if float(args[1]).is_integer() and args[1] >= 0:
                return f"(aten.pow {a[0]} {int(args[1])})"
            raise Unsupported("pow with a non-natural exponent")
        if t == "aten.mean.dim" and list(args[1]) in ([-1], [len(args[0].meta["val"].shape) - 1]):
            return f"(aten.mean_last {a[0]})"
        if t == "aten.sum.dim_IntList":
            nd = len(args[0].meta["val"].shape)
            if list(args[1]) in ([-1], [nd - 1]):
                return f"(aten.sum_last {a[0]})"
            if list(args[1]) == list(range(nd - 1)) or (nd == 2 and list(args[1]) == [0]):
                return f"(aten.sum_first {a[0]})"
            raise Unsupported(f"sum over dims {args[1]}")
        if t == "aten.mean.default":
            return f"(aten.mean_all {a[0]})"
        if t == "aten.sum.default":
            return f"(aten.sum_all {a[0]})"
        if t == "aten.softmax.int" or t == "aten._softmax.default":
            if args[1] in (-1, len(args[0].meta["val"].shape) - 1):
                return f"(aten.softmax {a[0]})"
        if t == "aten.logsumexp.default" and list(args[1]) in ([-1], [len(args[0].meta["val"].shape) - 1]):
            return f"(aten.log (aten.sum_last (aten.exp {a[0]})))"
        if t in ("aten.permute.default", "aten.t.default", "aten.transpose.int", "aten.numpy_T.default"):
            if len(args[0].meta["val"].shape) == 2:
                return f"(aten.t {a[0]})"
        if t in ("aten.matmul.default", "aten.mm.default"):
            if len(args[1].meta["val"].shape) == 2:
                return f"(aten.mm {a[0]} {a[1]})"
        if t == "aten.gather.default" and args[1] in (1, -1):
            rows, cols = tc(0)
            d = self.data_def(self.ints(args[2]), int(cols[1:]))
            return f"(aten.view (fun p : {rows} × Unit => (p.1, {d} p.1)) {a[0]})"
        if t == "aten.index.Tensor":
            idx = args[1]
            src = args[0]
            if len(idx) == 1 and len(src.meta["val"].shape) == 2:  # embedding lookup E[tokens]
                d = self.data_def(self.ints(idx[0]), src.meta["val"].shape[0])
                return f"(aten.index_select {d} {a[0]})"
            if len(idx) == 2 and self._is_arange(idx[0]):
                rows, cols = tc(0)
                d = self.data_def(self.ints(idx[1]), int(cols[1:]))
                return f"(aten.view (fun p : {rows} × Unit => (p.1, {d} p.1)) {a[0]})"
        if t in ("aten.index_put.default", "aten.index_put_.default"):
            base, idx, vals = args[0], args[1], args[2]
            if len(idx) == 2 and self._is_arange(idx[0]) and str(vals.target) in ("aten.sub.Tensor", "aten.add.Tensor"):
                inner, c = vals.args
                if (str(inner.target) == "aten.index.Tensor" and inner.args[0] is base and not isinstance(c, torch.fx.Node)):
                    c = -c if str(vals.target) == "aten.sub.Tensor" else c
                    rows, cols = tc(0)
                    d = self.data_def(self.ints(idx[1]), int(cols[1:]))
                    oh = f"(aten.one_hot {d})"
                    return f"(aten.sub {a[0]} {oh})" if c == -1 else f"(aten.add {a[0]} (aten.scale {num(c)} {oh}))"
        if t == "aten.zeros_like.default":
            return "(aten.full 0)"
        if t == "aten.full_like.default":
            return f"(aten.full {num(args[1])})"
        if t in ("aten.gt.Scalar", "aten.lt.Scalar") and isinstance(args[0], torch.fx.Node):
            return f"(aten.{t.split('.')[1]} {a[0]} {num(args[1])})"
        if t == "aten.where.self" and all(isinstance(x, torch.fx.Node) for x in args):
            if tc(1) == out and tc(2) == out and tc(0) == out:
                return f"(aten.where_ {a[0]} {a[1]} {a[2]})"
        if t in ("aten.index_add.default", "aten.index_add_.default"):
            base, d0, idx, src = args[0], args[1], args[2], args[3]
            if d0 == 0 and str(base.target) in ("aten.zeros_like.default", "aten.zeros.default", "aten.new_zeros.default"):
                d = self.data_def(self.ints(idx), base.meta["val"].shape[0])
                return f"(aten.index_add {d} {a[3]})"
        raise Unsupported(f"op {t}{list(args)[1:] if len(args) > 1 else ''}")

    def _is_arange(self, n) -> bool:
        v = self.values.get(n.name)
        return v is not None and torch.equal(v.reshape(-1).cpu(), torch.arange(v.numel()))

    def tensor_args(self, n) -> list:
        """Positions of the args whose Lean term is needed (data and pattern parts are excluded)."""
        t = str(n.target)
        if t == "aten.gather.default" or t == "aten.index.Tensor":
            return [n.args[0]]
        if t in ("aten.index_put.default", "aten.index_put_.default"):
            return [n.args[0]]
        if t in ("aten.index_add.default", "aten.index_add_.default"):
            return [None, None, None, n.args[3]]
        if t in ("aten.zeros_like.default", "aten.full_like.default"):
            return []
        return [x if isinstance(x, torch.fx.Node) else None for x in n.args]


class Expr:
    """Builds one Lean term from a set of root nodes, stopping at ``cuts`` (node -> term)."""

    def __init__(self, pr: Printer, order: dict[str, int]):
        self.pr, self.order = pr, order

    def build(self, roots: list, cuts: dict[str, str]) -> tuple[list[str], list[str], set[str]]:
        """-> (let lines, root terms, visited node names)."""
        uses: dict[str, int] = {}
        seen: set[str] = set()

        def visit(n):
            uses[n.name] = uses.get(n.name, 0) + 1
            if n.name in seen or n.name in cuts:
                return
            seen.add(n.name)
            if n.op != "call_function":
                raise Unsupported(f"{n.name} ({n.op}) is used but is not an input of this segment")
            for x in self.pr.tensor_args(n):
                if isinstance(x, torch.fx.Node):
                    visit(x)

        for r in roots:
            visit(r)
        names: dict[str, str] = dict(cuts)
        lets: list[str] = []
        for name in sorted(seen, key=lambda k: self.order[k]):
            n = self.pr.nodes[name]
            a = [names[x.name] if isinstance(x, torch.fx.Node) else None for x in self.pr.tensor_args(n)]
            term = self.pr.op(n, a)
            if uses.get(name, 0) > 1 and not re.fullmatch(r"[\w.]+", term):
                v = f"v{len(lets)}"
                lets.append(f"let {v} := {term}")
                names[name] = v
            else:
                names[name] = term
        return lets, [names[r.name] for r in roots], seen


# --------------------------------------------------------------------------- IR -> segments

_RULES = {
    "linear": "Rules.linear_isVJP",
    "swiglu": "Rules.swigluP_isVJP",
    "add": "Rules.addP_isVJP",
}
_IMPORTS = ["Gradsmith.Check.Program", "Gradsmith.Check.Tactic", "Gradsmith.Rules.RMSNorm", "Gradsmith.Rules.Linear",
            "Gradsmith.Rules.Elementwise", "Gradsmith.Rules.Embedding", "Gradsmith.Rules.CrossEntropy"]


def _ident(name: str) -> str:
    return "c_" + re.sub(r"\W", "_", name)


def build_lean(fb, model64, inputs64) -> tuple[str, list[SegInfo]]:
    from .api import compile as gs_compile

    cm = gs_compile(model64, inputs64)
    g = cm.graph
    tr = trace_user(fb, model64, inputs64)
    al = align(tr, cm, model64, inputs64)
    params = {n: p.detach().clone() for n, p in model64.named_parameters()}
    values = tr.run(params, inputs64)
    ref = reference_values(cm, inputs64)
    pr = Printer(tr.gm, values)
    order = {n.name: i for i, n in enumerate(tr.gm.graph.nodes)}
    nodes = pr.nodes
    ex = Expr(pr, order)
    lines_of = LineMap(tr, params, inputs64)

    # --- IR: canonical values (reshapes that only regroup rows are aliases), integer data
    alias: dict[str, str] = {}
    data_vals: set[str] = {v.name for v in g.values.values() if not v.dtype.is_floating_point}
    for n in g.nodes:
        if n.op == "reshape" and n.name not in data_vals:
            src = g.values[n.args[0].name]
            if src.shape and n.attrs.get("shape") and src.shape[-1] == g.values[n.name].shape[-1]:
                alias[n.name] = alias.get(n.args[0].name, n.args[0].name)
                continue
        if n.op in ("reshape",) and n.name in data_vals:
            continue
    canon = lambda x: alias.get(x, x)  # noqa: E731
    names_of: dict[str, set[str]] = {}
    for v in g.values:
        names_of.setdefault(canon(v), set()).add(v)

    # user forward node for each IR value; user placeholder for each parameter
    fwd_user: dict[str, list[str]] = {}
    for u, refs in al.matches.items():
        if u in al.forward:
            for r in refs:
                if "#" not in r and not r.startswith("d_") and r in g.values:
                    fwd_user.setdefault(canon(r), []).append(u)
    for pname, ph in tr.param_nodes.items():
        irn = next((v.name for v in g.params() if v.target == pname), None)
        if irn:
            fwd_user.setdefault(irn, []).insert(0, ph)
    loss_ir = canon(g.outputs[0])
    out_node = next(n for n in tr.gm.graph.nodes if n.op == "output")
    loss_user = out_node.args[0][0]
    grad_user = dict(zip(tr.names, out_node.args[0][1:]))

    # final cotangent (ref name) of each canonical IR value, and the user nodes equal to it
    def final_cot(v: str) -> set[str]:
        out = set()
        for name in names_of.get(v, {v}):
            vs = [k for k in ref if k == f"d_{name}" or k.startswith(f"d_{name}#")]
            if vs:
                out.add(max(vs, key=lambda k: int(k.split("#")[1]) if "#" in k else 0))
        return out

    cut_users: dict[str, set[str]] = {}  # canonical IR value -> user backward nodes equal to its total gradient
    for v in names_of:
        fc = final_cot(v)
        cut_users[v] = {u for u, refs in al.matches.items() if u not in al.forward and fc & set(refs)}
    for pname, gnode in grad_user.items():
        irn = next((p.name for p in g.params() if p.target == pname), None)
        if irn and isinstance(gnode, torch.fx.Node):
            cut_users.setdefault(irn, set()).add(gnode.name)
    cut_of: dict[str, set[str]] = {}
    for v, us in cut_users.items():
        for u in us:
            cut_of.setdefault(u, set()).add(v)

    fwd_user.setdefault(loss_ir, []).insert(0, loss_user.name)
    ir_nodes = [n for n in g.nodes if n.name not in alias and n.name not in data_vals]
    consumers: dict[str, list] = {}
    for n in ir_nodes:
        for r in n.refs():
            if canon(r.name) not in data_vals:
                consumers.setdefault(canon(r.name), []).append(n)

    # --- split each total gradient into per-consumer summands
    def deps(u: str, stop: set[str]) -> set[str]:
        """IR values whose total gradient this backward node reads."""
        out, stack, seen = set(), [nodes[u]], set()
        while stack:
            n = stack.pop()
            if n.name in seen or n.name in al.forward or n.op != "call_function":
                continue
            seen.add(n.name)
            if n.name in cut_of and n.name not in stop:
                out |= cut_of[n.name]
                continue
            stack.extend(x for x in pr.tensor_args(n) if isinstance(x, torch.fx.Node))
        return out

    contrib: dict[tuple[str, str], list[str]] = {}  # (IR node, input value) -> user summand nodes
    for v, cons in consumers.items():
        if v in data_vals:
            continue
        totals = sorted(cut_users.get(v, ()), key=lambda k: order[k])
        if not totals:
            raise Unsupported(f"no value in your code equals the gradient of {v}")
        total = totals[-1]
        out_cuts = {canon(c.name): c for c in cons}
        summands, stack = [], [total]
        while stack:
            s = stack.pop()
            n = nodes[s]
            if set(cut_of.get(s, ())) & set(out_cuts):
                summands.append(s)
            elif str(n.target) == "aten.add.Tensor" and n.kwargs.get("alpha", 1) == 1 and all(isinstance(x, torch.fx.Node) for x in n.args[:2]):
                stack.extend(x.name for x in n.args[:2])
            elif str(n.target) in ("aten.detach.default", "aten.clone.default"):
                stack.append(n.args[0].name)
            else:
                summands.append(s)
        for s in summands:
            hit = set(cut_of.get(s, ())) & set(out_cuts)
            own = cut_users.get(v, set()) | {s}
            d = hit or (deps(s, stop=own) & set(out_cuts))
            if not d and not deps(s, stop=own):
                d = {loss_ir} & set(out_cuts)  # reads no gradient: the loss seed
            if len(d) != 1:
                raise Unsupported(f"a term of the gradient of {v} reads the gradients of {sorted(d) or 'nothing'}")
            contrib.setdefault((out_cuts[d.pop()].name, v), []).append(s)

    # --- emit segments
    segs: list[SegInfo] = []
    body: list[str] = []
    cells: dict[str, str] = {}

    def cell(v):
        node = nodes[fwd_user[v][0]] if v in fwd_user else None
        if node is None:
            raise Unsupported(f"no value in your forward equals {v}")
        cells[v] = ty(pr.canon(node))
        return "." + _ident(v)

    for i, n in enumerate(ir_nodes):
        ins = [canon(r.name) for r in n.refs() if canon(r.name) not in data_vals]
        out_v = canon(n.name)
        if n.op not in ("rmsnorm", "linear", "swiglu", "add", "embedding", "cross_entropy"):
            raise Unsupported(f"no Lean rule for IR op {n.op} yet")
        if n.op == "linear" and n.attrs.get("bias"):
            raise Unsupported("linear with bias")
        if n.op == "add" and n.attrs.get("alpha", 1) != 1:
            raise Unsupported("add with alpha")
        acc = ["z"] if len(ins) == 1 else ["(fst z)", "(snd z)"]
        rd = cell(ins[0]) if len(ins) == 1 else f"(Sum.elim {cell(ins[0])} {cell(ins[1])})"
        wr = cell(out_v)
        fcuts = {}
        for v, a in zip(ins, acc):
            for u in fwd_user.get(v, []):
                fcuts[u] = a
        f_root = loss_user if out_v == loss_ir else nodes[fwd_user[out_v][0]]
        flets, fterm, _ = ex.build([f_root], fcuts)
        bcuts = dict(fcuts)
        for u in cut_users.get(out_v, ()):
            bcuts[u] = "g"
        broots, groups = [], []
        for v in ins:
            ss = contrib.get((n.name, v))
            if not ss:
                raise Unsupported(f"your backward has no gradient for input {v} of {n.op} {n.name}")
            groups.append(len(ss))
            broots += [nodes[s] for s in ss]
        blets, bterms, visited = ex.build(broots, bcuts)
        parts, k = [], 0
        for v, cnt in zip(ins, groups):
            terms = bterms[k:k + cnt]
            k += cnt
            t = terms[0]
            for extra in terms[1:]:
                t = f"(aten.add {t} {extra})"
            if out_v == loss_ir:  # the loss seed: the user's code is the VJP at g = 1
                t = f"(aten.mul {t} (aten.expand_all g))"
            parts.append(t)
        bterm = parts[0] if len(parts) == 1 else f"(pair {parts[0]} {parts[1]})"
        if n.op == "rmsnorm":
            rule = f"(Rules.rmsnorm_isVJP (eps := {num(n.attrs['eps'])}) (by norm_num))"
        elif n.op == "embedding":
            tok = next(r for r in n.refs() if canon(r.name) in data_vals)
            rule = f"(Rules.embedding_isVJP {pr.data_def([int(x) for x in inputs64[_input_index(g, tok.name)].reshape(-1).tolist()], g.values[ins[0]].shape[0])})"
        elif n.op == "cross_entropy":
            if n.attrs.get("ignore_index", -100) in [int(x) for x in _ce_targets(g, n, inputs64)]:
                raise Unsupported("cross-entropy with ignored targets")
            classes = g.values[ins[0]].shape[-1] if ins[0] in g.values else None
            rule = f"(Rules.crossEntropy_isVJP {pr.data_def(_ce_targets(g, n, inputs64), classes)})"
        else:
            rule = _RULES[n.op]
        user = sorted({(a.file, a.line) for s in visited if s not in al.forward for a in lines_of(s)}, key=lambda x: x[1])
        info = SegInfo(i, n.op, n.name, user_lines=user)
        segs.append(info)
        fl = "\n      ".join(flets + [fterm[0]])
        bl = "\n      ".join(blets + [bterm])
        body.append((info, f"-- segment {i}: {n.op} {n.name}\ndef seg{i} : Seg Cell :=\n  Seg.ofRule {rd} {wr}\n"
                           f"    (fun z =>\n      {fl})\n    (fun z g =>\n      {bl})\n    {rule}\n"))

    leaves = [p.name for p in g.params() if p.name in cells]
    # --- assemble
    out = ["-- Generated by gradsmith.check(lean=True). Do not edit.", *[f"import {m}" for m in _IMPORTS], "",
           "set_option maxHeartbeats 4000000", "", "noncomputable section", "",
           "namespace Gradsmith.Check.Generated.UserBackward", "", "open Ten", ""]
    pr.dims.discard(1)
    out += [f"gradsmith_dim {dim(d)} {d}" for d in sorted(pr.dims)] + [""]
    out += ["inductive Cell where", *[f"  | {_ident(v)} (p : {t})" for v, t in cells.items()],
            "  deriving DecidableEq, Fintype", ""]
    out += ["inductive In where", *[f"  | {_ident(v)} (p : {cells[v]})" for v in leaves], "  deriving DecidableEq, Fintype", ""]
    out += ["def inp : In → Cell", *[f"  | .{_ident(v)} p => .{_ident(v)} p" for v in leaves], ""]
    out += [f"def out : Unit → Cell := fun _ => .{_ident(loss_ir)} ()", ""]
    out += pr.data_defs() + [""]
    for info, text in body:
        out += (text + "    (by vjp_eq)\n    (by vjp_eq)\n").splitlines() + [""]
    out += [f"def prog : List (Seg Cell) := [{', '.join(f'seg{i}' for i in range(len(segs)))}]", "",
            "/-- The user's hand-written backward pass is the true gradient of the loss. -/",
            "theorem grad_correct (x : Ten In) :",
            "    HasGradientAt (fun p => Graph.model (nodes prog) inp out p ())",
            "      (Graph.modelVJP (nodes prog) inp out x (mk fun _ => 1)) x :=",
            "  hasGradientAt prog inp out x", "", "end Gradsmith.Check.Generated.UserBackward", ""]
    text = "\n".join(out)
    lines = text.splitlines()
    for info in segs:  # 1-based line numbers of the segment's two `(by vjp_eq)`
        start = lines.index(f"def seg{info.index} : Seg Cell :=")
        proofs = [k + 1 for k in range(start, len(lines)) if lines[k].strip() == "(by vjp_eq)"][:2]
        info.forward_line, info.backward_line = proofs
    return text, segs


def _input_index(g, name: str) -> int:
    ins = [v for v in g.inputs if g.values[v].kind == "input"]
    return ins.index(name)


def _ce_targets(g, n, inputs64) -> list[int]:
    t = n.refs()[1].name
    while t not in g.inputs:
        t = next(m for m in g.nodes if m.name == t).refs()[0].name
    return [int(x) for x in inputs64[_input_index(g, t)].reshape(-1).tolist()]


# ----------------------------------------------------------------------------------- running


def prove(fb, model64, inputs64, *, out_dir=None, timeout: int = 3600) -> LeanReport:
    try:
        src, segs = build_lean(fb, model64, inputs64)
    except Unsupported as e:
        return LeanReport("unsupported", message=f"your code uses something the Lean printer does not handle yet: {e}")
    h = hashlib.sha1(src.encode()).hexdigest()[:10]
    d = Path(out_dir) if out_dir else Path(tempfile.mkdtemp(prefix="gradsmith_lean_"))
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"UserBackward_{h}.lean"
    path.write_text(src)
    lake = shutil.which("lake") or str(Path.home() / ".elan/bin/lake")
    if not (LEAN_DIR / "lakefile.lean").exists() and not (LEAN_DIR / "lakefile.toml").exists():
        return LeanReport("lean unavailable", path, segs, "gradsmith's lean/ project was not found next to the package")
    if not Path(lake).exists():
        return LeanReport("lean unavailable", path, segs, "`lake` not found: install Lean (elan) to run the proof")
    try:
        r = subprocess.run([lake, "env", "lean", str(path)], cwd=LEAN_DIR, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return LeanReport("not proven", path, segs, f"Lean timed out after {timeout} s")
    errs = [(int(m.group(1)), m.group(2)) for m in re.finditer(rf"{re.escape(path.name)}:(\d+):\d+: error: (.*)", r.stdout + r.stderr)]
    for s in segs:
        s.forward_ok = not any(ln == s.forward_line for ln, _ in errs)
        s.backward_ok = not any(ln == s.backward_line for ln, _ in errs)
    if r.returncode == 0 and not errs:
        return LeanReport("proven", path, segs)
    other = [f"line {ln}: {msg}" for ln, msg in errs if all(ln not in (s.forward_line, s.backward_line) for s in segs)]
    msg = "; ".join(other[:3]) if other else ""
    if not errs:
        msg = (r.stdout + r.stderr).strip()[-500:]
    return LeanReport("not proven", path, segs, msg)
