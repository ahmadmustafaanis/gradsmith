"""Rule interface.

A rule turns one IR node into (a) forward code and (b) its vector-Jacobian product (VJP) code.
Both are emitted as plain PyTorch source lines with no autograd, so the generated program can be
read, diffed and checked against autograd and, at the math level, against the Lean theorem named
in ``lean_theorem``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from ..ir import Graph, IRError, Node, Ref


class Ctx:
    """What a rule sees when emitting code for one node."""

    def __init__(self, node: Node, graph: Graph):
        self.node = node
        self.graph = graph
        self.out = node.name
        self.attrs = node.attrs

    # value / argument helpers
    def a(self, i: int) -> str:
        """Source code for argument i: a variable name or a python literal."""
        return code(self.node.args[i])

    def ref(self, i: int) -> Ref:
        r = self.node.args[i]
        if not isinstance(r, Ref):
            raise IRError(f"{self.out}: argument {i} of {self.node.op} must be a tensor")
        return r

    def is_ref(self, i: int) -> bool:
        return isinstance(self.node.args[i], Ref)

    def shape(self, x: int | Ref) -> tuple[int, ...]:
        r = self.ref(x) if isinstance(x, int) else x
        return self.graph.values[r.name].shape

    @property
    def out_shape(self) -> tuple[int, ...]:
        return self.graph.values[self.out].shape

    def t(self, suffix: str) -> str:
        """A temporary variable name private to this node."""
        return f"{self.out}__{suffix}"


def code(x: Any) -> str:
    import torch

    if isinstance(x, Ref):
        return x.name
    if isinstance(x, torch.dtype):
        return str(x)  # e.g. torch.float32
    if isinstance(x, torch.device):
        return "DEVICE"  # bound at runtime to the parameters' device
    if isinstance(x, (torch.layout, torch.memory_format)):
        return str(x)
    if isinstance(x, dict):
        return "{" + ", ".join(f"{k!r}: {code(v)}" for k, v in x.items()) + "}"
    if isinstance(x, (list, tuple)):
        return "[" + ", ".join(code(y) for y in x) + "]"
    if isinstance(x, float):
        return repr(x) if x == x and abs(x) != float("inf") else f"float({str(x)!r})"
    return repr(x)


_ASSIGN = re.compile(r"^([A-Za-z_]\w*(?:\s*,\s*[A-Za-z_]\w*)*)\s*=(?!=)")


def assigned(lines: list[str]) -> list[str]:
    """Names bound by the unindented assignment lines (indented lines live in their own branch)."""
    out = []
    for line in lines:
        m = _ASSIGN.match(line)
        if m:
            out += [t.strip() for t in m.group(1).split(",")]
    return sorted(set(out))


def norm_dim(d: int, rank: int) -> int:
    return d + rank if d < 0 else d


def sum_to(expr: str, from_shape: tuple[int, ...], to_shape: tuple[int, ...]) -> str:
    """Reduce a broadcast gradient back to ``to_shape`` (no-op when shapes already match)."""
    if tuple(from_shape) == tuple(to_shape):
        return expr
    return f"sum_to({expr}, {tuple(to_shape)!r})"


@dataclass
class VJP:
    pre: list[str]  # temporaries shared by the contributions
    contribs: list[tuple[Ref, str]]  # (input, cotangent expression)
    # temporaries to free after the node; None = every name assigned by an unindented line of pre
    cleanup: list[str] | None = None


class Rule:
    op: str = ""
    lean_theorem: str | None = None  # name of the Lean theorem proving the VJP, if any
    description: str = ""

    def lean_for(self, c: Ctx) -> str | None:
        """The Lean theorem covering this particular node (may depend on its attributes)."""
        return self.lean_theorem

    def fwd_temps(self, c: Ctx) -> list[str]:
        """Temporaries the forward code defines that backward may read (e.g. a kernel's rstd)."""
        return []

    def diff_args(self, c: Ctx) -> list[Ref]:
        """Inputs that the VJP produces cotangents for (default: every tensor argument)."""
        return c.node.refs()

    def fwd(self, c: Ctx) -> list[str]:
        raise NotImplementedError

    def vjp(self, c: Ctx, g: str, need: set[str]) -> VJP:
        """Emit cotangents for the inputs named in ``need`` given output cotangent ``g``."""
        raise NotImplementedError


RULES: dict[str, Rule] = {}


def register(rule_cls: type[Rule]) -> type[Rule]:
    RULES[rule_cls.op] = rule_cls()
    return rule_cls


def get_rule(op: str) -> Rule:
    if op not in RULES:
        raise IRError(f"no differentiation rule for op '{op}'")
    return RULES[op]
