"""gradsmith IR: a straight-line SSA program over named tensor values.

Every tensor value has exactly one definition: either a graph input (parameter, buffer, user
input) or the single output of one node. Non-tensor arguments (ints, floats, shape lists) are
stored inline. This is deliberately tiny so the same structure can be mirrored in Lean.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch


@dataclass(frozen=True)
class Ref:
    """A reference to a tensor value by name (or a list of them, for ops like ``cat``)."""

    name: str

    def __repr__(self) -> str:
        return f"%{self.name}"


@dataclass
class Value:
    name: str
    shape: tuple[int, ...]
    dtype: torch.dtype
    kind: str  # "param" | "buffer" | "input" | "node"
    target: str | None = None  # original fully-qualified name for params/buffers/inputs

    @property
    def is_float(self) -> bool:
        return self.dtype.is_floating_point or self.dtype.is_complex


@dataclass
class Node:
    name: str  # also the name of its (single) output value
    op: str
    args: list[Any]  # Ref | list[Ref] | python scalars / lists
    attrs: dict[str, Any] = field(default_factory=dict)
    origin: str = ""  # where it came from (aten op / source line), for error messages

    def refs(self) -> list[Ref]:
        out: list[Ref] = []
        for a in self.args:
            if isinstance(a, Ref):
                out.append(a)
            elif isinstance(a, (list, tuple)):
                out.extend(x for x in a if isinstance(x, Ref))
        return out


class IRError(Exception):
    pass


@dataclass
class Graph:
    values: dict[str, Value] = field(default_factory=dict)
    inputs: list[str] = field(default_factory=list)  # params, buffers, user inputs, in order
    nodes: list[Node] = field(default_factory=list)
    outputs: list[str] = field(default_factory=list)

    # ---- construction helpers -------------------------------------------------
    def add_input(self, v: Value) -> None:
        self.values[v.name] = v
        self.inputs.append(v.name)

    def add_node(self, n: Node, shape, dtype) -> None:
        self.values[n.name] = Value(n.name, tuple(shape), dtype, "node")
        self.nodes.append(n)

    # ---- queries ---------------------------------------------------------------
    def params(self) -> list[Value]:
        return [self.values[n] for n in self.inputs if self.values[n].kind == "param"]

    def users(self) -> dict[str, list[Node]]:
        u: dict[str, list[Node]] = {name: [] for name in self.values}
        for n in self.nodes:
            for r in n.refs():
                u[r.name].append(n)
        return u

    def node_map(self) -> dict[str, Node]:
        return {n.name: n for n in self.nodes}

    # ---- checks ----------------------------------------------------------------
    def verify(self) -> None:
        """SSA + topological order + every reference is defined before use."""
        seen = set(self.inputs)
        for name in self.inputs:
            if name not in self.values:
                raise IRError(f"input {name} has no Value")
        for n in self.nodes:
            for r in n.refs():
                if r.name not in seen:
                    raise IRError(f"{n.name} ({n.op}) uses %{r.name} before it is defined")
            if n.name in seen:
                raise IRError(f"value {n.name} defined twice")
            seen.add(n.name)
        for o in self.outputs:
            if o not in seen:
                raise IRError(f"output {o} is never defined")

    def dce(self) -> None:
        """Remove nodes whose output is not used by any output."""
        live = set(self.outputs)
        keep = []
        for n in reversed(self.nodes):
            if n.name in live:
                keep.append(n)
                live.update(r.name for r in n.refs())
        dropped = {n.name for n in self.nodes} - {n.name for n in keep}
        self.nodes = list(reversed(keep))
        for d in dropped:
            self.values.pop(d, None)

    def __str__(self) -> str:
        lines = []
        for name in self.inputs:
            v = self.values[name]
            lines.append(f"  {v.kind:6} %{name}: {list(v.shape)} {str(v.dtype).removeprefix('torch.')}")
        for n in self.nodes:
            v = self.values[n.name]
            args = ", ".join(repr(a) for a in n.args)
            attrs = "".join(f", {k}={v_!r}" for k, v_ in n.attrs.items())
            lines.append(f"  %{n.name} = {n.op}({args}{attrs})  # {list(v.shape)}")
        lines.append(f"  return {', '.join('%' + o for o in self.outputs)}")
        return "graph:\n" + "\n".join(lines)
