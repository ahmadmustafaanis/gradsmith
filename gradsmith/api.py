"""Public entry point: ``gradsmith.compile(model, example_inputs)``."""

from __future__ import annotations

import builtins
import copy
import types
from dataclasses import dataclass, field
from pathlib import Path

import torch

from .autodiff import Backward, differentiate
from .codegen.python import emit
from .frontend.export import export
from .ir import Graph
from .kernel_select import fuse_linear_ce, mark_triton
from .raise_patterns import raise_patterns
from .rules import Ctx, get_rule


@dataclass
class CompiledModel:
    model: torch.nn.Module
    graph: Graph
    backward_ir: Backward
    source: str
    raised: dict[str, int] = field(default_factory=dict)

    def __post_init__(self):
        self.module = types.ModuleType("gradsmith_generated")
        exec(builtins.compile(self.source, "<gradsmith generated>", "exec"), self.module.__dict__)

    def _state(self):
        params = dict(self.model.named_parameters(remove_duplicate=False))
        buffers = dict(self.model.named_buffers(remove_duplicate=False))
        return params, buffers

    def forward(self, *inputs):
        params, buffers = self._state()
        return self.module.forward(params, buffers, list(inputs))

    def backward(self, saved, grad_outputs=None):
        if grad_outputs is None:
            grad_outputs = [None] * len(self.graph.outputs)
            for i, o in enumerate(self.graph.outputs):
                v = self.graph.values[o]
                if v.shape != ():
                    raise ValueError("grad_outputs is required for non-scalar outputs")
                p = next(iter(self.model.parameters()))
                grad_outputs[i] = torch.ones((), dtype=v.dtype, device=p.device)
        grads = self.module.backward(saved, grad_outputs)
        # tied parameters: export keeps one name per tensor; report the grad under every alias
        by_id: dict[int, list[str]] = {}
        for name, p in self.model.named_parameters(remove_duplicate=False):
            by_id.setdefault(id(p), []).append(name)
        out = {}
        for name, p in self.model.named_parameters(remove_duplicate=False):
            for alias in by_id[id(p)]:
                if alias in grads:
                    out[name] = grads[alias]
        return out

    def value_and_grad(self, *inputs):
        """Loss (first output) and {param name: grad}: the drop-in for loss.backward()."""
        outs, saved = self.forward(*inputs)
        return outs[0], self.backward(saved)

    def emit(self, path: str | Path) -> Path:
        path = Path(path)
        path.write_text(self.source)
        return path

    def proof_status(self) -> dict[str, list[str | None]]:
        """op -> Lean theorems covering its nodes in this graph (None = some node has no proof).

        Per-op theorems only: instantiating Gradsmith.program_isVJP for this exact graph
        (a generated Model.lean) is not done yet.
        """
        out: dict[str, set] = {}
        for n in self.graph.nodes:
            out.setdefault(n.op, set()).add(get_rule(n.op).lean_for(Ctx(n, self.graph)))
        return {op: sorted(ts, key=str) for op, ts in sorted(out.items())}


KERNELS = (None, "reference", "triton")


def trace(model: torch.nn.Module, example_inputs: tuple, *, fuse: bool = True, kernels: str | None = None) -> tuple[Graph, dict[str, int]]:
    """torch.export + cleanup + pattern raising: the IR that differentiation starts from.

    kernels="triton" also fuses linear + cross-entropy and marks the nodes that run as Triton
    kernels (see gradsmith.kernel_select); the counts come back as "triton:<op>".
    kernels="reference" does the same graph rewrite but keeps PyTorch code everywhere.
    """
    if kernels not in KERNELS:
        raise ValueError(f"kernels must be one of {KERNELS}")
    graph = export(model, example_inputs)
    graph.dce()
    raised = raise_patterns(graph) if fuse else {}
    if kernels is not None:
        n = fuse_linear_ce(graph)
        if n:
            raised["linear_ce"] = n
    if kernels == "triton":
        raised.update({f"triton:{op}": k for op, k in mark_triton(graph).items()})
    return graph, raised


def from_graph(model: torch.nn.Module, graph: Graph, raised: dict[str, int] | None = None) -> CompiledModel:
    """Differentiate and generate code for a traced graph (``model`` supplies the parameters)."""
    graph = copy.deepcopy(graph)
    bwd = differentiate(graph, [v.name for v in graph.params()])
    return CompiledModel(model, graph, bwd, emit(graph, bwd), dict(raised or {}))


def generate(model: torch.nn.Module, example_inputs: tuple, *, fuse: bool = True, kernels: str | None = None) -> str:
    """The generated forward()/backward() source, without executing it.

    Default: plain PyTorch, a file that needs nothing but torch. kernels="triton": the same
    program calling gradsmith's fused kernels where they apply. Generating either works on any
    machine (no GPU or triton needed); running the kernel variant needs both.
    """
    graph, _ = trace(model, example_inputs, fuse=fuse, kernels=kernels)
    graph = copy.deepcopy(graph)
    return emit(graph, differentiate(graph, [v.name for v in graph.params()]))


def compile(model: torch.nn.Module, example_inputs: tuple, *, fuse: bool = True, kernels: str | None = None) -> CompiledModel:  # noqa: A001
    """Plain PyTorch backprop by default; kernels="triton" opts in to the fused kernels (CUDA)."""
    graph, raised = trace(model, example_inputs, fuse=fuse, kernels=kernels)
    return from_graph(model, graph, raised)
