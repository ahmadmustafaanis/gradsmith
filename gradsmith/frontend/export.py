"""torch.export -> gradsmith IR.

We consume the default (training, non-decomposed) ATen graph that ``torch.export.export``
produces. Each supported ATen overload has a small parser that normalizes its arguments into
``Node(op, args, attrs)``. Anything else fails loudly with the op name and the user's source line.
"""

from __future__ import annotations

import operator
from typing import Any, Callable

import torch
from torch.export import ExportedProgram
from torch.export.graph_signature import InputKind

from ..ir import Graph, IRError, Node, Ref, Value

aten = torch.ops.aten

Parser = Callable[[list[Any], dict[str, Any]], tuple[str, list[Any], dict[str, Any]]]
_PARSERS: dict[Any, Parser] = {}


def _p(*targets):
    def deco(fn: Parser) -> Parser:
        for t in targets:
            _PARSERS[t] = fn
        return fn

    return deco


def _scalar(x):
    if isinstance(x, (int, float, bool)) or x is None:
        return x
    raise IRError(f"expected a python scalar, got {type(x).__name__}")


@_p(aten.embedding.default)
def _embedding(a, k):
    weight, idx = a[0], a[1]
    padding_idx = a[2] if len(a) > 2 else k.get("padding_idx", -1)
    if padding_idx not in (-1, None):
        raise IRError("embedding with padding_idx is not supported yet")
    return "embedding", [weight, idx], {}


@_p(aten.linear.default)
def _linear(a, k):
    bias = a[2] if len(a) > 2 else k.get("bias")
    return "linear", [a[0], a[1]] + ([bias] if bias is not None else []), {"bias": bias is not None}


@_p(aten.add.Tensor)
def _add(a, k):
    alpha = k.get("alpha", 1)
    return "add", [a[0], a[1]], {"alpha": alpha}


@_p(aten.sub.Tensor)
def _sub(a, k):
    alpha = k.get("alpha", 1)
    return "add", [a[0], a[1]], {"alpha": -alpha}


@_p(aten.mul.Tensor, aten.mul.Scalar)
def _mul(a, k):
    return "mul", [a[0], a[1]], {}


@_p(aten.div.Tensor, aten.div.Scalar)
def _div(a, k):
    if k.get("rounding_mode") is not None:
        raise IRError("div with rounding_mode is not differentiable")
    if isinstance(a[1], Ref):
        return "div", [a[0], a[1]], {}
    return "mul", [a[0], 1.0 / a[1]], {}


@_p(aten.pow.Tensor_Scalar)
def _pow(a, k):
    return "pow", [a[0]], {"exponent": _scalar(a[1])}


@_p(aten.mean.dim)
def _mean(a, k):
    dims = a[1] if len(a) > 1 else k["dim"]
    keepdim = a[2] if len(a) > 2 else k.get("keepdim", False)
    if k.get("dtype") is not None:
        raise IRError("mean(dtype=...) is not supported")
    return "mean", [a[0]], {"dims": list(dims), "keepdim": bool(keepdim)}


@_p(aten.sum.dim_IntList)
def _sum(a, k):
    dims = a[1] if len(a) > 1 else k["dim"]
    keepdim = a[2] if len(a) > 2 else k.get("keepdim", False)
    return "sum", [a[0]], {"dims": list(dims), "keepdim": bool(keepdim)}


def _reduce_all(op):
    def parse(a, k):
        if k.get("dtype") is not None:
            raise IRError(f"{op}(dtype=...) is not supported")
        return op, [a[0]], {"dims": [], "keepdim": False}

    return parse


_PARSERS[aten.sum.default] = _reduce_all("sum")
_PARSERS[aten.mean.default] = _reduce_all("mean")


for _name in ("rsqrt", "neg", "silu", "exp", "sigmoid", "tanh"):
    _PARSERS[getattr(aten, _name).default] = (lambda nm: lambda a, k: (nm, [a[0]], {}))(_name)


@_p(aten.view.default, aten.reshape.default, aten._unsafe_view.default)
def _view(a, k):
    return "reshape", [a[0]], {"shape": list(a[1])}


@_p(aten.transpose.int)
def _transpose(a, k):
    return "transpose", [a[0]], {"dim0": a[1], "dim1": a[2]}


@_p(aten.permute.default)
def _permute(a, k):
    return "permute", [a[0]], {"dims": list(a[1])}


@_p(aten.unsqueeze.default)
def _unsqueeze(a, k):
    return "unsqueeze", [a[0]], {"dim": a[1]}


@_p(aten.expand.default)
def _expand(a, k):
    return "expand", [a[0]], {"shape": list(a[1])}


@_p(aten.contiguous.default, aten.clone.default, aten.alias.default)
def _identity(a, k):
    return "identity", [a[0]], {}


@_p(aten.slice.Tensor)
def _slice(a, k):
    dim = a[1] if len(a) > 1 else k.get("dim", 0)
    start = a[2] if len(a) > 2 else k.get("start")
    end = a[3] if len(a) > 3 else k.get("end")
    step = a[4] if len(a) > 4 else k.get("step", 1)
    return "slice", [a[0]], {"dim": dim, "start": start, "end": end, "step": step}


@_p(aten.cat.default)
def _cat(a, k):
    dim = a[1] if len(a) > 1 else k.get("dim", 0)
    return "cat", [list(a[0])], {"dim": dim}


@_p(aten.scaled_dot_product_attention.default)
def _sdpa(a, k):
    q, kk, v = a[0], a[1], a[2]
    attn_mask = a[3] if len(a) > 3 else k.get("attn_mask")
    dropout = a[4] if len(a) > 4 else k.get("dropout_p", 0.0)
    is_causal = a[5] if len(a) > 5 else k.get("is_causal", False)
    scale = a[6] if len(a) > 6 else k.get("scale")
    gqa = k.get("enable_gqa", False)
    if dropout:
        raise IRError("attention dropout is not supported (use dropout_p=0)")
    if attn_mask is not None and is_causal:
        raise IRError("attention with both attn_mask and is_causal is not supported")
    args = [q, kk, v] + ([attn_mask] if attn_mask is not None else [])
    return "attention", args, {"causal": bool(is_causal), "scale": scale, "gqa": bool(gqa), "mask": attn_mask is not None}


@_p(aten.cross_entropy_loss.default)
def _ce(a, k):
    logits, target = a[0], a[1]
    weight = a[2] if len(a) > 2 else k.get("weight")
    reduction = a[3] if len(a) > 3 else k.get("reduction", 1)
    ignore_index = a[4] if len(a) > 4 else k.get("ignore_index", -100)
    smoothing = a[5] if len(a) > 5 else k.get("label_smoothing", 0.0)
    if weight is not None or smoothing:
        raise IRError("cross_entropy with class weights or label smoothing is not supported yet")
    if reduction != 1:
        raise IRError("only reduction='mean' cross_entropy is supported")
    return "cross_entropy", [logits, target], {"ignore_index": ignore_index}


@_p(aten._to_copy.default)
def _to_copy(a, k):
    return "cast", [a[0]], {"dtype": k.get("dtype")}


@_p(aten.type_as.default)
def _type_as(a, k):
    return "cast", [a[0]], {"like": a[1]}


@_p(aten.bmm.default)
def _bmm(a, k):
    return "bmm", [a[0], a[1]], {}


@_p(aten.repeat.default)
def _repeat(a, k):
    return "repeat", [a[0]], {"repeats": list(a[1])}


@_p(aten.scatter.src)
def _scatter(a, k):
    if k.get("reduce") is not None:
        raise IRError("scatter with reduce= is not supported")
    return "scatter", [a[0], a[2], a[3]], {"dim": a[1]}


@_p(aten.gather.default)
def _gather(a, k):
    if k.get("sparse_grad"):
        raise IRError("gather(sparse_grad=True) is not supported")
    return "gather", [a[0], a[2]], {"dim": a[1]}


@_p(aten.layer_norm.default)
def _layer_norm(a, k):
    x, shape = a[0], list(a[1])
    w = a[2] if len(a) > 2 else k.get("weight")
    b = a[3] if len(a) > 3 else k.get("bias")
    eps = a[4] if len(a) > 4 else k.get("eps", 1e-5)
    if len(shape) != 1:
        raise IRError("layer_norm over more than the last dimension is not supported")
    args = [x] + ([w] if w is not None else []) + ([b] if b is not None else [])
    return "layernorm", args, {"eps": float(eps), "weight": w is not None, "bias": b is not None}


@_p(aten.gelu.default)
def _gelu(a, k):
    approx = a[1] if len(a) > 1 else k.get("approximate", "none")
    return "gelu", [a[0]], {"approximate": approx}


@_p(aten.dropout.default)
def _dropout(a, k):
    p = a[1] if len(a) > 1 else k.get("p", 0.5)
    train = a[2] if len(a) > 2 else k.get("train", True)
    if p and train:
        raise IRError("active dropout is not supported; use p=0 or model.eval()")
    return "identity", [a[0]], {}


@_p(aten.view_as_complex.default)
def _vac(a, k):
    return "view_as_complex", [a[0]], {}


@_p(aten.view_as_real.default)
def _var(a, k):
    return "view_as_real", [a[0]], {}


# ops dropped from the graph: they only assert metadata and return nothing
_DROP = {aten._assert_tensor_metadata.default}
# ops that return a tuple; handled at the getitem that reads them
_MULTI = {aten.topk.default, aten.split.Tensor, aten.split_with_sizes.default}


def _convert(x, env: dict[Any, Any]):
    if isinstance(x, torch.fx.Node):
        if x not in env:
            raise IRError(f"use of unknown fx node {x.name}")
        return env[x]
    if isinstance(x, (list, tuple)):
        return [_convert(y, env) for y in x]
    return x


def _meta(node: torch.fx.Node):
    val = node.meta.get("val")
    if not isinstance(val, torch.Tensor):
        raise IRError(f"{node.name}: expected a single tensor result")
    if any(not isinstance(s, int) for s in val.shape):
        raise IRError(f"{node.name}: dynamic shapes are not supported; export with static shapes")
    return tuple(val.shape), val.dtype


def _getitem(g: Graph, node: torch.fx.Node, env) -> None:
    src, i = node.args
    multi = env[src]
    if not isinstance(multi, torch.fx.Node):
        raise IRError(f"{node.name}: getitem on a non-tuple value")
    args = _convert(list(multi.args), env)
    kwargs = {k: _convert(v, env) for k, v in multi.kwargs.items()}
    shape, dtype = _meta(node)
    if multi.target in (aten.split.Tensor, aten.split_with_sizes.default):
        x, sizes = args[0], args[1]
        dim = args[2] if len(args) > 2 else kwargs.get("dim", 0)
        full = g.values[x.name].shape[dim]
        if isinstance(sizes, int):
            sizes = [min(sizes, full - j) for j in range(0, full, sizes)]
        start = sum(sizes[:i])
        g.add_node(Node(node.name, "slice", [x], {"dim": dim, "start": start, "end": start + sizes[i], "step": 1},
                        origin=f"{multi.target}[{i}]"), shape, dtype)
    elif multi.target == aten.topk.default:
        idx_name = f"{src.name}__indices"
        if idx_name not in g.values:
            ishape, idtype = _meta_of(multi, 1)
            g.add_node(Node(idx_name, "aten", args, {"target": str(multi.target), "kwargs": kwargs, "item": 1},
                            origin=f"{multi.target}[1]"), ishape, idtype)
        if i == 1:
            g.add_node(Node(node.name, "identity", [Ref(idx_name)], {}, origin=f"{multi.target}[1]"), shape, dtype)
        else:
            dim = args[2] if len(args) > 2 else kwargs.get("dim", -1)
            g.add_node(Node(node.name, "gather", [args[0], Ref(idx_name)], {"dim": dim}, origin=f"{multi.target}[0]"),
                       shape, dtype)
    else:
        raise IRError(f"unsupported multi-output op {multi.target}")
    env[node] = Ref(node.name)


def _meta_of(node: torch.fx.Node, i: int):
    val = node.meta["val"][i]
    return tuple(val.shape), val.dtype


def from_exported(ep: ExportedProgram) -> Graph:
    g = Graph()
    sig = {s.arg.name: s for s in ep.graph_signature.input_specs}
    env: dict[torch.fx.Node, Any] = {}
    for node in ep.graph.nodes:
        if node.op == "placeholder":
            spec = sig[node.name]
            kind = {
                InputKind.PARAMETER: "param",
                InputKind.BUFFER: "buffer",
                InputKind.USER_INPUT: "input",
                InputKind.CONSTANT_TENSOR: "buffer",
            }.get(spec.kind)
            if kind is None:
                raise IRError(f"unsupported input kind {spec.kind} for {node.name}")
            shape, dtype = _meta(node)
            g.add_input(Value(node.name, shape, dtype, kind, target=spec.target or node.name))
            env[node] = Ref(node.name)
        elif node.op == "call_function":
            if node.target in _DROP:
                continue
            if node.target in _MULTI:
                env[node] = node  # resolved at each getitem
                continue
            if node.target is operator.getitem:
                _getitem(g, node, env)
                continue
            args = _convert(list(node.args), env)
            kwargs = {k: _convert(v, env) for k, v in node.kwargs.items()}
            parser = _PARSERS.get(node.target)
            if parser is None:
                # no rule: keep it as a plain ATen call. autodiff refuses if a gradient must flow
                # through it, so this can never silently drop a gradient.
                op, nargs, attrs = "aten", args, {"target": str(node.target), "kwargs": kwargs, "item": None}
            else:
                op, nargs, attrs = parser(args, kwargs)
            shape, dtype = _meta(node)
            g.add_node(Node(node.name, op, nargs, attrs, origin=str(node.target)), shape, dtype)
            env[node] = Ref(node.name)
        elif node.op == "output":
            outs = node.args[0]
            for o in outs:
                if not isinstance(o, torch.fx.Node):
                    raise IRError("non-tensor outputs are not supported")
                g.outputs.append(env[o].name)
        else:
            raise IRError(f"unexpected fx node kind {node.op}")
    for o in ep.graph_signature.output_specs:
        if o.kind.name != "USER_OUTPUT":
            raise IRError(f"output kind {o.kind} (e.g. buffer mutation) is not supported")
    g.verify()
    return g


def export(model: torch.nn.Module, example_inputs: tuple, **kwargs) -> Graph:
    kwargs.setdefault("strict", False)  # non-strict tracing (the default from torch 2.7 on)
    ep = torch.export.export(model, tuple(example_inputs), **kwargs)
    # functionalize (removes in-place ops such as scatter_/add_) without decomposing anything
    ep = ep.run_decompositions({})
    return from_exported(ep)
