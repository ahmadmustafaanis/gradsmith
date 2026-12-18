"""Choose which IR nodes run as Triton kernels (``gradsmith.compile(..., kernels="triton")``).

Two steps, both pure graph work (nothing here imports triton):
  1. ``fuse_linear_ce``: rewrite linear → (cast) → reshape → cross_entropy into one ``linear_ce``
     node, so the fused kernel can skip materialising the [N, vocab] logits.
  2. ``mark_triton``: set attrs["kernel"] = "triton" on every node whose static preconditions the
     kernel meets (dtype, shapes, layout). LayerNorm and GELU, which have no Triton kernel, get
     attrs["kernel"] = "aten": ATen's own fused native forward and backward kernels. Rules then emit kernel calls for marked nodes and
     their reference PyTorch code for everything else. Attention with an explicit mask also
     checks at run time that the mask is exactly causal and otherwise takes the reference path.

A marked node keeps its op and therefore its Lean theorem: the kernel computes the same
formula in floating point, which the GPU tests check against autograd and a float64 reference.
"""

from __future__ import annotations

import torch

from .ir import Graph, Node, Ref
from .raise_patterns import _Matcher

KERNEL_DTYPES = (torch.float32, torch.bfloat16, torch.float16)


def fuse_linear_ce(g: Graph) -> int:
    count = 0
    while True:
        m = _Matcher(g)
        hit = None
        for ce in g.nodes:
            if ce.op != "cross_entropy":
                continue
            rs = m.node(ce.args[0], "reshape")
            if rs is None or not m.sole_user(rs, ce):
                continue
            cast = m.node(rs.args[0], "cast")
            src, dead = (cast, [rs, cast]) if cast is not None and "dtype" in cast.attrs else (None, [rs])
            if src is not None and not m.sole_user(cast, rs):
                continue
            lin = m.node((src or rs).args[0], "linear")
            if lin is None or lin.attrs.get("bias") or not m.sole_user(lin, src or rs):
                continue
            h, w = lin.args[0], lin.args[1]
            V, D = m.shape(w)
            if m.shape(ce.args[0]) != (m.g.values[ce.args[0].name].shape[0], V) or m.shape(h)[-1] != D:
                continue
            attrs = {"ignore_index": ce.attrs["ignore_index"], "logits_dtype": g.values[ce.args[0].name].dtype}
            hit = Node(ce.name, "linear_ce", [h, w, ce.args[1]], attrs, origin="fused: linear + cross_entropy"), dead + [lin], ce
            break
        if hit is None:
            break
        new, dead, ce = hit
        names = {d.name for d in dead}
        g.nodes = [new if n is ce else n for n in g.nodes if n.name not in names]
        for d in names:
            g.values.pop(d, None)
        count += 1
    g.verify()
    return count


def _dt(g: Graph, x) -> torch.dtype | None:
    return g.values[x.name].dtype if isinstance(x, Ref) else None


def _rope_seq_dim(g: Graph, n: Node) -> int | None:
    x, cos, sin = n.args
    xs, cs = g.values[x.name].shape, g.values[cos.name].shape
    if len(xs) != 4 or g.values[n.name].shape != xs or cs != g.values[sin.name].shape or len(cs) > 4:
        return None
    if xs[-1] % 2 or cs[-1] != xs[-1]:
        return None
    c4 = (1,) * (4 - len(cs)) + tuple(cs)
    if c4[0] not in (1, xs[0]):
        return None
    if c4[1] == 1 and c4[2] == xs[2]:
        return 2
    if c4[2] == 1 and c4[1] == xs[1] and len(cs) == 4:
        return 1
    return None


def _attention_ok(g: Graph, n: Node) -> bool:
    q, k, v = n.args[:3]
    qs, ks, vs = (g.values[r.name].shape for r in (q, k, v))
    B, H, T, D = qs
    if len(ks) != 4 or ks != vs or ks[0] != B or ks[2] != T or ks[3] != D or H % ks[1]:
        return False
    if D < 16 or D & (D - 1):
        return False
    if n.attrs.get("mask"):
        return g.values[n.args[3].name].shape[-2:] == (T, T)
    return n.attrs["causal"]


def mark_triton(g: Graph) -> dict[str, int]:
    counts: dict[str, int] = {}
    checked_masks: set[str] = set()
    for n in g.nodes:
        ok = False
        dts = {_dt(g, a) for a in n.args if isinstance(a, Ref) and g.values[a.name].is_float}
        same = len(dts) == 1 and next(iter(dts)) in KERNEL_DTYPES
        if n.op == "rmsnorm":
            ok = same and n.attrs.get("compute") in (None, torch.float32) and n.attrs["eps"] > 0
        elif n.op == "swiglu":
            ok = same and g.values[n.args[0].name].shape == g.values[n.args[1].name].shape
        elif n.op == "rope":
            sd = _rope_seq_dim(g, n)
            ok = sd is not None and all(d in KERNEL_DTYPES for d in dts)
            if ok:
                n.attrs["seq_dim"] = sd
        elif n.op == "attention":
            qkv = {_dt(g, a) for a in n.args[:3]}
            ok = len(qkv) == 1 and next(iter(qkv)) in KERNEL_DTYPES and _attention_ok(g, n)
            if ok and n.attrs.get("mask") and n.args[3].name not in checked_masks:
                n.attrs["check_mask"] = True
                checked_masks.add(n.args[3].name)
        elif n.op in ("layernorm", "gelu"):
            # no Triton kernel: use ATen's fused native forward/backward kernels instead
            if g.values[n.args[0].name].is_float:
                n.attrs["kernel"] = "aten"
                counts[f"aten_{n.op}"] = counts.get(f"aten_{n.op}", 0) + 1
            continue
        elif n.op == "linear_ce":
            ok = _dt(g, n.args[0]) == _dt(g, n.args[1]) and _dt(g, n.args[0]) in KERNEL_DTYPES
        if ok:
            n.attrs["kernel"] = "triton"
            counts[n.op] = counts.get(n.op, 0) + 1
    return counts
