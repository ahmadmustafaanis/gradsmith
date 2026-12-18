"""Layer 6: mutation testing. Break each VJP rule in many small ways and require the checks to notice.

A mutant that survives means the test suite could not tell a wrong gradient from a right one.
"""

from __future__ import annotations

import re
from collections import defaultdict

import pytest
import torch
import torch.nn as nn

import gradsmith
from gradsmith.examples.tiny_llama import LlamaConfig, TinyLlama
from gradsmith.rules import RULES, VJP

from .helpers import check_against_autograd, check_finite_differences
from .test_rules import CASES, INPUTS, Fn

# textual mutation operators applied to one site at a time in the VJP source
TEXT_MUTATIONS = [
    (r" - ", " + "),
    (r" \+ ", " - "),
    (r"triu\(1\)", "triu(2)"),
    (r"\*\* 3", "** 2"),
    (r"\.T @", " @"),
    (r"-0\.5", "0.5"),
    (r"1\.0 - ", "1.0 + "),
    (r"\.sum\(2\)", ".mean(2)"),
    (r"/ (\d+\.\d+)", r"/ (\1 + 1.0)"),
]


def _workloads():
    """op -> list of (model factory, inputs). Compiled once unmutated to see which ops each uses."""
    loads = []
    for name, (fn, params) in CASES.items():
        loads.append((lambda fn=fn, params=params: Fn(fn, **{k: nn.Parameter(v.detach().clone()) for k, v in params.items()}), INPUTS.get(name, ())))
    tok = torch.tensor([[1, 5, 2, 7, 3, 3]])
    tgt = torch.tensor([[5, 2, 7, 3, 3, -100]])
    loads.append((lambda: TinyLlama(LlamaConfig(vocab_size=11, dim=16, n_heads=4, n_kv_heads=2, ffn_dim=12, n_layers=1)), (tok, tgt)))
    loads.append((lambda: TinyLlama(LlamaConfig(vocab_size=11, dim=16, n_heads=4, n_kv_heads=2, ffn_dim=12, n_layers=1, tie_embeddings=True)), (tok, tgt)))
    by_op = defaultdict(list)
    for key, (make, inputs) in enumerate(loads):
        for fuse in (True, False, "linear_ce"):
            kw = dict(fuse=True, kernels="reference") if fuse == "linear_ce" else dict(fuse=fuse)
            graph, _ = gradsmith.api.trace(make().double(), inputs, **kw)
            for op in {n.op for n in graph.nodes}:
                by_op[op].append((make, inputs, fuse, key))
    return by_op


def _mutants(rule):
    """Yield (label, wrapped vjp) for every mutation site this rule's VJP output exposes."""
    orig = rule.vjp

    def contribution_mutant(kind, idx):
        def vjp(c, g, need):
            v = orig(c, g, need)
            cs = list(v.contribs)
            if idx < len(cs):
                r, e = cs[idx]
                cs[idx] = (r, {"neg": f"-({e})", "scale": f"(1.001 * ({e}))"}[kind])
            return VJP(v.pre, cs)

        return vjp

    def text_mutant(pat, rep, site):
        def vjp(c, g, need):
            v = orig(c, g, need)
            texts = v.pre + [e for _, e in v.contribs]
            count = 0
            out = []
            for t in texts:
                def sub(mo):
                    nonlocal count
                    count += 1
                    return mo.expand(rep) if count - 1 == site else mo.group(0)

                out.append(re.sub(pat, sub, t))
            n = len(v.pre)
            return VJP(out[:n], [(r, e) for (r, _), e in zip(v.contribs, out[n:])])

        return vjp

    for i in range(3):
        for kind in ("neg", "scale"):
            yield f"{kind}[{i}]", contribution_mutant(kind, i), ("contrib", i)
    for pat, rep in TEXT_MUTATIONS:
        for site in range(4):
            yield f"{pat}->{rep}@{site}", text_mutant(pat, rep, site), ("text", pat, site)


def _killed(rule, mutated, workloads) -> bool | None:
    """True if some check fails, False if all pass, None if the mutant never changed any code."""
    rule.vjp = mutated
    changed = False
    try:
        for make, inputs, fuse, key in workloads:
            try:
                check_against_autograd(make(), inputs, fuse=fuse, cache_key=key)
                check_finite_differences(make(), inputs, fuse=fuse, cache_key=key)
            except (AssertionError, RuntimeError, NameError, TypeError, IndexError, SyntaxError):
                return True
            changed = True
        return False if changed else None
    finally:
        del rule.vjp  # restore the class method


def _source(rule, workloads):
    """VJP text for the first workload, to tell whether a mutant changed anything."""
    make, inputs, fuse, key = workloads[0]
    from .helpers import _TRACE_CACHE

    if (key, fuse) not in _TRACE_CACHE:
        kw = dict(fuse=True, kernels="reference") if fuse == "linear_ce" else dict(fuse=fuse)
        _TRACE_CACHE[(key, fuse)] = gradsmith.api.trace(make().double(), inputs, **kw)
    return gradsmith.api.from_graph(make().double(), *_TRACE_CACHE[(key, fuse)]).source


@pytest.mark.slow
def test_every_mutant_is_killed():
    by_op = _workloads()
    survivors, killed, total = [], 0, 0
    for op, rule in sorted(RULES.items()):
        if getattr(rule, "passthrough", False):
            continue  # has no VJP to mutate
        loads = by_op.get(op)
        if not loads:
            continue
        loads = loads[:3]
        base = [_source(rule, [w]) for w in loads]
        for label, mutated, _ in _mutants(rule):
            rule.vjp = mutated
            try:
                srcs = [_source(rule, [w]) for w in loads]
            except Exception:
                srcs = None  # mutant broke codegen itself: counts as caught
            finally:
                del rule.vjp
            if srcs is not None and srcs == base:
                continue  # mutation site does not exist for this rule
            total += 1
            if srcs is None or _killed(rule, mutated, loads):
                killed += 1
            else:
                survivors.append(f"{op}: {label}")
    print(f"\nmutation score: {killed}/{total}")
    assert total > 50
    assert not survivors, "surviving mutants:\n" + "\n".join(survivors)


def test_rules_without_workload_are_listed():
    """Every registered rule must be exercised by at least one test workload."""
    by_op = _workloads()
    assert {op for op, r in RULES.items() if not getattr(r, "passthrough", False)} - set(by_op) == set()


def test_control_unmutated_rule_survives():
    """Sanity check on the harness itself: an unchanged VJP must not be reported as killed."""
    by_op = _workloads()
    for op in ("linear", "rmsnorm", "attention"):
        rule = RULES[op]
        orig = rule.vjp
        assert _killed(rule, lambda c, g, need: orig(c, g, need), by_op[op][:2]) is False
