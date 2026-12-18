"""Shared checks: generated backward vs autograd, and vs finite differences (autograd-free)."""

from __future__ import annotations

import torch

import gradsmith


def _cotangents(outs, gen):
    return [torch.randn(o.shape, dtype=o.dtype, generator=gen) for o in outs]


_TRACE_CACHE: dict = {}


def compile_and_grads(model, inputs, *, fuse=True, seed=0, cache_key=None):
    """``cache_key`` reuses the exported graph (the mutation tests re-run codegen thousands of times).

    ``fuse="linear_ce"`` = fused patterns plus the linear + cross-entropy rewrite (reference code).
    """
    gen = torch.Generator().manual_seed(seed)
    kw = dict(fuse=True, kernels="reference") if fuse == "linear_ce" else dict(fuse=fuse)
    if cache_key is None:
        cm = gradsmith.compile(model, inputs, **kw)
    else:
        if (cache_key, fuse) not in _TRACE_CACHE:
            _TRACE_CACHE[(cache_key, fuse)] = gradsmith.api.trace(model, inputs, **kw)
        cm = gradsmith.api.from_graph(model, *_TRACE_CACHE[(cache_key, fuse)])
    outs, saved = cm.forward(*inputs)
    cots = _cotangents(outs, gen)
    grads = cm.backward(saved, cots)
    return cm, outs, cots, grads


def check_against_autograd(model, inputs, *, fuse=True, rtol=1e-10, atol=1e-12, seed=0, cache_key=None):
    """float64: generated grads must equal autograd's to ~machine precision."""
    model = model.double()
    cm, outs, cots, grads = compile_and_grads(model, inputs, fuse=fuse, seed=seed, cache_key=cache_key)
    ref_outs = model(*inputs)
    ref_outs = ref_outs if isinstance(ref_outs, tuple) else (ref_outs,)
    for o, r in zip(outs, ref_outs):
        torch.testing.assert_close(o, r, rtol=rtol, atol=atol)
    params = dict(model.named_parameters())
    ref = torch.autograd.grad(ref_outs, list(params.values()), cots, allow_unused=True)
    for (name, _), r in zip(params.items(), ref):
        if r is None:
            assert name not in grads or grads[name] is None, f"{name}: spurious gradient"
            continue
        assert name in grads, f"{name}: gradient missing"
        torch.testing.assert_close(grads[name], r, rtol=rtol, atol=atol, msg=lambda m: f"{name}: {m}")
    return cm


def check_finite_differences(model, inputs, *, fuse=True, eps=1e-6, n_dirs=3, seed=0, rtol=1e-6, cache_key=None):
    """Directional derivative of <cot, f(θ)> via central differences of the *generated* forward,
    compared with <grad, v>. Uses no autograd at all."""
    model = model.double()
    cm, outs, cots, grads = compile_and_grads(model, inputs, fuse=fuse, seed=seed, cache_key=cache_key)
    gen = torch.Generator().manual_seed(seed + 1)
    params = dict(model.named_parameters())

    def objective():
        o, _ = cm.forward(*inputs)
        return sum((oi * ci).sum() for oi, ci in zip(o, cots)).item()

    for _ in range(n_dirs):
        dirs = {n: torch.randn(p.shape, dtype=p.dtype, generator=gen) for n, p in params.items()}
        with torch.no_grad():
            for n, p in params.items():
                p.add_(eps * dirs[n])
            up = objective()
            for n, p in params.items():
                p.sub_(2 * eps * dirs[n])
            down = objective()
            for n, p in params.items():
                p.add_(eps * dirs[n])
        fd = (up - down) / (2 * eps)
        analytic = sum((grads[n] * dirs[n]).sum().item() for n in params if grads.get(n) is not None)
        assert abs(fd - analytic) <= rtol * max(1.0, abs(fd)) + 1e-7, f"FD {fd} vs analytic {analytic}"
    return cm
