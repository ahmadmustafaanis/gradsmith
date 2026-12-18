"""Per-kernel fwd+bwd timing: eager PyTorch autograd vs torch.compile vs gradsmith Triton kernels.

Run on the GPU box:  python bench/kernels.py [--dtype bf16|fp32] [--json out.json]
Shapes are Llama-2-7B-like (hidden 4096, ffn 11008, 32 heads / 8 kv heads, head dim 128,
vocab 32000) at 8192 tokens (batch 4 × seq 2048), scaled down where fp32 would not fit.
Times are medians from triton.testing.do_bench (L2 flushed between reps); peak memory is the
extra memory allocated by one fwd+bwd call.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import triton

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    import gradsmith.kernels as gk
except Exception:  # core package mid-edit: load the kernels on their own
    import importlib
    import types

    for _m in [m for m in sys.modules if m == "gradsmith" or m.startswith("gradsmith.")]:
        del sys.modules[_m]
    _pkg = types.ModuleType("gradsmith")
    _pkg.__path__ = [str(Path(__file__).resolve().parents[1] / "gradsmith")]
    sys.modules["gradsmith"] = _pkg
    gk = importlib.import_module("gradsmith.kernels")


def rotate_half(x):
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


# ---------------------------------------------------------------- eager references (autograd)

def eager_rmsnorm(x, w):
    return F.rms_norm(x, (x.shape[-1],), w, 1e-6)


def eager_add_rmsnorm(x, res, w):
    h = x + res
    return F.rms_norm(h, (h.shape[-1],), w, 1e-6), h


def eager_swiglu(a, b):
    return F.silu(a) * b


def eager_rope(q, k, cos, sin):
    return q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin


def eager_attention(q, k, v):
    g = q.shape[1] // k.shape[1]
    return F.scaled_dot_product_attention(q, k.repeat_interleave(g, 1), v.repeat_interleave(g, 1), is_causal=True)


def eager_linear_ce(h, w, t):
    return F.cross_entropy(h @ w.t(), t)


# ---------------------------------------------------------------- gradsmith fwd+bwd

def gs_rmsnorm(x, w, dy):
    y, rstd = gk.rmsnorm_fwd(x, w, 1e-6)
    return gk.rmsnorm_bwd(dy, x, w, rstd)


def gs_add_rmsnorm(x, res, w, dy, dh):
    y, h, rstd = gk.add_rmsnorm_fwd(x, res, w, 1e-6)
    return gk.add_rmsnorm_bwd(dy, h, w, rstd, dh)


def gs_swiglu(a, b, do):
    gk.swiglu_fwd(a, b)
    return gk.swiglu_bwd(do, a, b)


def gs_rope(q, k, cos, sin, dq, dk):
    gk.rope_fwd(q, cos, sin), gk.rope_fwd(k, cos, sin)
    return gk.rope_bwd(dq, cos, sin), gk.rope_bwd(dk, cos, sin)


def gs_attention(q, k, v, do):
    o, lse = gk.attention_fwd(q, k, v)
    return gk.attention_bwd(do, q, k, v, o, lse)


def gs_linear_ce(h, w, t):
    loss, dh, dw = gk.linear_ce_fwd(h, w, t)
    return gk.linear_ce_bwd(1.0, dh, dw)


# ---------------------------------------------------------------- harness

def autograd_step(fn, inputs, grads):
    """fwd + bwd through autograd for leaf ``inputs`` (requires_grad) and output grads."""
    def step():
        for x in inputs:
            x.grad = None
        out = fn(*inputs)
        outs = out if isinstance(out, tuple) else (out,)
        torch.autograd.backward(outs, grads if grads else None)
    return step


def measure(step):
    step()
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    step()
    torch.cuda.synchronize()
    peak = (torch.cuda.max_memory_allocated() - base) / 2**20
    ms = triton.testing.do_bench(step, warmup=25, rep=200)
    return ms, peak


def cases(dt: torch.dtype):
    T = 8192 if dt == torch.bfloat16 else 4096
    B, S = (4, 2048) if dt == torch.bfloat16 else (2, 2048)
    dev = "cuda"
    r = lambda *s, scale=1.0: (torch.randn(*s, device=dev, dtype=dt) * scale)  # noqa: E731

    # rmsnorm
    x, w, dy = r(T, 4096), r(4096) + 1, r(T, 4096)
    yield ("rmsnorm", f"{T}x4096", eager_rmsnorm, [x, w], [dy], lambda: gs_rmsnorm(x, w, dy))
    # residual add + rmsnorm
    res, dh = r(T, 4096), r(T, 4096)
    yield ("add_rmsnorm", f"{T}x4096", eager_add_rmsnorm, [x, res, w], [dy, dh],
           lambda: gs_add_rmsnorm(x, res, w, dy, dh))
    # swiglu
    a, b, do = r(T, 11008), r(T, 11008), r(T, 11008)
    yield ("swiglu", f"{T}x11008", eager_swiglu, [a, b], [do], lambda: gs_swiglu(a, b, do))
    # rope (q and k, [B,H,S,D])
    q, k = r(B, 32, S, 128), r(B, 8, S, 128)
    dq, dk = r(B, 32, S, 128), r(B, 8, S, 128)
    inv = 1.0 / (10000 ** (torch.arange(0, 128, 2, device=dev, dtype=torch.float32) / 128))
    emb = torch.cat([torch.outer(torch.arange(S, device=dev, dtype=torch.float32), inv)] * 2, -1)
    cos, sin = emb.cos().to(dt), emb.sin().to(dt)
    yield ("rope", f"q{B}x32x{S}x128+k", lambda q_, k_: eager_rope(q_, k_, cos, sin), [q, k], [dq, dk],
           lambda: gs_rope(q, k, cos, sin, dq, dk))
    # attention, GQA 32/8
    v, dout = r(B, 8, S, 128), r(B, 32, S, 128)
    yield ("attention", f"B{B} H32/8 S{S} D128", eager_attention, [q, k, v], [dout],
           lambda: gs_attention(q, k, v, dout))
    # linear + CE
    hid, W = r(T, 4096), r(32000, 4096, scale=0.02)
    t = torch.randint(0, 32000, (T,), device=dev)
    yield ("linear_ce", f"{T}x4096 V32000", lambda h_, w_: eager_linear_ce(h_, w_, t), [hid, W], [],
           lambda: gs_linear_ce(hid, W, t))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp32"])
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    dt = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    torch.backends.cuda.matmul.allow_tf32 = False
    print(f"# {torch.cuda.get_device_name()} | torch {torch.__version__} | triton {triton.__version__} | {args.dtype}")
    rows = []
    for name, shape, eager_fn, inputs, grads, gs_step in cases(dt):
        leaves = [x.detach().clone().requires_grad_(True) for x in inputs]
        t_e, m_e = measure(autograd_step(eager_fn, leaves, grads))
        torch._dynamo.reset()
        compiled = torch.compile(eager_fn)
        t_c, m_c = measure(autograd_step(compiled, leaves, grads))
        t_g, m_g = measure(gs_step)
        rows.append(dict(kernel=name, shape=shape, eager_ms=t_e, compile_ms=t_c, gradsmith_ms=t_g,
                         speedup_eager=t_e / t_g, speedup_compile=t_c / t_g,
                         peak_mb_eager=m_e, peak_mb_compile=m_c, peak_mb_gradsmith=m_g))
        del leaves, compiled
        torch.cuda.empty_cache()

    hdr = (f"{'kernel':<12}{'shape':<22}{'eager ms':>10}{'compile ms':>12}{'gradsmith ms':>14}"
           f"{'vs eager':>10}{'vs compile':>12}{'peak MB e/c/g':>22}")
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        mem = f"{r['peak_mb_eager']:.0f}/{r['peak_mb_compile']:.0f}/{r['peak_mb_gradsmith']:.0f}"
        print(f"{r['kernel']:<12}{r['shape']:<22}{r['eager_ms']:>10.3f}{r['compile_ms']:>12.3f}"
              f"{r['gradsmith_ms']:>14.3f}{r['speedup_eager']:>9.2f}x{r['speedup_compile']:>11.2f}x{mem:>22}")
    if args.json:
        Path(args.json).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
