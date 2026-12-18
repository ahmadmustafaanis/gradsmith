"""Full training-step benchmark: forward + backward (no optimizer) of whole models on one GPU.

Variants, all on the same weights and tokens:
  eager      PyTorch autograd, the model's own code
  compile    torch.compile(model) + autograd
  gradsmith  generated raw backward, PyTorch ops only
  triton     generated raw backward with the fused Triton kernels (kernels="triton")

Also re-checks the gradients of the triton variant:
  fp32: normwise relative error of every parameter gradient vs eager autograd
  bf16: error vs an fp32 autograd reference on the same bf16-rounded weights, divided by eager
        bf16's own error (≤ 2 passes, the same rule as the kernel tests)

Usage (one model per process, so memory starts clean):
  python scripts/bench_step.py --model llama3_1b --dtype bfloat16
Results are merged into results/step_bench.json.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import platform
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

import gradsmith
from gradsmith import zoo

OUT = Path(__file__).resolve().parents[1] / "results" / "step_bench.json"


def _hf_from_pretrained(name, layers=None):
    from transformers import AutoModelForCausalLM

    hf = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32, attn_implementation="sdpa").eval()
    if layers:
        hf.model.layers = hf.model.layers[:layers]
        hf.config.num_hidden_layers = layers
    return zoo.LossWrapper(hf, "hf")


def _hf_from_config(name, layers):
    from transformers import AutoConfig, AutoModelForCausalLM

    cfg = AutoConfig.from_pretrained(name)
    cfg.num_hidden_layers = layers
    cfg._attn_implementation = "sdpa"
    torch.manual_seed(0)
    hf = AutoModelForCausalLM.from_config(cfg).eval()
    return zoo.LossWrapper(zoo.randomize_(hf, 0, std=0.02), "hf")


def _llama4_scout_1l():
    from transformers import Llama4ForCausalLM, Llama4TextConfig

    cfg = Llama4TextConfig(num_hidden_layers=1, interleave_moe_layer_step=1)  # Scout dims, chunk 8192
    cfg._attn_implementation = "sdpa"
    torch.manual_seed(0)
    hf = Llama4ForCausalLM(cfg).eval()
    return zoo.LossWrapper(zoo.randomize_(hf, 0, std=0.02), "hf")


# name -> (label, note, factory, batch, seq, vocab, ignore_index)
MODELS = {
    "gpt2": ("GPT-2 124M (nanoGPT code)", "openai-community/gpt2 weights", lambda: zoo.nanogpt_pretrained("gpt2").eval(),
             8, 1024, 50257, -1),
    "llama3_1b": ("Llama 3.2 1B", "meta-llama/Llama-3.2-1B weights, full model",
                  lambda: _hf_from_pretrained("meta-llama/Llama-3.2-1B"), 4, 1024, 128256, -100),
    "mistral7b_4l": ("Mistral 7B, 4 layers", "Mistral-7B-v0.1 config, 4 of 32 layers, random weights",
                     lambda: _hf_from_config("mistralai/Mistral-7B-v0.1", 4), 2, 2048, 32000, -100),
    "llama4_scout_1l": ("Llama 4 Scout, 1 MoE layer", "Scout config (16 experts + shared), 1 layer, random weights",
                        _llama4_scout_1l, 1, 2048, 202048, -100),
}


def _rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-30)).item()


def _time(step, iters):
    times, peaks = [], []
    for i in range(iters + 2):
        torch.cuda.synchronize()
        gc.collect()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        t = time.perf_counter()
        out = step()
        torch.cuda.synchronize()
        dt = time.perf_counter() - t
        del out
        if i >= 2:  # first two calls warm up (and compile, for torch.compile / triton)
            times.append(dt)
            peaks.append(torch.cuda.max_memory_allocated() - base)
    return statistics.median(times), max(peaks)


def _grads(model, inputs):
    params = dict(model.named_parameters())
    loss = model(*inputs)
    return loss, dict(zip(params, torch.autograd.grad(loss, list(params.values()))))


def run(name, dtype, iters):
    label, note, factory, B, S, V, ii = MODELS[name]
    dev = torch.device("cuda")
    model = factory().to(device=dev, dtype=dtype)
    g = torch.Generator().manual_seed(0)
    tok = torch.randint(0, V, (B, S), generator=g).to(dev)
    tgt = torch.randint(0, V, (B, S), generator=g).to(dev)
    tgt[0, :8] = ii
    inputs = (tok, tgt)
    params = dict(model.named_parameters())
    row = dict(model=name, label=label, note=note, dtype=str(dtype).removeprefix("torch."), batch=B, seq=S,
               params=sum(p.numel() for p in {id(p): p for p in params.values()}.values()))

    # gradients of both gradsmith variants (all on the CPU), checked before any timing
    got = {}
    for v in ("triton", "gradsmith"):
        t0 = time.perf_counter()
        cm = gradsmith.compile(model, inputs, kernels="triton" if v == "triton" else None)
        row[f"compile_s_{v}"] = time.perf_counter() - t0
        outs, saved = cm.forward(*inputs)
        if v == "triton":
            row["kernels"] = {k.removeprefix("triton:"): n for k, n in cm.raised.items() if k.startswith("triton:")}
            row["causal_mask_flags"] = sorted({bool(f) for k, f in saved.items() if k.endswith("__causal")})
        row[f"loss_{v}"] = outs[0].item()
        got[v] = {k: t.detach().float().cpu() for k, t in cm.backward(saved).items()}
        del cm, outs, saved
        gc.collect()
        torch.cuda.empty_cache()
    loss_e, eager = _grads(model, inputs)
    row["loss_eager"] = loss_e.item()
    eager = {k: t.float().cpu() for k, t in eager.items()}
    del loss_e
    gc.collect()
    torch.cuda.empty_cache()
    for v, g in got.items():
        if dtype == torch.float32:
            errs = {k: _rel(g[k], eager[k]) for k in eager}
            row[f"max_rel_err_vs_eager_{v}"] = max(errs.values())
            row[f"median_rel_err_vs_eager_{v}"] = statistics.median(errs.values())
    if dtype != torch.float32:
        try:
            ref_model = copy.deepcopy(model).float()
            _, ref = _grads(ref_model, inputs)
            ref = {k: t.cpu() for k, t in ref.items()}
            del ref_model
            for v, g in got.items():
                ratios = {k: _rel(g[k], ref[k]) / max(_rel(eager[k], ref[k]), 1e-3) for k in ref}
                worst = max(ratios, key=ratios.get)
                row[f"bf16_err_ratio_max_{v}"] = ratios[worst]
                row[f"bf16_err_ratio_median_{v}"] = statistics.median(ratios.values())
                row[f"bf16_worst_param_{v}"] = worst
            del ref
        except torch.OutOfMemoryError:
            for v, g in got.items():
                row[f"max_rel_diff_vs_eager_bf16_{v}"] = max(_rel(g[k], eager[k]) for k in eager)
            row["note"] += "; fp32 reference did not fit, compared with eager bf16 only"
    del eager, got
    gc.collect()
    torch.cuda.empty_cache()

    variants = {
        "eager": lambda: _grads(model, inputs),
        "gradsmith": None,
        "triton": None,
        "compile": None,
    }
    times, mems = {}, {}
    for v in variants:
        try:
            if v == "eager":
                step = variants["eager"]
            elif v == "compile":
                cmod = torch.compile(model)
                step = lambda: _grads(cmod, inputs)  # noqa: E731
            else:
                cm = gradsmith.compile(model, inputs, kernels="triton" if v == "triton" else None)
                step = lambda cm=cm: cm.value_and_grad(*inputs)  # noqa: E731
            times[v], mems[v] = _time(step, iters)
        except Exception as e:  # report, don't hide: torch.compile on some HF models can fail
            times[v], mems[v] = None, None
            row.setdefault("errors", {})[v] = f"{type(e).__name__}: {str(e)[:200]}"
        step = cm = cmod = None
        gc.collect()
        torch.cuda.empty_cache()
        torch._dynamo.reset()
    row["step_ms"] = {k: (t * 1e3 if t else None) for k, t in times.items()}
    row["peak_mb"] = {k: (m / 2**20 if m else None) for k, m in mems.items()}
    print(json.dumps(row), flush=True)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODELS), required=True)
    ap.add_argument("--dtype", choices=["float32", "bfloat16"], required=True)
    ap.add_argument("--iters", type=int, default=10)
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    row = run(args.model, getattr(torch, args.dtype), args.iters)
    OUT.parent.mkdir(exist_ok=True)
    data = json.loads(OUT.read_text()) if OUT.exists() else {"rows": []}
    data["rows"] = [r for r in data["rows"] if (r["model"], r["dtype"]) != (row["model"], row["dtype"])] + [row]
    data["env"] = dict(when=datetime.now(timezone.utc).isoformat(timespec="seconds"), host=platform.node(),
                       gpu=torch.cuda.get_device_name(0), torch=torch.__version__)
    import triton
    import transformers

    data["env"].update(triton=triton.__version__, transformers=transformers.__version__, tf32=False)
    OUT.write_text(json.dumps(data, indent=1))


if __name__ == "__main__":
    main()
