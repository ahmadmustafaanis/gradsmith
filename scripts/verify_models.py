"""Verify gradsmith's generated backward against PyTorch autograd on real architectures.

Usage (on the GPU box, with HF_HUB_CACHE pointing at a disk with space):
    python scripts/verify_models.py --suite small        # official code, reduced size, fp64 + fp32
    python scripts/verify_models.py --suite pretrained   # real checkpoints, fp32 on GPU
Results are appended to results/verification.json.
"""

from __future__ import annotations

import argparse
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
from gradsmith.rules import Ctx, get_rule

OUT = Path(__file__).resolve().parents[1] / "results" / "verification.json"


def _sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()


def lean_coverage(cm):
    """Fraction of differentiable nodes whose rule cites a Lean theorem, and the ops that do not."""
    diff = [n for n in cm.graph.nodes if n.op != "aten"]
    missing = sorted({n.op for n in diff if get_rule(n.op).lean_for(Ctx(n, cm.graph)) is None})
    covered = sum(get_rule(n.op).lean_for(Ctx(n, cm.graph)) is not None for n in diff)
    return covered / max(1, len(diff)), missing


def verify(label, model, tokens, targets, *, timing=True, note=""):
    dev = tokens.device
    params = dict(model.named_parameters())
    n_params = sum(p.numel() for p in {id(p): p for p in params.values()}.values())
    t0 = time.perf_counter()
    cm = gradsmith.compile(model, (tokens, targets))
    t_compile = time.perf_counter() - t0

    def ours():
        outs, saved = cm.forward(tokens, targets)
        g = cm.backward(saved)
        return outs[0], g

    def ref():
        loss = model(tokens, targets)
        return loss, torch.autograd.grad(loss, list(params.values()), allow_unused=True)

    loss_o, g_o = ours()
    g_o = {k: v.detach() for k, v in g_o.items()}
    loss_r, g_r = ref()
    errs = {}
    for (k, _), r in zip(params.items(), g_r):
        if r is None:
            continue
        errs[k] = ((g_o[k].double() - r.double()).norm() / r.double().norm().clamp_min(1e-300)).item()
    del g_r
    worst_k = max(errs, key=errs.get)

    times = {}
    if timing:
        for name, fn in (("gradsmith", ours), ("autograd", ref)):
            ts = []
            for i in range(4):
                _sync(dev)
                t = time.perf_counter()
                out = fn()
                _sync(dev)
                if i:
                    ts.append(time.perf_counter() - t)
                del out
            times[name] = statistics.median(ts)
    cov, missing = lean_coverage(cm)
    row = dict(
        label=label, note=note, dtype=str(next(iter(params.values())).dtype).removeprefix("torch."), device=str(dev),
        params=n_params, tokens=list(tokens.shape), nodes=len(cm.graph.nodes), fused=cm.raised,
        loss_gradsmith=loss_o.item(), loss_autograd=loss_r.item(), loss_abs_diff=abs(loss_o.item() - loss_r.item()),
        max_rel_err=errs[worst_k], worst_param=worst_k, median_rel_err=statistics.median(errs.values()),
        n_grads=len(errs), lean_node_coverage=cov, ops_without_lean_proof=missing, compile_s=t_compile,
        step_s=times, generated_lines=len(cm.source.splitlines()),
    )
    print(json.dumps(row), flush=True)
    del cm, g_o
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return row


def tokens_for(vocab, batch, seq, dev, ignore):
    g = torch.Generator().manual_seed(0)
    tok = torch.randint(0, vocab, (batch, seq), generator=g)
    tgt = torch.randint(0, vocab, (batch, seq), generator=g)
    tgt[0, :3] = ignore
    return tok.to(dev), tgt.to(dev)


def suite_small(dev):
    rows = []
    for name in sorted(zoo.SMALL):
        ignore = -1 if name == "nanogpt" else -100
        for dtype, d in ((torch.float64, torch.device("cpu")), (torch.float32, dev)):
            m = zoo.randomize_(zoo.SMALL[name]().eval(), 0).to(dtype=dtype, device=d)
            tok, tgt = tokens_for(97, 2, 12, d, ignore)
            rows.append(verify(f"{name} (official code, small config)", m, tok, tgt, timing=False,
                               note="random weights; every architectural feature enabled"))
    return rows


def _truncate_hf(model, n_layers):
    model.model.layers = model.model.layers[:n_layers]
    model.config.num_hidden_layers = n_layers
    if getattr(model.config, "layer_types", None):
        model.config.layer_types = model.config.layer_types[:n_layers]
    return model


def suite_pretrained(dev, which):
    from transformers import AutoModelForCausalLM, Llama4ForCausalLM, Llama4TextConfig

    rows = []
    if "nanogpt" in which:
        m = zoo.nanogpt_pretrained("gpt2").eval().to(dev)
        tok, tgt = tokens_for(50257, 4, 256, dev, -1)
        rows.append(verify("nanoGPT + GPT-2 124M weights", m, tok, tgt, note="openai-community/gpt2, full model"))
        del m
    if "llama3" in which:
        hf = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-3.2-1B", torch_dtype=torch.float32,
                                                  attn_implementation="sdpa").eval().to(dev)
        tok, tgt = tokens_for(hf.config.vocab_size, 2, 256, dev, -100)
        rows.append(verify("Llama 3.2 1B", zoo.LossWrapper(hf, "hf"), tok, tgt,
                           note="meta-llama/Llama-3.2-1B, full model (16 layers, tied embeddings)"))
        del hf
    if "mistral" in which:
        hf = AutoModelForCausalLM.from_pretrained("mistralai/Mistral-7B-v0.1", torch_dtype=torch.float32,
                                                  attn_implementation="sdpa").eval()
        hf = _truncate_hf(hf, 4).to(dev)
        gc.collect()
        tok, tgt = tokens_for(hf.config.vocab_size, 2, 256, dev, -100)
        rows.append(verify("Mistral 7B v0.1 (first 4 layers)", zoo.LossWrapper(hf, "hf"), tok, tgt,
                           note="mistralai/Mistral-7B-v0.1 weights, truncated to 4 of 32 layers to fit fp32 + 2 grad copies"))
        del hf
    if "llama4" in which:
        cfg = Llama4TextConfig(num_hidden_layers=1, interleave_moe_layer_step=1, attention_chunk_size=16)
        cfg._attn_implementation = "sdpa"
        torch.manual_seed(0)
        hf = Llama4ForCausalLM(cfg).eval()
        zoo.randomize_(hf, 0, std=0.02)
        d = torch.device("cpu")
        tok, tgt = tokens_for(cfg.vocab_size, 1, 40, d, -100)
        rows.append(verify("Llama 4 Scout dimensions (1 MoE layer, random weights)", zoo.LossWrapper(hf, "hf"), tok, tgt,
                           note="weights gated (no access); Scout config: d=5120, 16 experts + shared, vocab 202048, "
                                "chunked attention (chunk 16 < seq 40); CPU fp32 for memory"))
        del hf
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=["small", "pretrained"], required=True)
    ap.add_argument("--models", default="nanogpt,llama3,mistral,llama4")
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    rows = suite_small(dev) if args.suite == "small" else suite_pretrained(dev, args.models.split(","))
    env = dict(when=datetime.now(timezone.utc).isoformat(timespec="seconds"), host=platform.node(),
               gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, torch=torch.__version__)
    try:
        import transformers

        env["transformers"] = transformers.__version__
    except ImportError:
        pass
    OUT.parent.mkdir(exist_ok=True)
    data = json.loads(OUT.read_text()) if OUT.exists() else {}
    # merge by label so a partial rerun (--models ...) replaces only its own rows
    key = lambda r: (r["label"], r["dtype"], r["device"])  # noqa: E731
    old = {key(r): r for r in data.get(args.suite, {}).get("rows", [])}
    order = list(old) + [key(r) for r in rows if key(r) not in old]
    old.update({key(r): r for r in rows})
    data[args.suite] = dict(env=env, rows=[old[k] for k in order])
    OUT.write_text(json.dumps(data, indent=1))


if __name__ == "__main__":
    main()
