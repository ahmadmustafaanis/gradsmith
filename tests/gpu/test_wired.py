"""The real Triton kernels wired into whole generated models (gradsmith.compile(kernels="triton")).

fp32: every parameter gradient matches autograd (normwise relative error ≤ 1e-4).
bf16: against an fp32 autograd reference from the same bf16 weights, every gradient's error is
at most 2× eager bf16 autograd's own error (+ a floor of 1e-3, a quarter of a bf16 ulp).
Also checks that the kernel path was really taken (call sites in the source, runtime mask flags).
"""

from __future__ import annotations

import importlib.util

import pytest
import torch

import gradsmith
from gradsmith import zoo
from gradsmith.examples.tiny_llama import LlamaConfig, TinyLlama

HAVE_HF = importlib.util.find_spec("transformers") is not None


def _rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-30)).item()


def _make(name):
    torch.manual_seed(0)
    if name == "tiny":
        m = TinyLlama(LlamaConfig(vocab_size=1000, dim=256, n_heads=4, n_kv_heads=2, ffn_dim=384, n_layers=2, max_seq_len=128))
        V, seq, ii = 1000, 128, -100
    else:
        if name == "nanogpt" and not (zoo.NANOGPT / "model.py").exists() or name != "nanogpt" and not HAVE_HF:
            pytest.skip("model code not available")
        m = zoo.randomize_(zoo.SMALL[name]())
        V, seq, ii = 97, 32, (-1 if name == "nanogpt" else -100)
    tok = torch.randint(0, V, (2, seq), device="cuda")
    tgt = torch.randint(0, V, (2, seq), device="cuda")
    tgt[0, -3:] = ii
    return m.cuda(), (tok, tgt)


def _autograd(model, inputs):
    loss = model(*inputs)
    params = dict(model.named_parameters())
    return loss, dict(zip(params, torch.autograd.grad(loss, list(params.values()))))


MODELS = ["tiny", "nanogpt", "llama3", "mistral", "llama4"]


@pytest.mark.parametrize("name", MODELS)
def test_wired_fp32(name):
    model, inputs = _make(name)
    cm = gradsmith.compile(model, inputs, kernels="triton")
    assert cm.source.count("K.") >= 2 and "triton:linear_ce" in cm.raised
    outs, saved = cm.forward(*inputs)
    grads = cm.backward(saved)
    ref_loss, ref = _autograd(model, inputs)
    assert abs(outs[0].item() - ref_loss.item()) <= 1e-5 * abs(ref_loss.item())
    for n, r in ref.items():
        assert _rel(grads[n], r) <= 1e-4, f"{n}: {_rel(grads[n], r):.2e}"
    flags = {k: v for k, v in saved.items() if k.endswith("__causal")}
    if name == "mistral":  # sliding window 5 < 32 tokens: must fall back
        assert flags and not any(flags.values())
    if name in ("llama3", "tiny"):
        assert all(flags.values())


@pytest.mark.parametrize("name", MODELS)
def test_wired_bf16(name):
    model, inputs = _make(name)
    model = model.to(torch.bfloat16)
    cm = gradsmith.compile(model, inputs, kernels="triton")
    assert any(k.startswith("triton:") for k in cm.raised)
    _, grads = cm.value_and_grad(*inputs)
    _, eager = _autograd(model, inputs)
    ref_model = model.float()  # same bf16-rounded weights, fp32 math
    _, ref = _autograd(ref_model, inputs)
    worst = []
    for n, r in ref.items():
        e_gs, e_ag = _rel(grads[n], r), _rel(eager[n], r)
        worst.append((e_gs / max(e_ag, 1e-3), n, e_gs, e_ag))
        assert e_gs <= 2 * e_ag + 1e-3, f"{n}: gradsmith {e_gs:.2e} vs eager bf16 {e_ag:.2e}"
    print(f"\n{name} bf16 worst ratio: {max(worst)}")
