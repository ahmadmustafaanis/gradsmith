"""Official nanoGPT / Llama 3 / Llama 4 / Mistral code at reduced size, every feature switched on."""

from __future__ import annotations

import importlib.util

import pytest
import torch

import gradsmith
from gradsmith import zoo

HAVE_HF = importlib.util.find_spec("transformers") is not None
HAVE_NANOGPT = (zoo.NANOGPT / "model.py").exists()

# HF RMSNorm / loss upcast to float32 internally, so float64 runs are only fp32-exact there
TOL = {"nanogpt": {torch.float64: 1e-12, torch.float32: 1e-4}, "hf": {torch.float64: 1e-5, torch.float32: 1e-4}}
EXPECT_FUSED = {"nanogpt": set(), "llama3": {"rmsnorm", "rope", "swiglu"}, "mistral": {"rmsnorm", "rope", "swiglu"},
                "llama4": {"rmsnorm", "swiglu"}}


def _skip(name):
    if name == "nanogpt" and not HAVE_NANOGPT:
        pytest.skip("nanoGPT not cloned into third_party/")
    if name != "nanogpt" and not HAVE_HF:
        pytest.skip("transformers not installed (uv sync --group models)")


def rel_errors(name, dtype, seed=0, seq=12):
    torch.manual_seed(seed)
    m = zoo.randomize_(zoo.SMALL[name]().eval(), seed).to(dtype)
    tok = torch.randint(0, 97, (2, seq))
    tgt = torch.randint(0, 97, (2, seq))
    tgt[0, 3] = -1 if name == "nanogpt" else -100
    cm = gradsmith.compile(m, (tok, tgt))
    loss, grads = cm.value_and_grad(tok, tgt)
    ref = m(tok, tgt)
    params = dict(m.named_parameters())
    ref_g = torch.autograd.grad(ref, list(params.values()), allow_unused=True)
    errs = {}
    for (k, _), r in zip(params.items(), ref_g):
        if r is not None:
            errs[k] = ((grads[k] - r).norm() / r.norm().clamp_min(1e-30)).item()
        else:
            assert k not in grads
    return cm, abs(loss.item() - ref.item()), errs


@pytest.mark.parametrize("name", sorted(zoo.SMALL))
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_zoo_model(name, dtype):
    _skip(name)
    cm, dloss, errs = rel_errors(name, dtype)
    tol = TOL["nanogpt" if name == "nanogpt" else "hf"][dtype]
    assert dloss < tol
    assert max(errs.values()) < tol, max(errs.items(), key=lambda kv: kv[1])
    if dtype == torch.float32:
        assert EXPECT_FUSED[name] <= set(cm.raised), cm.raised
