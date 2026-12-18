"""kernels="triton": which nodes get kernels, and that the generated kernel code is wired right.

The real kernels need CUDA (tests/gpu); here ``gradsmith.kernels`` is swapped for CPU stand-ins
with the same signatures (fake_kernels.py), and float64 is admitted, so the generated code can be
compared with autograd to machine precision.
"""

from __future__ import annotations

import builtins
import sys

import pytest
import torch

import gradsmith
from gradsmith import kernel_select, zoo
from gradsmith.autodiff import differentiate
from gradsmith.codegen.python import emit
from gradsmith.examples.tiny_llama import LlamaConfig, TinyLlama
from gradsmith.runtime import causal_mask_ok

from . import fake_kernels
from .helpers import check_against_autograd, check_finite_differences
from .test_zoo import HAVE_HF, HAVE_NANOGPT


def _tiny(**kw):
    cfg = dict(vocab_size=23, dim=64, n_heads=4, n_kv_heads=2, ffn_dim=48, n_layers=2)
    cfg.update(kw)
    return TinyLlama(LlamaConfig(**cfg))


TOK = torch.tensor([[1, 5, 2, 7, 3, 3, 9, 4], [2, 2, 8, 1, 0, 6, 5, 22]])
TGT = torch.tensor([[5, 2, 7, 3, 3, -100, 4, 1], [2, 8, 1, 0, 6, 5, 22, -100]])


@pytest.fixture
def fake(monkeypatch):
    import gradsmith as pkg

    monkeypatch.setitem(sys.modules, "gradsmith.kernels", fake_kernels)
    monkeypatch.setattr(pkg, "kernels", fake_kernels, raising=False)
    monkeypatch.setattr(kernel_select, "KERNEL_DTYPES", kernel_select.KERNEL_DTYPES + (torch.float64,))
    fake_kernels.CALLS.clear()
    return fake_kernels.CALLS


def test_marks_every_kernel_op_in_a_llama():
    _, raised = gradsmith.api.trace(_tiny().float(), (TOK, TGT), kernels="triton")
    assert raised["linear_ce"] == 1
    assert {k: v for k, v in raised.items() if k.startswith("triton:")} == {
        "triton:rmsnorm": 5, "triton:rope": 4, "triton:swiglu": 2, "triton:attention": 2, "triton:linear_ce": 1}


def test_float64_and_odd_head_dims_stay_on_pytorch():
    _, raised = gradsmith.api.trace(_tiny().double(), (TOK, TGT), kernels="triton")
    assert not any(k.startswith("triton:") for k in raised)
    _, raised = gradsmith.api.trace(_tiny(dim=48, n_heads=4, n_kv_heads=2).float(), (TOK, TGT), kernels="triton")
    assert "triton:attention" not in raised  # head dim 12 is not a power of two


def test_generated_kernel_code_is_valid_python():
    g, _ = gradsmith.api.trace(_tiny().float(), (TOK, TGT), kernels="triton")
    src = emit(g, differentiate(g, [v.name for v in g.params()]))
    builtins.compile(src, "<kernel code>", "exec")
    assert "from gradsmith import kernels as K" in src and "K.attention_bwd(" in src


@pytest.mark.parametrize("tie", [False, True])
def test_reference_linear_ce_matches_autograd(tie):
    """The linear + cross-entropy rewrite with PyTorch code (no kernels), incl. ignored targets."""
    m = _tiny(tie_embeddings=tie)
    check_against_autograd(m, (TOK, TGT), fuse="linear_ce")
    check_finite_differences(m, (TOK, TGT), fuse="linear_ce")
    assert any(n.op == "linear_ce" for n in gradsmith.api.trace(m.double(), (TOK, TGT), kernels="reference")[0].nodes)


def _kernel_grads(model, inputs):
    model = model.double()
    cm = gradsmith.compile(model, inputs, kernels="triton")
    loss, grads = cm.value_and_grad(*inputs)
    ref_loss = model(*inputs)
    params = dict(model.named_parameters())
    ref = torch.autograd.grad(ref_loss, list(params.values()))
    return cm, loss, ref_loss, grads, dict(zip(params, ref))


@pytest.mark.parametrize("tie", [False, True])
def test_kernel_wiring_tiny_llama(fake, tie):
    cm, loss, ref_loss, grads, ref = _kernel_grads(_tiny(tie_embeddings=tie), (TOK, TGT))
    torch.testing.assert_close(loss, ref_loss, rtol=1e-12, atol=0)
    for name, r in ref.items():
        torch.testing.assert_close(grads[name], r, rtol=1e-10, atol=1e-12, msg=lambda m: f"{name}: {m}")
    for k in ("rmsnorm", "rope", "swiglu", "attention", "linear_ce"):
        assert fake[f"{k}_fwd"] > 0 and fake[f"{k}_bwd"] > 0, k


def _zoo(name, seq=12):
    torch.manual_seed(0)
    model = zoo.randomize_(zoo.SMALL[name]()).double()
    tok = torch.randint(0, 97, (2, seq))
    tgt = torch.randint(0, 97, (2, seq))
    tgt[0, -1] = -1 if name == "nanogpt" else -100
    return model, (tok, tgt)


@pytest.mark.parametrize("name", ["nanogpt", "llama3", "mistral", "llama4"])
def test_kernel_wiring_zoo(fake, name):
    if name == "nanogpt" and not HAVE_NANOGPT or name != "nanogpt" and not HAVE_HF:
        pytest.skip("model code not available")
    model, inputs = _zoo(name)
    cm, loss, ref_loss, grads, ref = _kernel_grads(model, inputs)
    # HF RMSNorm / loss upcast to float32 internally; the stand-in kernels compute in float64
    tol = 1e-10 if name == "nanogpt" else 1e-5
    torch.testing.assert_close(loss, ref_loss, rtol=tol, atol=0)
    for n, r in ref.items():
        err = ((grads[n] - r).norm() / r.norm().clamp_min(1e-30)).item()
        assert err < tol, f"{n}: {err:.2e}"
    assert fake.get("linear_ce_fwd") == 1
    src = cm.source
    if name == "llama3":  # causal mask: checked once, then the kernel
        assert src.count("causal_mask_ok(") == 1 and fake["attention_fwd"] == 2
        assert fake["rmsnorm_fwd"] == 5 and fake["rope_fwd"] == 4
    if name == "mistral":  # sliding window 5 < 12 tokens: the mask is not causal, reference path
        assert src.count("causal_mask_ok(") == 1 and "attention_fwd" not in fake
    if name == "nanogpt":  # is_causal=True, no mask: no runtime check
        assert "causal_mask_ok(" not in src and fake["attention_fwd"] == 2


def test_causal_mask_ok():
    T = 6
    tril = torch.ones(T, T, dtype=torch.bool).tril()
    assert causal_mask_ok(tril[None, None].expand(2, 1, T, T), T, T)
    assert not causal_mask_ok(tril & torch.ones(T, T, dtype=torch.bool).triu(-2), T, T)  # sliding window
    add = torch.zeros(T, T).masked_fill(~tril, torch.finfo(torch.float32).min)
    assert causal_mask_ok(add, T, T)
    assert causal_mask_ok(torch.zeros(T, T).masked_fill(~tril, float("-inf")), T, T)
    assert not causal_mask_ok(add.masked_fill(~tril, -1e4), T, T)  # not exactly zero after softmax
    assert not causal_mask_ok(tril, T, T + 1)


@pytest.mark.parametrize("approx", ["none", "tanh"])
def test_bf16_layernorm_gelu_round_once_like_torch(approx):
    """The bf16 code path of the LayerNorm / GELU rules (fp32 inside, one rounding, like torch's
    native kernels) agrees with autograd to bf16 precision. At this size per-op bf16 rounding
    would pass too; the drift it causes at GPT-2 scale is measured by scripts/bench_step.py."""

    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.ln = torch.nn.LayerNorm(64)

        def forward(self, x):
            return torch.nn.functional.gelu(self.ln(x), approximate=approx).float().pow(2).sum()

    torch.manual_seed(0)
    m = M()
    with torch.no_grad():
        m.ln.weight.normal_(1, 0.3), m.ln.bias.normal_(0, 0.3)
    m = m.to(torch.bfloat16)
    x = (torch.randn(4, 8, 64) * 3 + 1).to(torch.bfloat16)
    cm = gradsmith.compile(m, (x,))
    loss, grads = cm.value_and_grad(x)
    ref_loss = m(x)
    ref = dict(zip(dict(m.named_parameters()), torch.autograd.grad(ref_loss, list(m.parameters()))))
    torch.testing.assert_close(loss, ref_loss, rtol=1e-3, atol=0)
    for n, r in ref.items():  # a few bf16 roundings apart at most, not a per-op drift
        err = ((grads[n].float() - r.float()).norm() / r.float().norm()).item()
        assert err < 8e-3, f"{n}: {err:.2e}"


def test_plain_file_needs_only_torch(tmp_path, monkeypatch):
    """Default output is plain PyTorch: the emitted file runs with gradsmith not importable."""
    m = _tiny().double()
    src = gradsmith.generate(m, (TOK, TGT))
    assert "gradsmith" not in "\n".join(l for l in src.splitlines() if l.startswith(("import", "from")))
    monkeypatch.setitem(sys.modules, "gradsmith", None)  # any `import gradsmith...` now fails
    ns: dict = {}
    exec(builtins.compile(src, "raw.py", "exec"), ns)
    params = dict(m.named_parameters(remove_duplicate=False))
    buffers = dict(m.named_buffers(remove_duplicate=False))
    (loss,), saved = ns["forward"](params, buffers, [TOK, TGT])
    grads = ns["backward"](saved, [torch.ones((), dtype=torch.float64)])
    monkeypatch.delitem(sys.modules, "gradsmith")
    ref = torch.autograd.grad(m(TOK, TGT), list(m.parameters()))
    for (n, _), r in zip(m.named_parameters(), ref):
        torch.testing.assert_close(grads[n], r, rtol=1e-10, atol=1e-12)


def test_kernel_variant_is_opt_in_and_generates_without_triton():
    plain = gradsmith.generate(_tiny().float(), (TOK, TGT))
    fused = gradsmith.generate(_tiny().float(), (TOK, TGT), kernels="triton")
    assert "kernels as K" not in plain and "K." not in plain
    assert "from gradsmith import kernels as K" in fused and "K.rmsnorm_fwd(" in fused
    assert "triton" not in sys.modules  # generating the kernel variant never imports triton
