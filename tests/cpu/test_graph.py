"""Layers 2-3: whole-model gradients over randomly drawn Llama configurations."""

from __future__ import annotations

import torch
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from gradsmith.examples.tiny_llama import LlamaConfig, TinyLlama

from .helpers import check_against_autograd, check_finite_differences


@st.composite
def llama_configs(draw):
    n_kv = draw(st.sampled_from([1, 2, 3]))
    group = draw(st.sampled_from([1, 2, 4]))
    head_dim = draw(st.sampled_from([2, 4, 6, 8]))
    n_heads = n_kv * group
    cfg = LlamaConfig(
        vocab_size=draw(st.integers(2, 50)),
        dim=n_heads * head_dim,
        n_layers=draw(st.integers(1, 3)),
        n_heads=n_heads,
        n_kv_heads=n_kv,
        ffn_dim=draw(st.integers(1, 40)),
        max_seq_len=16,
        norm_eps=draw(st.sampled_from([1e-6, 1e-5, 1e-2])),
        tie_embeddings=draw(st.booleans()),
    )
    batch = draw(st.integers(1, 3))
    seq = draw(st.integers(1, 9))
    seed = draw(st.integers(0, 2**16))
    ignore_some = draw(st.booleans())
    return cfg, batch, seq, seed, ignore_some


def _model_and_inputs(cfg, batch, seq, seed, ignore_some):
    g = torch.Generator().manual_seed(seed)
    m = TinyLlama(cfg)
    m.reset_parameters(seed)
    tok = torch.randint(0, cfg.vocab_size, (batch, seq), generator=g)
    tgt = torch.randint(0, cfg.vocab_size, (batch, seq), generator=g)
    if ignore_some and batch * seq > 1:
        tgt[0, 0] = -100
    return m, (tok, tgt)


@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(llama_configs())
def test_llama_matches_autograd(case):
    m, inputs = _model_and_inputs(*case)
    cm = check_against_autograd(m, inputs, rtol=1e-9, atol=1e-11)
    # with default shapes every architectural pattern must have been recovered
    assert {"rmsnorm", "rope", "swiglu", "attention", "cross_entropy"} <= {n.op for n in cm.graph.nodes}


@settings(max_examples=8, deadline=None)
@given(llama_configs())
def test_llama_unfused_matches_autograd(case):
    m, inputs = _model_and_inputs(*case)
    check_against_autograd(m, inputs, fuse=False, rtol=1e-9, atol=1e-11)


@settings(max_examples=8, deadline=None)
@given(llama_configs())
def test_llama_finite_differences(case):
    m, inputs = _model_and_inputs(*case)
    check_finite_differences(m, inputs, n_dirs=2)


def test_fused_and_unfused_agree():
    cfg = LlamaConfig()
    m, inputs = _model_and_inputs(cfg, 2, 8, 0, True)
    from .helpers import compile_and_grads

    _, _, _, g1 = compile_and_grads(m.double(), inputs, fuse=True)
    _, _, _, g2 = compile_and_grads(m.double(), inputs, fuse=False)
    assert g1.keys() == g2.keys()
    for k in g1:
        torch.testing.assert_close(g1[k], g2[k], rtol=1e-10, atol=1e-12)


def test_float32_close_to_float64():
    """Generated code in float32 stays within PyTorch's own float32 error vs the float64 truth."""
    cfg = LlamaConfig(n_layers=2)
    m, inputs = _model_and_inputs(cfg, 2, 16, 3, False)
    from .helpers import compile_and_grads

    truth = {k: v for k, v in compile_and_grads(m.double(), inputs)[3].items()}
    m32 = m.float()
    _, _, _, ours = compile_and_grads(m32, inputs)
    loss = m32(*inputs)
    ref = dict(zip([n for n, _ in m32.named_parameters()], torch.autograd.grad(loss, list(m32.parameters()))))
    for k in truth:
        e_ours = (ours[k].double() - truth[k]).abs().max().item()
        e_torch = (ref[k].double() - truth[k]).abs().max().item()
        assert e_ours <= 4 * e_torch + 1e-6, f"{k}: ours {e_ours:.2e} vs torch {e_torch:.2e}"
