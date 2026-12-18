"""Real-world architectures, wrapped as ``loss = model(tokens, targets)`` for gradsmith.

* nanoGPT  - Karpathy's ``model.py`` (cloned into ``third_party/nanoGPT``; GPT-2 weights)
* llama3   - HF ``LlamaForCausalLM`` (Llama 3.x: GQA, llama3 RoPE scaling, tied or untied head)
* llama4   - HF ``Llama4ForCausalLM`` (Llama 4 text: MoE + shared expert, chunked attention,
             NoPE layers, QK L2-norm, attention temperature tuning, complex RoPE)
* mistral  - HF ``MistralForCausalLM`` (sliding-window attention)

``small(name)`` builds a reduced-size model with the *official* code path and every
architectural feature switched on; ``pretrained(name, ...)`` loads real checkpoint weights.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
NANOGPT = ROOT / "third_party" / "nanoGPT"


class LossWrapper(nn.Module):
    """Expose ``forward(tokens, targets) -> scalar loss`` for any of the zoo models."""

    def __init__(self, model: nn.Module, kind: str):
        super().__init__()
        self.model = model
        self.kind = kind

    def forward(self, tokens, targets):
        if self.kind == "nanogpt":
            _, loss = self.model(tokens, targets)
            return loss
        out = self.model(input_ids=tokens, labels=targets, use_cache=False)
        return out.loss


# ----------------------------------------------------------------------------- nanoGPT


def _nanogpt_module():
    if not (NANOGPT / "model.py").exists():
        raise FileNotFoundError(f"clone https://github.com/karpathy/nanoGPT into {NANOGPT}")
    if str(NANOGPT) not in sys.path:
        sys.path.insert(0, str(NANOGPT))
    import model as nanogpt_model  # type: ignore

    return nanogpt_model


def nanogpt_small():
    m = _nanogpt_module()
    cfg = m.GPTConfig(block_size=32, vocab_size=97, n_layer=2, n_head=4, n_embd=64, dropout=0.0, bias=True)
    return LossWrapper(m.GPT(cfg), "nanogpt")


def nanogpt_pretrained(model_type="gpt2"):
    m = _nanogpt_module()
    return LossWrapper(m.GPT.from_pretrained(model_type, dict(dropout=0.0)), "nanogpt")


# ----------------------------------------------------------------------------- Hugging Face


def _hf(cls_name: str, cfg):
    import transformers

    cfg._attn_implementation = "sdpa"
    model = getattr(transformers, cls_name)(cfg)
    return model


def llama3_small(tie=False):
    from transformers import LlamaConfig

    cfg = LlamaConfig(
        vocab_size=97, hidden_size=64, intermediate_size=96, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, max_position_embeddings=64, rope_theta=500000.0, tie_word_embeddings=tie,
        rope_scaling={"rope_type": "llama3", "factor": 32.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0,
                      "original_max_position_embeddings": 16},
    )
    return LossWrapper(_hf("LlamaForCausalLM", cfg), "hf")


def mistral_small():
    from transformers import MistralConfig

    cfg = MistralConfig(
        vocab_size=97, hidden_size=64, intermediate_size=96, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=1, max_position_embeddings=64, sliding_window=5, head_dim=16,
    )
    return LossWrapper(_hf("MistralForCausalLM", cfg), "hf")


def llama4_small():
    from transformers import Llama4TextConfig

    cfg = Llama4TextConfig(
        vocab_size=97, hidden_size=64, intermediate_size=48, intermediate_size_mlp=96, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, num_local_experts=4, num_experts_per_tok=1,
        interleave_moe_layer_step=2, attention_chunk_size=6, use_qk_norm=True, attn_temperature_tuning=True,
        floor_scale=4, attn_scale=0.1, max_position_embeddings=64, no_rope_layers=None,
        rope_scaling={"rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0,
                      "original_max_position_embeddings": 16},
        tie_word_embeddings=False,
    )
    return LossWrapper(_hf("Llama4ForCausalLM", cfg), "hf")


SMALL = {"nanogpt": nanogpt_small, "llama3": llama3_small, "llama4": llama4_small, "mistral": mistral_small}


def randomize_(model: nn.Module, seed: int = 0, std: float = 0.2) -> nn.Module:
    """Give every parameter (including norm weights) non-trivial values so no term vanishes."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.randn(p.shape, generator=g, dtype=torch.float64).to(p.dtype) * std + (1.0 if p.dim() == 1 else 0.0))
    return model
