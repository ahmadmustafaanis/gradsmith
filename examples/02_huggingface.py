"""A Hugging Face model (any Llama / Mistral / Llama 4 / GPT-2 style), and which Lean theorem covers each op.

    uv sync --group models && uv run python examples/02_huggingface.py
"""

import torch
from transformers import LlamaConfig, LlamaForCausalLM

import gradsmith
from gradsmith.zoo import LossWrapper

# a small random Llama so the example needs no download; from_pretrained(...) works the same
cfg = LlamaConfig(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                  num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64)
model = LossWrapper(LlamaForCausalLM(cfg), "hf")  # forward(tokens, labels) -> scalar loss
tokens = torch.randint(0, 128, (2, 16))

cm = gradsmith.compile(model, (tokens, tokens))
print("fused ops recovered from the graph:", cm.raised)  # e.g. {'rmsnorm': 5, 'rope': 4, 'swiglu': 2}

loss, grads = cm.value_and_grad(tokens, tokens)
print(f"loss {loss.item():.4f}, {len(grads)} parameter gradients")

for op, theorems in cm.proof_status().items():
    print(f"  {op:14} {', '.join(str(t) for t in theorems)}")
