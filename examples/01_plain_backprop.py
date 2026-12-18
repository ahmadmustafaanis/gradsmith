"""Generate a plain-PyTorch backward for a model, then train with it. CPU is fine.

    uv run python examples/01_plain_backprop.py
"""

import torch

import gradsmith
from gradsmith.examples.tiny_llama import LlamaConfig, TinyLlama

torch.manual_seed(0)
model = TinyLlama(LlamaConfig(vocab_size=100, dim=64, n_heads=4, n_kv_heads=2, ffn_dim=128, n_layers=2))
tokens = torch.randint(0, 100, (4, 32))
targets = torch.randint(0, 100, (4, 32))

# 1. compile: torch.export -> IR -> hand-written-style forward() + backward()
cm = gradsmith.compile(model, (tokens, targets))

# 2. the code is yours: one file, nothing but torch
cm.emit("raw_tiny_llama.py")
print("wrote raw_tiny_llama.py:", len(cm.source.splitlines()), "lines")

# 3. use it in a training loop instead of loss.backward()
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
for step in range(5):
    loss, grads = cm.value_and_grad(tokens, targets)
    for name, p in model.named_parameters():
        p.grad = grads[name]
    opt.step()
    print(f"step {step}  loss {loss.item():.4f}")

# 4. same gradients as autograd
loss = model(tokens, targets)
ref = torch.autograd.grad(loss, list(model.parameters()))
_, grads = cm.value_and_grad(tokens, targets)
worst = max(((grads[n] - r).norm() / r.norm()).item() for (n, _), r in zip(model.named_parameters(), ref))
print(f"max relative difference vs autograd: {worst:.1e}")
