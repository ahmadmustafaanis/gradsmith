"""Opt in to the fused Triton kernels (CUDA GPU + `pip install gradsmith[triton]`).

    python examples/03_fused_kernels.py
"""

import time

import torch

import gradsmith
from gradsmith.examples.tiny_llama import LlamaConfig, TinyLlama

model = TinyLlama(LlamaConfig(vocab_size=32000, dim=1024, n_heads=16, n_kv_heads=4, ffn_dim=2816,
                              n_layers=4, max_seq_len=1024)).cuda().to(torch.bfloat16)
tokens = torch.randint(0, 32000, (4, 1024), device="cuda")
targets = torch.randint(0, 32000, (4, 1024), device="cuda")

plain = gradsmith.compile(model, (tokens, targets))                    # PyTorch ops only
fused = gradsmith.compile(model, (tokens, targets), kernels="triton")  # + fused kernels
print("kernels used:", {k: v for k, v in fused.raised.items() if k.startswith("triton:")})


def bench(step):
    for _ in range(3):
        step()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(10):
        step()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / 10 * 1e3


def eager():
    loss = model(tokens, targets)
    return torch.autograd.grad(loss, list(model.parameters()))


print(f"eager autograd   {bench(eager):.1f} ms/step")
print(f"gradsmith plain  {bench(lambda: plain.value_and_grad(tokens, targets)):.1f} ms/step")
print(f"gradsmith fused  {bench(lambda: fused.value_and_grad(tokens, targets)):.1f} ms/step")
