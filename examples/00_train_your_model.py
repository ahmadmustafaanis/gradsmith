"""Bring your own model: gradsmith writes its backward pass, you train with it. CPU, a few seconds.

    uv run python examples/00_train_your_model.py

1. define a model whose forward returns the loss;
2. gradsmith.compile writes forward() + backward() as plain PyTorch, into a file you keep;
3. train with that file: no autograd, no loss.backward(), no gradsmith at training time.
"""

import importlib.util
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

import gradsmith


# 1. your model: anything built from standard layers; forward returns a scalar loss
class SpiralNet(nn.Module):
    def __init__(self, hidden=64, classes=3):
        super().__init__()
        self.fc1 = nn.Linear(2, hidden)
        self.norm = nn.LayerNorm(hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.out = nn.Linear(hidden, classes)

    def logits(self, x):
        h = F.gelu(self.norm(self.fc1(x)))
        return self.out(F.gelu(self.fc2(h)))

    def forward(self, x, y):
        return F.cross_entropy(self.logits(x), y)


def spirals(n, classes=3, seed=0):
    """n points on `classes` interleaved spiral arms: not linearly separable."""
    g = torch.Generator().manual_seed(seed)
    y = torch.randint(0, classes, (n,), generator=g)
    r = torch.rand(n, generator=g)
    theta = 4 * r + y * 2 * math.pi / classes + 0.2 * torch.randn(n, generator=g)
    return torch.stack([r * theta.cos(), r * theta.sin()], 1), y


torch.manual_seed(0)
model = SpiralNet()
x, y = spirals(512)

# 2. generate the backward pass and save it: one file, nothing but torch
cm = gradsmith.compile(model, (x, y))  # traced at these shapes: batches must be 512 points
cm.emit("raw_spiralnet.py")
print(f"wrote raw_spiralnet.py ({len(cm.source.splitlines())} lines)")

# 3. train with the generated file alone
spec = importlib.util.spec_from_file_location("raw_spiralnet", "raw_spiralnet.py")
raw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(raw)

params = dict(model.named_parameters())
buffers = dict(model.named_buffers())
opt = torch.optim.Adam(model.parameters(), lr=1e-2)
for step in range(301):
    xb, yb = spirals(512, seed=step + 1)                        # a fresh batch each step
    outs, saved = raw.forward(params, buffers, [xb, yb])        # loss, plus what backward needs
    grads = raw.backward(saved, [torch.ones(())])               # d loss / d every parameter
    for name, p in params.items():
        p.grad = grads[name]
    opt.step()
    if step % 50 == 0:
        print(f"step {step:3d}  loss {outs[0].item():.3f}")

with torch.no_grad():
    xt, yt = spirals(512, seed=10_000)
    acc = (model.logits(xt).argmax(1) == yt).float().mean().item()
print(f"held-out accuracy: {acc:.1%}")

# the generated gradients are autograd's gradients
loss = model(x, y)
ref = dict(zip(params, torch.autograd.grad(loss, list(params.values()))))
_, saved = raw.forward(params, buffers, [x, y])
grads = raw.backward(saved, [torch.ones(())])
worst = max(((grads[n] - ref[n]).norm() / ref[n].norm()).item() for n in params)
print(f"max relative difference vs autograd: {worst:.1e}")
