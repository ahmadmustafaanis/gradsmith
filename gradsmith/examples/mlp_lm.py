"""A small language model and a hand-written ``forward_backward`` for it, in the style of an
agent-written training step: no autograd, explicit stash, one recompute trick.

    tokens -> embed -> L x [x + W2(silu(W1 n) * W3 n), n = rmsnorm(x)] -> rmsnorm -> head -> CE
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class MLPConfig:
    vocab: int = 64
    dim: int = 32
    hidden: int = 64
    layers: int = 2
    eps: float = 1e-5


class RMSNorm(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class Block(nn.Module):
    def __init__(self, c: MLPConfig):
        super().__init__()
        self.norm = RMSNorm(c.dim, c.eps)
        self.w1 = nn.Linear(c.dim, c.hidden, bias=False)
        self.w3 = nn.Linear(c.dim, c.hidden, bias=False)
        self.w2 = nn.Linear(c.hidden, c.dim, bias=False)

    def forward(self, x):
        n = self.norm(x)
        return x + self.w2(F.silu(self.w1(n)) * self.w3(n))


class MLPLM(nn.Module):
    def __init__(self, c: MLPConfig = MLPConfig()):
        super().__init__()
        self.c = c
        self.embed = nn.Embedding(c.vocab, c.dim)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.layers))
        self.norm = RMSNorm(c.dim, c.eps)
        self.head = nn.Linear(c.dim, c.vocab, bias=False)
        g = torch.Generator().manual_seed(0)
        with torch.no_grad():
            for p in self.parameters():
                p.copy_(torch.randn(p.shape, generator=g) * (0.2 if p.dim() > 1 else 0.1) + (1.0 if p.dim() == 1 else 0.0))

    def forward(self, tokens, targets):
        x = self.embed(tokens)
        for b in self.blocks:
            x = b(x)
        logits = self.head(self.norm(x))
        return F.cross_entropy(logits.flatten(0, 1), targets.flatten())


# ---------------------------------------------------------------- hand-written training step


def _rmsnorm_fwd(x, w, eps):
    r = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)  # stash only the inverse rms
    return x * r * w, r


def _rmsnorm_bwd(g, x, r, w):
    gw = g * w
    dx = r * gw - x * (r ** 3) * (gw * x).mean(-1, keepdim=True)
    dw = (g * x * r).flatten(0, -2).sum(0)
    return dx, dw


def forward_backward(params: dict[str, torch.Tensor], tokens, targets, *, eps: float = 1e-5):
    """One step without autograd: returns (loss, {name: grad})."""
    P, grads, stash = params, {}, []
    B, T = tokens.shape
    L = sum(1 for k in P if k.endswith(".w1.weight"))

    # ---- forward, stashing what backward needs (silu(a) is recomputed, not stored)
    x = P["embed.weight"][tokens]
    for i in range(L):
        n, r = _rmsnorm_fwd(x, P[f"blocks.{i}.norm.weight"], eps)
        a = n @ P[f"blocks.{i}.w1.weight"].T
        b = n @ P[f"blocks.{i}.w3.weight"].T
        h = F.silu(a) * b
        stash.append((x, r, n, a, b, h))
        x = x + h @ P[f"blocks.{i}.w2.weight"].T
    nf, rf = _rmsnorm_fwd(x, P["norm.weight"], eps)
    logits = nf @ P["head.weight"].T
    z = logits.reshape(B * T, -1)
    lse = torch.logsumexp(z, -1)
    loss = (lse - z.gather(1, targets.reshape(-1, 1)).squeeze(1)).mean()

    # ---- backward
    dz = torch.softmax(z, -1)
    dz[torch.arange(B * T), targets.reshape(-1)] -= 1
    dlogits = (dz / (B * T)).reshape(B, T, -1)
    grads["head.weight"] = dlogits.reshape(B * T, -1).T @ nf.reshape(B * T, -1)
    dx, grads["norm.weight"] = _rmsnorm_bwd(dlogits @ P["head.weight"], x, rf, P["norm.weight"])
    for i in reversed(range(L)):
        xi, r, n, a, b, h = stash[i]
        w2 = P[f"blocks.{i}.w2.weight"]
        grads[f"blocks.{i}.w2.weight"] = dx.reshape(B * T, -1).T @ h.reshape(B * T, -1)
        dh = dx @ w2
        s = torch.sigmoid(a)
        da = dh * b * s * (1 + a * (1 - s))
        db = dh * a * s
        w1, w3 = P[f"blocks.{i}.w1.weight"], P[f"blocks.{i}.w3.weight"]
        grads[f"blocks.{i}.w1.weight"] = da.reshape(B * T, -1).T @ n.reshape(B * T, -1)
        grads[f"blocks.{i}.w3.weight"] = db.reshape(B * T, -1).T @ n.reshape(B * T, -1)
        dn = da @ w1 + db @ w3
        dxi, grads[f"blocks.{i}.norm.weight"] = _rmsnorm_bwd(dn, xi, r, P[f"blocks.{i}.norm.weight"])
        dx = dx + dxi  # residual
    grads["embed.weight"] = torch.zeros_like(P["embed.weight"]).index_add_(0, tokens.reshape(-1), dx.reshape(B * T, -1))
    return loss, grads
