"""The only helpers generated code imports besides torch."""

import torch


def sum_to(g: torch.Tensor, shape: tuple[int, ...]) -> torch.Tensor:
    """Adjoint of broadcasting ``shape`` up to ``g.shape``: sum over the broadcast dimensions."""
    shape = tuple(shape)
    if g.shape == shape:
        return g
    lead = g.dim() - len(shape)
    dims = list(range(lead)) + [lead + i for i, s in enumerate(shape) if s == 1 and g.shape[lead + i] != 1]
    out = g.sum(dims, keepdim=True) if dims else g
    return out.reshape(shape)


def lastc(t: torch.Tensor) -> torch.Tensor:
    """``t`` with a contiguous last dimension (what the attention kernel requires)."""
    return t if t.stride(-1) == 1 else t.contiguous()


def causal_mask_ok(mask: torch.Tensor, t: int, s: int) -> bool:
    """True iff an SDPA attention mask is exactly causal for every batch and head.

    Boolean masks must equal tril(ones(t, s)). Additive masks must be 0 on and below the diagonal
    and -inf or the dtype's lowest value above it (Hugging Face uses finfo.min), which softmax
    turns into an exact 0, the same as the kernel's causal skip. One host sync per mask.
    """
    if t != s or mask.shape[-2:] != (t, s):
        return False
    keep = torch.ones(t, s, dtype=torch.bool, device=mask.device).tril()
    if mask.dtype == torch.bool:
        return bool((mask == keep).all())
    lo = torch.finfo(mask.dtype).min
    blocked = (mask == float("-inf")) | (mask == lo)
    return bool(torch.where(keep, mask == 0, blocked).all())
