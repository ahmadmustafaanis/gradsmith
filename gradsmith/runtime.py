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
