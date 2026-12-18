"""Fused, autograd-free Triton kernels for a Llama-style block (forward + backward pairs).

Each op is a pair of plain functions that take and return tensors; nothing here records an
autograd graph. GEMMs stay on cuBLAS (torch.matmul).
"""

from .attention import attention_bwd, attention_fwd
from .linear_ce import linear_ce_bwd, linear_ce_fwd
from .rmsnorm import add_rmsnorm_bwd, add_rmsnorm_fwd, rmsnorm_bwd, rmsnorm_fwd
from .rope import rope_bwd, rope_fwd
from .swiglu import swiglu_bwd, swiglu_fwd

__all__ = [
    "add_rmsnorm_bwd", "add_rmsnorm_fwd", "attention_bwd", "attention_fwd",
    "linear_ce_bwd", "linear_ce_fwd", "rmsnorm_bwd", "rmsnorm_fwd",
    "rope_bwd", "rope_fwd", "swiglu_bwd", "swiglu_fwd",
]
