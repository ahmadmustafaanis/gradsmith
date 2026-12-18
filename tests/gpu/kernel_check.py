"""Error-checking helpers for GPU kernel tests (run on a CUDA box, e.g. `tyer`).

Tolerance rule (no magic epsilons): for every output and gradient,

    err(kernel) ≤ 2 · err(eager PyTorch, same dtype) + floor

where err(t) = max |t − ref₆₄| and ref₆₄ is a float64 autograd reference (computed on the CPU)
from the *same* (already dtype-rounded) inputs, so input quantization is not counted.

The floor is 4 fp32 unit roundoffs (4·2⁻²⁴ ≈ 2.4e-7) times the output's natural magnitude:
max|ref₆₄|, or, where an output is a sum of terms that cancel, the magnitude of those terms
(passed as ``natural`` by the test, e.g. max r·|w⊙dy| for RMSNorm dx, or |v|·(1 + Σ|q||k|/√d)
for attention outputs, whose fp32 score error scales with Σ|q||k|). Without it, two fp32
results that are both at rounding-noise level would be compared 2× against each other, which
is a coin flip. The floor is far below one bf16 ulp, so bf16 comparisons are unaffected.
"""

from __future__ import annotations

import importlib
import json
import os
import sys
import types
from collections import defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# The kernels do not depend on the rest of gradsmith. If the core package is mid-edit and its
# __init__ fails to import, load gradsmith.kernels on its own so kernel tests stay independent.
try:
    importlib.import_module("gradsmith.kernels")
except Exception:  # pragma: no cover - only when the core package is broken
    for name in [m for m in sys.modules if m == "gradsmith" or m.startswith("gradsmith.")]:
        del sys.modules[name]
    pkg = types.ModuleType("gradsmith")
    pkg.__path__ = [str(ROOT / "gradsmith")]
    sys.modules["gradsmith"] = pkg
    importlib.import_module("gradsmith.kernels")

DTYPES = [torch.float32, torch.bfloat16]
# GRADSMITH_HYP_MULT=10 runs 10× more Hypothesis examples per test (a thorough sweep).
HYP_MULT = int(os.environ.get("GRADSMITH_HYP_MULT", "1"))
FLOOR = 4 * 2.0**-24
_RESULTS: dict[tuple[str, str, str], dict] = defaultdict(
    lambda: {"kernel": 0.0, "eager": 0.0, "worst_ratio": 0.0, "n": 0}
)


def dtype_name(dt: torch.dtype) -> str:
    return str(dt).replace("torch.", "")


def check(kernel_name: str, what: str, dtype: torch.dtype, out, eager, ref, natural: float | None = None,
          stored_floor: float = 0.0):
    """Assert the 2×-eager rule for one tensor and record the errors for the summary.

    ``stored_floor`` (absolute, default 0) is for an intermediate that eager and the kernel must
    both store in ``dtype`` but may round to different neighbours (e.g. bf16 logits from two
    cuBLAS GEMMs of different sizes); it is one rounding of that intermediate.
    """
    ref = ref.detach().to(device=out.device, dtype=torch.float64)
    k_err = (out.detach().double() - ref).abs().max().item()
    e_err = (eager.detach().double() - ref).abs().max().item()
    s = ref.abs().max().item()
    nat = max(s, natural or 0.0) or 1.0
    s = s or nat
    floor = FLOOR * nat + stored_floor
    bound = 2.0 * e_err + floor
    rec = _RESULTS[(kernel_name, dtype_name(dtype), what)]
    rec["kernel"] = max(rec["kernel"], k_err / s)
    rec["eager"] = max(rec["eager"], e_err / s)
    rec["worst_ratio"] = max(rec["worst_ratio"], k_err / bound)
    rec["n"] += 1
    assert torch.isfinite(out).all(), f"{kernel_name}/{what}: non-finite kernel output"
    assert k_err <= bound, (
        f"{kernel_name}/{what} [{dtype_name(dtype)}]: kernel err {k_err:.3e} > 2×eager {e_err:.3e} "
        f"+ floor {floor:.1e} (|ref|max {s:.3e}, natural {nat:.3e})"
    )


def make(shape, dtype, scale=1.0, gen=None):
    """Random tensor in ``dtype`` on CUDA (drawn in fp64, then rounded)."""
    t = torch.randn(shape, dtype=torch.float64, generator=gen) * scale
    return t.to(device="cuda", dtype=dtype)


def leaf(t: torch.Tensor, dtype=None) -> torch.Tensor:
    return t.detach().to(dtype or t.dtype).clone().requires_grad_(True)


def r64(t: torch.Tensor) -> torch.Tensor:
    """fp64 copy on the CPU. References run on the CPU on purpose: torch 2.6.0+cu124's CUDA
    fp64 softmax/log_softmax returns wrong values for odd row lengths 513..529 on sm_86."""
    return t.detach().to(device="cpu", dtype=torch.float64)


def ref_leaf(t: torch.Tensor) -> torch.Tensor:
    return r64(t).requires_grad_(True)
