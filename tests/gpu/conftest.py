"""pytest config for GPU kernel tests: skip without CUDA/triton, print the error table at the end."""

from __future__ import annotations

import json
import os
from pathlib import Path

try:
    import torch
    import triton  # noqa: F401

    HAVE_GPU = torch.cuda.is_available()
except ImportError:
    HAVE_GPU = False

if not HAVE_GPU:
    collect_ignore_glob = ["test_*.py"]


def pytest_terminal_summary(terminalreporter):
    if not HAVE_GPU:
        return
    from kernel_check import _RESULTS

    if not _RESULTS:
        return
    tr = terminalreporter
    tr.section("gradsmith kernel errors vs fp64 (max |err| / max |ref|)")
    tr.write_line(f"{'kernel':<14}{'dtype':<10}{'tensor':<8}{'kernel err':>12}{'eager err':>12}"
                  f"{'worst k/bound':>15}{'cases':>7}")
    for (k, dt, what), r in sorted(_RESULTS.items()):
        tr.write_line(f"{k:<14}{dt:<10}{what:<8}{r['kernel']:>12.2e}{r['eager']:>12.2e}"
                      f"{r['worst_ratio']:>15.3f}{r['n']:>7}")
    out = os.environ.get("GRADSMITH_ERR_JSON")
    if out:
        Path(out).write_text(json.dumps([{"kernel": k, "dtype": dt, "tensor": w, **r}
                                         for (k, dt, w), r in sorted(_RESULTS.items())], indent=1))
