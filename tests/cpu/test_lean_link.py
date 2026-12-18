"""The Lean theorem every rule cites must exist in the built Lean project (checked by Lean itself)."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from gradsmith.rules import RULES

LEAN_DIR = Path(__file__).resolve().parents[2] / "lean"
LAKE = shutil.which("lake") or os.path.expanduser("~/.elan/bin/lake")

# theorems cited conditionally by lean_for() overrides
EXTRA = {"Gradsmith.Rules.scale_isVJP", "Gradsmith.Rules.geluTanh_isVJP"}
# rules that knowingly have no Lean proof yet (shown as NO LEAN PROOF in generated code)
UNPROVEN = {"aten", "view_as_complex", "view_as_real"}  # aten = constant-only ops, no gradient
# proven only pointwise (x > 0, b != 0), so not covered by the program-level theorem
POINTWISE = {"rsqrt": "Gradsmith.Rules.rsqrtPos_isVJPAt", "div": "Gradsmith.Rules.divP_isVJPAt"}


def cited() -> set[str]:
    return {r.lean_theorem for r in RULES.values() if r.lean_theorem} | EXTRA


def test_unproven_set_is_exact():
    assert {op for op, r in RULES.items() if r.lean_theorem is None} == UNPROVEN


@pytest.mark.skipif(not (LEAN_DIR / ".lake").exists() or not Path(LAKE).exists(), reason="Lean project not built")
def test_cited_theorems_exist(tmp_path):
    src = "import Gradsmith\n" + "".join(f"#check @{t}\n" for t in sorted(cited()))
    f = tmp_path / "Link.lean"
    f.write_text(src)
    res = subprocess.run([LAKE, "env", "lean", str(f)], cwd=LEAN_DIR, capture_output=True, text=True, timeout=600)
    assert res.returncode == 0, res.stdout + res.stderr
    for t in cited():
        assert t in res.stdout, f"{t} missing from Lean output"
