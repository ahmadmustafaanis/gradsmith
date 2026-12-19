"""gradsmith.check (numeric mode) on a hand-written backward and on broken copies of it."""

import importlib.util
import inspect
import sys
import tempfile
from pathlib import Path

import pytest
import torch

import gradsmith
import gradsmith.examples.mlp_lm as mlp
from gradsmith.examples.mlp_lm import MLPLM, forward_backward

SRC = inspect.getsource(mlp)


def _inputs():
    g = torch.Generator().manual_seed(1)
    return torch.randint(0, 64, (2, 8), generator=g), torch.randint(0, 64, (2, 8), generator=g)


_TMP = Path(tempfile.mkdtemp(prefix="gradsmith_mutants_"))


def _mutant(old: str, new: str):
    """forward_backward from a copy of mlp_lm.py with one edit, saved as a real file."""
    assert SRC.count(old) == 1, old
    path = _TMP / f"mutant_{abs(hash((old, new)))}.py"
    path.write_text(SRC.replace(old, new))
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = mod  # dataclasses look their module up
    spec.loader.exec_module(mod)
    return mod.forward_backward


def test_correct_backward_passes():
    rep = gradsmith.check(forward_backward, MLPLM(), _inputs())
    assert rep.ok, str(rep)
    assert all(p.rel_error < 1e-12 for p in rep.params)
    assert "CORRECT" in str(rep)


# (description, old, new, parameters expected to be reported wrong; None = "some")
MUTANTS = [
    ("rmsnorm sign", "dx = r * gw - x", "dx = r * gw + x", None),
    ("rmsnorm drops r**3", "(r ** 3)", "(r ** 2)", None),
    ("silu derivative", "(1 + a * (1 - s))", "(1 + (1 - s))", None),
    ("forgot residual", "dx = dx + dxi", "dx = dxi", None),
    ("mean not sum", "(dz / (B * T))", "dz", None),
    ("swapped w1/w3", "dn = da @ w1 + db @ w3", "dn = da @ w3 + db @ w1", None),
    ("transpose", "grads[\"head.weight\"] = dlogits.reshape(B * T, -1).T @ nf.reshape(B * T, -1)",
     "grads[\"head.weight\"] = (nf.reshape(B * T, -1).T @ dlogits.reshape(B * T, -1)).T * 1.0001", {"head.weight"}),
    ("tiny scale bug", "dw = (g * x * r)", "dw = 1.000001 * (g * x * r)", None),
]


@pytest.mark.parametrize("desc,old,new,expected", MUTANTS, ids=[m[0] for m in MUTANTS])
def test_broken_backward_is_caught(desc, old, new, expected):
    rep = gradsmith.check(_mutant(old, new), MLPLM(), _inputs())
    assert not rep.ok, desc
    wrong = {p.name for p in rep.wrong}
    if expected is not None:
        assert wrong == expected, (desc, wrong)
    # the finite-difference check on the user's own loss agrees wherever the gradient is wrong
    assert all(p.fd_rel_error > 1e-7 for p in rep.wrong if p.problem == "wrong"), str(rep)
    # and the report points at the edited line
    bug_line = SRC.replace(old, new)[: SRC.index(old)].count("\n") + 1
    assert bug_line in {ln for _, ln, _ in rep.suspects}, (desc, bug_line, rep.suspects)
    assert f":{bug_line} " in str(rep)


def test_missing_and_misshaped_gradients():
    def fb(params, *inputs):
        loss, g = forward_backward(params, *inputs)
        del g["embed.weight"]
        g["head.weight"] = g["head.weight"].T
        return loss, g

    rep = gradsmith.check(fb, MLPLM(), _inputs())
    problems = {p.name: p.problem for p in rep.wrong}
    assert problems == {"embed.weight": "missing", "head.weight": "shape [32, 64]"}


def test_wrong_loss_is_reported():
    def fb(params, *inputs):
        loss, g = forward_backward(params, *inputs)
        return loss * 2, g

    rep = gradsmith.check(fb, MLPLM(), _inputs())
    assert not rep.ok and "loss differs" in str(rep)


def test_autograd_inside_is_not_allowed():
    def fb(params, tokens, targets):
        p = {k: v.requires_grad_() for k, v in params.items()}
        m = MLPLM().double()
        loss = torch.func.functional_call(m, p, (tokens, targets))
        loss.backward()
        return loss, {k: v.grad for k, v in p.items()}

    with pytest.raises(RuntimeError):
        gradsmith.check(fb, MLPLM(), _inputs())


def test_exact_zero_gradient_is_not_a_false_alarm():
    """One token: attention's q/k weights get exactly zero gradient, the reference ~1e-16 noise.

    Found when checking agent-written Llama backward passes, which return an exact 0 there.
    """
    from gradsmith.examples.tiny_llama import LlamaConfig, TinyLlama

    cfg = LlamaConfig(tie_embeddings=True)
    tok = torch.randint(0, cfg.vocab_size, (1, 1), generator=torch.Generator().manual_seed(0))
    m64 = TinyLlama(cfg).double()
    ref = gradsmith.compile(m64, (tok, tok))

    def fb(params, tokens, targets):
        with torch.no_grad():
            for n, p in m64.named_parameters():
                p.copy_(params[n])
        loss, grads = ref.value_and_grad(tokens, targets)
        return loss, {n: torch.zeros_like(g) if g.norm() < 1e-12 else g for n, g in grads.items()}

    rep = gradsmith.check(fb, TinyLlama(cfg), (tok, tok))
    assert rep.ok, str(rep)


# ------------------------------------------------------------------ lean=True

from gradsmith.check_lean import LEAN_DIR  # noqa: E402


def _lean_ready() -> bool:
    import shutil

    lake = shutil.which("lake") or Path.home() / ".elan/bin/lake"
    return Path(lake).exists() and (LEAN_DIR / ".lake/build/lib/lean/Gradsmith/Check/Program.olean").exists()


lean = pytest.mark.skipif(not _lean_ready(), reason="needs Lean and a built lean/ project (lake build)")


@lean
def test_lean_proves_the_hand_written_backward():
    rep = gradsmith.check(forward_backward, MLPLM(), _inputs(), lean=True)
    assert rep.lean.proven, str(rep)
    assert bool(rep) and "CORRECT and PROVEN" in str(rep)
    assert len(rep.lean.segments) == 16
    assert "theorem grad_correct" in rep.lean.file.read_text()


@lean
def test_lean_proves_a_differently_factored_backward():
    fb = _mutant("dx = r * gw - x * (r ** 3) * (gw * x).mean(-1, keepdim=True)",
                 "dx = r * (gw - x * (r * r) * (gw * x).mean(-1, keepdim=True))")
    rep = gradsmith.check(fb, MLPLM(), _inputs(), lean=True)
    assert rep.lean.proven, str(rep)


@lean
def test_lean_rejects_a_bug_the_numeric_check_cannot_see():
    # the branch never fires on these inputs, so every number matches; the math is still wrong
    old, new = "db = dh * a * s", "db = torch.where(a > 50, torch.zeros_like(a), dh * a * s)"
    rep = gradsmith.check(_mutant(old, new), MLPLM(), _inputs(), lean=True)
    assert rep.ok and not bool(rep), str(rep)
    assert rep.lean.status == "not proven"
    failed = [(s.op, s.forward_ok, s.backward_ok) for s in rep.lean.segments if not (s.forward_ok and s.backward_ok)]
    assert failed == [("swiglu", True, False), ("swiglu", True, False)], failed
    bug_line = SRC[: SRC.index(old)].count("\n") + 1
    assert all(bug_line in {ln for _, ln in s.user_lines} for s in rep.lean.segments if s.backward_ok is False)
    assert "NOT PROVEN" in str(rep)


def test_lean_is_skipped_when_the_numbers_are_wrong():
    rep = gradsmith.check(_mutant("dx = r * gw - x", "dx = r * gw + x"), MLPLM(), _inputs(), lean=True)
    assert not rep.ok and rep.lean.status == "unsupported" and "no proof exists" in str(rep)


def test_lean_reports_ops_it_cannot_translate():
    fb = _mutant("s = torch.sigmoid(a)", "s = torch.sigmoid(a) + 0 * torch.erf(a)")
    rep = gradsmith.check(fb, MLPLM(), _inputs(), lean=True)
    assert rep.ok and rep.lean.status == "unsupported" and "erf" in rep.lean.message, str(rep)
    assert "proof not attempted" in str(rep)
