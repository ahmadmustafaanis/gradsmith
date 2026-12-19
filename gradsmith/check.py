"""``gradsmith.check``: is a hand-written (or agent-written) backward pass correct?

The contract for the code under test::

    def forward_backward(params: dict[str, Tensor], *inputs) -> tuple[Tensor, dict[str, Tensor]]:
        ...   # explicit forward, stash, explicit backward; no autograd
        return loss, grads          # grads[name] has the shape of params[name]

``params`` is keyed like ``model.named_parameters()``, and ``model(*inputs)`` must return the
same scalar loss. Two independent checks run in float64:

* **reference**: every gradient is compared with gradsmith's own generated backward, whose
  rules are proven in Lean;
* **finite differences**: directional derivatives of *your* loss, per parameter, so the verdict
  on a wrong gradient never rests on gradsmith alone.

``lean=True`` additionally proves, in Lean over the reals, that your backward is the true gradient
(see ``gradsmith.check_lean`` for exactly what is proven); it needs the repo's ``lean/`` project built.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Callable

import torch

FB = Callable[..., tuple[torch.Tensor, dict[str, torch.Tensor]]]


@dataclass
class ParamCheck:
    name: str
    shape: tuple[int, ...]
    rel_error: float = float("nan")  # ‖yours − reference‖ / ‖reference‖, worst over trials
    fd_rel_error: float = float("nan")  # directional derivative mismatch of your own loss
    worst_index: tuple[int, ...] | None = None
    yours: float = float("nan")  # value at worst_index
    reference: float = float("nan")
    problem: str = ""  # missing, shape, nan, wrong; "" when fine

    @property
    def ok(self) -> bool:
        return not self.problem


@dataclass
class CheckReport:
    ok: bool
    loss_error: float
    params: list[ParamCheck]
    trials: int
    notes: list[str] = field(default_factory=list)
    lean: object | None = None  # gradsmith.check_lean.LeanReport when lean=True
    suspects: list[tuple[str, int, str]] = field(default_factory=list)  # (file, line, variable)

    def __bool__(self) -> bool:
        """Numerically correct, and proven too when ``lean=True`` was asked for."""
        return self.ok and (self.lean is None or self.lean.proven)

    @property
    def wrong(self) -> list[ParamCheck]:
        return [p for p in self.params if not p.ok]

    def __str__(self) -> str:
        n = len(self.params)
        if not self.ok:
            head = "WRONG"
        elif self.lean is None:
            head = "CORRECT"
        elif self.lean.proven:
            head = "CORRECT and PROVEN"
        elif self.lean.status == "not proven":
            head = "NOT PROVEN (numerically correct on the sampled inputs, but Lean rejects it)"
        else:
            head = "CORRECT (numerically); proof not attempted"
        lines = [f"gradsmith.check: {head}  ({n - len(self.wrong)}/{n} gradients match, "
                 f"{self.trials} random trials, float64)"]
        lines.append(f"  loss vs model: relative error {self.loss_error:.1e}")
        if self.wrong:
            lines.append("  wrong gradients:")
            for p in self.wrong:
                where = f" at {list(p.worst_index)}: yours {p.yours:.6g}, true {p.reference:.6g}" if p.worst_index else ""
                lines.append(f"    {p.name} {list(p.shape)}: {p.problem}, rel. error {p.rel_error:.1e}, "
                             f"finite differences {p.fd_rel_error:.1e}{where}")
        else:
            worst = max(self.params, key=lambda p: p.rel_error)
            lines.append(f"  worst gradient: {worst.name}, rel. error {worst.rel_error:.1e} "
                         f"(finite differences {max(p.fd_rel_error for p in self.params):.1e})")
        if self.suspects:
            import linecache
            import os

            lines.append("  the bug is in one of these lines (values feeding only wrong gradients):")
            for f, ln, var in self.suspects:
                src = linecache.getline(f, ln).strip()
                lines.append(f"    {os.path.basename(f)}:{ln}  {src}")
        lines += [f"  note: {s}" for s in self.notes]
        if self.lean is not None:
            lines.append(str(self.lean))
        return "\n".join(lines)


def _to64(x):
    return x.to(torch.float64) if isinstance(x, torch.Tensor) and x.is_floating_point() else x


def _call(fb: FB, params, inputs):
    with torch.no_grad():
        out = fb({k: v.detach().clone() for k, v in params.items()}, *inputs)
    if not (isinstance(out, tuple) and len(out) == 2 and isinstance(out[1], dict)):
        raise TypeError("forward_backward must return (loss, {param name: grad})")
    return out


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return ((a - b).norm() / b.norm().clamp_min(1e-300)).item()


def _fd(fb: FB, params, inputs, name, grad, gen, eps=1e-6) -> float:
    """|central difference − ⟨grad, v⟩| for a random unit direction v in one parameter."""
    v = torch.randn(params[name].shape, generator=gen, dtype=torch.float64)
    v /= v.norm()
    scale = max(params[name].abs().max().item(), 1.0) * eps
    hi, lo = dict(params), dict(params)
    hi[name] = params[name] + scale * v
    lo[name] = params[name] - scale * v
    num = (_call(fb, hi, inputs)[0] - _call(fb, lo, inputs)[0]).item() / (2 * scale)
    ana = (grad * v).sum().item()
    # a random direction can be nearly orthogonal to the gradient; measure against the size a
    # typical directional derivative has (‖grad‖/√n), not only this one's, so FD noise is not a "bug"
    typical = grad.norm().item() / max(grad.numel(), 1) ** 0.5
    return abs(num - ana) / max(abs(num), abs(ana), typical, 1e-12)


def _locate(fb, model64, inputs64, ref, params, wrong):
    """Best effort: source lines of the backward values that feed only wrong gradients."""
    from .check_trace import align, locate, trace_user

    try:
        tr = trace_user(fb, model64, inputs64)
        al = align(tr, ref, model64, inputs64)
        return locate(tr, al, wrong, params, inputs64)
    except Exception:  # noqa: BLE001 - localisation is a hint; the verdict stands without it
        return []


def check(forward_backward: FB, model: torch.nn.Module, inputs: tuple, *, lean: bool = False,
          trials: int = 3, rtol: float = 1e-6, fd_rtol: float = 1e-4, seed: int = 0,
          lean_dir=None, locate_bugs: bool = True) -> CheckReport:
    """Check ``forward_backward`` against gradsmith's proven reference and finite differences.

    Runs in float64 on CPU copies; ``forward_backward`` should not hard-code a dtype or device.
    Trial 0 uses the model's own parameters, the others perturb them randomly.

    A gradient's relative error is measured against its own norm, floored at 1e-6 of the norm of
    all gradients together: a gradient that is truly zero (e.g. attention's q/k weights with a
    single token) then accepts an exact 0 where the reference holds rounding noise. ``rtol``
    leaves room for models that build buffers (RoPE tables, masks) in float32 before the cast.
    """
    from .api import compile as gs_compile

    gen = torch.Generator().manual_seed(seed)
    model64 = copy.deepcopy(model).cpu().to(torch.float64)
    inputs64 = tuple(_to64(x.cpu()) if isinstance(x, torch.Tensor) else x for x in inputs)
    names = [n for n, _ in model64.named_parameters()]
    base = {n: p.detach().clone() for n, p in model64.named_parameters()}
    ref = gs_compile(model64, inputs64)

    results = {n: ParamCheck(n, tuple(base[n].shape), rel_error=0.0, fd_rel_error=0.0) for n in names}
    loss_err, notes = 0.0, []
    for t in range(trials):
        params = {n: p if t == 0 else p + 0.1 * p.std().nan_to_num(1.0).clamp_min(1e-3) * torch.randn(p.shape, generator=gen, dtype=p.dtype)
                  for n, p in base.items()}
        with torch.no_grad():
            for n, p in model64.named_parameters():
                p.copy_(params[n])
        ref_loss, ref_grads = ref.value_and_grad(*inputs64)
        loss, grads = _call(forward_backward, params, inputs64)
        floor = 1e-6 * sum(r.norm() ** 2 for r in ref_grads.values()).sqrt().item()
        loss_err = max(loss_err, _rel(torch.as_tensor(loss, dtype=torch.float64), ref_loss))
        extra = sorted(set(grads) - set(names))
        if extra and t == 0:
            notes.append(f"grads for unknown names ignored: {', '.join(extra[:5])}")
        for n in names:
            r = results[n]
            if r.problem in ("missing", "shape"):
                continue
            g = grads.get(n)
            if g is None:
                r.problem = "missing"
                continue
            g = torch.as_tensor(g).to(torch.float64)
            if tuple(g.shape) != r.shape:
                r.problem = f"shape {list(g.shape)}"
                continue
            if not torch.isfinite(g).all():
                r.problem, r.rel_error = "nan/inf", float("inf")
                continue
            e = ((g - ref_grads[n]).norm() / max(ref_grads[n].norm().item(), floor, 1e-300)).item()
            r.fd_rel_error = max(r.fd_rel_error, _fd(forward_backward, params, inputs64, n, g, gen))
            if e > r.rel_error:
                r.rel_error = e
                i = (g - ref_grads[n]).abs().argmax().item()
                idx = tuple(int(k) for k in torch.unravel_index(torch.tensor(i), g.shape)) if g.dim() else ()
                r.worst_index, r.yours, r.reference = idx, g[idx].item(), ref_grads[n][idx].item()
            if r.rel_error > rtol and not r.problem:
                r.problem = "wrong"
    for r in results.values():
        if r.ok and r.fd_rel_error > fd_rtol:
            notes.append(f"{r.name}: matches gradsmith but finite differences disagree "
                         f"({r.fd_rel_error:.1e}); please report this")
    ok = loss_err <= rtol and all(r.ok for r in results.values())
    if loss_err > rtol:
        notes.insert(0, "your loss differs from model(*inputs): gradients are compared for the model's loss")
    report = CheckReport(ok, loss_err, list(results.values()), trials, notes)
    wrong = [r.name for r in results.values() if r.problem == "wrong"]
    if wrong and locate_bugs:
        report.suspects = _locate(forward_backward, model64, inputs64, ref, base, wrong)
    if lean:
        from .check_lean import LeanReport, prove

        if ok:
            report.lean = prove(forward_backward, model64, inputs64, out_dir=lean_dir)
        else:
            report.lean = LeanReport("unsupported", message="skipped: the numeric check found wrong gradients, so no proof exists")
    return report
