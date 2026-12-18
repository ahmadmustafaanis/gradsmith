"""Render results/verification.json as the markdown tables used in the README."""

from __future__ import annotations

import json
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "results" / "verification.json"
STEP = Path(__file__).resolve().parents[1] / "results" / "step_bench.json"


def _params(n):
    return f"{n / 1e9:.2f}B" if n >= 1e9 else f"{n / 1e6:.1f}M" if n >= 1e6 else f"{n / 1e3:.1f}K"


def _fused(f):
    return ", ".join(f"{k}×{v}" for k, v in sorted(f.items())) or "—"


def _lean(r):
    cov = f"{r['lean_node_coverage']:.0%}"
    return cov + (f" (not: {', '.join(r['ops_without_lean_proof'])})" if r["ops_without_lean_proof"] else "")


def render() -> str:
    data = json.loads(DATA.read_text())
    out = []
    if "small" in data:
        env = data["small"]["env"]
        out += [
            f"**Official architecture code, reduced size, random weights** ({env['host']}, {env['gpu']}, "
            f"torch {env['torch']}, transformers {env.get('transformers', '—')}, {env['when'][:10]})",
            "",
            "| model | dtype | device | params | fused ops recovered | max rel. grad error | median | Lean coverage |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for r in data["small"]["rows"]:
            out.append(
                f"| {r['label'].split(' ')[0]} | {r['dtype']} | {r['device'].split(':')[0]} | {_params(r['params'])} | "
                f"{_fused(r['fused'])} | {r['max_rel_err']:.1e} | {r['median_rel_err']:.1e} | {_lean(r)} |"
            )
        out.append("")
    if "pretrained" in data:
        env = data["pretrained"]["env"]
        out += [
            f"**Real checkpoints** ({env['host']}, {env['gpu']}, torch {env['torch']}, "
            f"transformers {env.get('transformers', '—')}, {env['when'][:10]})",
            "",
            "| model | params | tokens | dtype / device | max rel. grad error | median | |Δloss| | "
            "gradsmith step | autograd step | Lean coverage |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        for r in data["pretrained"]["rows"]:
            st = r["step_s"]
            out.append(
                f"| {r['label']} | {_params(r['params'])} | {'×'.join(map(str, r['tokens']))} | "
                f"{r['dtype']} / {r['device'].split(':')[0]} | {r['max_rel_err']:.1e} | {r['median_rel_err']:.1e} | "
                f"{r['loss_abs_diff']:.1e} | {st['gradsmith']:.3f} s | {st['autograd']:.3f} s | {_lean(r)} |"
            )
        out.append("")
        out += [f"- {r['label']}: {r['note']}" for r in data["pretrained"]["rows"]]
    return "\n".join(out) + "\n"


def _ms(x):
    return f"{x:.0f} ms" if x is not None else "failed"


def _vs(base, x):
    return f"{base / x:.2f}×" if base and x else "—"


def render_step() -> str:
    """results/step_bench.json: full forward + backward step, four variants."""
    data = json.loads(STEP.read_text())
    env = data["env"]
    out = [
        f"Forward + backward, no optimizer step ({env['gpu']}, torch {env['torch']}, triton {env['triton']}, "
        f"TF32 off; median of 10 steps after 2 warm-up steps).",
        "",
        "| model | dtype | batch × seq | eager | torch.compile | gradsmith (PyTorch ops) | gradsmith + kernels | "
        "kernels vs eager | kernels vs compile | peak MB eager / compile / kernels |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    order = {m: i for i, m in enumerate(["gpt2", "llama3_1b", "mistral7b_4l", "llama4_scout_1l"])}
    rows = sorted(data["rows"], key=lambda r: (order.get(r["model"], 9), r["dtype"] != "float32"))
    for r in rows:
        t, m = r["step_ms"], r["peak_mb"]
        mem = " / ".join(f"{m[k]:.0f}" if m[k] else "—" for k in ("eager", "compile", "triton"))
        out.append(
            f"| {r['label']} | {r['dtype']} | {r['batch']}×{r['seq']} | {_ms(t['eager'])} | {_ms(t['compile'])} | "
            f"{_ms(t['gradsmith'])} | {_ms(t['triton'])} | {_vs(t['eager'], t['triton'])} | "
            f"{_vs(t['compile'], t['triton'])} | {mem} |"
        )
    out += ["", "Gradient check of the kernel variant in the same runs:", "",
            "| model | dtype | kernels used | check | result |", "|---|---|---|---|---|"]
    for r in rows:
        k = ", ".join(f"{a}×{b}" for a, b in sorted(r["kernels"].items()))
        if r["dtype"] == "float32":
            chk, res = "max rel. error vs eager autograd", f"{r['max_rel_err_vs_eager_triton']:.1e}"
        elif "bf16_err_ratio_max_triton" in r:
            chk = "error vs fp32 reference ÷ eager bf16's error (max / median)"
            res = f"{r['bf16_err_ratio_max_triton']:.2f} / {r['bf16_err_ratio_median_triton']:.2f}"
        else:
            chk, res = "max rel. difference vs eager bf16 (fp32 reference did not fit)", f"{r['max_rel_diff_vs_eager_bf16_triton']:.1e}"
        out.append(f"| {r['label']} | {r['dtype']} | {k} | {chk} | {res} |")
    errs = [f"- {r['label']} {r['dtype']}, {v}: {e}" for r in rows for v, e in r.get("errors", {}).items()]
    if errs:
        out += ["", "Variants that failed to run:", "", *errs]
    out += ["", *sorted({f"- {r['label']}: {r['note']}" for r in rows})]
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    print(render())
    if STEP.exists():
        print(render_step())
