"""Render results/verification.json as the markdown tables used in the README."""

from __future__ import annotations

import json
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "results" / "verification.json"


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


if __name__ == "__main__":
    print(render())
