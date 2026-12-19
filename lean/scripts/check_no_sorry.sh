#!/usr/bin/env bash
# Gate for the Lean proof layer:
#   1. no `sorry` / `admit` / `native_decide` / new `axiom` in the sources,
#   2. `lake build` succeeds,
#   3. `#print axioms` of the main theorems shows only propext, Classical.choice, Quot.sound.
set -euo pipefail

cd "$(dirname "$0")/.."
export PATH="$HOME/.elan/bin:$PATH"

SRC=(Gradsmith.lean Gradsmith)
fail=0

echo "== 1. forbidden tokens"
if grep -rnE '\b(sorry|admit|native_decide)\b' "${SRC[@]}" --include='*.lean'; then
  echo "FAIL: forbidden token found"; fail=1
fi
if grep -rnE '^\s*(private\s+|protected\s+)?(axiom|opaque)\b|@\[implemented_by' "${SRC[@]}" --include='*.lean'; then
  echo "FAIL: axiom/opaque/implemented_by declaration found"; fail=1
fi
[ $fail -eq 0 ] && echo "ok"

echo "== 2. lake build"
lake build 2>&1 | tail -n 3

echo "== 3. axioms of the main theorems"
THEOREMS=(
  Gradsmith.IsVJPAt.comp
  Gradsmith.IsVJPAt.add
  Gradsmith.IsVJPAt.smul
  Gradsmith.IsVJPAt.inner
  Gradsmith.isVJPAt_iff_adjoint
  Gradsmith.Ten.isVJPAt_of_line
  Gradsmith.Ten.hasGradientAt_of_isVJPAt_unit
  Gradsmith.Ten.isVJP_gather
  Gradsmith.Ten.isVJP_scatter
  Gradsmith.Ten.isVJPAt_pair
  Gradsmith.Ten.isVJP_par
  Gradsmith.Ten.isVJP_batch
  Gradsmith.Rules.linear_isVJP
  Gradsmith.Rules.matmul_isVJP
  Gradsmith.Rules.embedding_isVJP
  Gradsmith.Rules.rmsnorm_isVJP
  Gradsmith.Rules.addP_isVJP
  Gradsmith.Rules.mulP_isVJP
  Gradsmith.Rules.scale_isVJP
  Gradsmith.Rules.emap_isVJP
  Gradsmith.Rules.silu_isVJP
  Gradsmith.Rules.swigluP_isVJP
  Gradsmith.Rules.rope_isVJP
  Gradsmith.Rules.softmax_isVJP
  Gradsmith.Rules.attention_isVJP
  Gradsmith.Rules.gqa_isVJP
  Gradsmith.Rules.gqaVJP_Q
  Gradsmith.Rules.gqaVJP_K
  Gradsmith.Rules.gqaVJP_V
  Gradsmith.Rules.crossEntropy_isVJP
  Gradsmith.Rules.linearCrossEntropy_isVJP
  Gradsmith.Rules.layernorm_isVJP
  Gradsmith.Rules.gelu_isVJP
  Gradsmith.Rules.geluTanh_isVJP
  Gradsmith.Rules.hasDerivAt_erf
  Gradsmith.Rules.bmm_isVJP
  Gradsmith.Rules.scatterSrc_isVJP
  Gradsmith.Rules.scatterSrc_apply_image
  Gradsmith.Rules.scatterSrcDself_apply_image
  Gradsmith.Rules.emap_isVJPAt
  Gradsmith.Rules.rsqrtPos_isVJPAt
  Gradsmith.Rules.divP_isVJPAt
  Gradsmith.Graph.Node.step_isVJP
  Gradsmith.Graph.Node.step_apply_wr
  Gradsmith.Graph.fwd_isVJP
  Gradsmith.Graph.bwdTape_eq
  Gradsmith.Graph.fwd_isVJP_tape
  Gradsmith.Graph.model_isVJP
  Gradsmith.Graph.model_hasGradientAt
  Gradsmith.Op.isVJP
  Gradsmith.program_isVJP
  Gradsmith.program_hasGradientAt
  Gradsmith.IsVJP.fanout
  Gradsmith.aten.mm_isVJP
  Gradsmith.aten.linear_isVJP
  Gradsmith.aten.softmax_isVJP
  Gradsmith.aten.relu2_isVJP
  Gradsmith.aten.relu_isVJPAt
  Gradsmith.aten.rsqrt_isVJPAt
  Gradsmith.Check.hasGradientAt
  Gradsmith.Check.fwd_isVJPAt
  Gradsmith.Check.hasGradientAt_on
  Gradsmith.Check.Example.grad_correct
  Gradsmith.Check.Example.grad_correct_relu
  Gradsmith.Check.Generated.MlpLm.grad_correct
)
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
{
  echo "import Gradsmith"
  for t in "${THEOREMS[@]}"; do echo "#print axioms $t"; done
} > "$tmp/Axioms.lean"
out="$(lake env lean "$tmp/Axioms.lean" 2>&1)" || { echo "$out"; echo "FAIL: axiom check did not compile"; exit 1; }
echo "$out"

allowed='^(propext|Classical\.choice|Quot\.sound)$'
n_ok=$(echo "$out" | grep -c "depends on axioms" || true)
if [ "$n_ok" -ne "${#THEOREMS[@]}" ]; then
  echo "FAIL: expected ${#THEOREMS[@]} axiom reports, got $n_ok"; fail=1
fi
bad=$(echo "$out" | grep -o '\[.*\]' | tr -d '[]' | tr ',' '\n' | sed 's/^ *//;s/ *$//' \
      | grep -v '^$' | grep -vE "$allowed" | sort -u || true)
if [ -n "$bad" ]; then
  echo "FAIL: non-standard axioms: $bad"; fail=1
fi

if [ $fail -ne 0 ]; then echo "CHECK FAILED"; exit 1; fi
echo "CHECK PASSED: ${#THEOREMS[@]} theorems, only standard axioms, no sorry"
