# gradsmith / lean

This folder holds the Lean 4 + Mathlib proofs that gradsmith's backward rules are correct.

```bash
lake exe cache get              # once: fetch prebuilt Mathlib (never `lake clean`: it wipes Mathlib too)
lake build                      # about 1 min for Gradsmith on top of the cache
./scripts/check_no_sorry.sh     # no sorry/admit/axiom; prints #print axioms for 65 main theorems
```

| File | Contents |
|---|---|
| `Gradsmith/VJP.lean` | `IsVJPAt`/`IsVJP` (VJP = adjoint of `fderiv`), chain rule, sum/fan-out, scalar product rule, inner-product pairing, CLMs/adjoint, tensors `Ten ι`, gather/scatter, pair/par/batch, the `isVJPAt_of_line` workhorse |
| `Gradsmith/Spec/*.lean` | Reference definitions of each op and its VJP (the conventions the Python side uses) |
| `Gradsmith/Rules/*.lean` | One `IsVJP` theorem per op: linear/matmul/bmm, elementwise (add, mul, scale, SiLU, SwiGLU, GELU erf/tanh), embedding, RMSNorm, LayerNorm, RoPE, softmax, attention/GQA, cross-entropy, scatter; rsqrt and div hold pointwise (`IsVJPAt`) on their domains |
| `Gradsmith/Graph.lean` | Straight-line program language, reverse-mode interpreter (recursive and tape-based), soundness theorems |
| `Gradsmith/Ops.lean` | The milestone `Op` enum, each op tied to its rule; `program_isVJP`, `program_hasGradientAt` |
| `Gradsmith/Check/*.lean` | `gradsmith.check(..., lean=True)`: ATen-level op semantics (`Aten`), their VJP rules (`Rules`), segment programs and the combining theorem (`Program`), the `vjp_eq` tactic (`Tactic`), tactic targets (`Tests`), worked examples (`Example` generic, `ExampleFin` = the generated-file format reference) |
