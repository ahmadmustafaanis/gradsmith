/-
Reference semantics: GELU, exact (erf) and tanh-approximate forms.

Mathlib has no `erf`, so it is defined here by its integral:
  erf x = 2/√π · ∫₀ˣ exp(−t²) dt          (the standard error function)
  Φ x   = (1 + erf (x/√2)) / 2           (standard normal CDF)
  φ x   = exp(−x²/2) / √(2π)             (standard normal PDF)
  gelu x  = x Φ(x),            gelu' x = Φ(x) + x φ(x)
  geluTanh x = ½ x (1 + tanh u),  u = √(2/π)(x + 0.044715 x³)
  geluTanh' x = ½(1 + tanh u) + ½ x (1 − tanh² u) √(2/π)(1 + 3·0.044715 x²)
Applied elementwise with `Spec.emap`; VJP `emapVJP gelu'` (= dy ⊙ gelu'(x)).
-/
import Gradsmith.Spec.Elementwise

namespace Gradsmith.Spec

noncomputable def erf (x : ℝ) : ℝ := 2 / Real.sqrt Real.pi * ∫ t in (0 : ℝ)..x, Real.exp (-t ^ 2)

noncomputable def normCdf (x : ℝ) : ℝ := (1 + erf (x / Real.sqrt 2)) / 2

noncomputable def normPdf (x : ℝ) : ℝ := Real.exp (-x ^ 2 / 2) / Real.sqrt (2 * Real.pi)

noncomputable def gelu (x : ℝ) : ℝ := x * normCdf x

noncomputable def gelu' (x : ℝ) : ℝ := normCdf x + x * normPdf x

/-- `√(2/π)` -/
noncomputable def geluTanhC : ℝ := Real.sqrt (2 / Real.pi)

noncomputable def geluTanhArg (x : ℝ) : ℝ := geluTanhC * (x + 0.044715 * x ^ 3)

noncomputable def geluTanh (x : ℝ) : ℝ := 1 / 2 * x * (1 + Real.tanh (geluTanhArg x))

noncomputable def geluTanh' (x : ℝ) : ℝ :=
  1 / 2 * (1 + Real.tanh (geluTanhArg x)) +
    1 / 2 * x * (1 - Real.tanh (geluTanhArg x) ^ 2) *
      (geluTanhC * (1 + 3 * 0.044715 * x ^ 2))

end Gradsmith.Spec
