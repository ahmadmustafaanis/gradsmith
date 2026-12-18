/-
Reference semantics: pointwise ops that are only differentiable on part of the domain.
* `rsqrt a = 1/√a`, proved on the positive orthant: VJP `−½ · dy · y³` (y = rsqrt x).
* `div (a, b) = a / b` (packed `(a, b)`), proved where every `b i ≠ 0`:
  `da = dy / b`, `db = −dy · a / b²`.
-/
import Gradsmith.Spec.Elementwise

namespace Gradsmith.Spec

open Ten

variable {ι : Type} [Fintype ι]

noncomputable def rsqrt (a : ℝ) : ℝ := (Real.sqrt a)⁻¹

noncomputable def rsqrtVJP (x : Ten ι) (dy : Ten ι) : Ten ι :=
  mk fun i => -(1 / 2) * dy i * rsqrt (x i) ^ 3

noncomputable def divP (z : Ten (ι ⊕ ι)) : Ten ι := mk fun i => fst z i / snd z i

noncomputable def divPVJP (z : Ten (ι ⊕ ι)) (dy : Ten ι) : Ten (ι ⊕ ι) :=
  pair (mk fun i => dy i / snd z i) (mk fun i => -(dy i * fst z i / snd z i ^ 2))

end Gradsmith.Spec
