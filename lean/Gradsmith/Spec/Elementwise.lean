/-
Reference semantics: elementwise ops.
* `add a b = a + b`              VJP `(du, du)`
* `mul a b = a ⊙ b`              VJP `(du ⊙ b, du ⊙ a)`
* `emap φ x = φ ∘ x` (φ : ℝ → ℝ)  VJP `du ⊙ φ'(x)`
* SiLU `silu a = a σ(a)` with `σ a = 1 / (1 + exp (-a))`,
  `silu' a = σ(a) (1 + a (1 − σ(a)))`.
* SwiGLU `swiglu a b = silu(a) ⊙ b`: `da = du ⊙ b ⊙ silu'(a)`, `db = du ⊙ silu(a)`.
-/
import Gradsmith.VJP

namespace Gradsmith.Spec

open Ten

variable {ι : Type} [Fintype ι]

noncomputable def addP (z : Ten (ι ⊕ ι)) : Ten ι := mk fun i => fst z i + snd z i
noncomputable def addPVJP (_z : Ten (ι ⊕ ι)) (u : Ten ι) : Ten (ι ⊕ ι) := pair u u

noncomputable def mulP (z : Ten (ι ⊕ ι)) : Ten ι := mk fun i => fst z i * snd z i
noncomputable def mulPVJP (z : Ten (ι ⊕ ι)) (u : Ten ι) : Ten (ι ⊕ ι) :=
  pair (mk fun i => u i * snd z i) (mk fun i => u i * fst z i)

/-- Multiplication by a constant (e.g. `1/√d`). -/
noncomputable def scale (c : ℝ) (x : Ten ι) : Ten ι := mk fun i => c * x i
noncomputable def scaleVJP (c : ℝ) (_x : Ten ι) (u : Ten ι) : Ten ι := mk fun i => c * u i

noncomputable def emap (φ : ℝ → ℝ) (x : Ten ι) : Ten ι := mk fun i => φ (x i)
noncomputable def emapVJP (φ' : ℝ → ℝ) (x : Ten ι) (u : Ten ι) : Ten ι := mk fun i => u i * φ' (x i)

/-- The logistic function. -/
noncomputable def sigmoid (a : ℝ) : ℝ := 1 / (1 + Real.exp (-a))

noncomputable def silu (a : ℝ) : ℝ := a * sigmoid a

noncomputable def silu' (a : ℝ) : ℝ := sigmoid a * (1 + a * (1 - sigmoid a))

noncomputable def swigluP (z : Ten (ι ⊕ ι)) : Ten ι := mk fun i => silu (fst z i) * snd z i
noncomputable def swigluPVJP (z : Ten (ι ⊕ ι)) (u : Ten ι) : Ten (ι ⊕ ι) :=
  pair (mk fun i => u i * snd z i * silu' (fst z i)) (mk fun i => u i * silu (fst z i))

end Gradsmith.Spec
