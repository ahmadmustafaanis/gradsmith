/-
Reference semantics: mean cross-entropy over `N` tokens with integer targets.

`L(z) = (1/N) Σₙ (log Σ_c exp z[n,c] − z[n, y n])`,   output is a scalar (`Ten Unit`).
VJP: `dz = dL · (softmax(z) − onehot(y)) / N`.
-/
import Gradsmith.VJP

namespace Gradsmith.Spec

open Ten

variable {N C : Type} [Fintype N] [Fintype C] [DecidableEq C]

noncomputable def logSumExp (z : Ten (N × C)) (n : N) : ℝ := Real.log (∑ c, Real.exp (z (n, c)))

noncomputable def probs (z : Ten (N × C)) : Ten (N × C) :=
  mk fun p => Real.exp (z p) / ∑ c, Real.exp (z (p.1, c))

noncomputable def crossEntropy (y : N → C) (z : Ten (N × C)) : Ten Unit :=
  mk fun _ => (∑ n, (logSumExp z n - z (n, y n))) / Fintype.card N

noncomputable def crossEntropyVJP (y : N → C) (z : Ten (N × C)) (dL : Ten Unit) : Ten (N × C) :=
  mk fun p => dL () * (probs z p - if p.2 = y p.1 then 1 else 0) / Fintype.card N

end Gradsmith.Spec
