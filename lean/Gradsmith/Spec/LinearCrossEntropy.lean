/-
Reference semantics: fused `linear` + mean `crossEntropy` (the `linear_ce` kernel).

Input packed `(h, W)` with `h : N × D`, `W : V × D` (no bias); targets `y` fixed.
`L(h, W) = crossEntropy y (h Wᵀ)`.
VJP: `dlogits = dL · (softmax(h Wᵀ) − onehot(y)) / N`, `dh = dlogits W`, `dW = dlogitsᵀ h`.
No `ignore_index`: the mean is over all `N` rows, as in `crossEntropy`.
-/
import Gradsmith.Spec.Linear
import Gradsmith.Spec.CrossEntropy

namespace Gradsmith.Spec

open Ten

variable {N D V : Type} [Fintype N] [Fintype D] [Fintype V] [DecidableEq V]

noncomputable def linearCrossEntropy (y : N → V) (z : Ten ((N × D) ⊕ (V × D))) : Ten Unit :=
  crossEntropy y (linearP z)

/-- `(dh, dW) = (linearDx W dlogits, linearDW h dlogits)`, `dlogits = crossEntropyVJP`. -/
noncomputable def linearCrossEntropyVJP (y : N → V) (z : Ten ((N × D) ⊕ (V × D)))
    (dL : Ten Unit) : Ten ((N × D) ⊕ (V × D)) :=
  linearPVJP z (crossEntropyVJP y (linearP z) dL)

end Gradsmith.Spec
