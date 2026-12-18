/-
Reference semantics: RMSNorm over the last axis (`n = |D|`, `eps > 0`, weight `w : D`).

  r[t]   = (mean_d x[t,d]² + eps)^(-1/2)
  y[t,d] = x[t,d] · r[t] · w[d]

VJP (with `g = w ⊙ dy`):
  dx[t,d] = r[t]·g[t,d] − (r[t]³ / n) · x[t,d] · Σ_e g[t,e]·x[t,e]
  dw[d]   = Σ_t dy[t,d] · x[t,d] · r[t]
-/
import Gradsmith.VJP

namespace Gradsmith.Spec

open Ten

variable {T D : Type} [Fintype T] [Fintype D]

noncomputable def meanSq (x : Ten (T × D)) (t : T) : ℝ := (∑ d, x (t, d) ^ 2) / Fintype.card D

noncomputable def rmsInv (eps : ℝ) (x : Ten (T × D)) (t : T) : ℝ :=
  (meanSq x t + eps) ^ (-(1 / 2 : ℝ))

noncomputable def rmsnorm (eps : ℝ) (x : Ten (T × D)) (w : Ten D) : Ten (T × D) :=
  mk fun p => x p * rmsInv eps x p.1 * w p.2

noncomputable def rmsnormDx (eps : ℝ) (x : Ten (T × D)) (w : Ten D) (dy : Ten (T × D)) :
    Ten (T × D) :=
  mk fun p => rmsInv eps x p.1 * (w p.2 * dy p) -
    rmsInv eps x p.1 ^ 3 / Fintype.card D * x p * ∑ e, w e * dy (p.1, e) * x (p.1, e)

noncomputable def rmsnormDw (eps : ℝ) (x : Ten (T × D)) (dy : Ten (T × D)) : Ten D :=
  mk fun d => ∑ t, dy (t, d) * x (t, d) * rmsInv eps x t

/-- Packed form: input `(x, w)`. -/
noncomputable def rmsnormP (eps : ℝ) (z : Ten ((T × D) ⊕ D)) : Ten (T × D) :=
  rmsnorm eps (fst z) (snd z)

noncomputable def rmsnormPVJP (eps : ℝ) (z : Ten ((T × D) ⊕ D)) (dy : Ten (T × D)) :
    Ten ((T × D) ⊕ D) :=
  pair (rmsnormDx eps (fst z) (snd z) dy) (rmsnormDw eps (fst z) dy)

end Gradsmith.Spec
