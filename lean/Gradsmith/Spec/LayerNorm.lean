/-
Reference semantics: LayerNorm over the last axis (`n = |D|`, `eps > 0`, biased variance).

  μ[t]    = mean_d x[t,d]
  σ²[t]   = mean_d (x[t,d] − μ[t])²
  r[t]    = (σ²[t] + eps)^(-1/2)
  x̂[t,d]  = (x[t,d] − μ[t]) · r[t]
  y[t,d]  = x̂[t,d] · w[d] + b[d]

Input packed as `((x, w), b)`.  VJP with `g' = dy ⊙ w`:
  dx[t,d] = r[t] · (g'[t,d] − mean_e g'[t,e] − x̂[t,d] · mean_e (g'[t,e] x̂[t,e]))
  dw[d]   = Σ_t dy[t,d] · x̂[t,d]
  db[d]   = Σ_t dy[t,d]
-/
import Gradsmith.VJP

namespace Gradsmith.Spec

open Ten

variable {T D : Type} [Fintype T] [Fintype D]

noncomputable def lnMean (x : Ten (T × D)) (t : T) : ℝ := (∑ d, x (t, d)) / Fintype.card D

noncomputable def lnVar (x : Ten (T × D)) (t : T) : ℝ :=
  (∑ d, (x (t, d) - lnMean x t) ^ 2) / Fintype.card D

noncomputable def lnInv (eps : ℝ) (x : Ten (T × D)) (t : T) : ℝ :=
  (lnVar x t + eps) ^ (-(1 / 2 : ℝ))

noncomputable def lnHat (eps : ℝ) (x : Ten (T × D)) (p : T × D) : ℝ :=
  (x p - lnMean x p.1) * lnInv eps x p.1

noncomputable def layernorm (eps : ℝ) (x : Ten (T × D)) (w b : Ten D) : Ten (T × D) :=
  mk fun p => lnHat eps x p * w p.2 + b p.2

noncomputable def layernormDx (eps : ℝ) (x : Ten (T × D)) (w : Ten D) (dy : Ten (T × D)) :
    Ten (T × D) :=
  mk fun p => lnInv eps x p.1 *
    (w p.2 * dy p - (∑ e, w e * dy (p.1, e)) / Fintype.card D -
      lnHat eps x p * (∑ e, w e * dy (p.1, e) * lnHat eps x (p.1, e)) / Fintype.card D)

noncomputable def layernormDw (eps : ℝ) (x : Ten (T × D)) (dy : Ten (T × D)) : Ten D :=
  mk fun d => ∑ t, dy (t, d) * lnHat eps x (t, d)

noncomputable def layernormDb (dy : Ten (T × D)) : Ten D := mk fun d => ∑ t, dy (t, d)

noncomputable def layernormP (eps : ℝ) (z : Ten (((T × D) ⊕ D) ⊕ D)) : Ten (T × D) :=
  layernorm eps (fst (fst z)) (snd (fst z)) (snd z)

noncomputable def layernormPVJP (eps : ℝ) (z : Ten (((T × D) ⊕ D) ⊕ D)) (dy : Ten (T × D)) :
    Ten (((T × D) ⊕ D) ⊕ D) :=
  pair (pair (layernormDx eps (fst (fst z)) (snd (fst z)) dy) (layernormDw eps (fst (fst z)) dy))
    (layernormDb dy)

end Gradsmith.Spec
