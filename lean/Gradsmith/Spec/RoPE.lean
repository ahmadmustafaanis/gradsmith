/-
Reference semantics: rotary position embedding, half-split (`rotate_half`) convention of
HF Llama.  The head dimension `d = 2·h` is indexed as `Fin 2 × H`: flat index
`k = half · h + j` ↔ `(half, j)` (this is `finProdFinEquiv`), so entries `j` and `j + h`
form a rotated pair, with angle `θ t j` (any reals; HF uses `t · base^(-2j/d)`).

  y[t,(0,j)] = x[t,(0,j)] cos θ − x[t,(1,j)] sin θ
  y[t,(1,j)] = x[t,(1,j)] cos θ + x[t,(0,j)] sin θ

i.e. `y = x·cos + rotate_half(x)·sin`.  The map is a rotation, so its VJP is the rotation by
`−θ`: `ropeVJP θ x dy = rope (−θ) dy`.  Extra leading axes (batch, heads) are handled with
`Ten.batch`.
-/
import Gradsmith.VJP

namespace Gradsmith.Spec

open Ten

variable {T H : Type} [Fintype T] [Fintype H]

noncomputable def rope (θ : T → H → ℝ) (x : Ten (T × (Fin 2 × H))) : Ten (T × (Fin 2 × H)) :=
  mk fun p =>
    if p.2.1 = 0 then
      x (p.1, (0, p.2.2)) * Real.cos (θ p.1 p.2.2) - x (p.1, (1, p.2.2)) * Real.sin (θ p.1 p.2.2)
    else
      x (p.1, (1, p.2.2)) * Real.cos (θ p.1 p.2.2) + x (p.1, (0, p.2.2)) * Real.sin (θ p.1 p.2.2)

noncomputable def ropeVJP (θ : T → H → ℝ) (_x : Ten (T × (Fin 2 × H)))
    (dy : Ten (T × (Fin 2 × H))) : Ten (T × (Fin 2 × H)) :=
  rope (fun t j => -θ t j) dy

end Gradsmith.Spec
