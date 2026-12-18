/-
Reference semantics: embedding lookup.  `E : V × D` (vocab × dim), integer ids `idx : T → V`.
`y[t, d] = E[idx t, d]`;  VJP: `dE[v, d] = Σ_{t : idx t = v} dy[t, d]` (scatter-add of rows).
The ids are data, not differentiated.
-/
import Gradsmith.VJP

namespace Gradsmith.Spec

open Ten

variable {T V D : Type} [Fintype T] [Fintype V] [Fintype D] [DecidableEq V]

noncomputable def embedding (idx : T → V) (E : Ten (V × D)) : Ten (T × D) :=
  mk fun p => E (idx p.1, p.2)

noncomputable def embeddingVJP (idx : T → V) (_E : Ten (V × D)) (dy : Ten (T × D)) :
    Ten (V × D) :=
  mk fun q => ∑ t, if idx t = q.1 then dy (t, q.2) else 0

end Gradsmith.Spec
