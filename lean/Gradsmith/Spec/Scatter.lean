/-
Reference semantics: `torch.scatter` with unique indices (scatter-*replace*).

`σ : κ → ι` says where each `src` entry goes (injective = unique indices; with a per-row
index tensor, `σ (r, j) = (r, index[r, j])`).
  out = self with entry `σ k` replaced by `src k`
      = self − σᵀ(σ self) + σᵀ src             (`σ` = gather, `σᵀ` = scatter-add)
VJP (packed `(self, src)`):
  dself = dy with the scattered positions zeroed   (= dy − σᵀ(σ dy))
  dsrc  = gather(dy, σ)
For an injective `σ` the formulas mean exactly what the words say
(`Rules.scatterSrc_apply_image`, `Rules.scatterSrc_apply_of_ne`, `Rules.scatterSrcDself_*`).
The VJP theorem itself holds for any `σ`.
-/
import Gradsmith.VJP

namespace Gradsmith.Spec

open Ten

variable {ι κ : Type} [Fintype ι] [Fintype κ] [DecidableEq ι]

noncomputable def scatterSrc (σ : κ → ι) (self : Ten ι) (src : Ten κ) : Ten ι :=
  self - scatter σ (gather σ self) + scatter σ src

noncomputable def scatterSrcP (σ : κ → ι) (z : Ten (ι ⊕ κ)) : Ten ι := scatterSrc σ (fst z) (snd z)

noncomputable def scatterSrcDself (σ : κ → ι) (dy : Ten ι) : Ten ι := dy - scatter σ (gather σ dy)

noncomputable def scatterSrcPVJP (σ : κ → ι) (_z : Ten (ι ⊕ κ)) (dy : Ten ι) : Ten (ι ⊕ κ) :=
  pair (scatterSrcDself σ dy) (gather σ dy)

end Gradsmith.Spec
