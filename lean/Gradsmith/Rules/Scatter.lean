import Gradsmith.Spec.Scatter

namespace Gradsmith.Rules

open Ten Spec Finset

variable {ι κ : Type} [Fintype ι] [Fintype κ] [DecidableEq ι]

/-- **Scatter-replace** (`torch.scatter`), joint in `(self, src)`. -/
theorem scatterSrc_isVJP [DecidableEq κ] (σ : κ → ι) : IsVJP (scatterSrcP σ) (scatterSrcPVJP σ) := by
  have h1 := isVJP_gather (κ := ι) (Sum.inl : ι → ι ⊕ κ)
  have h2 := (isVJP_scatter σ).comp ((isVJP_gather σ).comp (isVJP_gather (Sum.inl : ι → ι ⊕ κ)))
  have h3 := (isVJP_scatter σ).comp (isVJP_gather (Sum.inr : κ → ι ⊕ κ))
  intro x
  refine ((((h1 x).sub (h2 x)).add (h3 x)).congr_fun fun z => ?_).congr fun u => ?_
  · simp only [scatterSrcP, scatterSrc, Function.comp_apply]; rfl
  · ext i
    rcases i with a | k
    · simp [scatterSrcPVJP, scatterSrcDself, scatter, gather]
    · simp [scatterSrcPVJP, scatter, gather]

theorem scatter_apply_image {σ : κ → ι} (hσ : Function.Injective σ) (g : Ten κ) (k : κ) :
    scatter σ g (σ k) = g k := by
  simp only [scatter, mk_apply]
  rw [Finset.sum_eq_single k (fun k' _ hk' => by simp [hσ.ne hk']) (by simp)]
  simp

theorem scatter_apply_of_ne {σ : κ → ι} {i : ι} (hi : ∀ k, σ k ≠ i) (g : Ten κ) :
    scatter σ g i = 0 := by
  simp [scatter, hi]

/-- With unique indices, the scattered positions hold `src` … -/
theorem scatterSrc_apply_image {σ : κ → ι} (hσ : Function.Injective σ) (self : Ten ι)
    (src : Ten κ) (k : κ) : scatterSrc σ self src (σ k) = src k := by
  simp [scatterSrc, scatter_apply_image hσ, gather]

/-- … and every other position keeps `self`. -/
theorem scatterSrc_apply_of_ne {σ : κ → ι} {i : ι} (hi : ∀ k, σ k ≠ i) (self : Ten ι)
    (src : Ten κ) : scatterSrc σ self src i = self i := by
  simp [scatterSrc, scatter_apply_of_ne hi]

/-- `dself` is zero at the scattered positions … -/
theorem scatterSrcDself_apply_image {σ : κ → ι} (hσ : Function.Injective σ) (dy : Ten ι)
    (k : κ) : scatterSrcDself σ dy (σ k) = 0 := by
  simp [scatterSrcDself, scatter_apply_image hσ, gather]

/-- … and `dy` elsewhere. -/
theorem scatterSrcDself_apply_of_ne {σ : κ → ι} {i : ι} (hi : ∀ k, σ k ≠ i) (dy : Ten ι) :
    scatterSrcDself σ dy i = dy i := by
  simp [scatterSrcDself, scatter_apply_of_ne hi]

end Gradsmith.Rules
