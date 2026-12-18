import Gradsmith.Spec.Pointwise
import Gradsmith.Rules.Elementwise

namespace Gradsmith.Rules

open Ten Spec Finset

variable {ι : Type} [Fintype ι]

theorem hasDerivAt_rsqrt {a : ℝ} (ha : 0 < a) :
    HasDerivAt rsqrt (-(1 / 2) * rsqrt a ^ 3) a := by
  have hs : Real.sqrt a ≠ 0 := (Real.sqrt_pos.2 ha).ne'
  have h := (Real.hasDerivAt_sqrt ha.ne').inv hs
  convert h using 1
  · funext b; simp [rsqrt]
  · simp only [rsqrt]
    field_simp

/-- **rsqrt on the positive orthant.** -/
theorem rsqrtPos_isVJPAt (x : Ten ι) (hx : ∀ i, 0 < x i) :
    IsVJPAt (emap rsqrt) rsqrtVJP x :=
  (emap_isVJPAt rsqrt (fun a => -(1 / 2) * rsqrt a ^ 3) x fun i => hasDerivAt_rsqrt (hx i)).congr
    fun u => by ext i; simp only [emapVJP, rsqrtVJP, mk_apply]; ring

/-- **Division**, at points where no denominator vanishes. -/
theorem divP_isVJPAt (x : Ten (ι ⊕ ι)) (hb : ∀ i, x (Sum.inr i) ≠ 0) :
    IsVJPAt divP divPVJP x := by
  refine isVJPAt_of_line (fun i => ?_)
    (fun v i => (v (Sum.inl i) * x (Sum.inr i) - x (Sum.inl i) * v (Sum.inr i)) /
      x (Sum.inr i) ^ 2) (fun v i => ?_) (fun u v => ?_)
  · simp only [divP, mk_apply, fst_apply, snd_apply]
    have := hb i
    fun_prop (disch := exact this)
  · simp only [divP, mk_apply, fst_apply, snd_apply]
    convert (hasDerivAt_line x v (Sum.inl i)).div (hasDerivAt_line x v (Sum.inr i))
      (by simpa using hb i) using 1
    simp
  · simp only [divPVJP, Fintype.sum_sum_type, pair_inl, pair_inr, mk_apply, fst_apply,
      snd_apply, ← sum_add_distrib]
    refine sum_congr rfl fun i _ => ?_
    have := hb i
    field_simp
    ring

end Gradsmith.Rules
