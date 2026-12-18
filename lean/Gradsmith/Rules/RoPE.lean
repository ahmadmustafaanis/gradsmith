import Gradsmith.Spec.RoPE

namespace Gradsmith.Rules

open Ten Spec Finset

variable {T H : Type} [Fintype T] [Fintype H]

theorem rope_isVJP (θ : T → H → ℝ) : IsVJP (rope θ) (ropeVJP θ) := by
  intro x
  refine isVJPAt_of_line (fun p => ?_) (fun v p => rope θ v p) (fun v p => ?_) (fun u v => ?_)
  · simp only [rope, mk_apply]; split_ifs <;> fun_prop
  · simp only [rope, mk_apply]
    split_ifs
    · convert ((hasDerivAt_line x v _).mul_const _).sub ((hasDerivAt_line x v _).mul_const _)
        using 1
    · convert ((hasDerivAt_line x v _).mul_const _).add ((hasDerivAt_line x v _).mul_const _)
        using 1
  · simp only [ropeVJP, rope, mk_apply, Fintype.sum_prod_type, Fin.sum_univ_two]
    refine sum_congr rfl fun t _ => ?_
    rw [← sum_add_distrib, ← sum_add_distrib]
    refine sum_congr rfl fun j _ => ?_
    simp only [Fin.isValue, ite_true, one_ne_zero, ite_false, Real.cos_neg, Real.sin_neg]
    ring

end Gradsmith.Rules
