import Gradsmith.Spec.CrossEntropy

namespace Gradsmith.Rules

open Ten Spec Finset

variable {N C : Type} [Fintype N] [Fintype C] [DecidableEq C]

omit [DecidableEq C] in
theorem sumExp_pos [Nonempty C] (z : Ten (N × C)) (n : N) : 0 < ∑ c, Real.exp (z (n, c)) :=
  Finset.sum_pos (fun _ _ => Real.exp_pos _) univ_nonempty

/-- **Mean cross-entropy** (needs at least one class). -/
theorem crossEntropy_isVJP [Nonempty C] (y : N → C) :
    IsVJP (crossEntropy (N := N) (C := C) y) (crossEntropyVJP y) := by
  intro x
  refine isVJPAt_of_line (fun k => ?_)
    (fun v _ => (∑ n, ((∑ c, Real.exp (x (n, c)) * v (n, c)) / ∑ c, Real.exp (x (n, c))
        - v (n, y n))) / Fintype.card N)
    (fun v k => ?_) (fun u v => ?_)
  · simp only [crossEntropy, logSumExp, mk_apply]
    have hz := fun n => (sumExp_pos x n).ne'
    fun_prop (disch := exact hz _)
  · simp only [crossEntropy, logSumExp, mk_apply]
    refine HasDerivAt.div_const (HasDerivAt.fun_sum fun n _ => ?_) _
    have hZ : HasDerivAt (fun t : ℝ => ∑ c, Real.exp ((x + t • v) (n, c)))
        (∑ c, Real.exp (x (n, c)) * v (n, c)) 0 :=
      HasDerivAt.fun_sum fun c _ => hasDerivAt_line_comp x v (n, c) (Real.hasDerivAt_exp _)
    have hl := hZ.log (by simpa using (sumExp_pos x n).ne')
    convert hl.sub (hasDerivAt_line x v (n, y n)) using 1
    simp
  · simp only [crossEntropyVJP, probs, mk_apply, Fintype.sum_prod_type, Fintype.sum_unique,
      PUnit.default_eq_unit]
    rw [Finset.sum_div, Finset.sum_mul]
    refine sum_congr rfl fun n _ => ?_
    have hz := (sumExp_pos x n).ne'
    have e1 : ∀ c, v (n, c) * (u () * (Real.exp (x (n, c)) / ∑ c, Real.exp (x (n, c)) -
        (if c = y n then 1 else 0)) / Fintype.card N) =
        u () / Fintype.card N * (Real.exp (x (n, c)) * v (n, c) / ∑ c, Real.exp (x (n, c))) -
        u () / Fintype.card N * ((if c = y n then 1 else 0) * v (n, c)) := fun c => by ring
    rw [sum_congr rfl fun c _ => e1 c, sum_sub_distrib, ← mul_sum, ← mul_sum, ← sum_div]
    simp only [ite_mul, one_mul, zero_mul, sum_ite_eq', mem_univ, ite_true]
    ring

end Gradsmith.Rules
