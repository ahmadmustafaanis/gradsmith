import Gradsmith.Spec.Softmax

namespace Gradsmith.Rules

open Ten Spec Finset

variable {R J : Type} [Fintype R] [Fintype J]

theorem mexp_nonneg (allowed : R → J → Bool) (S : Ten (R × J)) (p : R × J) :
    0 ≤ mexp allowed S p := by
  unfold mexp; split_ifs <;> positivity

theorem rowZ_pos (allowed : R → J → Bool) (h : RowsNonempty allowed) (S : Ten (R × J)) (r : R) :
    0 < rowZ allowed S r := by
  obtain ⟨j, hj⟩ := h r
  unfold rowZ
  calc (0 : ℝ) < mexp allowed S (r, j) := by simp [mexp, hj, Real.exp_pos]
    _ ≤ ∑ j, mexp allowed S (r, j) :=
      Finset.single_le_sum (f := fun j => mexp allowed S (r, j))
        (fun j _ => mexp_nonneg _ _ _) (mem_univ j)

@[fun_prop] theorem differentiable_mexp (allowed : R → J → Bool) (p : R × J) :
    Differentiable ℝ (fun S : Ten (R × J) => mexp allowed S p) := by
  unfold mexp; fun_prop

@[fun_prop] theorem differentiable_rowZ (allowed : R → J → Bool) (r : R) :
    Differentiable ℝ (fun S : Ten (R × J) => rowZ allowed S r) := by
  unfold rowZ; fun_prop

theorem hasDerivAt_mexp (allowed : R → J → Bool) (x v : Ten (R × J)) (p : R × J) :
    HasDerivAt (fun t : ℝ => mexp allowed (x + t • v) p) (mexp allowed x p * v p) 0 := by
  unfold mexp
  have := (hasDerivAt_line_comp x v p (Real.hasDerivAt_exp (x p))).const_mul
    (if allowed p.1 p.2 then (1 : ℝ) else 0)
  convert this using 1
  ring

theorem hasDerivAt_rowZ (allowed : R → J → Bool) (x v : Ten (R × J)) (r : R) :
    HasDerivAt (fun t : ℝ => rowZ allowed (x + t • v) r)
      (∑ j, mexp allowed x (r, j) * v (r, j)) 0 := by
  unfold rowZ
  exact HasDerivAt.fun_sum fun j _ => hasDerivAt_mexp allowed x v (r, j)

/-- **Masked row softmax.** -/
theorem softmax_isVJP (allowed : R → J → Bool) (h : RowsNonempty allowed) :
    IsVJP (softmax allowed) (softmaxVJP allowed) := by
  intro x
  refine isVJPAt_of_line (fun p => ?_)
    (fun v p => softmax allowed x p * (v p - ∑ j, softmax allowed x (p.1, j) * v (p.1, j)))
    (fun v p => ?_) (fun u v => ?_)
  · simp only [softmax, mk_apply]
    have hz := (rowZ_pos allowed h x p.1).ne'
    fun_prop (disch := exact hz)
  · have hz := (rowZ_pos allowed h x p.1).ne'
    have hq := (hasDerivAt_mexp allowed x v p).div (hasDerivAt_rowZ allowed x v p.1)
      (by simpa using hz)
    simp only [softmax, mk_apply]
    convert hq using 1
    simp only [zero_smul, add_zero]
    rw [show ∑ j, mexp allowed x (p.1, j) / rowZ allowed x p.1 * v (p.1, j)
        = (∑ j, mexp allowed x (p.1, j) * v (p.1, j)) / rowZ allowed x p.1 by
      rw [Finset.sum_div]; exact sum_congr rfl fun j _ => by ring]
    field_simp
  · simp only [softmaxVJP, mk_apply, Fintype.sum_prod_type]
    refine sum_congr rfl fun r _ => ?_
    simp only [mul_sub, sub_mul, sum_sub_distrib]
    congr 1
    · exact sum_congr rfl fun j _ => by ring
    · simp only [Finset.mul_sum, Finset.sum_mul]
      rw [Finset.sum_comm]
      exact sum_congr rfl fun j _ => sum_congr rfl fun j' _ => by ring

end Gradsmith.Rules
