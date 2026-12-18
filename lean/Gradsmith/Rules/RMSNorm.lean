import Gradsmith.Spec.RMSNorm

namespace Gradsmith.Rules

open Ten Spec Finset

variable {T D : Type} [Fintype T] [Fintype D]

theorem meanSq_add_eps_pos {eps : ℝ} (heps : 0 < eps) (x : Ten (T × D)) (t : T) :
    0 < meanSq x t + eps := by
  have : 0 ≤ meanSq x t := by unfold meanSq; positivity
  linarith

theorem differentiable_meanSq (t : T) : Differentiable ℝ (fun x : Ten (T × D) => meanSq x t) := by
  unfold meanSq; fun_prop

theorem differentiable_rmsInv {eps : ℝ} (heps : 0 < eps) (t : T) :
    Differentiable ℝ (fun x : Ten (T × D) => rmsInv eps x t) := fun x => by
  unfold rmsInv
  exact ((differentiable_meanSq t x).add_const eps).rpow_const
    (Or.inl (meanSq_add_eps_pos heps x t).ne')

theorem hasDerivAt_meanSq (x v : Ten (T × D)) (t : T) :
    HasDerivAt (fun s : ℝ => meanSq (x + s • v) t)
      ((∑ d, 2 * x (t, d) * v (t, d)) / Fintype.card D) 0 := by
  unfold meanSq
  refine (HasDerivAt.fun_sum fun d _ => ?_).div_const _
  convert (hasDerivAt_line x v (t, d)).mul (hasDerivAt_line x v (t, d)) using 1
  · funext s; simp only [Pi.mul_apply]; ring
  · simp; ring

theorem hasDerivAt_rmsInv {eps : ℝ} (heps : 0 < eps) (x v : Ten (T × D)) (t : T) :
    HasDerivAt (fun s : ℝ => rmsInv eps (x + s • v) t)
      (-(rmsInv eps x t ^ 3 / Fintype.card D) * ∑ e, x (t, e) * v (t, e)) 0 := by
  have hpos := meanSq_add_eps_pos heps x t
  have hm := (hasDerivAt_meanSq x v t).add_const eps
  have := hm.rpow_const (p := -(1 / 2 : ℝ)) (Or.inl (by simpa using hpos.ne'))
  unfold rmsInv
  convert this using 1
  simp only [zero_smul, add_zero]
  have e : (meanSq x t + eps) ^ (-(1 / 2 : ℝ) - 1) = ((meanSq x t + eps) ^ (-(1 / 2 : ℝ))) ^ 3 := by
    rw [← Real.rpow_natCast, ← Real.rpow_mul hpos.le]; norm_num
  rw [e, show ∑ d, 2 * x (t, d) * v (t, d) = 2 * ∑ d, x (t, d) * v (t, d) by
    rw [mul_sum]; exact sum_congr rfl fun _ _ => by ring]
  ring

/-- The per-row algebra of the RMSNorm adjoint identity. -/
theorem rmsnorm_adj_row (a X W u b : D → ℝ) (r K : ℝ) :
    ∑ d, (a d * r * W d + X d * (-K * ∑ e, X e * a e) * W d + X d * r * b d) * u d =
      ∑ d, a d * (r * (W d * u d) - K * X d * ∑ e, W e * u e * X e) +
        ∑ d, b d * (u d * X d * r) := by
  have h1 : ∀ d, (a d * r * W d + X d * (-K * ∑ e, X e * a e) * W d + X d * r * b d) * u d =
      a d * (r * (W d * u d)) + (-K * ∑ e, X e * a e) * (X d * W d * u d) +
        b d * (u d * X d * r) := fun d => by ring
  have h2 : ∀ d, a d * (r * (W d * u d) - K * X d * ∑ e, W e * u e * X e) =
      a d * (r * (W d * u d)) - (K * ∑ e, W e * u e * X e) * (X d * a d) := fun d => by ring
  simp only [h1, h2, sum_add_distrib, sum_sub_distrib, ← mul_sum]
  have h3 : ∑ d, X d * W d * u d = ∑ e, W e * u e * X e := sum_congr rfl fun _ _ => by ring
  rw [h3]
  ring

/-- **RMSNorm** (joint in `x` and `w`), for `eps > 0`. -/
theorem rmsnorm_isVJP {eps : ℝ} (heps : 0 < eps) :
    IsVJP (rmsnormP (T := T) (D := D) eps) (rmsnormPVJP eps) := by
  intro x
  refine isVJPAt_of_line (fun p => ?_)
    (fun v p => fst v p * rmsInv eps (fst x) p.1 * snd x p.2 +
      fst x p * (-(rmsInv eps (fst x) p.1 ^ 3 / Fintype.card D) *
        ∑ e, fst x (p.1, e) * fst v (p.1, e)) * snd x p.2 +
      fst x p * rmsInv eps (fst x) p.1 * snd v p.2)
    (fun v p => ?_) (fun u v => ?_)
  · simp only [rmsnormP, rmsnorm, mk_apply]
    have := differentiable_rmsInv (D := D) heps p.1
    fun_prop
  · simp only [rmsnormP, rmsnorm, mk_apply, fst_add_smul, snd_add_smul]
    have hr := hasDerivAt_rmsInv heps (fst x) (fst v) p.1
    convert ((hasDerivAt_line (fst x) (fst v) p).mul hr).mul
      (hasDerivAt_line (snd x) (snd v) p.2) using 1
    simp
    ring
  · simp only [rmsnormPVJP, rmsnormDx, rmsnormDw, Fintype.sum_sum_type, Fintype.sum_prod_type,
      pair_inl, pair_inr, mk_apply, fst_apply, snd_apply]
    conv_rhs => enter [2]; simp only [mul_sum]; rw [Finset.sum_comm]
    rw [← sum_add_distrib]
    refine sum_congr rfl fun t _ => ?_
    exact rmsnorm_adj_row (fun d => v (Sum.inl (t, d))) (fun d => x (Sum.inl (t, d)))
      (fun d => x (Sum.inr d)) (fun d => u (t, d)) (fun d => v (Sum.inr d))
      (rmsInv eps (fst x) t) (rmsInv eps (fst x) t ^ 3 / Fintype.card D)

end Gradsmith.Rules
