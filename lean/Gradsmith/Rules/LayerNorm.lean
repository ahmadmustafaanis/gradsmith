import Gradsmith.Spec.LayerNorm

namespace Gradsmith.Rules

open Ten Spec Finset

variable {T D : Type} [Fintype T] [Fintype D]

theorem sum_sub_lnMean (x : Ten (T × D)) (t : T) : ∑ e, (x (t, e) - lnMean x t) = 0 := by
  rw [sum_sub_distrib, sum_const, card_univ, nsmul_eq_mul]
  unfold lnMean
  by_cases h : Fintype.card D = 0
  · have := Fintype.card_eq_zero_iff.1 h
    simp
  · have : (Fintype.card D : ℝ) ≠ 0 := by exact_mod_cast h
    field_simp
    ring

theorem lnVar_add_eps_pos {eps : ℝ} (heps : 0 < eps) (x : Ten (T × D)) (t : T) :
    0 < lnVar x t + eps := by
  have : 0 ≤ lnVar x t := by unfold lnVar; positivity
  linarith

theorem differentiable_lnMean (t : T) : Differentiable ℝ (fun x : Ten (T × D) => lnMean x t) := by
  unfold lnMean; fun_prop

theorem differentiable_lnVar (t : T) : Differentiable ℝ (fun x : Ten (T × D) => lnVar x t) := by
  have := differentiable_lnMean (D := D) t
  unfold lnVar; fun_prop

theorem differentiable_lnHat {eps : ℝ} (heps : 0 < eps) (p : T × D) :
    Differentiable ℝ (fun x : Ten (T × D) => lnHat eps x p) := fun x => by
  have hm := differentiable_lnMean (D := D) p.1
  have hi : DifferentiableAt ℝ (fun x : Ten (T × D) => lnInv eps x p.1) x := by
    unfold lnInv
    exact ((differentiable_lnVar p.1 x).add_const eps).rpow_const
      (Or.inl (lnVar_add_eps_pos heps x p.1).ne')
  unfold lnHat
  fun_prop

theorem hasDerivAt_lnMean (x v : Ten (T × D)) (t : T) :
    HasDerivAt (fun s : ℝ => lnMean (x + s • v) t) ((∑ e, v (t, e)) / Fintype.card D) 0 := by
  unfold lnMean
  exact (HasDerivAt.fun_sum fun e _ => hasDerivAt_line x v (t, e)).div_const _

theorem hasDerivAt_lnVar (x v : Ten (T × D)) (t : T) :
    HasDerivAt (fun s : ℝ => lnVar (x + s • v) t)
      ((∑ e, 2 * (x (t, e) - lnMean x t) * (v (t, e) - (∑ e, v (t, e)) / Fintype.card D)) /
        Fintype.card D) 0 := by
  unfold lnVar
  refine (HasDerivAt.fun_sum fun d _ => ?_).div_const _
  have h := (hasDerivAt_line x v (t, d)).sub (hasDerivAt_lnMean x v t)
  convert h.mul h using 1
  · funext s; simp only [Pi.mul_apply, Pi.sub_apply]; ring
  · simp; ring

theorem hasDerivAt_lnInv {eps : ℝ} (heps : 0 < eps) (x v : Ten (T × D)) (t : T) :
    HasDerivAt (fun s : ℝ => lnInv eps (x + s • v) t)
      (-(lnInv eps x t ^ 3 / Fintype.card D) *
        ∑ e, (x (t, e) - lnMean x t) * (v (t, e) - (∑ e, v (t, e)) / Fintype.card D)) 0 := by
  have hpos := lnVar_add_eps_pos heps x t
  have hm := (hasDerivAt_lnVar x v t).add_const eps
  have := hm.rpow_const (p := -(1 / 2 : ℝ)) (Or.inl (by simpa using hpos.ne'))
  unfold lnInv
  convert this using 1
  simp only [zero_smul, add_zero]
  have e : (lnVar x t + eps) ^ (-(1 / 2 : ℝ) - 1) = ((lnVar x t + eps) ^ (-(1 / 2 : ℝ))) ^ 3 := by
    rw [← Real.rpow_natCast, ← Real.rpow_mul hpos.le]; norm_num
  rw [e, show ∑ e, 2 * (x (t, e) - lnMean x t) * (v (t, e) - (∑ e, v (t, e)) / Fintype.card D)
      = 2 * ∑ e, (x (t, e) - lnMean x t) * (v (t, e) - (∑ e, v (t, e)) / Fintype.card D) by
    rw [mul_sum]; exact sum_congr rfl fun _ _ => by ring]
  ring

/-- Directional derivative of `x̂` along `v`. -/
noncomputable def lnHatD (eps : ℝ) (x v : Ten (T × D)) (p : T × D) : ℝ :=
  (v p - (∑ e, v (p.1, e)) / Fintype.card D) * lnInv eps x p.1 +
    (x p - lnMean x p.1) * (-(lnInv eps x p.1 ^ 3 / Fintype.card D) *
      ∑ e, (x (p.1, e) - lnMean x p.1) * (v (p.1, e) - (∑ e, v (p.1, e)) / Fintype.card D))

theorem hasDerivAt_lnHat {eps : ℝ} (heps : 0 < eps) (x v : Ten (T × D)) (p : T × D) :
    HasDerivAt (fun s : ℝ => lnHat eps (x + s • v) p) (lnHatD eps x v p) 0 := by
  unfold lnHat
  convert ((hasDerivAt_line x v p).sub (hasDerivAt_lnMean x v p.1)).mul
    (hasDerivAt_lnInv heps x v p.1) using 1
  simp [lnHatD]

/-- The per-row algebra of the LayerNorm adjoint identity. -/
theorem layernorm_adj_row (a X W u bw bb : D → ℝ) (μ dμ r K n : ℝ)
    (hμ : ∑ e, (X e - μ) = 0) (hdμ : dμ = (∑ e, a e) / n) (hK : K = r ^ 3 / n) :
    ∑ d, (((a d - dμ) * r + (X d - μ) * (-K * ∑ e, (X e - μ) * (a e - dμ))) * W d +
        (X d - μ) * r * bw d + bb d) * u d =
      ∑ d, a d * (r * (W d * u d - (∑ e, W e * u e) / n -
          (X d - μ) * r * (∑ e, W e * u e * ((X e - μ) * r)) / n)) +
        ∑ d, bw d * (u d * ((X d - μ) * r)) + ∑ d, bb d * u d := by
  set S := ∑ e, (X e - μ) * (a e - dμ) with hS
  set G := ∑ e, W e * u e with hG
  set H := ∑ e, W e * u e * ((X e - μ) * r) with hH
  have h1 : ∀ d, (((a d - dμ) * r + (X d - μ) * (-K * S)) * W d + (X d - μ) * r * bw d + bb d) *
      u d = r * (a d * W d * u d) + (-dμ * r) * (W d * u d) + (-K * S) * ((X d - μ) * W d * u d) +
        bw d * (u d * ((X d - μ) * r)) + bb d * u d := fun d => by ring
  have h2 : ∀ d, a d * (r * (W d * u d - G / n - (X d - μ) * r * H / n)) =
      r * (a d * W d * u d) + (-r * G / n) * a d + (-r * r * H / n) * (a d * (X d - μ)) :=
    fun d => by ring
  simp only [h1, h2, sum_add_distrib, ← mul_sum]
  have hS' : S = ∑ e, a e * (X e - μ) := by
    calc S = ∑ e, (a e * (X e - μ) - dμ * (X e - μ)) := sum_congr rfl fun _ _ => by ring
      _ = ∑ e, a e * (X e - μ) - dμ * ∑ e, (X e - μ) := by rw [sum_sub_distrib, mul_sum]
      _ = ∑ e, a e * (X e - μ) := by rw [hμ, mul_zero, sub_zero]
  have hH' : H = r * ∑ e, (X e - μ) * W e * u e := by
    rw [hH, mul_sum]; exact sum_congr rfl fun _ _ => by ring
  have hG' : ∑ d, W d * u d = G := rfl
  rw [hG', hS', hH', hdμ, hK]
  ring

/-- **LayerNorm** (joint in `x`, `w`, `b`; input packed `((x, w), b)`), for `eps > 0`. -/
theorem layernorm_isVJP {eps : ℝ} (heps : 0 < eps) :
    IsVJP (layernormP (T := T) (D := D) eps) (layernormPVJP eps) := by
  intro x
  refine isVJPAt_of_line (fun p => ?_)
    (fun v p => lnHatD eps (fst (fst x)) (fst (fst v)) p * snd (fst x) p.2 +
      lnHat eps (fst (fst x)) p * snd (fst v) p.2 + snd v p.2)
    (fun v p => ?_) (fun u v => ?_)
  · simp only [layernormP, layernorm, mk_apply]
    have := differentiable_lnHat (T := T) (D := D) heps p
    fun_prop
  · simp only [layernormP, layernorm, mk_apply, fst_add_smul, snd_add_smul]
    convert ((hasDerivAt_lnHat heps (fst (fst x)) (fst (fst v)) p).mul
      (hasDerivAt_line (snd (fst x)) (snd (fst v)) p.2)).add
      (hasDerivAt_line (snd x) (snd v) p.2) using 1
    simp
  · simp only [layernormPVJP, layernormDx, layernormDw, layernormDb, lnHat, lnHatD,
      Fintype.sum_sum_type, Fintype.sum_prod_type, pair_inl, pair_inr, mk_apply, fst_apply,
      snd_apply]
    conv_rhs => enter [1, 2]; simp only [mul_sum]; rw [Finset.sum_comm]
    conv_rhs => enter [2]; simp only [mul_sum]; rw [Finset.sum_comm]
    rw [← sum_add_distrib, ← sum_add_distrib]
    refine sum_congr rfl fun t _ => ?_
    exact layernorm_adj_row (fun d => v (Sum.inl (Sum.inl (t, d))))
      (fun d => x (Sum.inl (Sum.inl (t, d)))) (fun d => x (Sum.inl (Sum.inr d)))
      (fun d => u (t, d)) (fun d => v (Sum.inl (Sum.inr d))) (fun d => v (Sum.inr d))
      (lnMean (fst (fst x)) t) _ (lnInv eps (fst (fst x)) t) _ _
      (by simpa using sum_sub_lnMean (fst (fst x)) t) rfl rfl

end Gradsmith.Rules
