import Gradsmith.Spec.Elementwise

namespace Gradsmith.Rules

open Ten Spec Finset

variable {ι : Type} [Fintype ι]

theorem hasDerivAt_line_coord (x v : Ten ι) (i : ι) :
    HasDerivAt (fun t : ℝ => x i + t * v i) (v i) 0 := by
  simpa using ((hasDerivAt_id (0 : ℝ)).mul_const (v i)).const_add (x i)

theorem addP_isVJP : IsVJP (addP (ι := ι)) addPVJP := by
  intro x
  refine isVJPAt_of_line (fun i => ?_) (fun v i => v (Sum.inl i) + v (Sum.inr i))
    (fun v i => ?_) (fun u v => ?_)
  · simp only [addP, mk_apply, fst_apply, snd_apply]; fun_prop
  · simp only [addP, mk_apply, fst_apply, snd_apply]
    exact (hasDerivAt_line x v _).add (hasDerivAt_line x v _)
  · simp only [addPVJP, Fintype.sum_sum_type, pair_inl, pair_inr, add_mul, sum_add_distrib]

theorem mulP_isVJP : IsVJP (mulP (ι := ι)) mulPVJP := by
  intro x
  refine isVJPAt_of_line (fun i => ?_)
    (fun v i => v (Sum.inl i) * x (Sum.inr i) + x (Sum.inl i) * v (Sum.inr i))
    (fun v i => ?_) (fun u v => ?_)
  · simp only [mulP, mk_apply, fst_apply, snd_apply]; fun_prop
  · simp only [mulP, mk_apply, fst_apply, snd_apply]
    convert (hasDerivAt_line x v _).mul (hasDerivAt_line x v _) using 1
    simp
  · simp only [mulPVJP, Fintype.sum_sum_type, pair_inl, pair_inr, mk_apply, fst_apply,
      snd_apply, add_mul, sum_add_distrib]
    congr 1 <;> exact sum_congr rfl fun i _ => by ring

theorem scale_isVJP (c : ℝ) : IsVJP (scale (ι := ι) c) (scaleVJP c) := by
  intro x
  refine isVJPAt_of_line (fun i => ?_) (fun v i => c * v i) (fun v i => ?_) (fun u v => ?_)
  · simp only [scale, mk_apply]; fun_prop
  · simp only [scale, mk_apply]
    exact (hasDerivAt_line x v i).const_mul c
  · simp only [scaleVJP, mk_apply]
    exact sum_congr rfl fun i _ => by ring

/-- A scalar function applied elementwise, at a point where it is differentiable in every
entry (e.g. `rsqrt` on the positive orthant). -/
theorem emap_isVJPAt (φ φ' : ℝ → ℝ) (x : Ten ι) (h : ∀ i, HasDerivAt φ (φ' (x i)) (x i)) :
    IsVJPAt (emap φ) (emapVJP φ') x := by
  refine isVJPAt_of_line (fun i => ?_) (fun v i => φ' (x i) * v i) (fun v i => ?_)
    (fun u v => ?_)
  · simp only [emap, mk_apply]
    exact (h i).differentiableAt.comp x ((Ten.differentiable_apply i) x)
  · simp only [emap, mk_apply]
    convert hasDerivAt_line_comp x v i (h i) using 1
  · simp only [emapVJP, mk_apply]
    exact sum_congr rfl fun i _ => by ring

/-- Any differentiable scalar function applied elementwise. -/
theorem emap_isVJP (φ φ' : ℝ → ℝ) (h : ∀ a, HasDerivAt φ (φ' a) a) :
    IsVJP (emap (ι := ι) φ) (emapVJP φ') :=
  fun x => emap_isVJPAt φ φ' x fun i => h (x i)

/-! ### Sigmoid / SiLU / SwiGLU -/

theorem one_add_exp_neg_pos (a : ℝ) : 0 < 1 + Real.exp (-a) := by positivity

theorem hasDerivAt_sigmoid (a : ℝ) : HasDerivAt sigmoid (sigmoid a * (1 - sigmoid a)) a := by
  have h : HasDerivAt (fun a => 1 + Real.exp (-a)) (-Real.exp (-a)) a := by
    simpa using ((Real.hasDerivAt_exp (-a)).comp a (hasDerivAt_neg a)).const_add 1
  have := (hasDerivAt_const a (1 : ℝ)).div h (one_add_exp_neg_pos a).ne'
  convert this using 1
  · funext b; simp [sigmoid]
  · have h1 := (one_add_exp_neg_pos a).ne'
    simp only [sigmoid]
    field_simp
    ring

@[fun_prop] theorem differentiable_sigmoid : Differentiable ℝ sigmoid :=
  fun a => (hasDerivAt_sigmoid a).differentiableAt

theorem hasDerivAt_silu (a : ℝ) : HasDerivAt silu (silu' a) a := by
  have := (hasDerivAt_id a).mul (hasDerivAt_sigmoid a)
  convert this using 1
  · funext b; simp [silu]
  · simp only [silu', id]
    ring

@[fun_prop] theorem differentiable_silu : Differentiable ℝ silu :=
  fun a => (hasDerivAt_silu a).differentiableAt

theorem silu_isVJP : IsVJP (emap (ι := ι) silu) (emapVJP silu') :=
  emap_isVJP silu silu' hasDerivAt_silu

theorem swigluP_isVJP : IsVJP (swigluP (ι := ι)) swigluPVJP := by
  intro x
  refine isVJPAt_of_line (fun i => ?_)
    (fun v i => silu' (x (Sum.inl i)) * v (Sum.inl i) * x (Sum.inr i) +
      silu (x (Sum.inl i)) * v (Sum.inr i))
    (fun v i => ?_) (fun u v => ?_)
  · simp only [swigluP, mk_apply, fst_apply, snd_apply]; fun_prop
  · simp only [swigluP, mk_apply, fst_apply, snd_apply]
    have h1 := hasDerivAt_line_comp x v (Sum.inl i) (hasDerivAt_silu (x (Sum.inl i)))
    convert h1.mul (hasDerivAt_line x v (Sum.inr i)) using 1
    simp
  · simp only [swigluPVJP, Fintype.sum_sum_type, pair_inl, pair_inr, mk_apply, fst_apply,
      snd_apply, add_mul, sum_add_distrib]
    congr 1 <;> exact sum_congr rfl fun i _ => by ring

end Gradsmith.Rules
