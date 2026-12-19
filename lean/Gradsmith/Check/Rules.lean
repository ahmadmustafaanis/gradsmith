/-
Gradsmith.Check.Rules — VJP theorems for the `aten` ops, and combinators to build the
rule of a fused segment (`IsVJP.comp` for chains, `IsVJP.fanout` + `fst_isVJP`/`snd_isVJP`
for DAGs).

Every rule is stated with its VJP written in `aten` ops, e.g.
`exp_isVJP : IsVJP exp (fun x u => mul u (exp x))`.  Binary ops take their two inputs
packed as `Ten (α ⊕ β)` (`Ten.pair`).

Ops differentiable only on part of the domain have pointwise (`IsVJPAt`) rules with the
hypothesis spelled out: `relu` (no entry `= 0`), `rsqrt` (`> 0`), `sqrt`/`log`/`div`
(`≠ 0`).  `relu2` is C¹, so it has a global rule.
-/
import Gradsmith.Check.Aten
import Gradsmith.Rules.Elementwise
import Gradsmith.Rules.Pointwise
import Gradsmith.Rules.Softmax
import Gradsmith.Rules.Linear
import Gradsmith.Rules.Embedding
import Gradsmith.Rules.Gelu

open scoped Topology

noncomputable section

namespace Gradsmith

open Ten Finset

variable {ι α β : Type} [Fintype ι] [Fintype α] [Fintype β]

/-! ### Combinators -/

/-- Fan-out: `y ↦ (f y, g y)`; the cotangents of the two uses add up. -/
theorem IsVJP.fanout {γ : Type} [Fintype γ] {f : Ten ι → Ten α} {g : Ten ι → Ten γ}
    {fb : Ten ι → Ten α → Ten ι} {gb : Ten ι → Ten γ → Ten ι}
    (hf : IsVJP f fb) (hg : IsVJP g gb) :
    IsVJP (fun y => pair (f y) (g y)) (fun y u => fb y (fst u) + gb y (snd u)) :=
  fun x => isVJPAt_pair (hf x) (hg x)

theorem fst_isVJP : IsVJP (fst : Ten (α ⊕ β) → Ten α) (fun _ u => pair u 0) := by
  classical
  refine ((isVJP_gather (Sum.inl : α → α ⊕ β)).congr_fun fun _ => rfl).congr fun _ u => ?_
  ext i; rcases i with i | i <;> simp [scatter]

theorem snd_isVJP : IsVJP (snd : Ten (α ⊕ β) → Ten β) (fun _ u => pair 0 u) := by
  classical
  refine ((isVJP_gather (Sum.inr : β → α ⊕ β)).congr_fun fun _ => rfl).congr fun _ u => ?_
  ext i; rcases i with i | i <;> simp [scatter]

namespace aten

variable {κ R D V M K N : Type} [Fintype κ] [Fintype R] [Fintype D] [Fintype V]
  [Fintype M] [Fintype K] [Fintype N]

/-! ### Elementwise maps -/

/-- An entrywise scalar function `y i = φ i (x i)`, at a point where each is differentiable. -/
theorem isVJPAt_pointwise {f : Ten ι → Ten ι} {fb : Ten ι → Ten ι → Ten ι} {x : Ten ι}
    (φ φ' : ι → ℝ → ℝ) (h : ∀ i, HasDerivAt (φ i) (φ' i (x i)) (x i))
    (hf : ∀ y, f y = mk fun i => φ i (y i)) (hb : ∀ u i, fb x u i = u i * φ' i (x i)) :
    IsVJPAt f fb x := by
  have hf' : f = fun y => mk fun i => φ i (y i) := funext hf
  subst hf'
  refine isVJPAt_of_line (fun i => ?_) (fun v i => φ' i (x i) * v i) (fun v i => ?_)
    (fun u v => ?_)
  · simp only [mk_apply]; exact (h i).differentiableAt.comp x ((Ten.differentiable_apply i) x)
  · simp only [mk_apply]; exact hasDerivAt_line_comp x v i (h i)
  · simp only [hb]; exact sum_congr rfl fun i _ => by ring

theorem isVJP_pointwise {f : Ten ι → Ten ι} {fb : Ten ι → Ten ι → Ten ι}
    (φ φ' : ι → ℝ → ℝ) (h : ∀ i a, HasDerivAt (φ i) (φ' i a) a)
    (hf : ∀ y, f y = mk fun i => φ i (y i)) (hb : ∀ x u i, fb x u i = u i * φ' i (x i)) :
    IsVJP f fb := fun x =>
  isVJPAt_pointwise φ φ' (fun i => h i (x i)) hf (hb x)

theorem neg_isVJP : IsVJP (neg (ι := ι)) (fun _ u => neg u) :=
  isVJP_pointwise (fun _ a => -a) (fun _ _ => -1) (fun _ a => hasDerivAt_neg a)
    (fun _ => rfl) (fun _ _ _ => by simp [neg])

theorem scale_isVJP (c : ℝ) : IsVJP (scale (ι := ι) c) (fun _ u => scale c u) :=
  isVJP_pointwise (fun _ a => c * a) (fun _ _ => c)
    (fun _ a => by simpa using (hasDerivAt_id a).const_mul c) (fun _ => rfl)
    (fun _ _ _ => by simp [scale, mul_comm])

theorem divc_isVJP (c : ℝ) : IsVJP (fun x : Ten ι => divc x c) (fun _ u => divc u c) :=
  isVJP_pointwise (fun _ a => a / c) (fun _ _ => 1 / c)
    (fun _ a => by simpa using (hasDerivAt_id a).div_const c) (fun _ => rfl)
    (fun _ _ _ => by simp [divc, div_eq_mul_inv])

theorem addc_isVJP (c : ℝ) : IsVJP (fun x : Ten ι => addc x c) (fun _ u => u) :=
  isVJP_pointwise (fun _ a => a + c) (fun _ _ => 1)
    (fun _ a => by simpa using (hasDerivAt_id a).add_const c) (fun _ => rfl)
    (fun _ _ _ => by simp)

theorem rsubc_isVJP (c : ℝ) : IsVJP (rsubc (ι := ι) c) (fun _ u => neg u) :=
  isVJP_pointwise (fun _ a => c - a) (fun _ _ => -1)
    (fun _ a => by simpa using (hasDerivAt_id a).const_sub c) (fun _ => rfl)
    (fun _ _ _ => by simp [neg])

/-- `d(xⁿ) = n·xⁿ⁻¹`. -/
theorem pow_isVJP (n : ℕ) :
    IsVJP (fun x : Ten ι => pow x n) (fun x u => mul u (scale n (pow x (n - 1)))) :=
  isVJP_pointwise (fun _ a => a ^ n) (fun _ a => n * a ^ (n - 1))
    (fun _ a => hasDerivAt_pow n a) (fun _ => rfl) (fun _ _ _ => by simp [mul, scale, pow])

theorem exp_isVJP : IsVJP (exp (ι := ι)) (fun x u => mul u (exp x)) :=
  isVJP_pointwise (fun _ a => Real.exp a) (fun _ a => Real.exp a)
    (fun _ a => Real.hasDerivAt_exp a) (fun _ => rfl) (fun _ _ _ => by simp [mul, exp])

theorem sigmoid_isVJP :
    IsVJP (sigmoid (ι := ι)) (fun x u => mul u (mul (sigmoid x) (rsubc 1 (sigmoid x)))) :=
  isVJP_pointwise (fun _ a => Spec.sigmoid a) (fun _ a => Spec.sigmoid a * (1 - Spec.sigmoid a))
    (fun _ a => Rules.hasDerivAt_sigmoid a) (fun _ => rfl)
    (fun _ _ _ => by simp [mul, sigmoid, rsubc])

theorem tanh_isVJP : IsVJP (tanh (ι := ι)) (fun x u => mul u (rsubc 1 (pow (tanh x) 2))) :=
  isVJP_pointwise (fun _ a => Real.tanh a) (fun _ a => 1 - Real.tanh a ^ 2)
    (fun _ a => Rules.hasDerivAt_tanh a) (fun _ => rfl)
    (fun _ _ _ => by simp [mul, tanh, rsubc, pow])

theorem silu_isVJP : IsVJP (silu (ι := ι)) (fun x u => mk fun i => u i * Spec.silu' (x i)) :=
  isVJP_pointwise (fun _ a => Spec.silu a) (fun _ a => Spec.silu' a)
    (fun _ a => Rules.hasDerivAt_silu a) (fun _ => rfl) (fun _ _ _ => by simp)

theorem hasDerivAt_relu2F (a : ℝ) : HasDerivAt relu2F (2 * max a 0) a := by
  rcases lt_trichotomy a 0 with ha | ha | ha
  · have : relu2F =ᶠ[𝓝 a] fun _ => 0 :=
      (eventually_lt_nhds ha).mono fun y hy => by simp [relu2F, max_eq_right hy.le]
    rw [max_eq_right ha.le, mul_zero]
    exact (hasDerivAt_const a 0).congr_of_eventuallyEq this
  · subst ha
    rw [max_self, mul_zero, hasDerivAt_iff_isLittleO_nhds_zero]
    simp only [zero_add, relu2F, max_self, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true,
      zero_pow, sub_zero, smul_eq_mul, mul_zero]
    refine Asymptotics.IsBigO.trans_isLittleO (g := fun h : ℝ => h ^ 2) ?_
      (Asymptotics.isLittleO_pow_id one_lt_two)
    refine Asymptotics.IsBigO.of_bound 1 (Filter.Eventually.of_forall fun h => ?_)
    simp only [norm_pow, Real.norm_eq_abs, one_mul]
    have habs : |max h 0| ≤ |h| := by
      rcases le_total h 0 with hh | hh
      · rw [max_eq_right hh]; simp
      · rw [max_eq_left hh]
    exact pow_le_pow_left₀ (abs_nonneg _) habs 2
  · have : relu2F =ᶠ[𝓝 a] fun y => y ^ 2 :=
      (eventually_gt_nhds ha).mono fun y hy => by simp [relu2F, max_eq_left hy.le]
    rw [max_eq_left ha.le]
    exact (by simpa using hasDerivAt_pow 2 a : HasDerivAt (fun y : ℝ => y ^ 2) (2 * a) a)
      |>.congr_of_eventuallyEq this

/-- `relu(x)²` is C¹: `d = 2·relu(x)` everywhere. -/
theorem relu2_isVJP : IsVJP (relu2 (ι := ι)) (fun x u => mul u (scale 2 (relu x))) :=
  isVJP_pointwise (fun _ a => relu2F a) (fun _ a => 2 * max a 0)
    (fun _ a => hasDerivAt_relu2F a) (fun _ => rfl) (fun _ _ _ => by simp [mul, scale, relu, reluF])

theorem hasDerivAt_reluF {a : ℝ} (ha : a ≠ 0) :
    HasDerivAt reluF (if 0 < a then 1 else 0) a := by
  rcases lt_or_gt_of_ne ha with ha | ha
  · have : reluF =ᶠ[𝓝 a] fun _ => 0 :=
      (eventually_lt_nhds ha).mono fun y hy => by simp [reluF, max_eq_right hy.le]
    simp only [show ¬(0 < a) from not_lt.2 ha.le, ↓reduceIte]
    exact (hasDerivAt_const a 0).congr_of_eventuallyEq this
  · have : reluF =ᶠ[𝓝 a] fun y => y :=
      (eventually_gt_nhds ha).mono fun y hy => by simp [reluF, max_eq_left hy.le]
    simp only [ha, ↓reduceIte]
    exact (hasDerivAt_id a).congr_of_eventuallyEq this

/-- **ReLU**, at every point with no zero entry; the VJP is torch's `g ⊙ (x > 0)`. -/
theorem relu_isVJPAt (x : Ten ι) (hx : ∀ i, x i ≠ 0) :
    IsVJPAt relu (fun x u => mul u (toFloat (gt x 0))) x :=
  isVJPAt_pointwise (fun _ a => reluF a) (fun _ a => if 0 < a then 1 else 0)
    (fun i => hasDerivAt_reluF (hx i)) (fun _ => rfl) (fun _ _ => by simp [mul, toFloat, gt])

/-- `rsqrt` on the positive orthant: `d = −½·rsqrt(x)³`. -/
theorem rsqrt_isVJPAt (x : Ten ι) (hx : ∀ i, 0 < x i) :
    IsVJPAt rsqrt (fun x u => mul u (scale (-(1 / 2)) (pow (rsqrt x) 3))) x :=
  isVJPAt_pointwise (fun _ a => Spec.rsqrt a) (fun _ a => -(1 / 2) * Spec.rsqrt a ^ 3)
    (fun i => Rules.hasDerivAt_rsqrt (hx i)) (fun _ => rfl)
    (fun _ _ => by simp [mul, scale, pow, rsqrt])

theorem sqrt_isVJPAt (x : Ten ι) (hx : ∀ i, x i ≠ 0) :
    IsVJPAt sqrt (fun x u => div u (scale 2 (sqrt x))) x :=
  isVJPAt_pointwise (fun _ a => Real.sqrt a) (fun _ a => 1 / (2 * Real.sqrt a))
    (fun i => Real.hasDerivAt_sqrt (hx i)) (fun _ => rfl)
    (fun _ _ => by simp [div, scale, sqrt, div_eq_mul_inv])

theorem log_isVJPAt (x : Ten ι) (hx : ∀ i, x i ≠ 0) :
    IsVJPAt log (fun x u => div u x) x :=
  isVJPAt_pointwise (fun _ a => Real.log a) (fun _ a => a⁻¹)
    (fun i => Real.hasDerivAt_log (hx i)) (fun _ => rfl)
    (fun _ _ => by simp [div, div_eq_mul_inv])

/-- `masked_fill` with a constant mask: the cotangent is zeroed where the mask is set. -/
theorem masked_fill_isVJP (m : ι → Bool) (c : ℝ) :
    IsVJP (fun x : Ten ι => masked_fill x m c) (fun _ u => masked_fill u m 0) :=
  isVJP_pointwise (fun i a => if m i then c else a) (fun i _ => if m i then 0 else 1)
    (fun i a => by
      cases m i
      · simpa using hasDerivAt_id' a
      · simpa using hasDerivAt_const a c)
    (fun _ => rfl) (fun _ _ i => by cases h : m i <;> simp [masked_fill, h])

/-- Constants (`full`, `toFloat` of a data mask, `one_hot`, …) have zero VJP. -/
theorem const_isVJP (c : Ten β) : IsVJP (fun _ : Ten ι => c) (fun _ _ => 0) := isVJP_const c

/-! ### Binary elementwise (input `(a, b)` packed as `Ten (ι ⊕ ι)`) -/

theorem add_isVJP :
    IsVJP (fun z : Ten (ι ⊕ ι) => add (fst z) (snd z)) (fun _ u => pair u u) :=
  Rules.addP_isVJP

theorem mul_isVJP :
    IsVJP (fun z : Ten (ι ⊕ ι) => mul (fst z) (snd z))
      (fun z u => pair (mul u (snd z)) (mul u (fst z))) :=
  Rules.mulP_isVJP

theorem sub_isVJP :
    IsVJP (fun z : Ten (ι ⊕ ι) => sub (fst z) (snd z)) (fun _ u => pair u (neg u)) := by
  intro x
  refine isVJPAt_of_line (fun i => ?_) (fun v i => v (Sum.inl i) - v (Sum.inr i))
    (fun v i => ?_) (fun u v => ?_)
  · simp only [sub, mk_apply, fst_apply, snd_apply]; fun_prop
  · simp only [sub, mk_apply, fst_apply, snd_apply]
    exact (hasDerivAt_line x v _).sub (hasDerivAt_line x v _)
  · simp only [neg, Fintype.sum_sum_type, pair_inl, pair_inr, mk_apply, sub_mul,
      sum_sub_distrib]
    simp [sum_neg_distrib, mul_neg, sub_eq_add_neg]

/-- `torch.where(m, a, b)` with a constant mask. -/
theorem where_isVJP (m : ι → Bool) :
    IsVJP (fun z : Ten (ι ⊕ ι) => where_ m (fst z) (snd z))
      (fun _ u => pair (where_ m u (full 0)) (where_ m (full 0) u)) := by
  intro x
  refine isVJPAt_of_line (fun i => ?_) (fun v i => if m i then v (Sum.inl i) else v (Sum.inr i))
    (fun v i => ?_) (fun u v => ?_)
  · simp only [where_, mk_apply, fst_apply, snd_apply]; cases m i <;> simp <;> fun_prop
  · simp only [where_, mk_apply, fst_apply, snd_apply]
    cases m i <;> simpa using hasDerivAt_line x v _
  · simp only [where_, full, Fintype.sum_sum_type, pair_inl, pair_inr, mk_apply,
      ← sum_add_distrib]
    exact sum_congr rfl fun i _ => by cases m i <;> simp

/-! ### Reductions and broadcasts (all gathers/scatters) -/

theorem expand_last_isVJP :
    IsVJP (expand_last (R := R) (D := D)) (fun _ u => sum_last u) := by
  classical
  refine ((isVJP_gather (fun p : R × D => (p.1, ()))).congr_fun fun _ => rfl).congr
    fun _ u => ?_
  ext ⟨r, _⟩
  simp [scatter, sum_last, Fintype.sum_prod_type]

theorem sum_last_isVJP :
    IsVJP (sum_last (R := R) (D := D)) (fun _ u => expand_last u) := by
  classical
  refine ((isVJP_scatter (fun p : R × D => (p.1, ()))).congr_fun fun y => ?_).congr
    fun _ _ => rfl
  ext ⟨r, _⟩
  simp [scatter, sum_last, Fintype.sum_prod_type]

theorem mean_last_isVJP :
    IsVJP (mean_last (R := R) (D := D))
      (fun _ u => divc (expand_last u) (Fintype.card D)) :=
  (((divc_isVJP _).comp sum_last_isVJP).congr_fun fun _ => rfl).congr fun _ u => by
    ext p; simp [divc, expand_last]

theorem expand_first_isVJP :
    IsVJP (expand_first (R := R) (D := D)) (fun _ u => sum_first u) := by
  classical
  refine ((isVJP_gather (fun p : R × D => p.2)).congr_fun fun _ => rfl).congr fun _ u => ?_
  ext d
  simp [scatter, sum_first, Fintype.sum_prod_type]

theorem sum_first_isVJP :
    IsVJP (sum_first (R := R) (D := D)) (fun _ u => expand_first u) := by
  classical
  refine ((isVJP_scatter (fun p : R × D => p.2)).congr_fun fun y => ?_).congr fun _ _ => rfl
  ext d
  simp [scatter, sum_first, Fintype.sum_prod_type]

theorem expand_all_isVJP : IsVJP (expand_all (ι := ι)) (fun _ u => sum_all u) := by
  classical
  refine ((isVJP_gather (fun _ : ι => ())).congr_fun fun _ => rfl).congr fun _ u => ?_
  ext ⟨⟩
  simp [scatter, sum_all]

theorem sum_all_isVJP : IsVJP (sum_all (ι := ι)) (fun _ u => expand_all u) := by
  classical
  refine ((isVJP_scatter (fun _ : ι => ())).congr_fun fun y => ?_).congr fun _ _ => rfl
  ext ⟨⟩
  simp [scatter, sum_all]

theorem mean_all_isVJP :
    IsVJP (mean_all (ι := ι)) (fun _ u => divc (expand_all u) (Fintype.card ι)) :=
  (((divc_isVJP _).comp sum_all_isVJP).congr_fun fun _ => rfl).congr fun _ u => by
    ext p; simp [divc, expand_all]

/-! ### Linear algebra and indexing -/

theorem t_isVJP : IsVJP (t (M := M) (N := N)) (fun _ u => t u) := by
  classical
  refine ((isVJP_gather (Prod.swap : N × M → M × N)).congr_fun fun _ => rfl).congr
    fun _ u => ?_
  ext ⟨m, n⟩
  simp only [scatter, t, mk_apply, Fintype.sum_prod_type, Prod.swap_prod_mk, Prod.mk.injEq]
  rw [Finset.sum_eq_single n (fun b _ hb => by simp [hb]) (by simp)]
  simp

/-- Any re-indexing (`view`/`permute`/`expand`/slice …): VJP is the scatter-add. -/
theorem view_isVJP [DecidableEq ι] (σ : κ → ι) :
    IsVJP (view σ) (fun _ u => scatter_add σ u) :=
  isVJP_gather σ

/-- `E[idx]`: VJP is `index_add` (the embedding backward). -/
theorem index_select_isVJP [DecidableEq V] (idx : R → V) :
    IsVJP (index_select (D := D) idx) (fun _ u => index_add idx u) :=
  Rules.embedding_isVJP idx

/-- `a @ b`, input `(a, b)`: `da = u @ bᵀ`, `db = aᵀ @ u`. -/
theorem mm_isVJP :
    IsVJP (fun z : Ten ((M × K) ⊕ (K × N)) => mm (fst z) (snd z))
      (fun z u => pair (mm u (t (snd z))) (mm (t (fst z)) u)) :=
  Rules.matmul_isVJP.congr fun _ _ => by
    ext i; rcases i with i | i <;> simp [Spec.matmulPVJP, Spec.matmulDA, Spec.matmulDB, mm,
      Spec.matmul, t, mul_comm]

/-- `F.linear(x, W)` = `x @ Wᵀ`, input `(x, W)`: `dx = u @ W`, `dW = uᵀ @ x`. -/
theorem linear_isVJP :
    IsVJP (fun z : Ten ((M × K) ⊕ (N × K)) => linear (fst z) (snd z))
      (fun z u => pair (mm u (snd z)) (mm (t u) (fst z))) :=
  Rules.linear_isVJP.congr fun _ _ => by
    ext i; rcases i with i | i <;> simp [Spec.linearPVJP, Spec.linearDx, Spec.linearDW, mm,
      Spec.matmul, t]

/-- `softmax(x, -1)`: `dx = s ⊙ (u − Σ_last(u ⊙ s))`. -/
theorem softmax_isVJP [Nonempty D] :
    IsVJP (softmax (R := R) (D := D))
      (fun x u => mul (softmax x) (sub u (expand_last (sum_last (mul u (softmax x)))))) :=
  (Rules.softmax_isVJP (fun _ _ => true) fun _ => ⟨Classical.arbitrary D, rfl⟩).congr
    fun _ _ => by ext p; simp [Spec.softmaxVJP, softmax, mul, sub, expand_last, sum_last]

end aten

end Gradsmith
