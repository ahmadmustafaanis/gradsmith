/-
Gradsmith.Check.Tactic — `vjp_eq`, which proves one segment equality
(`∀ x, f x = fR x` or `∀ x g, fb x g = fbR x g`) automatically.

Pipeline:
1. introduce the arguments, go entrywise (`Ten.ext'`), split sum/product indices;
2. unfold every `aten` op and `Spec` definition (`vjp_unfold`), and rewrite
   `a ^ (-(1/2))` (the `Spec` RMSNorm/LayerNorm form) to `(√a)⁻¹` (the `rsqrt` form);
3. move everything to one side and bring finite sums to a canonical form: products are
   distributed, scalar factors pushed into the sums, sums split over `+`/`−`, and every
   product AC-sorted (a deterministic order, so the two sides' summands coincide);
   Every real `if` becomes an indicator factor `ind c` (masks, `relu`, `one_hot`).
   Numerals: write constants as integers or fractions (`2`, `(1/4 : ℝ)`, `(1/100000 : ℝ)`),
   never decimals (`2.0`, `0.25`, `1e-5`): `ring` misreads decimal literals, and they would
   not be identified with `Fintype.card (Fin 4)`⁻¹ inside sums.
   (Pass order: distribute and push into sums; then AC-sort products; then sums.  A plain
   `ring1` is tried first, which already closes goals whose sums agree syntactically.)
4. `ring1` on the result: sums are atoms, and both sides' sums are now syntactically equal
   (`ring_nf` must not be used here: it would re-normalize inside each binder separately).

Cost: a few seconds per segment; RMSNorm-sized segments need `maxHeartbeats` ≈ 10⁶, so
generated files start with `set_option maxHeartbeats 1000000`.
-/
import Gradsmith.Check.Aten
import Gradsmith.Spec.RMSNorm
import Gradsmith.Spec.LayerNorm
import Gradsmith.Spec.CrossEntropy
import Gradsmith.Spec.Softmax
import Gradsmith.Spec.Attention
import Gradsmith.Spec.RoPE
import Gradsmith.Spec.Gelu
import Gradsmith.Spec.Scatter
import Gradsmith.Spec.LinearCrossEntropy

namespace Gradsmith.Check

/-- `a^(-1/2) = 1/√a` for **every** real `a` (both sides are `0` for `a ≤ 0`). -/
theorem rpow_neg_half (a : ℝ) : a ^ (-(1 / 2 : ℝ)) = (Real.sqrt a)⁻¹ := by
  rcases lt_or_ge a 0 with h | h
  · rw [Real.rpow_def_of_neg h, Real.sqrt_eq_zero'.2 h.le]
    have : Real.cos (-(1 / 2 : ℝ) * Real.pi) = 0 := by
      rw [neg_mul, Real.cos_neg]; simpa [div_eq_inv_mul, mul_comm] using Real.cos_pi_div_two
    rw [this]; simp
  · rw [Real.rpow_neg h, Real.sqrt_eq_rpow]

/-- The indicator `1_c`.  `vjp_eq` rewrites every real `if` to it, so that masks become
ordinary factors (also under `∑`, where `split_ifs` cannot reach). -/
noncomputable def ind (c : Prop) [Decidable c] : ℝ := if c then 1 else 0

theorem ite_eq_ind (c : Prop) [Decidable c] (a b : ℝ) :
    (if c then a else b) = a * ind c + b * (1 - ind c) := by
  unfold ind; split_ifs <;> ring

theorem ind_mul_ind (c : Prop) [Decidable c] : ind c * ind c = ind c := by
  unfold ind; split_ifs <;> ring

theorem ind_mul_ind_mul (c : Prop) [Decidable c] (x : ℝ) : ind c * (ind c * x) = ind c * x := by
  rw [← mul_assoc, ind_mul_ind]

theorem ind_true : ind True = 1 := by simp [ind]

theorem ind_false : ind False = 0 := by simp [ind]

/-- A numeral, hidden from reducible unfolding: AC-sorting compares terms up to reducible
unfolding, and unfolding a real numeral such as `(4 : ℝ)` is very expensive. -/
noncomputable def lit (n : ℕ) : ℝ := n

theorem lit_eq (n : ℕ) [n.AtLeastTwo] : lit n = (OfNat.ofNat n : ℝ) := rfl

theorem ofNat_eq_lit (n : ℕ) [n.AtLeastTwo] : (OfNat.ofNat n : ℝ) = lit n := (lit_eq n).symm

/-- `relu a = a · 1_{a > 0}` (equal to `max a 0` everywhere). -/
theorem reluF_eq (a : ℝ) : aten.reluF a = a * ind (0 < a) := by
  unfold aten.reluF ind; split_ifs with h
  · rw [max_eq_left h.le, mul_one]
  · rw [max_eq_right (not_lt.1 h), mul_zero]

theorem relu2F_eq (a : ℝ) : aten.relu2F a = aten.reluF a ^ 2 := rfl

attribute [vjp_unfold] rpow_neg_half reluF_eq relu2F_eq
  Ten.mk_apply Ten.fst_apply Ten.snd_apply Ten.pair_inl Ten.pair_inr Ten.gather Ten.scatter
  Ten.slice Function.comp_apply
  Spec.rsqrt Spec.rsqrtVJP Spec.divP Spec.divPVJP
  Spec.linear Spec.linearDx Spec.linearDW Spec.linearP Spec.linearPVJP
  Spec.matmul Spec.matmulDA Spec.matmulDB Spec.matmulP Spec.matmulPVJP
  Spec.bmm Spec.bmmDA Spec.bmmDB Spec.bmmP Spec.bmmPVJP
  Spec.addP Spec.addPVJP Spec.mulP Spec.mulPVJP Spec.scale Spec.scaleVJP Spec.emap Spec.emapVJP
  Spec.silu Spec.silu' Spec.swigluP Spec.swigluPVJP
  Spec.embedding Spec.embeddingVJP
  Spec.meanSq Spec.rmsInv Spec.rmsnorm Spec.rmsnormDx Spec.rmsnormDw Spec.rmsnormP
  Spec.rmsnormPVJP
  Spec.lnMean Spec.lnVar Spec.lnInv Spec.lnHat Spec.layernorm Spec.layernormDx
  Spec.layernormDw Spec.layernormDb Spec.layernormP Spec.layernormPVJP
  Spec.mexp Spec.rowZ Spec.softmax Spec.softmaxVJP
  Spec.logSumExp Spec.probs Spec.crossEntropy Spec.crossEntropyVJP
  Spec.linearCrossEntropy Spec.linearCrossEntropyVJP
  Spec.gelu Spec.gelu' Spec.geluTanh Spec.geluTanh' Spec.geluTanhArg
  Spec.scatterSrc Spec.scatterSrcDself Spec.scatterSrcP Spec.scatterSrcPVJP

/-- Canonical form for expressions with finite sums (see the module doc). -/
macro "vjp_normalize" : tactic => `(tactic| (
  (try simp only [ite_eq_ind, ind_true, ind_false, add_zero, zero_add, sub_zero, sub_self,
    Finset.mul_sum, Finset.sum_mul, Finset.sum_div, Finset.sum_add_distrib,
    Finset.sum_sub_distrib, Finset.sum_neg_distrib, mul_add, add_mul, mul_sub, sub_mul,
    neg_mul, mul_neg, neg_neg, div_eq_mul_inv, mul_inv, pow_succ, pow_zero, one_mul, mul_one,
    mul_zero, zero_mul, Finset.sum_const_zero]) <;>
  (try simp only [ofNat_eq_lit]) <;>
  (try simp only [mul_comm, mul_assoc, mul_left_comm, ind_mul_ind, ind_mul_ind_mul]) <;>
  (try simp only [add_comm, add_assoc, add_left_comm]) <;>
  (try simp only [lit_eq]) <;>
  ring1))

/-- Prove a segment equality `∀ x, f x = fR x` / `∀ x g, fb x g = fbR x g` between tensor
expressions built from `aten` ops and `Spec` definitions. -/
macro "vjp_eq" : tactic => `(tactic| (
  intros
  apply Ten.ext'
  simp only [Sum.forall, Prod.forall]
  repeat' (first | (intro) | (apply And.intro))
  all_goals (
    simp only [vjp_unfold, Bool.false_eq_true, ↓reduceIte, decide_eq_true_eq, one_mul,
      ite_true, ite_false, Fintype.sum_prod_type, Fintype.sum_sum_type, Finset.univ_unique,
      Finset.sum_singleton, PUnit.default_eq_unit, Fintype.card_prod, Fintype.card_unit,
      Fintype.card_sum, Fintype.card_fin, Nat.cast_mul, Nat.cast_add, Nat.cast_one,
      Nat.cast_ofNat]
    try rw [← sub_eq_zero]
    first
      | done
      | ring1
      | vjp_normalize)))

/-- `gradsmith_dim I64 64` declares the index type of one dimension size: `I64 := Fin 64`
with its `Fintype`/`DecidableEq`/`Nonempty` instances and `I64.card : card I64 = 64`
(tagged `vjp_unfold`).  Generated files use these atomic types, never `Fin 64` directly in
terms: `vjp_eq`'s AC-sorting is exponentially slower on index types with numeral arguments. -/
macro "gradsmith_dim " id:ident n:num : command => do
  let card := Lean.mkIdentFrom id (id.getId ++ `card)
  `(def $id : Type := Fin $n
    instance : Fintype $id := inferInstanceAs (Fintype (Fin $n))
    instance : DecidableEq $id := inferInstanceAs (DecidableEq (Fin $n))
    instance : Nonempty $id := inferInstanceAs (Nonempty (Fin $n))
    @[vjp_unfold] theorem $card : Fintype.card $id = $n := Fintype.card_fin $n)

end Gradsmith.Check
