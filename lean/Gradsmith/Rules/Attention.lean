import Gradsmith.Spec.Attention
import Gradsmith.Rules.Linear
import Gradsmith.Rules.Elementwise
import Gradsmith.Rules.Softmax

namespace Gradsmith.Rules

open Ten Spec Finset

variable {Q K E F : Type} [Fintype Q] [Fintype K] [Fintype E] [Fintype F]

/-- **Masked single-head attention**, by composing linear, scale, softmax and matmul. -/
theorem attention_isVJP (c : ℝ) (allowed : Q → K → Bool) (h : RowsNonempty allowed) :
    IsVJP (attentionP (E := E) (F := F) c allowed) (attentionPVJP c allowed) := by
  have hS := (scale_isVJP (ι := Q × K) c).comp (linear_isVJP (M := Q) (I := E) (O := K))
  have hP := (softmax_isVJP allowed h).comp hS
  have hA := (matmul_isVJP (M := Q) (K := K) (N := F)).comp
    (isVJP_par (β := K × F) (β' := K × F) hP isVJP_id)
  refine (hA.congr_fun fun z => ?_).congr fun z u => ?_
  · simp only [Function.comp_apply, matmulP, par, fst_pair, snd_pair, attentionP, attention,
      attnScores, linearP]
  · simp only [Function.comp_apply, parVJP, matmulPVJP, par, fst_pair, snd_pair, attentionPVJP,
      attnScores, linearP, linearPVJP, scaleVJP, scale]

variable {Hh G : Type} [Fintype Hh] [Fintype G]
  [DecidableEq Hh] [DecidableEq G] [DecidableEq Q] [DecidableEq K] [DecidableEq E] [DecidableEq F]

/-- **Grouped-query attention.** -/
theorem gqa_isVJP (c : ℝ) (allowed : Q → K → Bool) (h : RowsNonempty allowed) (grp : Hh → G) :
    IsVJP (gqa (E := E) (F := F) c allowed grp) (gqaVJP c allowed grp) := by
  have h1 := (isVJP_batch (β := Hh) fun _ => attention_isVJP (E := E) (F := F) c allowed h).comp
    (isVJP_gather (gqaIdx (Q := Q) (K := K) (E := E) (F := F) grp))
  refine (h1.congr_fun fun z => ?_).congr fun z u => ?_
  · simp only [Function.comp_apply, gqa]
  · simp only [gqaVJP]

/-- The K cotangent of KV head `g` is the sum over the query heads in its group. -/
theorem gqaVJP_K (c : ℝ) (allowed : Q → K → Bool) (grp : Hh → G)
    (z : Ten (((Hh × (Q × E)) ⊕ (G × (K × E))) ⊕ (G × (K × F)))) (dO : Ten (Hh × (Q × F)))
    (g : G) (b : K × E) :
    gqaVJP c allowed grp z dO (Sum.inl (Sum.inr (g, b))) =
      ∑ h, if grp h = g then
        attentionPVJP c allowed (slice (gather (gqaIdx grp) z) h) (slice dO h)
          (Sum.inl (Sum.inr b)) else 0 := by
  simp only [gqaVJP, scatter, batchVJP, mk_apply]
  rw [Fintype.sum_prod_type]
  refine sum_congr rfl fun h _ => ?_
  simp only [Fintype.sum_sum_type, gqaIdx]
  by_cases hg : grp h = g <;> simp [hg]

/-- The V cotangent of KV head `g` is the sum over the query heads in its group. -/
theorem gqaVJP_V (c : ℝ) (allowed : Q → K → Bool) (grp : Hh → G)
    (z : Ten (((Hh × (Q × E)) ⊕ (G × (K × E))) ⊕ (G × (K × F)))) (dO : Ten (Hh × (Q × F)))
    (g : G) (b : K × F) :
    gqaVJP c allowed grp z dO (Sum.inr (g, b)) =
      ∑ h, if grp h = g then
        attentionPVJP c allowed (slice (gather (gqaIdx grp) z) h) (slice dO h)
          (Sum.inr b) else 0 := by
  simp only [gqaVJP, scatter, batchVJP, mk_apply]
  rw [Fintype.sum_prod_type]
  refine sum_congr rfl fun h _ => ?_
  simp only [Fintype.sum_sum_type, gqaIdx]
  by_cases hg : grp h = g <;> simp [hg]

/-- The Q cotangent of head `h` is that head's own attention VJP (no sharing). -/
theorem gqaVJP_Q (c : ℝ) (allowed : Q → K → Bool) (grp : Hh → G)
    (z : Ten (((Hh × (Q × E)) ⊕ (G × (K × E))) ⊕ (G × (K × F)))) (dO : Ten (Hh × (Q × F)))
    (h : Hh) (a : Q × E) :
    gqaVJP c allowed grp z dO (Sum.inl (Sum.inl (h, a))) =
      attentionPVJP c allowed (slice (gather (gqaIdx grp) z) h) (slice dO h)
        (Sum.inl (Sum.inl a)) := by
  simp only [gqaVJP, scatter, batchVJP, mk_apply]
  rw [Fintype.sum_prod_type]
  simp only [Fintype.sum_sum_type, gqaIdx]
  simp [ite_and, Finset.sum_ite_irrel]

end Gradsmith.Rules
