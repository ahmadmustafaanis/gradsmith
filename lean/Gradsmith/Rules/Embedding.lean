import Gradsmith.Spec.Embedding

namespace Gradsmith.Rules

open Ten Spec Finset

variable {T V D : Type} [Fintype T] [Fintype V] [Fintype D] [DecidableEq V]

theorem embedding_isVJP (idx : T → V) :
    IsVJP (embedding (D := D) idx) (embeddingVJP idx) := by
  intro x
  refine isVJPAt_of_line (fun p => ?_) (fun v p => v (idx p.1, p.2)) (fun v p => ?_)
    (fun u v => ?_)
  · simp only [embedding, mk_apply]; fun_prop
  · simp only [embedding, mk_apply]; exact hasDerivAt_line x v _
  · simp only [embeddingVJP, mk_apply, Fintype.sum_prod_type, mul_sum, mul_ite, mul_zero]
    conv_rhs => rw [Finset.sum_comm]; enter [2, d]; rw [Finset.sum_comm]
    conv_lhs => rw [Finset.sum_comm]
    refine sum_congr rfl fun d _ => sum_congr rfl fun t _ => ?_
    rw [Finset.sum_ite_eq]
    simp

end Gradsmith.Rules
