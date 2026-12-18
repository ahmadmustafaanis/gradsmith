import Gradsmith.Spec.Linear

namespace Gradsmith.Rules

open Ten Spec Finset

variable {M I O K N : Type} [Fintype M] [Fintype I] [Fintype O] [Fintype K] [Fintype N]

theorem linear_isVJP : IsVJP (linearP (M := M) (I := I) (O := O)) linearPVJP := by
  intro x
  refine isVJPAt_of_line (fun p => ?_)
    (fun v p => ∑ i, (v (Sum.inl (p.1, i)) * x (Sum.inr (p.2, i)) +
      x (Sum.inl (p.1, i)) * v (Sum.inr (p.2, i)))) (fun v p => ?_) (fun u v => ?_)
  · simp only [linearP, linear, mk_apply, fst_apply, snd_apply]; fun_prop
  · simp only [linearP, linear, mk_apply, fst_apply, snd_apply]
    refine HasDerivAt.fun_sum fun i _ => ?_
    convert (hasDerivAt_line x v _).mul (hasDerivAt_line x v _) using 1
    simp
  · simp only [linearPVJP, linearDx, linearDW, Fintype.sum_sum_type, Fintype.sum_prod_type,
      pair_inl, pair_inr, mk_apply, fst_apply, snd_apply, Finset.sum_mul, Finset.mul_sum,
      add_mul, Finset.sum_add_distrib]
    congr 1
    · refine sum_congr rfl fun m _ => ?_
      rw [Finset.sum_comm]
      exact sum_congr rfl fun i _ => sum_congr rfl fun o _ => by ring
    · rw [Finset.sum_comm]
      refine sum_congr rfl fun o _ => ?_
      rw [Finset.sum_comm]
      exact sum_congr rfl fun i _ => sum_congr rfl fun m _ => by ring

theorem matmul_isVJP : IsVJP (matmulP (M := M) (K := K) (N := N)) matmulPVJP := by
  intro x
  refine isVJPAt_of_line (fun p => ?_)
    (fun (v : Ten ((M × K) ⊕ (K × N))) (p : M × N) => ∑ k : K, (v (Sum.inl (p.1, k)) * x (Sum.inr (k, p.2)) +
      x (Sum.inl (p.1, k)) * v (Sum.inr (k, p.2)))) (fun v p => ?_) (fun u v => ?_)
  · simp only [matmulP, matmul, mk_apply, fst_apply, snd_apply]; fun_prop
  · simp only [matmulP, matmul, mk_apply, fst_apply, snd_apply]
    refine HasDerivAt.fun_sum fun i _ => ?_
    convert (hasDerivAt_line x v _).mul (hasDerivAt_line x v _) using 1
    simp
  · simp only [matmulPVJP, matmulDA, matmulDB, Fintype.sum_sum_type, Fintype.sum_prod_type,
      pair_inl, pair_inr, mk_apply, fst_apply, snd_apply, Finset.sum_mul, Finset.mul_sum,
      add_mul, Finset.sum_add_distrib]
    congr 1
    · refine sum_congr rfl fun m _ => ?_
      rw [Finset.sum_comm]
      exact sum_congr rfl fun i _ => sum_congr rfl fun o _ => by ring
    · conv_lhs => rw [Finset.sum_comm]; enter [2, n]; rw [Finset.sum_comm]
      conv_lhs => rw [Finset.sum_comm]
      exact sum_congr rfl fun k _ => sum_congr rfl fun n _ => sum_congr rfl fun m _ => by ring

variable {Bt : Type} [Fintype Bt]

/-- **Batched matmul.** -/
theorem bmm_isVJP : IsVJP (bmmP (Bt := Bt) (M := M) (K := K) (N := N)) bmmPVJP := by
  intro x
  refine isVJPAt_of_line (fun p => ?_)
    (fun (v : Ten ((Bt × (M × K)) ⊕ (Bt × (K × N)))) (p : Bt × (M × N)) =>
      ∑ k : K, (v (Sum.inl (p.1, (p.2.1, k))) * x (Sum.inr (p.1, (k, p.2.2))) +
        x (Sum.inl (p.1, (p.2.1, k))) * v (Sum.inr (p.1, (k, p.2.2)))))
    (fun v p => ?_) (fun u v => ?_)
  · simp only [bmmP, bmm, mk_apply, fst_apply, snd_apply]; fun_prop
  · simp only [bmmP, bmm, mk_apply, fst_apply, snd_apply]
    refine HasDerivAt.fun_sum fun i _ => ?_
    convert (hasDerivAt_line x v _).mul (hasDerivAt_line x v _) using 1
    simp
  · simp only [bmmPVJP, bmmDA, bmmDB, Fintype.sum_sum_type, Fintype.sum_prod_type,
      pair_inl, pair_inr, mk_apply, fst_apply, snd_apply, Finset.sum_mul, Finset.mul_sum,
      add_mul, Finset.sum_add_distrib]
    congr 1
    · refine sum_congr rfl fun b _ => sum_congr rfl fun m _ => ?_
      rw [Finset.sum_comm]
      exact sum_congr rfl fun i _ => sum_congr rfl fun o _ => by ring
    · refine sum_congr rfl fun b _ => ?_
      conv_lhs => rw [Finset.sum_comm]; enter [2, n]; rw [Finset.sum_comm]
      conv_lhs => rw [Finset.sum_comm]
      exact sum_congr rfl fun k _ => sum_congr rfl fun n _ => sum_congr rfl fun m _ => by ring

end Gradsmith.Rules
