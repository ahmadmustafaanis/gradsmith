/-
Reference semantics: linear layer (no bias) and plain matrix products.

Conventions (shared with the Python side):
* `linear x W = x Wᵀ` with `x : M × I`, `W : O × I` (PyTorch `nn.Linear` weight layout).
  `dx = dy W`, `dW = dyᵀ x`.
* `matmul A B = A B` with `A : M × K`, `B : K × N`.  `dA = dC Bᵀ`, `dB = Aᵀ dC`.
* `bmm A B` = batched `A[b] B[b]` with `A : Bt × M × K`, `B : Bt × K × N`, packed `(A, B)`.
  `dA[b] = dC[b] B[b]ᵀ`, `dB[b] = A[b]ᵀ dC[b]`.
Two-input ops take their inputs packed as one tensor over a sum index (`Ten.pair`).
-/
import Gradsmith.VJP

namespace Gradsmith.Spec

open Ten

variable {M I O K N : Type} [Fintype M] [Fintype I] [Fintype O] [Fintype K] [Fintype N]

/-- `y = x Wᵀ`. -/
noncomputable def linear (x : Ten (M × I)) (W : Ten (O × I)) : Ten (M × O) :=
  mk fun p => ∑ i, x (p.1, i) * W (p.2, i)

/-- `dx = dy W`. -/
noncomputable def linearDx (W : Ten (O × I)) (dy : Ten (M × O)) : Ten (M × I) :=
  mk fun p => ∑ o, dy (p.1, o) * W (o, p.2)

/-- `dW = dyᵀ x`. -/
noncomputable def linearDW (x : Ten (M × I)) (dy : Ten (M × O)) : Ten (O × I) :=
  mk fun q => ∑ m, dy (m, q.1) * x (m, q.2)

/-- Packed form: input `(x, W)`. -/
noncomputable def linearP (z : Ten ((M × I) ⊕ (O × I))) : Ten (M × O) := linear (fst z) (snd z)

noncomputable def linearPVJP (z : Ten ((M × I) ⊕ (O × I))) (dy : Ten (M × O)) :
    Ten ((M × I) ⊕ (O × I)) :=
  pair (linearDx (snd z) dy) (linearDW (fst z) dy)

/-- `C = A B`. -/
noncomputable def matmul (A : Ten (M × K)) (B : Ten (K × N)) : Ten (M × N) :=
  mk fun p => ∑ k, A (p.1, k) * B (k, p.2)

/-- `dA = dC Bᵀ`. -/
noncomputable def matmulDA (B : Ten (K × N)) (dC : Ten (M × N)) : Ten (M × K) :=
  mk fun p => ∑ n, dC (p.1, n) * B (p.2, n)

/-- `dB = Aᵀ dC`. -/
noncomputable def matmulDB (A : Ten (M × K)) (dC : Ten (M × N)) : Ten (K × N) :=
  mk fun q => ∑ m, A (m, q.1) * dC (m, q.2)

noncomputable def matmulP (z : Ten ((M × K) ⊕ (K × N))) : Ten (M × N) := matmul (fst z) (snd z)

noncomputable def matmulPVJP (z : Ten ((M × K) ⊕ (K × N))) (dC : Ten (M × N)) :
    Ten ((M × K) ⊕ (K × N)) :=
  pair (matmulDA (snd z) dC) (matmulDB (fst z) dC)

variable {Bt : Type} [Fintype Bt]

/-- Batched matmul `C[b] = A[b] B[b]`. -/
noncomputable def bmm (A : Ten (Bt × (M × K))) (B : Ten (Bt × (K × N))) : Ten (Bt × (M × N)) :=
  mk fun p => ∑ k, A (p.1, (p.2.1, k)) * B (p.1, (k, p.2.2))

/-- `dA[b] = dC[b] B[b]ᵀ`. -/
noncomputable def bmmDA (B : Ten (Bt × (K × N))) (dC : Ten (Bt × (M × N))) :
    Ten (Bt × (M × K)) :=
  mk fun p => ∑ n, dC (p.1, (p.2.1, n)) * B (p.1, (p.2.2, n))

/-- `dB[b] = A[b]ᵀ dC[b]`. -/
noncomputable def bmmDB (A : Ten (Bt × (M × K))) (dC : Ten (Bt × (M × N))) :
    Ten (Bt × (K × N)) :=
  mk fun p => ∑ m, A (p.1, (m, p.2.1)) * dC (p.1, (m, p.2.2))

noncomputable def bmmP (z : Ten ((Bt × (M × K)) ⊕ (Bt × (K × N)))) : Ten (Bt × (M × N)) :=
  bmm (fst z) (snd z)

noncomputable def bmmPVJP (z : Ten ((Bt × (M × K)) ⊕ (Bt × (K × N)))) (dC : Ten (Bt × (M × N))) :
    Ten ((Bt × (M × K)) ⊕ (Bt × (K × N))) :=
  pair (bmmDA (snd z) dC) (bmmDB (fst z) dC)

end Gradsmith.Spec
