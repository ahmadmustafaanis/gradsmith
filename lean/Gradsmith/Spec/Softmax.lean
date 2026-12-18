/-
Reference semantics: row-wise softmax with a mask.

`softmax allowed S` normalises each row `r` over the allowed set `{j | allowed r j}`;
masked entries are exactly `0`.  (This is what `S + M` with `M ∈ {0, -∞}` followed by
softmax computes; no finite stand-in for `-∞` is involved.)  The unmasked softmax is
`allowed = fun _ _ => true`.

Jacobian of each row: `diag p − p pᵀ`, so the VJP is `dS = P ⊙ (dP − rowsum(dP ⊙ P))`.
Every row must have at least one allowed entry (true for causal masks: `j = i`).
-/
import Gradsmith.VJP

namespace Gradsmith.Spec

open Ten

variable {R J : Type} [Fintype R] [Fintype J]

/-- Masked exponential: `exp (S r j)` on allowed entries, `0` elsewhere. -/
noncomputable def mexp (allowed : R → J → Bool) (S : Ten (R × J)) (p : R × J) : ℝ :=
  (if allowed p.1 p.2 then 1 else 0) * Real.exp (S p)

/-- Row normaliser. -/
noncomputable def rowZ (allowed : R → J → Bool) (S : Ten (R × J)) (r : R) : ℝ :=
  ∑ j, mexp allowed S (r, j)

noncomputable def softmax (allowed : R → J → Bool) (S : Ten (R × J)) : Ten (R × J) :=
  mk fun p => mexp allowed S p / rowZ allowed S p.1

/-- `dS = P ⊙ (dP − rowsum(dP ⊙ P))`. -/
noncomputable def softmaxVJP (allowed : R → J → Bool) (S : Ten (R × J)) (dP : Ten (R × J)) :
    Ten (R × J) :=
  mk fun p => softmax allowed S p *
    (dP p - ∑ j, dP (p.1, j) * softmax allowed S (p.1, j))

/-- Every row has an allowed entry. -/
def RowsNonempty (allowed : R → J → Bool) : Prop := ∀ r, ∃ j, allowed r j = true

/-- The causal mask on `Fin n`: query `i` may attend to key `j` iff `j ≤ i`. -/
def causal (n : ℕ) : Fin n → Fin n → Bool := fun i j => decide (j ≤ i)

theorem causal_rowsNonempty (n : ℕ) : RowsNonempty (causal n) := fun i => ⟨i, by simp [causal]⟩

end Gradsmith.Spec
