/-
Reference semantics: masked (e.g. causal) softmax attention, single head and GQA.

Single head, scale `c` (= 1/√d in practice), mask `allowed q k` (causal: `k ≤ q`):
  S = c · Q Kᵀ          (Q : Q × E, K : K × E)
  P = softmax_allowed(S)   (row-wise over allowed keys; masked entries are 0)
  O = P V               (V : K × F)
VJP:
  dV = Pᵀ dO,  dP = dO Vᵀ,  dS = P ⊙ (dP − rowsum(dP ⊙ P)),
  dQ = c · dS K,  dK = c · dSᵀ Q.
Input packing: `((Q, K), V)` as `Ten (((Q × E) ⊕ (K × E)) ⊕ (K × F))`.

GQA: query heads `Hh`, KV heads `G`, `grp : Hh → G` (e.g. `h ↦ h / (|Hh|/|G|)`).  Head `h`
uses `K[grp h]`, `V[grp h]`.  K/V are fanned out to their heads by a gather, so their
cotangents are the scatter-add (sum over the heads of each group), see
`Rules.gqaVJP_K` / `Rules.gqaVJP_V`.
-/
import Gradsmith.Spec.Linear
import Gradsmith.Spec.Elementwise
import Gradsmith.Spec.Softmax

namespace Gradsmith.Spec

open Ten

variable {Q K E F : Type} [Fintype Q] [Fintype K] [Fintype E] [Fintype F]

/-- `S = c · Q Kᵀ`. -/
noncomputable def attnScores (c : ℝ) (Qm : Ten (Q × E)) (Km : Ten (K × E)) : Ten (Q × K) :=
  scale c (linear Qm Km)

noncomputable def attention (c : ℝ) (allowed : Q → K → Bool)
    (Qm : Ten (Q × E)) (Km : Ten (K × E)) (Vm : Ten (K × F)) : Ten (Q × F) :=
  matmul (softmax allowed (attnScores c Qm Km)) Vm

noncomputable def attentionP (c : ℝ) (allowed : Q → K → Bool)
    (z : Ten (((Q × E) ⊕ (K × E)) ⊕ (K × F))) : Ten (Q × F) :=
  attention c allowed (fst (fst z)) (snd (fst z)) (snd z)

noncomputable def attentionPVJP (c : ℝ) (allowed : Q → K → Bool)
    (z : Ten (((Q × E) ⊕ (K × E)) ⊕ (K × F))) (dO : Ten (Q × F)) :
    Ten (((Q × E) ⊕ (K × E)) ⊕ (K × F)) :=
  let Qm := fst (fst z)
  let Km := snd (fst z)
  let Vm := snd z
  let S := attnScores c Qm Km
  let P := softmax allowed S
  let dV := matmulDB P dO                 -- Pᵀ dO
  let dP := matmulDA Vm dO                -- dO Vᵀ
  let dS := softmaxVJP allowed S dP       -- P ⊙ (dP − rowsum(dP ⊙ P))
  let dQ := linearDx Km (scale c dS)      -- c · dS K
  let dK := linearDW Qm (scale c dS)      -- c · dSᵀ Q
  pair (pair dQ dK) dV

/-! ### Grouped-query attention -/

variable {Hh G : Type} [Fintype Hh] [Fintype G]

/-- Where head `h`'s attention inputs come from. -/
def gqaIdx (grp : Hh → G) :
    Hh × (((Q × E) ⊕ (K × E)) ⊕ (K × F)) → ((Hh × (Q × E)) ⊕ (G × (K × E))) ⊕ (G × (K × F))
  | (h, Sum.inl (Sum.inl a)) => Sum.inl (Sum.inl (h, a))
  | (h, Sum.inl (Sum.inr b)) => Sum.inl (Sum.inr (grp h, b))
  | (h, Sum.inr b) => Sum.inr (grp h, b)

/-- GQA attention: input `((Q : Hh×Q×E, K : G×K×E), V : G×K×F)`, output `Hh × Q × F`. -/
noncomputable def gqa (c : ℝ) (allowed : Q → K → Bool) (grp : Hh → G)
    (z : Ten (((Hh × (Q × E)) ⊕ (G × (K × E))) ⊕ (G × (K × F)))) : Ten (Hh × (Q × F)) :=
  batch (fun _ => attentionP c allowed) (gather (gqaIdx grp) z)

noncomputable def gqaVJP [DecidableEq Hh] [DecidableEq G] [DecidableEq Q] [DecidableEq K]
    [DecidableEq E] [DecidableEq F] (c : ℝ) (allowed : Q → K → Bool) (grp : Hh → G)
    (z : Ten (((Hh × (Q × E)) ⊕ (G × (K × E))) ⊕ (G × (K × F)))) (dO : Ten (Hh × (Q × F))) :
    Ten (((Hh × (Q × E)) ⊕ (G × (K × E))) ⊕ (G × (K × F))) :=
  scatter (gqaIdx grp) (batchVJP (fun _ => attentionPVJP c allowed) (gather (gqaIdx grp) z) dO)

end Gradsmith.Spec
