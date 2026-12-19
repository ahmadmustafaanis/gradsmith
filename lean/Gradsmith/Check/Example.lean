/-
Worked example for `gradsmith.check(..., lean=True)`: a 3-segment model whose hand-written
backward is factored differently from the rules, proven correct end to end.

  h    = x W1ᵀ                      segment 1  (linear)
  a    = relu(h)²                   segment 2  (relu²; the user stashes h, re-applies the mask)
  loss = CE(a W2ᵀ, y), mean         segment 3  (fused linear + cross-entropy)

The file has the exact shape the printer emits: cells, the input/output maps, one
`Seg.ofRule` per segment with `by vjp_eq` for both equalities, the program, and the final
theorem.  At the end, a sign-flipped backward is shown to be *rejected*.
-/
import Gradsmith.Check.Program
import Gradsmith.Check.Tactic
import Gradsmith.Rules.LinearCrossEntropy

set_option maxHeartbeats 1000000

noncomputable section

namespace Gradsmith.Check.Example

open Ten _root_.Gradsmith.Graph

variable {T D H V : Type} [Fintype T] [Fintype D] [Fintype H] [Fintype V]
  [DecidableEq T] [DecidableEq D] [DecidableEq H] [DecidableEq V]

/-- All cells of the program, one constructor per tensor (its index type as the field). -/
inductive Cell (T D H V : Type) where
  | x (p : T × D)
  | W1 (p : H × D)
  | W2 (p : V × H)
  | h (p : T × H)
  | a (p : T × H)
  | loss (p : Unit)
  deriving DecidableEq, Fintype

/-- Model inputs, data and parameters. -/
inductive In (T D H V : Type) where
  | x (p : T × D)
  | W1 (p : H × D)
  | W2 (p : V × H)
  deriving DecidableEq, Fintype

def inp : In T D H V → Cell T D H V
  | .x p => .x p
  | .W1 p => .W1 p
  | .W2 p => .W2 p

def out : Unit → Cell T D H V := .loss

/-- Segment 1: `h = linear(x, W1)`; user backward `dx = dh @ W1`, `dW1 = dhᵀ @ x`. -/
def seg1 : Seg (Cell T D H V) :=
  Seg.ofRule
    (Sum.elim .x .W1) .h
    (fun z => aten.linear (fst z) (snd z))
    (fun z dh => pair (aten.mm dh (snd z)) (aten.mm (aten.t dh) (fst z)))
    Rules.linear_isVJP (by vjp_eq) (by vjp_eq)

/-- Segment 2: `a = relu(h)²`; the user stashed `h` and writes
`dh = where(h > 0, 2·h·da, 0)` (the rule says `da ⊙ 2·relu(h)`). -/
def seg2 : Seg (Cell T D H V) :=
  Seg.ofRule
    .h .a
    (fun h => aten.relu2 h)
    (fun h da => aten.where_ (aten.gt h 0) (aten.scale 2 (aten.mul h da)) (aten.full 0))
    aten.relu2_isVJP (by vjp_eq) (by vjp_eq)

/-- Segment 3, fused: `loss = mean(logsumexp(a W2ᵀ) − (a W2ᵀ)[t, y t])`; the user scales by
`dL/N` after the matmuls: `e = softmax(logits) − onehot(y)`, `da = (dL/N)·(e @ W2)`,
`dW2 = (dL/N)·(eᵀ @ a)`. -/
def seg3 [Nonempty V] (y : T → V) : Seg (Cell T D H V) :=
  Seg.ofRule
    (Sum.elim .a .W2) .loss
    (fun z =>
      let logits := aten.linear (fst z) (snd z)
      aten.mean_all (aten.sub (aten.log (aten.sum_last (aten.exp logits)))
        (aten.view (fun p : T × Unit => (p.1, y p.1)) logits)))
    (fun z dL =>
      let logits := aten.linear (fst z) (snd z)
      let e := aten.sub (aten.softmax logits) (aten.one_hot y)
      let s := dL () / Fintype.card T
      pair (aten.scale s (aten.mm e (snd z))) (aten.scale s (aten.mm (aten.t e) (fst z))))
    (Rules.linearCrossEntropy_isVJP y) (by vjp_eq) (by vjp_eq)

def prog [Nonempty V] (y : T → V) : List (Seg (Cell T D H V)) := [seg1, seg2, seg3 y]

/-- **The hand-written backward is the true gradient** of the loss with respect to
`(x, W1, W2)`, at every input. -/
theorem grad_correct [Nonempty V] (y : T → V) (x : Ten (In T D H V)) :
    HasGradientAt (fun p => model (nodes (prog y)) inp out p ())
      (modelVJP (nodes (prog y)) inp out x (mk fun _ => 1)) x :=
  hasGradientAt (prog y) inp out x

/-! ### Plain ReLU: correct wherever no pre-activation is exactly zero -/

/-- `a = relu(h)` with the user's `da ↦ where(h > 0, da, 0)`; rule only off `h = 0`. -/
def segRelu : SegOn (Cell T D H V) :=
  SegOn.ofRule
    .h .a
    (fun h => aten.relu h)
    (fun h da => aten.where_ (aten.gt h 0) da (aten.full 0))
    (fun h => ∀ i, h i ≠ 0) (fun h hh => aten.relu_isVJPAt h hh) (by vjp_eq) (by vjp_eq)

theorem grad_correct_relu [Nonempty V] (y : T → V) (x : Ten (In T D H V))
    (hv : Valid [seg1.toOn, segRelu, (seg3 y).toOn] (scatter inp x)) :
    HasGradientAt (fun p => model (nodesOn [seg1.toOn, segRelu, (seg3 y).toOn]) inp out p ())
      (modelVJP (nodesOn [seg1.toOn, segRelu, (seg3 y).toOn]) inp out x (mk fun _ => 1)) x :=
  hasGradientAt_on _ inp out x hv

/-! ### A wrong backward is rejected

The same relu² segment with the sign flipped (`−2·h·da`).  `vjp_eq` must FAIL on it: the
failure is expected, and `fail_if_success` turns it into a check (this example compiles
only because `vjp_eq` does not prove the wrong equality). -/

/-- Control: the correct sign is proved by the same call. -/
example : ∀ (h da : Ten (T × H)),
    aten.where_ (aten.gt h 0) (aten.scale 2 (aten.mul h da)) (aten.full 0) =
      aten.mul da (aten.scale 2 (aten.relu h)) := by
  vjp_eq

/-- The sign-flipped version: `vjp_eq` fails on it, as it must. -/
example : True := by
  fail_if_success
    suffices ∀ (h da : Ten (T × H)),
        aten.where_ (aten.gt h 0) (aten.scale (-2) (aten.mul h da)) (aten.full 0) =
          aten.mul da (aten.scale 2 (aten.relu h)) from trivial
    vjp_eq
  trivial

end Gradsmith.Check.Example
