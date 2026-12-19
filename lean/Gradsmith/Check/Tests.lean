/-
Regression tests for `vjp_eq` (all compiled by `lake build`): the required targets, each
against the `Spec`/`aten` rule, in at least one factoring different from the rule; and
wrong versions that must be rejected (`fail_if_success`).
-/
import Gradsmith.Check.Program
import Gradsmith.Check.Tactic

set_option maxHeartbeats 1000000

noncomputable section

namespace Gradsmith.Check.Tests

open Ten

variable {R D N V H ι : Type} [Fintype R] [Fintype D] [Fintype N] [Fintype V] [Fintype H]
  [Fintype ι]

/-! ### RMSNorm with a saved `inv_rms` `r` -/

/-- Form A: `dx = r·(g⊙w) − (r³/n)·x·Σ(g⊙w⊙x)`, `dw = Σ_rows g⊙x·r`. -/
example (eps : ℝ) : ∀ (z : Ten ((R × D) ⊕ D)) (g : Ten (R × D)),
    (let x := fst z; let w := snd z
     let r := aten.rsqrt (aten.addc (aten.mean_last (aten.pow x 2)) eps)
     let gw := aten.mul g (aten.expand_first w)
     pair (aten.sub (aten.mul (aten.expand_last r) gw)
        (aten.mul (aten.expand_last (aten.divc (aten.mul (aten.pow r 3)
          (aten.sum_last (aten.mul gw x))) (Fintype.card D))) x))
       (aten.sum_first (aten.mul g (aten.mul x (aten.expand_last r)))))
    = Spec.rmsnormPVJP eps z g := by
  vjp_eq

/-- Form B: `dx = r ⊙ (gw − x ⊙ (r·r · mean(gw ⊙ x)))`, `r` from `x*x`. -/
example (eps : ℝ) : ∀ (z : Ten ((R × D) ⊕ D)) (g : Ten (R × D)),
    (let x := fst z; let w := snd z
     let r := aten.rsqrt (aten.addc (aten.mean_last (aten.mul x x)) eps)
     let gw := aten.mul g (aten.expand_first w)
     pair (aten.mul (aten.expand_last r) (aten.sub gw (aten.mul x
          (aten.expand_last (aten.mul (aten.mul r r) (aten.mean_last (aten.mul gw x)))))))
       (aten.sum_first (aten.mul (aten.mul g x) (aten.expand_last r))))
    = Spec.rmsnormPVJP eps z g := by
  vjp_eq

/-- The forward: the user's ATen ops equal `Spec.rmsnormP`. -/
example (eps : ℝ) : ∀ (z : Ten ((R × D) ⊕ D)),
    aten.mul (aten.mul (fst z) (aten.expand_last
      (aten.rsqrt (aten.addc (aten.mean_last (aten.pow (fst z) 2)) eps))))
      (aten.expand_first (snd z)) = Spec.rmsnormP eps z := by
  vjp_eq

/-- Wrong: `+` instead of `−` in `dx`. Expected to FAIL. -/
example : True := by
  fail_if_success
    suffices ∀ (eps : ℝ) (z : Ten ((R × D) ⊕ D)) (g : Ten (R × D)),
        (let x := fst z; let w := snd z
         let r := aten.rsqrt (aten.addc (aten.mean_last (aten.pow x 2)) eps)
         let gw := aten.mul g (aten.expand_first w)
         pair (aten.add (aten.mul (aten.expand_last r) gw)
            (aten.mul (aten.expand_last (aten.divc (aten.mul (aten.pow r 3)
              (aten.sum_last (aten.mul gw x))) (Fintype.card D))) x))
           (aten.sum_first (aten.mul g (aten.mul x (aten.expand_last r)))))
        = Spec.rmsnormPVJP eps z g from trivial
    vjp_eq
  trivial

/-! ### SwiGLU -/

example : ∀ (z : Ten (ι ⊕ ι)) (g : Ten ι),
    (let a := fst z; let b := snd z; let s := aten.sigmoid a
     pair (aten.mul (aten.mul g b) (aten.add s (aten.mul (aten.mul a s) (aten.rsubc 1 s))))
       (aten.mul g (aten.mul a s)))
    = Spec.swigluPVJP z g := by
  vjp_eq

/-! ### relu² -/

example : ∀ (x g : Ten ι), aten.scale 2 (aten.mul (aten.relu x) g) =
    aten.mul g (aten.scale 2 (aten.relu x)) := by
  vjp_eq

/-- Stashed pre-activation, mask re-applied. -/
example : ∀ (x g : Ten ι),
    aten.where_ (aten.gt x 0) (aten.scale 2 (aten.mul x g)) (aten.full 0) =
      aten.mul g (aten.scale 2 (aten.relu x)) := by
  vjp_eq

/-- Forward written as `relu(x).pow(2)` or `relu(x) * relu(x)`. -/
example : ∀ x : Ten ι, aten.mul (aten.relu x) (aten.relu x) = aten.relu2 x := by
  vjp_eq

/-- Wrong: the mask is `x < 0`. Expected to FAIL. -/
example : True := by
  fail_if_success
    suffices ∀ (x g : Ten ι),
        aten.where_ (aten.lt x 0) (aten.scale 2 (aten.mul x g)) (aten.full 0) =
          aten.mul g (aten.scale 2 (aten.relu x)) from trivial
    vjp_eq
  trivial

/-! ### Linear -/

example : ∀ (z : Ten ((N × D) ⊕ (V × D))) (g : Ten (N × V)),
    pair (aten.mm g (snd z)) (aten.mm (aten.t g) (fst z)) = Spec.linearPVJP z g := by
  vjp_eq

/-! ### Softmax / cross-entropy closed form -/

example [DecidableEq V] (y : N → V) : ∀ (z : Ten (N × V)) (dL : Ten Unit),
    aten.mul (aten.divc (aten.sub (aten.softmax z) (aten.one_hot y)) (Fintype.card N))
      (aten.expand_all dL) = Spec.crossEntropyVJP y z dL := by
  vjp_eq

/-- Softmax backward, user form `s·u − s·Σ(s·u)`. -/
example [Nonempty D] : ∀ (x u : Ten (R × D)),
    (let s := aten.softmax x
     aten.sub (aten.mul s u) (aten.mul s (aten.expand_last (aten.sum_last (aten.mul s u)))))
    = aten.mul (aten.softmax x)
        (aten.sub u (aten.expand_last (aten.sum_last (aten.mul u (aten.softmax x))))) := by
  vjp_eq

/-- Wrong: missing the `1/N`. Expected to FAIL. -/
example [DecidableEq V] : True := by
  fail_if_success
    suffices ∀ (y : N → V) (z : Ten (N × V)) (dL : Ten Unit),
        aten.mul (aten.sub (aten.softmax z) (aten.one_hot y)) (aten.expand_all dL) =
          Spec.crossEntropyVJP y z dL from trivial
    vjp_eq
  trivial

/-! ### A fused segment via `IsVJP.comp`: `relu²(x Wᵀ)` -/

/-- The user's fused backward re-applies the mask inside the matmuls. -/
def fusedSeg {κ : Type} (rd : (N × D) ⊕ (H × D) → κ) (wr : N × H → κ) : Seg κ :=
  Seg.ofRule rd wr
    (fun z => aten.relu2 (aten.linear (fst z) (snd z)))
    (fun z g =>
      let h := aten.linear (fst z) (snd z)
      let dh := aten.where_ (aten.gt h 0) (aten.scale 2 (aten.mul h g)) (aten.full 0)
      pair (aten.mm dh (snd z)) (aten.mm (aten.t dh) (fst z)))
    (aten.relu2_isVJP.comp Rules.linear_isVJP) (by vjp_eq) (by vjp_eq)

end Gradsmith.Check.Tests
