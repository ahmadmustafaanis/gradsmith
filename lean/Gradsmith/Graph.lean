/-
Gradsmith.Graph — a straight-line (DAG) program language and its reverse-mode interpreter.

Memory model: all tensors of a program live in one flat state `Ten κ` (`κ` = the set of
scalar cells, e.g. `Σ node, its shape`).  A node

* reads its argument tensor through `rd : α → κ` (any function: reading a cell from
  several nodes, or twice in one node, is fan-out),
* applies an op `f : Ten α → Ten β` with VJP `fb`,
* overwrites its output cells `wr : β → κ` (injective for a well-formed program).

Forward step:   `s ↦ s − wrᵀ(wr s) + wrᵀ(f (rd s))`     (clear the slot, write the result)
Backward step:  `ū ↦ ū − wrᵀ(wr ū) + rdᵀ(fb (rd s) (wr ū))`
i.e. read the node's output cotangent, zero it, push it through the op's VJP and
**scatter-add** it into the argument cells: textbook reverse mode with gradient
accumulation.  (`rd`, `wr` as maps are `gather`; their adjoints `rdᵀ`, `wrᵀ` are
`scatter`.)

Main theorems:
* `Node.step_isVJP`: each backward step is the VJP of its forward step.
* `fwd_isVJP`: for any program whose ops all have proven VJPs, the reverse pass `bwd` is
  the VJP (adjoint of the derivative) of the whole forward map — no other hypothesis;
  in particular no well-formedness assumption is needed for soundness.
* `bwdTape_eq`: the implementation that records a tape in the forward pass and walks it in
  reverse computes the same thing.
* `model_isVJP`, `model_hasGradientAt`: for a model with input cells `inp` and output cells
  `out`, the reverse pass seeded with the output cotangent yields the true gradient.
-/
import Gradsmith.VJP

open scoped InnerProductSpace RealInnerProductSpace

noncomputable section

namespace Gradsmith.Graph

open Ten

/-- One node of a program over the cell type `κ`. -/
structure Node (κ : Type) where
  /-- argument index type (multi-input ops use a sum type) -/
  α : Type
  /-- output index type -/
  β : Type
  [fα : Fintype α]
  [fβ : Fintype β]
  /-- which cell each argument entry is read from -/
  rd : α → κ
  /-- which cell each output entry is written to -/
  wr : β → κ
  /-- the op -/
  f : Ten α → Ten β
  /-- its VJP -/
  fb : Ten α → Ten β → Ten α

attribute [instance] Node.fα Node.fβ

variable {κ : Type} [Fintype κ] [DecidableEq κ]

namespace Node

/-- Forward step: overwrite the output slot with `f` of the arguments. -/
def step (n : Node κ) (s : Ten κ) : Ten κ :=
  s - scatter n.wr (gather n.wr s) + scatter n.wr (n.f (gather n.rd s))

/-- Backward step: take the slot's cotangent, clear it, scatter-add `fb` into the args. -/
def bstep (n : Node κ) (s u : Ten κ) : Ten κ :=
  u - scatter n.wr (gather n.wr u) + scatter n.rd (n.fb (gather n.rd s) (gather n.wr u))

theorem scatter_apply_of_injective {β : Type} [Fintype β] {σ : β → κ}
    (hσ : Function.Injective σ) (g : Ten β) (b : β) : scatter σ g (σ b) = g b := by
  simp only [scatter, mk_apply]
  rw [Finset.sum_eq_single b (fun b' _ hb' => by simp [hσ.ne hb']) (by simp)]
  simp

theorem scatter_apply_of_ne {β : Type} [Fintype β] {σ : β → κ} {c : κ} (hc : ∀ b, σ b ≠ c)
    (g : Ten β) : scatter σ g c = 0 := by
  simp [scatter, hc]

/-- With an injective write map, a step stores exactly the op's output in its slot … -/
theorem step_apply_wr (n : Node κ) (hinj : Function.Injective n.wr) (s : Ten κ) (b : n.β) :
    n.step s (n.wr b) = n.f (gather n.rd s) b := by
  simp [step, scatter_apply_of_injective hinj, gather]

/-- … and leaves every other cell unchanged. -/
theorem step_apply_of_ne (n : Node κ) {c : κ} (hc : ∀ b, n.wr b ≠ c) (s : Ten κ) :
    n.step s c = s c := by
  simp [step, scatter_apply_of_ne hc]

/-- **Local soundness**: the backward step is the VJP of the forward step. -/
theorem step_isVJP (n : Node κ) (h : IsVJP n.f n.fb) : IsVJP n.step n.bstep := by
  intro s
  have h1 : IsVJPAt (fun y : Ten κ => scatter n.wr (gather n.wr y))
      (fun _ u => scatter n.wr (gather n.wr u)) s :=
    (isVJP_scatter n.wr (gather n.wr s)).comp (isVJP_gather n.wr s)
  have h2 : IsVJPAt (fun y : Ten κ => scatter n.wr (n.f (gather n.rd y)))
      (fun y u => scatter n.rd (n.fb (gather n.rd y) (gather n.wr u))) s :=
    (isVJP_scatter n.wr _).comp ((h _).comp (isVJP_gather n.rd s))
  exact ((isVJP_id s).sub h1).add h2

end Node

/-- Forward evaluation of a straight-line program. -/
def fwd : List (Node κ) → Ten κ → Ten κ
  | [], s => s
  | n :: ns, s => fwd ns (n.step s)

/-- Reverse-mode pass (recursive form: recomputes forward states). -/
def bwd : List (Node κ) → Ten κ → Ten κ → Ten κ
  | [], _, u => u
  | n :: ns, s, u => n.bstep s (bwd ns (n.step s) u)

/-- **Global soundness of reverse mode.**  If every node's op has a proven VJP, the
reverse pass computes the VJP of the whole program, i.e. for all `s u v`,
`⟪D(fwd prog)(s) v, u⟫ = ⟪v, bwd prog s u⟫`. -/
theorem fwd_isVJP : ∀ (prog : List (Node κ)), (∀ n ∈ prog, IsVJP n.f n.fb) →
    IsVJP (fwd prog) (bwd prog)
  | [], _ => isVJP_id.congr_fun fun _ => rfl
  | n :: ns, h => by
    have hn := n.step_isVJP (h n (List.mem_cons_self ..))
    have hns := fwd_isVJP ns fun m hm => h m (List.mem_cons_of_mem _ hm)
    exact ((hns.comp hn).congr_fun fun _ => rfl).congr fun _ _ => rfl

/-! ### Tape-based implementation -/

/-- The states before each node, recorded during the forward pass. -/
def tape : List (Node κ) → Ten κ → List (Ten κ)
  | [], _ => []
  | n :: ns, s => s :: tape ns (n.step s)

/-- Walk the tape backwards, applying each node's backward step. -/
def bwdTape (taped : List (Node κ × Ten κ)) (u : Ten κ) : Ten κ :=
  taped.reverse.foldl (fun u ns => ns.1.bstep ns.2 u) u

theorem bwdTape_eq : ∀ (prog : List (Node κ)) (s u : Ten κ),
    bwdTape (prog.zip (tape prog s)) u = bwd prog s u
  | [], _, _ => rfl
  | n :: ns, s, u => by
    have ih := bwdTape_eq ns (n.step s) u
    simp only [bwdTape] at ih ⊢
    simp [tape, bwd, List.foldl_append, ih]

theorem fwd_isVJP_tape (prog : List (Node κ)) (h : ∀ n ∈ prog, IsVJP n.f n.fb) :
    IsVJP (fwd prog) (fun s u => bwdTape (prog.zip (tape prog s)) u) :=
  (fwd_isVJP prog h).congr fun s u => (bwdTape_eq prog s u).symm

/-! ### Whole models -/

/-- A model: inputs (activations and parameters) are placed in cells `inp`, the program
runs, and the output is read from cells `out`. -/
def model {ι o : Type} [Fintype ι] [Fintype o] (prog : List (Node κ)) (inp : ι → κ)
    (out : o → κ) (x : Ten ι) : Ten o :=
  gather out (fwd prog (scatter inp x))

/-- Its reverse-mode gradient: seed the output cells with `ȳ`, run `bwd`, read the
input cells. -/
def modelVJP {ι o : Type} [Fintype ι] [Fintype o] [DecidableEq ι] (prog : List (Node κ))
    (inp : ι → κ) (out : o → κ) (x : Ten ι) (ybar : Ten o) : Ten ι :=
  gather inp (bwd prog (scatter inp x) (scatter out ybar))

theorem model_isVJP {ι o : Type} [Fintype ι] [Fintype o] [DecidableEq ι]
    (prog : List (Node κ)) (h : ∀ n ∈ prog, IsVJP n.f n.fb) (inp : ι → κ) (out : o → κ) :
    IsVJP (model prog inp out) (modelVJP prog inp out) := fun x =>
  ((isVJP_gather out _).comp (((fwd_isVJP prog h) _).comp (isVJP_scatter inp x))).congr_fun
    (fun _ => rfl)

/-- **The reverse pass computes the true gradient of a scalar loss.**  For a model with a
single output cell `out ()`, the loss `x ↦ model x ()` has (Fréchet) gradient
`modelVJP … x 1` at every `x`. -/
theorem model_hasGradientAt {ι : Type} [Fintype ι] [DecidableEq ι]
    (prog : List (Node κ)) (h : ∀ n ∈ prog, IsVJP n.f n.fb) (inp : ι → κ) (out : Unit → κ)
    (x : Ten ι) :
    HasGradientAt (fun y => model prog inp out y ()) (modelVJP prog inp out x (mk fun _ => 1))
      x :=
  hasGradientAt_of_isVJPAt_unit (model_isVJP prog h inp out x)

end Gradsmith.Graph
