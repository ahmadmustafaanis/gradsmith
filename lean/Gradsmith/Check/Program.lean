/-
Gradsmith.Check.Program — the combining theorem for `gradsmith.check(..., lean=True)`.

A user's hand-written `forward_backward` is cut into *segments*.  A segment is one graph node
(`Graph.Node`: read map `rd`, write map `wr`, forward `f`, backward `fb`) whose forward `f` is
the user's forward code for one op (or several fused consecutive ops) and whose backward `fb`
is the user's backward code for it, with every saved/stashed tensor written as an
expression of the segment input.

`Seg.ofRule` turns a segment into a checked one from
1. a proven rule `IsVJP fR fbR` (a `Spec`/`aten` rule, or a composition of them via
   `IsVJP.comp` / `IsVJP.fanout` for fused segments), and
2. the two segment equalities `∀ x, f x = fR x` and `∀ x g, fb x g = fbR x g`
   (each usually `by vjp_eq`).

`Check.hasGradientAt` then says the reverse pass assembled from the user's segments is the
true gradient of the user's loss, at every input.  `Check.hasGradientAt_on` is the version
for segments that are only differentiable on part of their domain (plain `relu`, `rsqrt`,
`div`, `log`): the gradient is correct at every input whose forward pass stays in each
segment's domain (`Valid`), e.g. "no ReLU pre-activation is exactly 0".
-/
import Gradsmith.Graph
import Gradsmith.Check.Rules

open scoped InnerProductSpace RealInnerProductSpace

noncomputable section

namespace Gradsmith.Check

open Ten _root_.Gradsmith.Graph

/-- A checked segment: a node together with a proof that its backward is its VJP. -/
structure Seg (κ : Type) where
  node : Node κ
  ok : IsVJP node.f node.fb

/-- Build a checked segment from a rule and the two segment equalities. -/
def Seg.ofRule {κ α β : Type} [Fintype α] [Fintype β] (rd : α → κ) (wr : β → κ)
    (f : Ten α → Ten β) (fb : Ten α → Ten β → Ten α)
    {fR : Ten α → Ten β} {fbR : Ten α → Ten β → Ten α} (rule : IsVJP fR fbR)
    (hf : ∀ x, f x = fR x) (hb : ∀ x g, fb x g = fbR x g) : Seg κ :=
  ⟨⟨α, β, rd, wr, f, fb⟩, (rule.congr_fun fun x => (hf x).symm).congr fun x g => (hb x g).symm⟩

/-- The program's nodes. -/
def nodes {κ : Type} (prog : List (Seg κ)) : List (Node κ) := prog.map Seg.node

variable {κ : Type} [Fintype κ] [DecidableEq κ]

/-- **The user's backward is the true gradient.**  For a program of checked segments with
inputs (activations and parameters) in cells `inp` and the scalar loss in cell `out ()`,
the reverse pass built from the users' segment backwards, seeded with `1`, is the gradient
of the loss at every input `x`. -/
theorem hasGradientAt {ι : Type} [Fintype ι] [DecidableEq ι] (prog : List (Seg κ))
    (inp : ι → κ) (out : Unit → κ) (x : Ten ι) :
    HasGradientAt (fun y => model (nodes prog) inp out y ())
      (modelVJP (nodes prog) inp out x (mk fun _ => 1)) x :=
  model_hasGradientAt _ (by simp only [nodes, List.mem_map]; rintro _ ⟨s, _, rfl⟩; exact s.ok)
    inp out x

/-! ### Segments differentiable on part of the domain -/

/-- A segment whose rule holds on the set `dom` of segment inputs. -/
structure SegOn (κ : Type) where
  node : Node κ
  dom : Ten node.α → Prop
  ok : ∀ x, dom x → IsVJPAt node.f node.fb x

/-- An everywhere-differentiable segment, with `dom = True`. -/
def Seg.toOn {κ : Type} (s : Seg κ) : SegOn κ := ⟨s.node, fun _ => True, fun x _ => s.ok x⟩

/-- Build a segment from a pointwise rule `∀ x ∈ dom, IsVJPAt fR fbR x`. -/
def SegOn.ofRule {κ α β : Type} [Fintype α] [Fintype β] (rd : α → κ) (wr : β → κ)
    (f : Ten α → Ten β) (fb : Ten α → Ten β → Ten α) (dom : Ten α → Prop)
    {fR : Ten α → Ten β} {fbR : Ten α → Ten β → Ten α} (rule : ∀ x, dom x → IsVJPAt fR fbR x)
    (hf : ∀ x, f x = fR x) (hb : ∀ x g, fb x g = fbR x g) : SegOn κ :=
  ⟨⟨α, β, rd, wr, f, fb⟩, dom, fun x hx =>
    ((rule x hx).congr_fun fun y => (hf y).symm).congr fun g => (hb x g).symm⟩

/-- The program's nodes. -/
def nodesOn {κ : Type} (prog : List (SegOn κ)) : List (Node κ) := prog.map SegOn.node

/-- Every segment's input along the forward pass from state `s` lies in its domain. -/
def Valid : List (SegOn κ) → Ten κ → Prop
  | [], _ => True
  | n :: ns, s => n.dom (gather n.node.rd s) ∧ Valid ns (n.node.step s)

theorem Node.step_isVJPAt (n : Node κ) (s : Ten κ) (h : IsVJPAt n.f n.fb (gather n.rd s)) :
    IsVJPAt n.step n.bstep s := by
  have h1 : IsVJPAt (fun y : Ten κ => scatter n.wr (gather n.wr y))
      (fun _ u => scatter n.wr (gather n.wr u)) s :=
    (isVJP_scatter n.wr (gather n.wr s)).comp (isVJP_gather n.wr s)
  have h2 : IsVJPAt (fun y : Ten κ => scatter n.wr (n.f (gather n.rd y)))
      (fun y u => scatter n.rd (n.fb (gather n.rd y) (gather n.wr u))) s :=
    (isVJP_scatter n.wr _).comp (h.comp (isVJP_gather n.rd s))
  exact ((isVJP_id s).sub h1).add h2

theorem fwd_isVJPAt : ∀ (prog : List (SegOn κ)) (s : Ten κ), Valid prog s →
    IsVJPAt (fwd (nodesOn prog)) (bwd (nodesOn prog)) s
  | [], s, _ => (isVJP_id s).congr_fun fun _ => rfl
  | n :: ns, s, ⟨hn, hns⟩ => by
    have h1 := Node.step_isVJPAt n.node s (n.ok _ hn)
    have h2 := fwd_isVJPAt ns _ hns
    exact ((h2.comp h1).congr_fun fun _ => rfl).congr fun _ => rfl

/-- **The user's backward is the true gradient wherever every segment is differentiable**,
i.e. at every input `x` whose forward pass is `Valid`. -/
theorem hasGradientAt_on {ι : Type} [Fintype ι] [DecidableEq ι] (prog : List (SegOn κ))
    (inp : ι → κ) (out : Unit → κ) (x : Ten ι) (hv : Valid prog (scatter inp x)) :
    HasGradientAt (fun y => model (nodesOn prog) inp out y ())
      (modelVJP (nodesOn prog) inp out x (mk fun _ => 1)) x :=
  hasGradientAt_of_isVJPAt_unit
    (((isVJP_gather out _).comp ((fwd_isVJPAt prog _ hv).comp (isVJP_scatter inp x))).congr_fun
      fun _ => rfl)

/-- With only everywhere-differentiable segments, `Valid` holds trivially. -/
theorem valid_toOn (prog : List (Seg κ)) (s : Ten κ) : Valid (prog.map Seg.toOn) s := by
  induction prog generalizing s with
  | nil => trivial
  | cons n ns ih => exact ⟨trivial, ih _⟩

end Gradsmith.Check
