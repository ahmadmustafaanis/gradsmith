/-
Gradsmith.VJP — vector-Jacobian products (VJPs) as adjoints of Fréchet derivatives.

`IsVJPAt f fb x` says: `f` is differentiable at `x` and `fb x` is the adjoint of the
derivative `fderiv ℝ f x`, i.e. `⟪Df(x) v, u⟫ = ⟪v, fb x u⟫` for all `u v`.

The first part works for arbitrary real inner product spaces.  The second part
specialises to *tensors*: `Ten ι = EuclideanSpace ℝ ι` for a finite index type `ι`
(shapes are index types, e.g. `Fin T × Fin D`; several inputs are a sum type `α ⊕ β`,
which carries exactly the L² product inner product).
-/
import Mathlib

open scoped InnerProductSpace RealInnerProductSpace
open Finset

noncomputable section

namespace Gradsmith

/-! ## General inner product spaces -/

section General

variable {E F G : Type*}
  [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [NormedAddCommGroup F] [InnerProductSpace ℝ F]
  [NormedAddCommGroup G] [InnerProductSpace ℝ G]

/-- `fb x` is the vector-Jacobian product (adjoint of the derivative) of `f` at `x`. -/
def IsVJPAt (f : E → F) (fb : E → F → E) (x : E) : Prop :=
  DifferentiableAt ℝ f x ∧ ∀ u v, ⟪fderiv ℝ f x v, u⟫ = ⟪v, fb x u⟫

/-- `fb` is a VJP of `f` everywhere. -/
def IsVJP (f : E → F) (fb : E → F → E) : Prop := ∀ x, IsVJPAt f fb x

variable {f : E → F} {fb fb' : E → F → E} {x : E}

theorem real_inner_scalar (a b : ℝ) : ⟪a, b⟫ = a * b := by simp [mul_comm]

theorem IsVJPAt.differentiableAt (h : IsVJPAt f fb x) : DifferentiableAt ℝ f x := h.1

theorem IsVJPAt.inner_eq (h : IsVJPAt f fb x) (u : F) (v : E) :
    ⟪fderiv ℝ f x v, u⟫ = ⟪v, fb x u⟫ := h.2 u v

/-- VJPs are unique. -/
theorem IsVJPAt.unique (h₁ : IsVJPAt f fb x) (h₂ : IsVJPAt f fb' x) (u : F) :
    fb x u = fb' x u :=
  ext_inner_left ℝ fun v => by rw [← h₁.2, h₂.2]

/-- A VJP can be replaced by any pointwise-equal function. -/
theorem IsVJPAt.congr (h : IsVJPAt f fb x) (he : ∀ u, fb x u = fb' x u) : IsVJPAt f fb' x :=
  ⟨h.1, fun u v => by rw [h.2, he]⟩

theorem IsVJP.congr (h : IsVJP f fb) (he : ∀ x u, fb x u = fb' x u) : IsVJP f fb' :=
  fun x => (h x).congr (he x)

theorem IsVJPAt.congr_fun {g : E → F} (h : IsVJPAt f fb x) (he : ∀ y, f y = g y) :
    IsVJPAt g fb x := by
  have : f = g := funext he
  exact this ▸ h

theorem IsVJP.congr_fun {g : E → F} (h : IsVJP f fb) (he : ∀ y, f y = g y) : IsVJP g fb :=
  fun x => (h x).congr_fun he

/-- Characterisation: the VJP is the Hilbert adjoint of the derivative. -/
theorem isVJPAt_iff_adjoint [CompleteSpace E] [CompleteSpace F] :
    IsVJPAt f fb x ↔
      DifferentiableAt ℝ f x ∧ ∀ u, fb x u = ContinuousLinearMap.adjoint (fderiv ℝ f x) u := by
  constructor
  · rintro ⟨hd, h⟩
    refine ⟨hd, fun u => ext_inner_left ℝ fun v => ?_⟩
    rw [← h, ContinuousLinearMap.adjoint_inner_right]
  · rintro ⟨hd, h⟩
    refine ⟨hd, fun u v => ?_⟩
    rw [h, ContinuousLinearMap.adjoint_inner_right]

/-- Chain rule: the VJP of `g ∘ f` is `fb ∘ gb`. -/
theorem IsVJPAt.comp {g : F → G} {gb : F → G → F}
    (hg : IsVJPAt g gb (f x)) (hf : IsVJPAt f fb x) :
    IsVJPAt (g ∘ f) (fun x w => fb x (gb (f x) w)) x := by
  refine ⟨hg.1.comp x hf.1, fun u v => ?_⟩
  rw [fderiv_comp x hg.1 hf.1, ContinuousLinearMap.comp_apply, hg.2, hf.2]

theorem IsVJP.comp {g : F → G} {gb : F → G → F} (hg : IsVJP g gb) (hf : IsVJP f fb) :
    IsVJP (g ∘ f) (fun x w => fb x (gb (f x) w)) :=
  fun x => (hg (f x)).comp (hf x)

/-- A continuous linear map has VJP `M` as soon as `M` is its adjoint. -/
theorem isVJP_clm (L : E →L[ℝ] F) (M : F → E) (h : ∀ u v, ⟪L v, u⟫ = ⟪v, M u⟫) :
    IsVJP (fun y => L y) (fun _ u => M u) := fun x =>
  ⟨L.differentiableAt, fun u v => by rw [L.fderiv, h]⟩

theorem isVJP_adjoint [CompleteSpace E] [CompleteSpace F] (L : E →L[ℝ] F) :
    IsVJP (fun y => L y) (fun _ u => ContinuousLinearMap.adjoint L u) :=
  isVJP_clm L _ fun u v => (ContinuousLinearMap.adjoint_inner_right L v u).symm

theorem isVJP_id : IsVJP (fun y : E => y) (fun _ u => u) := fun x =>
  ⟨differentiableAt_id, fun u v => by simp⟩

theorem isVJP_const (c : F) : IsVJP (fun _ : E => c) (fun _ _ => 0) := fun x =>
  ⟨differentiableAt_const c, fun u v => by simp⟩

/-- Fan-out then sum: if `x` feeds both `f` and `g` and the results are added, the
cotangents coming back along the two edges are added. -/
theorem IsVJPAt.add {g : E → F} {gb : E → F → E}
    (hf : IsVJPAt f fb x) (hg : IsVJPAt g gb x) :
    IsVJPAt (fun y => f y + g y) (fun y u => fb y u + gb y u) x := by
  refine ⟨hf.1.add hg.1, fun u v => ?_⟩
  rw [fderiv_fun_add hf.1 hg.1]
  simp [inner_add_left, inner_add_right, hf.2, hg.2]

theorem IsVJP.add {g : E → F} {gb : E → F → E} (hf : IsVJP f fb) (hg : IsVJP g gb) :
    IsVJP (fun y => f y + g y) (fun y u => fb y u + gb y u) :=
  fun x => (hf x).add (hg x)

theorem IsVJPAt.const_smul (c : ℝ) (hf : IsVJPAt f fb x) :
    IsVJPAt (fun y => c • f y) (fun y u => c • fb y u) x := by
  refine ⟨hf.1.const_smul c, fun u v => ?_⟩
  rw [fderiv_fun_const_smul hf.1]
  simp [real_inner_smul_left, real_inner_smul_right, hf.2]

theorem IsVJP.const_smul (c : ℝ) (hf : IsVJP f fb) :
    IsVJP (fun y => c • f y) (fun y u => c • fb y u) := fun x => (hf x).const_smul c

theorem IsVJPAt.neg (hf : IsVJPAt f fb x) : IsVJPAt (fun y => -f y) (fun y u => -fb y u) x := by
  refine ⟨hf.1.neg, fun u v => ?_⟩
  rw [fderiv_fun_neg]
  simp [inner_neg_left, inner_neg_right, hf.2]

theorem IsVJPAt.sub {g : E → F} {gb : E → F → E}
    (hf : IsVJPAt f fb x) (hg : IsVJPAt g gb x) :
    IsVJPAt (fun y => f y - g y) (fun y u => fb y u - gb y u) x := by
  simpa [sub_eq_add_neg] using hf.add hg.neg

theorem IsVJPAt.add_const (c : F) (hf : IsVJPAt f fb x) :
    IsVJPAt (fun y => f y + c) fb x :=
  ⟨hf.1.add_const c, fun u v => by rw [fderiv_add_const, hf.2]⟩

/-- Product rule (scalar × vector): `x ↦ φ x • f x`. -/
theorem IsVJPAt.smul {φ : E → ℝ} {φb : E → ℝ → E}
    (hφ : IsVJPAt φ φb x) (hf : IsVJPAt f fb x) :
    IsVJPAt (fun y => φ y • f y) (fun y u => φb y ⟪f y, u⟫ + φ y • fb y u) x := by
  refine ⟨hφ.1.smul hf.1, fun u v => ?_⟩
  rw [fderiv_fun_smul hφ.1 hf.1, inner_add_right, ← hφ.2]
  simp [inner_add_left, real_inner_smul_left, real_inner_smul_right, hf.2]
  ring

/-- Pairing rule: `x ↦ ⟪f x, g x⟫` (the bilinear product rule). -/
theorem IsVJPAt.inner {g : E → F} {gb : E → F → E}
    (hf : IsVJPAt f fb x) (hg : IsVJPAt g gb x) :
    IsVJPAt (fun y => ⟪f y, g y⟫) (fun y s => s • (fb y (g y) + gb y (f y))) x := by
  refine ⟨hf.1.inner ℝ hg.1, fun s v => ?_⟩
  rw [fderiv_inner_apply ℝ hf.1 hg.1]
  simp only [real_inner_scalar, smul_add, inner_add_right, real_inner_smul_right, ← hf.2, ← hg.2]
  rw [real_inner_comm (f x)]
  ring

end General

/-! ## Tensors -/

/-- A real tensor with (finite) index type `ι`, with the Frobenius / L² inner product. -/
abbrev Ten (ι : Type) [Fintype ι] := EuclideanSpace ℝ ι

namespace Ten

variable {ι κ α β : Type} [Fintype ι] [Fintype κ] [Fintype α] [Fintype β]

/-- Build a tensor from its entries. -/
def mk (g : ι → ℝ) : Ten ι := WithLp.toLp 2 g

@[simp] theorem mk_apply (g : ι → ℝ) (i : ι) : mk g i = g i := rfl

@[ext] theorem ext' {x y : Ten ι} (h : ∀ i, x i = y i) : x = y := PiLp.ext h

theorem inner_eq (a b : Ten ι) : ⟪a, b⟫ = ∑ i, a i * b i := by
  simp [PiLp.inner_apply, mul_comm]

@[fun_prop] theorem differentiable_apply (i : ι) : Differentiable ℝ (fun y : Ten ι => y i) :=
  (EuclideanSpace.proj i : Ten ι →L[ℝ] ℝ).differentiable

/-- A tensor-valued map is differentiable once each entry is. -/
theorem differentiableAt_of_coord {f : Ten ι → Ten κ} {x : Ten ι}
    (h : ∀ k, DifferentiableAt ℝ (fun y => f y k) x) : DifferentiableAt ℝ f x :=
  differentiableAt_euclidean.2 h

theorem differentiableAt_mk {g : Ten ι → κ → ℝ} {x : Ten ι}
    (h : ∀ k, DifferentiableAt ℝ (fun y => g y k) x) :
    DifferentiableAt ℝ (fun y => mk (g y)) x :=
  differentiableAt_of_coord h

/-- The straight line through `x` in direction `v`. -/
theorem hasDerivAt_line (x v : Ten ι) (i : ι) :
    HasDerivAt (fun t : ℝ => (x + t • v) i) (v i) 0 := by
  have : (fun t : ℝ => (x + t • v) i) = fun t => x i + t * v i := by
    funext t; simp
  rw [this]
  simpa using ((hasDerivAt_id (0 : ℝ)).mul_const (v i)).const_add (x i)

/-- A scalar function of one entry, along a line. -/
theorem hasDerivAt_line_comp {φ : ℝ → ℝ} {d : ℝ} (x v : Ten ι) (i : ι)
    (h : HasDerivAt φ d (x i)) :
    HasDerivAt (fun t : ℝ => φ ((x + t • v) i)) (d * v i) 0 := by
  have e : (fun t : ℝ => (x + t • v) i) 0 = x i := by simp
  have h' : HasDerivAt φ d ((fun t : ℝ => (x + t • v) i) 0) := by rw [e]; exact h
  exact HasDerivAt.comp (h := fun t : ℝ => (x + t • v) i) (h₂ := φ) (0 : ℝ) h'
    (hasDerivAt_line x v i)

/-- Directional derivative of a differentiable tensor map, entrywise. -/
theorem hasDerivAt_line_fderiv {f : Ten ι → Ten κ} {x : Ten ι} (hf : DifferentiableAt ℝ f x)
    (v : Ten ι) (k : κ) :
    HasDerivAt (fun t : ℝ => f (x + t • v) k) (fderiv ℝ f x v k) 0 := by
  have hl : HasDerivAt (fun t : ℝ => x + t • v) v 0 := by
    simpa using ((hasDerivAt_id (0 : ℝ)).smul_const v).const_add x
  have hf' : HasFDerivAt f (fderiv ℝ f x) ((fun t : ℝ => x + t • v) 0) := by
    simpa using hf.hasFDerivAt
  have := (EuclideanSpace.proj k : Ten κ →L[ℝ] ℝ).hasFDerivAt.comp_hasDerivAt 0
    (hf'.comp_hasDerivAt 0 hl)
  simpa [Function.comp_def] using this

/-- **Workhorse.** To prove a VJP of a tensor map it suffices to (1) show each output
entry is differentiable, (2) compute the derivative of every entry along every line
through `x` (a one-variable calculus problem), and (3) check the adjoint identity as
an identity of finite sums. -/
theorem isVJPAt_of_line {f : Ten ι → Ten κ} {fb : Ten ι → Ten κ → Ten ι} {x : Ten ι}
    (hd : ∀ k, DifferentiableAt ℝ (fun y => f y k) x)
    (D : Ten ι → κ → ℝ)
    (hD : ∀ v k, HasDerivAt (fun t : ℝ => f (x + t • v) k) (D v k) 0)
    (hadj : ∀ u v, ∑ k, D v k * u k = ∑ i, v i * fb x u i) : IsVJPAt f fb x := by
  have hf : DifferentiableAt ℝ f x := differentiableAt_of_coord hd
  refine ⟨hf, fun u v => ?_⟩
  rw [inner_eq, inner_eq, ← hadj]
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [(hasDerivAt_line_fderiv hf v k).unique (hD v k)]

/-- For a scalar-valued map (output `Ten Unit`), the VJP seeded with `1` is the gradient. -/
theorem hasGradientAt_of_isVJPAt_unit {f : Ten ι → Ten Unit} {fb : Ten ι → Ten Unit → Ten ι}
    {x : Ten ι} (h : IsVJPAt f fb x) :
    HasGradientAt (fun y => f y ()) (fb x (mk fun _ => 1)) x := by
  have hd : HasFDerivAt (fun y => f y ())
      ((EuclideanSpace.proj () : Ten Unit →L[ℝ] ℝ).comp (fderiv ℝ f x)) x :=
    (EuclideanSpace.proj () : Ten Unit →L[ℝ] ℝ).hasFDerivAt.comp x h.1.hasFDerivAt
  rw [hasGradientAt_iff_hasFDerivAt]
  convert hd using 1
  refine ContinuousLinearMap.ext fun v => ?_
  rw [InnerProductSpace.toDual_apply_apply, real_inner_comm, ← h.2, inner_eq]
  simp

/-! ### Plumbing: gathers, sums of inputs, parallel maps, batching -/

/-- Gather (reindex with possible repetition): `y k = x (σ k)`.  Covers transposes,
reshapes, slicing, copying (fan-out) and embedding lookup. -/
def gather (σ : κ → ι) (x : Ten ι) : Ten κ := mk fun k => x (σ k)

/-- Scatter-add: the adjoint of `gather`. -/
def scatter [DecidableEq ι] (σ : κ → ι) (u : Ten κ) : Ten ι :=
  mk fun i => ∑ k, if σ k = i then u k else 0

theorem sum_mul_scatter [DecidableEq ι] (σ : κ → ι) (u : Ten κ) (v : Ten ι) :
    ∑ i, v i * scatter σ u i = ∑ k, v (σ k) * u k := by
  simp only [scatter, mk_apply, Finset.mul_sum, mul_ite, mul_zero]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [Finset.sum_ite_eq]
  simp

theorem inner_gather [DecidableEq ι] (σ : κ → ι) (u : Ten κ) (v : Ten ι) :
    ⟪gather σ v, u⟫ = ⟪v, scatter σ u⟫ := by
  rw [inner_eq, inner_eq, sum_mul_scatter]; rfl

/-- `gather σ` as a continuous linear map. -/
def gatherL (σ : κ → ι) : Ten ι →L[ℝ] Ten κ :=
  LinearMap.toContinuousLinearMap
    { toFun := gather σ
      map_add' := fun _ _ => by ext; simp [gather]
      map_smul' := fun _ _ => by ext; simp [gather] }

@[simp] theorem gatherL_apply (σ : κ → ι) (x : Ten ι) : gatherL σ x = gather σ x := rfl

theorem isVJP_gather [DecidableEq ι] (σ : κ → ι) :
    IsVJP (gather σ) (fun _ u => scatter σ u) :=
  isVJP_clm (gatherL σ) _ (fun u v => by simpa using inner_gather σ u v)

/-- Scatter-add is linear, with adjoint `gather`. -/
def scatterL [DecidableEq ι] (σ : κ → ι) : Ten κ →L[ℝ] Ten ι :=
  LinearMap.toContinuousLinearMap
    { toFun := scatter σ
      map_add' := fun _ _ => by
        ext i
        simp only [scatter, mk_apply, PiLp.add_apply, ← Finset.sum_add_distrib]
        exact Finset.sum_congr rfl fun k _ => by split_ifs <;> simp
      map_smul' := fun _ _ => by
        ext; simp [scatter, Finset.mul_sum] }

theorem isVJP_scatter [DecidableEq ι] (σ : κ → ι) :
    IsVJP (scatter σ) (fun _ u => gather σ u) :=
  isVJP_clm (scatterL σ) _ (fun u v => by
    show ⟪scatter σ v, u⟫ = ⟪v, gather σ u⟫
    rw [real_inner_comm u, ← inner_gather, real_inner_comm])

/-- Left / right parts of a tensor indexed by a sum type. -/
def fst (z : Ten (α ⊕ β)) : Ten α := mk fun a => z (Sum.inl a)
def snd (z : Ten (α ⊕ β)) : Ten β := mk fun b => z (Sum.inr b)
/-- Pair two tensors into one indexed by a sum type (the L² product). -/
def pair (a : Ten α) (b : Ten β) : Ten (α ⊕ β) := mk (Sum.elim (fun i => a i) (fun j => b j))

@[simp] theorem fst_apply (z : Ten (α ⊕ β)) (a : α) : fst z a = z (Sum.inl a) := rfl
@[simp] theorem snd_apply (z : Ten (α ⊕ β)) (b : β) : snd z b = z (Sum.inr b) := rfl
@[simp] theorem pair_inl (a : Ten α) (b : Ten β) (i : α) : pair a b (Sum.inl i) = a i := rfl
@[simp] theorem pair_inr (a : Ten α) (b : Ten β) (j : β) : pair a b (Sum.inr j) = b j := rfl
@[simp] theorem fst_pair (a : Ten α) (b : Ten β) : fst (pair a b) = a := by ext; simp
@[simp] theorem snd_pair (a : Ten α) (b : Ten β) : snd (pair a b) = b := by ext; simp

@[simp] theorem fst_add_smul (x v : Ten (α ⊕ β)) (t : ℝ) :
    fst (x + t • v) = fst x + t • fst v := by ext; simp
@[simp] theorem snd_add_smul (x v : Ten (α ⊕ β)) (t : ℝ) :
    snd (x + t • v) = snd x + t • snd v := by ext; simp

theorem inner_sum_type (z w : Ten (α ⊕ β)) : ⟪z, w⟫ = ⟪fst z, fst w⟫ + ⟪snd z, snd w⟫ := by
  simp [inner_eq, Fintype.sum_sum_type]

@[fun_prop] theorem differentiable_fst : Differentiable ℝ (fst : Ten (α ⊕ β) → Ten α) :=
  fun _ => differentiableAt_of_coord fun a => by simp only [fst_apply]; fun_prop

@[fun_prop] theorem differentiable_snd : Differentiable ℝ (snd : Ten (α ⊕ β) → Ten β) :=
  fun _ => differentiableAt_of_coord fun a => by simp only [snd_apply]; fun_prop

/-- Fan-out / pairing: `x ↦ (f x, g x)`; cotangents from both consumers are added. -/
theorem isVJPAt_pair {γ : Type} [Fintype γ] {f : Ten ι → Ten α} {g : Ten ι → Ten γ}
    {fb : Ten ι → Ten α → Ten ι} {gb : Ten ι → Ten γ → Ten ι} {x : Ten ι}
    (hf : IsVJPAt f fb x) (hg : IsVJPAt g gb x) :
    IsVJPAt (fun y => pair (f y) (g y)) (fun y u => fb y (fst u) + gb y (snd u)) x := by
  refine isVJPAt_of_line (fun k => ?_) (fun v => pair (fderiv ℝ f x v) (fderiv ℝ g x v))
    (fun v k => ?_) (fun u v => ?_)
  · rcases k with a | c
    · simp only [pair_inl]; exact (differentiable_apply a).differentiableAt.comp x hf.1
    · simp only [pair_inr]; exact (differentiable_apply c).differentiableAt.comp x hg.1
  · rcases k with a | c
    · simpa using hasDerivAt_line_fderiv hf.1 v a
    · simpa using hasDerivAt_line_fderiv hg.1 v c
  · have h1 := hf.2 (fst u) v
    have h2 := hg.2 (snd u) v
    rw [inner_eq, inner_eq] at h1 h2
    simp only [Fintype.sum_sum_type, pair_inl, pair_inr, PiLp.add_apply, mul_add,
      Finset.sum_add_distrib]
    simpa using congrArg₂ (· + ·) h1 h2

/-- Parallel composition on a pair of inputs: `(a, b) ↦ (f a, g b)`. -/
def par {α' β' : Type} [Fintype α'] [Fintype β'] (f : Ten α → Ten α') (g : Ten β → Ten β')
    (z : Ten (α ⊕ β)) : Ten (α' ⊕ β') :=
  pair (f (fst z)) (g (snd z))

def parVJP {α' β' : Type} [Fintype α'] [Fintype β']
    (fb : Ten α → Ten α' → Ten α) (gb : Ten β → Ten β' → Ten β)
    (z : Ten (α ⊕ β)) (u : Ten (α' ⊕ β')) : Ten (α ⊕ β) :=
  pair (fb (fst z) (fst u)) (gb (snd z) (snd u))

theorem isVJP_par {α' β' : Type} [Fintype α'] [Fintype β']
    {f : Ten α → Ten α'} {g : Ten β → Ten β'}
    {fb : Ten α → Ten α' → Ten α} {gb : Ten β → Ten β' → Ten β}
    (hf : IsVJP f fb) (hg : IsVJP g gb) : IsVJP (par f g) (parVJP fb gb) := by
  intro x
  refine isVJPAt_of_line (fun k => ?_)
    (fun v => pair (fderiv ℝ f (fst x) (fst v)) (fderiv ℝ g (snd x) (snd v)))
    (fun v k => ?_) (fun u v => ?_)
  · rcases k with a | c
    · simp only [par, pair_inl]
      exact (differentiable_apply a).differentiableAt.comp x
        ((hf (fst x)).1.comp x (differentiable_fst x))
    · simp only [par, pair_inr]
      exact (differentiable_apply c).differentiableAt.comp x
        ((hg (snd x)).1.comp x (differentiable_snd x))
  · rcases k with a | c
    · simpa [par] using hasDerivAt_line_fderiv (hf (fst x)).1 (fst v) a
    · simpa [par] using hasDerivAt_line_fderiv (hg (snd x)).1 (snd v) c
  · have h1 := (hf (fst x)).2 (fst u) (fst v)
    have h2 := (hg (snd x)).2 (snd u) (snd v)
    rw [inner_eq, inner_eq] at h1 h2
    simp only [Fintype.sum_sum_type, pair_inl, pair_inr, parVJP]
    simpa using congrArg₂ (· + ·) h1 h2

/-- Slice `b` of a batched tensor. -/
def slice (x : Ten (β × α)) (b : β) : Ten α := mk fun a => x (b, a)

@[simp] theorem slice_apply (x : Ten (β × α)) (b : β) (a : α) : slice x b a = x (b, a) := rfl

@[simp] theorem slice_add_smul (x v : Ten (β × α)) (t : ℝ) (b : β) :
    slice (x + t • v) b = slice x b + t • slice v b := by ext; simp

@[fun_prop] theorem differentiable_slice (b : β) :
    Differentiable ℝ (fun x : Ten (β × α) => slice x b) :=
  fun _ => differentiableAt_of_coord fun a => by simp only [slice_apply]; fun_prop

/-- Batching: apply `f b` independently to each slice `b` (e.g. per head). -/
def batch {γ : Type} [Fintype γ] (f : β → Ten α → Ten γ) (x : Ten (β × α)) : Ten (β × γ) :=
  mk fun p => f p.1 (slice x p.1) p.2

def batchVJP {γ : Type} [Fintype γ] (fb : β → Ten α → Ten γ → Ten α)
    (x : Ten (β × α)) (u : Ten (β × γ)) : Ten (β × α) :=
  mk fun p => fb p.1 (slice x p.1) (slice u p.1) p.2

theorem isVJP_batch {γ : Type} [Fintype γ] {f : β → Ten α → Ten γ}
    {fb : β → Ten α → Ten γ → Ten α} (h : ∀ b, IsVJP (f b) (fb b)) :
    IsVJP (batch f) (batchVJP fb) := by
  intro x
  refine isVJPAt_of_line (fun k => ?_)
    (fun v k => fderiv ℝ (f k.1) (slice x k.1) (slice v k.1) k.2) (fun v k => ?_) (fun u v => ?_)
  · simp only [batch, mk_apply]
    exact (differentiable_apply k.2).differentiableAt.comp x
        ((h k.1 (slice x k.1)).1.comp x (differentiable_slice k.1 x))
  · simpa [batch] using hasDerivAt_line_fderiv (h k.1 (slice x k.1)).1 (slice v k.1) k.2
  · simp only [Fintype.sum_prod_type, batchVJP, mk_apply]
    refine Finset.sum_congr rfl fun b _ => ?_
    have h1 := (h b (slice x b)).2 (slice u b) (slice v b)
    rw [inner_eq, inner_eq] at h1
    simpa using h1

end Ten

end Gradsmith
