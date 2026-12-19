/-
Gradsmith.Check.Aten — semantics of the ATen-level ops that appear in hand-written
forward/backward code, as functions on `Ten` over generic finite index types.

Conventions (the printer emits exactly these):
* A tensor of shape `[d₁, …, dₖ]` is `Ten (D₁ × … × Dₖ)` (right-nested products).
  Reductions "over the last dim" act on `Ten (R × D)` where `R` is everything before the
  last dim; `keepdim=True` keeps a `Unit` there: `Ten (R × Unit)`.
* No implicit broadcasting: a `[R, 1]` operand meets a `[R, D]` one through
  `expand_last`, a `[D]` operand through `expand_first`, a scalar through `expand_all`.
* Python scalars are real literals (`(1e-6 : ℝ)`, `0.125`), integers in `pow` are `ℕ`.
* Every op is `mk fun i => …` (or a `Spec` definition), and is tagged `@[vjp_unfold]`.
-/
import Gradsmith.Check.Attr
import Gradsmith.Spec.Linear
import Gradsmith.Spec.Elementwise
import Gradsmith.Spec.Pointwise
import Gradsmith.Spec.Softmax
import Gradsmith.Spec.Embedding

noncomputable section

namespace Gradsmith.aten

open Ten

variable {ι κ R D V C M K N : Type} [Fintype ι] [Fintype κ] [Fintype R] [Fintype D]
  [Fintype V] [Fintype C] [Fintype M] [Fintype K] [Fintype N]

/-! ### Scalar functions (for elementwise maps) -/

/-- `max a 0`. -/
def reluF (a : ℝ) : ℝ := max a 0

/-- `relu(a)²` (nanochat's ReLU²); C¹ with derivative `2·relu a`. -/
def relu2F (a : ℝ) : ℝ := max a 0 ^ 2

/-! ### Elementwise, same shape -/

@[vjp_unfold] def add (a b : Ten ι) : Ten ι := mk fun i => a i + b i
@[vjp_unfold] def sub (a b : Ten ι) : Ten ι := mk fun i => a i - b i
@[vjp_unfold] def mul (a b : Ten ι) : Ten ι := mk fun i => a i * b i
@[vjp_unfold] def div (a b : Ten ι) : Ten ι := mk fun i => a i / b i
@[vjp_unfold] def neg (a : Ten ι) : Ten ι := mk fun i => -a i
/-- `aten.mul.Scalar`: `c * a`. -/
@[vjp_unfold] def scale (c : ℝ) (a : Ten ι) : Ten ι := mk fun i => c * a i
/-- `aten.div.Scalar`: `a / c`. -/
@[vjp_unfold] def divc (a : Ten ι) (c : ℝ) : Ten ι := mk fun i => a i / c
/-- `aten.add.Scalar`: `a + c`. -/
@[vjp_unfold] def addc (a : Ten ι) (c : ℝ) : Ten ι := mk fun i => a i + c
/-- `aten.rsub.Scalar`: `c - a`. -/
@[vjp_unfold] def rsubc (c : ℝ) (a : Ten ι) : Ten ι := mk fun i => c - a i
/-- `aten.pow.Tensor_Scalar` with a natural exponent. -/
@[vjp_unfold] def pow (a : Ten ι) (n : ℕ) : Ten ι := mk fun i => a i ^ n
@[vjp_unfold] def sqrt (a : Ten ι) : Ten ι := mk fun i => Real.sqrt (a i)
/-- `1/√a` (`Spec.rsqrt`). -/
@[vjp_unfold] def rsqrt (a : Ten ι) : Ten ι := mk fun i => Spec.rsqrt (a i)
@[vjp_unfold] def exp (a : Ten ι) : Ten ι := mk fun i => Real.exp (a i)
@[vjp_unfold] def log (a : Ten ι) : Ten ι := mk fun i => Real.log (a i)
/-- `Spec.sigmoid`. -/
@[vjp_unfold] def sigmoid (a : Ten ι) : Ten ι := mk fun i => Spec.sigmoid (a i)
@[vjp_unfold] def tanh (a : Ten ι) : Ten ι := mk fun i => Real.tanh (a i)
@[vjp_unfold] def silu (a : Ten ι) : Ten ι := mk fun i => Spec.silu (a i)
@[vjp_unfold] def relu (a : Ten ι) : Ten ι := mk fun i => reluF (a i)
/-- `relu(a)²`, written `relu(a).pow(2)` or `relu(a).square()` in torch. -/
@[vjp_unfold] def relu2 (a : Ten ι) : Ten ι := mk fun i => relu2F (a i)
/-- A constant tensor (`full`, `zeros_like` = `full 0`, `ones_like` = `full 1`). -/
@[vjp_unfold] def full (c : ℝ) : Ten ι := mk fun _ => c

/-! ### Masks (`Bool`-valued, never differentiated) -/

/-- `a > c` (`aten.gt.Scalar`). -/
@[vjp_unfold] def gt (a : Ten ι) (c : ℝ) : ι → Bool := fun i => decide (c < a i)
/-- `a < c` (`aten.lt.Scalar`). -/
@[vjp_unfold] def lt (a : Ten ι) (c : ℝ) : ι → Bool := fun i => decide (a i < c)
/-- `torch.where(m, a, b)`. -/
@[vjp_unfold] def where_ (m : ι → Bool) (a b : Ten ι) : Ten ι :=
  mk fun i => if m i then a i else b i
/-- `a.masked_fill(m, c)`. -/
@[vjp_unfold] def masked_fill (a : Ten ι) (m : ι → Bool) (c : ℝ) : Ten ι :=
  mk fun i => if m i then c else a i
/-- `m.to(float)`: `1` where `m`, else `0`. -/
@[vjp_unfold] def toFloat (m : ι → Bool) : Ten ι := mk fun i => if m i then 1 else 0

/-! ### Reductions and broadcasts -/

/-- `a.sum(-1, keepdim=True)`. -/
@[vjp_unfold] def sum_last (a : Ten (R × D)) : Ten (R × Unit) := mk fun p => ∑ d, a (p.1, d)
/-- `a.mean(-1, keepdim=True)`. -/
@[vjp_unfold] def mean_last (a : Ten (R × D)) : Ten (R × Unit) :=
  mk fun p => (∑ d, a (p.1, d)) / Fintype.card D
/-- Broadcast a `keepdim` column back over the last dim. -/
@[vjp_unfold] def expand_last (a : Ten (R × Unit)) : Ten (R × D) := mk fun p => a (p.1, ())
/-- Sum over all leading dims (e.g. a weight/bias gradient `dy.sum(0)` after flattening). -/
@[vjp_unfold] def sum_first (a : Ten (R × D)) : Ten D := mk fun d => ∑ r, a (r, d)
/-- Broadcast a `[D]` tensor over leading dims. -/
@[vjp_unfold] def expand_first (a : Ten D) : Ten (R × D) := mk fun p => a p.2
/-- `a.sum()` (a scalar is `Ten Unit`). -/
@[vjp_unfold] def sum_all (a : Ten ι) : Ten Unit := mk fun _ => ∑ i, a i
/-- `a.mean()`. -/
@[vjp_unfold] def mean_all (a : Ten ι) : Ten Unit := mk fun _ => (∑ i, a i) / Fintype.card ι
/-- Broadcast a scalar. -/
@[vjp_unfold] def expand_all (a : Ten Unit) : Ten ι := mk fun _ => a ()

/-! ### Linear algebra and indexing -/

/-- `a @ b` (`Spec.matmul`). -/
@[vjp_unfold] def mm (a : Ten (M × K)) (b : Ten (K × N)) : Ten (M × N) := Spec.matmul a b
/-- `a.t()` / `a.transpose(-2, -1)` on a 2-D tensor. -/
@[vjp_unfold] def t (a : Ten (M × N)) : Ten (N × M) := mk fun p => a (p.2, p.1)
/-- Any pure re-indexing: `view`/`reshape`/`permute`/`transpose`/`expand`/`unsqueeze`/
`squeeze`/slicing: entry `k` of the result is entry `σ k` of `a` (`Ten.gather`). -/
@[vjp_unfold] def view (σ : κ → ι) (a : Ten ι) : Ten κ := mk fun k => a (σ k)
/-- `F.linear(x, W)` = `x @ W.T` (`Spec.linear`). -/
@[vjp_unfold] def linear (x : Ten (M × K)) (W : Ten (N × K)) : Ten (M × N) := Spec.linear x W
/-- `softmax(a, -1)` (`Spec.softmax` with no mask). -/
@[vjp_unfold] def softmax (a : Ten (R × D)) : Ten (R × D) := Spec.softmax (fun _ _ => true) a
/-- `F.one_hot(y, C)`, as floats. -/
@[vjp_unfold] def one_hot [DecidableEq C] (y : R → C) : Ten (R × C) :=
  mk fun p => if p.2 = y p.1 then 1 else 0
/-- `E[idx]` / `F.embedding(idx, E)` (`Spec.embedding`). -/
@[vjp_unfold] def index_select (idx : R → V) (E : Ten (V × D)) : Ten (R × D) :=
  Spec.embedding idx E
/-- `zeros(V, D).index_add_(0, idx, g)`: the embedding backward (`Spec.embeddingVJP`). -/
@[vjp_unfold] def index_add [DecidableEq V] (idx : R → V) (g : Ten (R × D)) : Ten (V × D) :=
  mk fun q => ∑ r, if idx r = q.1 then g (r, q.2) else 0
/-- General scatter-add (`Ten.scatter`): adjoint of `view σ`. -/
@[vjp_unfold] def scatter_add [DecidableEq ι] (σ : κ → ι) (u : Ten κ) : Ten ι :=
  mk fun i => ∑ k, if σ k = i then u k else 0

end Gradsmith.aten
