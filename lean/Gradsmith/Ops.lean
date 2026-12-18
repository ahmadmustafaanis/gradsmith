/-
Gradsmith.Ops — the milestone op set, each op bundled with its proven VJP rule.

A generated `Model.lean` is a `List (OpNode κ)`: every node names an `Op` (so every node
uses a proven rule by construction) and its read/write cell maps.  `program_isVJP` and
`program_hasGradientAt` then apply to it with **no side conditions**: the only
hypotheses an op needs (`eps > 0`, `≥ 1` class) are fields of the constructor, and
attention ops use the causal mask, whose rows are never empty.

Ops that are only differentiable on part of the domain (`rsqrt` on `x > 0`, `div` where
`b ≠ 0`; see `Rules/Pointwise.lean`) are not in this enum: the graph theorem needs a VJP at
every point.

Shapes are `Fin` index types; multi-input ops take a sum index (see each `Spec` file for
the packing order).
-/
import Gradsmith.Graph
import Gradsmith.Rules.Linear
import Gradsmith.Rules.Elementwise
import Gradsmith.Rules.Embedding
import Gradsmith.Rules.RMSNorm
import Gradsmith.Rules.RoPE
import Gradsmith.Rules.Softmax
import Gradsmith.Rules.Attention
import Gradsmith.Rules.CrossEntropy
import Gradsmith.Rules.LayerNorm
import Gradsmith.Rules.Gelu
import Gradsmith.Rules.Scatter

noncomputable section

namespace Gradsmith

open Ten Spec Rules _root_.Gradsmith.Graph

inductive Op where
  /-- `y = x Wᵀ`; input `(x : m×i, W : o×i)` -/
  | linear (m i o : ℕ)
  /-- `C = A B`; input `(A : m×k, B : k×n)` -/
  | matmul (m k n : ℕ)
  /-- `y[t] = E[idx t]`; input `E : v×d` -/
  | embedding (t v d : ℕ) (idx : Fin t → Fin v)
  /-- RMSNorm over the last axis; input `(x : t×d, w : d)` -/
  | rmsnorm (t d : ℕ) (eps : ℝ) (heps : 0 < eps)
  | add (n : ℕ)
  | mul (n : ℕ)
  | scale (n : ℕ) (c : ℝ)
  | silu (n : ℕ)
  /-- `silu(a) ⊙ b`; input `(a, b)` -/
  | swiglu (n : ℕ)
  /-- half-split RoPE; input `t × (Fin 2 × h)` -/
  | rope (t h : ℕ) (θ : Fin t → Fin h → ℝ)
  /-- causal single-head attention with scale `c`; input `((Q, K), V)` -/
  | attention (t e f : ℕ) (c : ℝ)
  /-- causal GQA with `nh` query heads, `ng` KV heads; input `((Q, K), V)` -/
  | gqa (nh ng t e f : ℕ) (grp : Fin nh → Fin ng) (c : ℝ)
  /-- mean cross-entropy over `n` tokens, `c ≥ 1` classes; output is a scalar -/
  | crossEntropy (n c : ℕ) (hc : 0 < c) (y : Fin n → Fin c)
  /-- LayerNorm over the last axis; input `((x : t×d, w : d), b : d)` -/
  | layernorm (t d : ℕ) (eps : ℝ) (heps : 0 < eps)
  /-- exact (erf) GELU -/
  | gelu (n : ℕ)
  /-- tanh-approximate GELU -/
  | geluTanh (n : ℕ)
  /-- batched matmul; input `(A : bt×m×k, B : bt×k×n)` -/
  | bmm (bt m k n : ℕ)
  /-- scatter-replace `src : Fin k` into `self : Fin n` at `σ`; input `(self, src)` -/
  | scatterSrc (n k : ℕ) (σ : Fin k → Fin n)

namespace Op

/-- Input index type. -/
def In : Op → Type
  | linear m i o => (Fin m × Fin i) ⊕ (Fin o × Fin i)
  | matmul m k n => (Fin m × Fin k) ⊕ (Fin k × Fin n)
  | embedding _ v d _ => Fin v × Fin d
  | rmsnorm t d _ _ => (Fin t × Fin d) ⊕ Fin d
  | add n => Fin n ⊕ Fin n
  | mul n => Fin n ⊕ Fin n
  | scale n _ => Fin n
  | silu n => Fin n
  | swiglu n => Fin n ⊕ Fin n
  | rope t h _ => Fin t × (Fin 2 × Fin h)
  | attention t e f _ => ((Fin t × Fin e) ⊕ (Fin t × Fin e)) ⊕ (Fin t × Fin f)
  | gqa nh ng t e f _ _ =>
      ((Fin nh × (Fin t × Fin e)) ⊕ (Fin ng × (Fin t × Fin e))) ⊕ (Fin ng × (Fin t × Fin f))
  | crossEntropy n c _ _ => Fin n × Fin c
  | layernorm t d _ _ => ((Fin t × Fin d) ⊕ Fin d) ⊕ Fin d
  | gelu n => Fin n
  | geluTanh n => Fin n
  | bmm bt m k n => (Fin bt × (Fin m × Fin k)) ⊕ (Fin bt × (Fin k × Fin n))
  | scatterSrc n k _ => Fin n ⊕ Fin k

/-- Output index type. -/
def Out : Op → Type
  | linear m _ o => Fin m × Fin o
  | matmul m _ n => Fin m × Fin n
  | embedding t _ d _ => Fin t × Fin d
  | rmsnorm t d _ _ => Fin t × Fin d
  | add n => Fin n
  | mul n => Fin n
  | scale n _ => Fin n
  | silu n => Fin n
  | swiglu n => Fin n
  | rope t h _ => Fin t × (Fin 2 × Fin h)
  | attention t _ f _ => Fin t × Fin f
  | gqa nh _ t _ f _ _ => Fin nh × (Fin t × Fin f)
  | crossEntropy _ _ _ _ => Unit
  | layernorm t d _ _ => Fin t × Fin d
  | gelu n => Fin n
  | geluTanh n => Fin n
  | bmm bt m _ n => Fin bt × (Fin m × Fin n)
  | scatterSrc n _ _ => Fin n

instance instFintypeIn : (o : Op) → Fintype o.In
  | linear .. | matmul .. | embedding .. | rmsnorm .. | add .. | mul .. | scale .. | silu ..
  | swiglu .. | rope .. | attention .. | gqa .. | crossEntropy .. | layernorm .. | gelu ..
  | geluTanh .. | bmm .. | scatterSrc .. => by
    unfold In; infer_instance

instance instFintypeOut : (o : Op) → Fintype o.Out
  | linear .. | matmul .. | embedding .. | rmsnorm .. | add .. | mul .. | scale .. | silu ..
  | swiglu .. | rope .. | attention .. | gqa .. | crossEntropy .. | layernorm .. | gelu ..
  | geluTanh .. | bmm .. | scatterSrc .. => by
    unfold Out; infer_instance

/-- Forward semantics (the `Spec` definitions). -/
def f : (o : Op) → Ten o.In → Ten o.Out
  | linear _ _ _ => linearP
  | matmul _ _ _ => matmulP
  | embedding _ _ _ idx => Spec.embedding idx
  | rmsnorm _ _ eps _ => rmsnormP eps
  | add _ => addP
  | mul _ => mulP
  | scale _ c => Spec.scale c
  | silu _ => emap Spec.silu
  | swiglu _ => swigluP
  | rope _ _ θ => Spec.rope θ
  | attention t _ _ c => attentionP c (causal t)
  | gqa _ _ t _ _ grp c => Spec.gqa c (causal t) grp
  | crossEntropy _ _ _ y => Spec.crossEntropy y
  | layernorm _ _ eps _ => layernormP eps
  | gelu _ => emap Spec.gelu
  | geluTanh _ => emap Spec.geluTanh
  | bmm _ _ _ _ => bmmP
  | scatterSrc _ _ σ => scatterSrcP σ

/-- Backward semantics (the `Spec` VJPs). -/
def fb : (o : Op) → Ten o.In → Ten o.Out → Ten o.In
  | linear _ _ _ => linearPVJP
  | matmul _ _ _ => matmulPVJP
  | embedding _ _ _ idx => embeddingVJP idx
  | rmsnorm _ _ eps _ => rmsnormPVJP eps
  | add _ => addPVJP
  | mul _ => mulPVJP
  | scale _ c => scaleVJP c
  | silu _ => emapVJP Spec.silu'
  | swiglu _ => swigluPVJP
  | rope _ _ θ => ropeVJP θ
  | attention t _ _ c => attentionPVJP c (causal t)
  | gqa _ _ t _ _ grp c => gqaVJP c (causal t) grp
  | crossEntropy _ _ _ y => crossEntropyVJP y
  | layernorm _ _ eps _ => layernormPVJP eps
  | gelu _ => emapVJP Spec.gelu'
  | geluTanh _ => emapVJP Spec.geluTanh'
  | bmm _ _ _ _ => bmmPVJP
  | scatterSrc _ _ σ => scatterSrcPVJP σ

/-- **Every op's backward rule is its true VJP.** -/
theorem isVJP : (o : Op) → IsVJP o.f o.fb
  | linear _ _ _ => linear_isVJP
  | matmul _ _ _ => matmul_isVJP
  | embedding _ _ _ idx => embedding_isVJP idx
  | rmsnorm _ _ _ heps => rmsnorm_isVJP heps
  | add _ => addP_isVJP
  | mul _ => mulP_isVJP
  | scale _ c => scale_isVJP c
  | silu _ => silu_isVJP
  | swiglu _ => swigluP_isVJP
  | rope _ _ θ => rope_isVJP θ
  | attention t _ _ c => attention_isVJP c (causal t) (causal_rowsNonempty t)
  | gqa _ _ t _ _ grp c => gqa_isVJP c (causal t) (causal_rowsNonempty t) grp
  | crossEntropy _ _ hc y =>
      haveI : Nonempty (Fin _) := ⟨⟨0, hc⟩⟩
      crossEntropy_isVJP y
  | layernorm _ _ _ heps => layernorm_isVJP heps
  | gelu _ => gelu_isVJP
  | geluTanh _ => geluTanh_isVJP
  | bmm _ _ _ _ => bmm_isVJP
  | scatterSrc _ _ σ => scatterSrc_isVJP σ

end Op

/-- A program node: an op plus where it reads its input and writes its output. -/
structure OpNode (κ : Type) where
  op : Op
  rd : op.In → κ
  wr : op.Out → κ

def OpNode.toNode {κ : Type} (n : OpNode κ) : Node κ where
  α := n.op.In
  β := n.op.Out
  rd := n.rd
  wr := n.wr
  f := n.op.f
  fb := n.op.fb

variable {κ : Type} [Fintype κ] [DecidableEq κ]

/-- **Reverse mode is sound for every program built from the milestone ops.** -/
theorem program_isVJP (prog : List (OpNode κ)) :
    IsVJP (fwd (prog.map OpNode.toNode)) (bwd (prog.map OpNode.toNode)) :=
  fwd_isVJP _ fun n hn => by
    obtain ⟨m, -, rfl⟩ := List.mem_map.1 hn
    exact m.op.isVJP

/-- **Gradient correctness for a scalar loss computed by such a program.** -/
theorem program_hasGradientAt {ι : Type} [Fintype ι] [DecidableEq ι]
    (prog : List (OpNode κ)) (inp : ι → κ) (out : Unit → κ) (x : Ten ι) :
    HasGradientAt (fun y => model (prog.map OpNode.toNode) inp out y ())
      (modelVJP (prog.map OpNode.toNode) inp out x (mk fun _ => 1)) x :=
  model_hasGradientAt _ (fun n hn => by
    obtain ⟨m, -, rfl⟩ := List.mem_map.1 hn
    exact m.op.isVJP) inp out x

end Gradsmith
