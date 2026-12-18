# gradsmith

gradsmith takes a PyTorch model and writes out its backward pass as plain, readable PyTorch code, with no autograd involved. Each backward rule is proved correct in Lean 4 + Mathlib, checked against autograd and finite differences, and stress-tested with mutation testing. Fused Triton kernels cover the hot ops of a Llama block.

```python
import gradsmith

cm = gradsmith.compile(model, (tokens, targets))   # model returns a scalar loss
loss, grads = cm.value_and_grad(tokens, targets)   # drop-in for loss.backward()
cm.emit("raw_model.py")                            # the generated forward()/backward()
cm.proof_status()                                  # op -> Lean theorem(s) covering it
```

## How it works

```
nn.Module ─torch.export─► ATen graph ─frontend─► gradsmith IR ─raise_patterns─► fused ops (RMSNorm, RoPE, SwiGLU)
                                                                     │
                      rules (forward + VJP template + Lean theorem) ─┴─► reverse mode ─► raw_<model>.py
```

1. **Frontend** ([gradsmith/frontend/export.py](gradsmith/frontend/export.py)). The model is captured with `torch.export` and functionalized, with no decompositions. Each ATen op with a rule becomes an IR node. An op without a rule is kept as a plain ATen call, which is only allowed where no gradient has to flow through it: masks, position ids, RoPE tables, `topk` indices. If a gradient would have to cross such an op, compile fails with an error. It never silently drops a gradient.
2. **Pattern raising** ([gradsmith/raise_patterns.py](gradsmith/raise_patterns.py)) recognises RMSNorm, RoPE and SwiGLU in the graph and replaces each with one fused node. A replacement only happens when every intermediate value is used nowhere else, so the rewritten program computes exactly the same thing.
3. **Rules** ([gradsmith/rules/](gradsmith/rules/)): each op has a forward template, a closed-form VJP template, and the name of the Lean theorem that proves the VJP.
4. **Reverse mode** ([gradsmith/autodiff.py](gradsmith/autodiff.py)) emits straight-line backward code. Fan-out is handled by summing cotangents, and each cotangent is freed right after its last use. The attention backward recomputes P instead of storing it, and cross-entropy uses the closed form `softmax − onehot`.
5. **Triton kernels** ([gradsmith/kernels/](gradsmith/kernels/)): fused forward/backward kernels for RMSNorm (with an optional residual add), SwiGLU, RoPE, causal GQA flash attention, and chunked linear + cross-entropy.

Supported model families: Llama-style models (RMSNorm, SwiGLU, RoPE, GQA), nanoGPT/GPT-2 (LayerNorm, GELU, learned positions, tied weights), Llama 3 (llama3 RoPE scaling), Mistral (sliding-window attention) and Llama 4 text (MoE with top-k router and shared expert, chunked attention, NoPE layers, QK L2-norm, attention temperature tuning, complex RoPE). See [gradsmith/zoo.py](gradsmith/zoo.py).

## What is proven, what is tested, what is trusted

| | How |
|---|---|
| **Proven (Lean 4 + Mathlib)** | Each backward rule is the true vector–Jacobian product (the adjoint of the Fréchet derivative) over ℝ. The reverse-mode interpreter computes the true gradient of any straight-line program built from proven ops (`Gradsmith.program_isVJP`). Every theorem the Python rules cite is checked to exist with Lean's `#check` (`tests/cpu/test_lean_link.py`). |
| **Proven only pointwise** | `rsqrt` (where x > 0) and `div` (where b ≠ 0). These are not part of the program-level theorem. Inside RMSNorm, the input to rsqrt is `mean(x²) + eps > 0`. |
| **Not proven** | Complex numbers in Llama 4's RoPE (`view_as_complex`, `view_as_real`, complex `mul`): the Lean tensors are real-valued. Ops without a rule run only where no gradient flows. |
| **Tested, not proven** | Floating point. The generated code and the Triton kernels are compared with autograd (in float64 to about 1e-15), with finite differences (no autograd involved), with float64 references (kernels must stay within 2× PyTorch's own error), and by mutation testing. |
| **Trusted** | The Lean kernel and Mathlib. `torch.export`. The Python→ATen templates: each rule's Python text is matched to its Lean statement by tests (autograd, finite differences, mutations), not by proof. Lean's `erf` is defined as the textbook integral; that it matches `torch.erf` is assumed, not proved. |

## Verification results

All numbers below were produced on 2026-12-18. The raw data is in [results/verification.json](results/verification.json); regenerate the tables with `python scripts/render_results.py`.

### 1. Real models: generated backward vs PyTorch autograd

For each model, gradsmith compiles the model's *official* code (Karpathy's nanoGPT `model.py`, or Hugging Face `transformers`) from its `torch.export` graph. The generated raw backward is then compared with `torch.autograd.grad` on every parameter.

- **Error metric:** ‖g_gradsmith − g_autograd‖ / ‖g_autograd‖ for each parameter tensor. The tables show the worst and the median over all parameters.
- **Fused ops recovered:** RMSNorm, RoPE and SwiGLU nodes rebuilt from the ATen graph.
- **Lean coverage:** the share of differentiable graph nodes whose rule cites a Lean theorem.

**Official architecture code, reduced size, random weights** (tayer, NVIDIA RTX A6000, torch 2.6.0+cu124, transformers 5.27.1, 2026-12-18)

| model | dtype | device | params | fused ops recovered | max rel. grad error | median | Lean coverage |
|---|---|---|---|---|---|---|---|
| llama3 | float64 | cpu | 74.2K | rope×4, swiglu×2 | 1.3e-07 | 7.0e-08 | 100% |
| llama3 | float32 | cuda | 74.2K | rmsnorm×5, rope×4, swiglu×2 | 7.2e-07 | 5.9e-07 | 100% |
| llama4 | float64 | cpu | 191.7K | swiglu×6 | 1.2e-07 | 6.0e-08 | 96% (not: mul, view_as_complex, view_as_real) |
| llama4 | float32 | cuda | 191.7K | rmsnorm×9, swiglu×6 | 1.8e-06 | 9.6e-07 | 94% (not: mul, view_as_complex, view_as_real) |
| mistral | float64 | cpu | 70.1K | rope×4, swiglu×2 | 1.1e-07 | 8.5e-08 | 100% |
| mistral | float32 | cuda | 70.1K | rmsnorm×5, rope×4, swiglu×2 | 1.8e-06 | 1.4e-06 | 100% |
| nanogpt | float64 | cpu | 108.4K | — | 2.9e-15 | 9.6e-16 | 100% |
| nanogpt | float32 | cuda | 108.4K | — | 1.2e-06 | 3.6e-07 | 100% |

**Real checkpoints** (tayer, NVIDIA RTX A6000, torch 2.6.0+cu124, transformers 5.27.1, 2026-12-18)

| model | params | tokens | dtype / device | max rel. grad error | median | |Δloss| | gradsmith step | autograd step | Lean coverage |
|---|---|---|---|---|---|---|---|---|---|
| nanoGPT + GPT-2 124M weights | 124.4M | 4×256 | float32 / cuda | 5.4e-06 | 1.2e-06 | 0.0e+00 | 0.073 s | 0.049 s | 100% |
| Llama 3.2 1B | 1.24B | 2×256 | float32 / cuda | 4.6e-06 | 1.7e-06 | 0.0e+00 | 0.239 s | 0.224 s | 100% |
| Mistral 7B v0.1 (first 4 layers) | 1.13B | 2×256 | float32 / cuda | 4.7e-06 | 2.0e-06 | 9.5e-07 | 0.158 s | 0.152 s | 100% |
| Llama 4 Scout dimensions (1 MoE layer, random weights) | 4.27B | 1×40 | float32 / cpu | 1.0e-06 | 6.0e-07 | 0.0e+00 | 6.234 s | 6.199 s | 94% (not: mul, view_as_complex, view_as_real) |

- nanoGPT + GPT-2 124M weights: openai-community/gpt2, full model
- Llama 3.2 1B: meta-llama/Llama-3.2-1B, full model (16 layers, tied embeddings)
- Mistral 7B v0.1 (first 4 layers): mistralai/Mistral-7B-v0.1 weights, truncated to 4 of 32 layers to fit fp32 + 2 grad copies
- Llama 4 Scout dimensions (1 MoE layer, random weights): weights gated (no access); Scout config: d=5120, 16 experts + shared, vocab 202048, chunked attention (chunk 16 < seq 40); CPU fp32 for memory

How to read these numbers:
- **fp32 runs agree to about 1e-6 relative.** That is the expected disagreement between two different but equally valid fp32 evaluation orders.
- **nanoGPT in fp64 agrees to 3e-15**, i.e. to machine precision.
- **The Hugging Face models in fp64 agree to about 1e-7.** That ceiling is set by the models themselves: HF's RMSNorm and loss upcast to `float32` internally, so even an fp64 model runs those ops in fp32, for both autograd and gradsmith. The same casts also stop the RMSNorm pattern from being recognised in fp64.
- **The models were deleted afterwards.** The weights were downloaded to a scratch disk on the GPU box and removed once the runs finished.
- **No Llama 4 checkpoint was tested.** Llama 4 weights are gated and this account has no access. Llama 4 was verified with the official `transformers` implementation instead: once at small size with every feature enabled (MoE router, shared expert, chunked attention, NoPE layers, QK-norm, temperature tuning, complex RoPE), and once at full Scout layer dimensions with random weights.
- **Mistral 7B was truncated to its first 4 layers.** Its real weights in fp32, plus two full gradient copies, don't fit in 48 GB. The remaining layers are identical in structure.
- **Speed:** step times compare gradsmith's *raw PyTorch* backward with eager autograd. They are about equal, except on GPT-2, where per-op Python overhead dominates at this size. The fused Triton kernels below are where the speed comes from; they are not yet wired into the generated code.

### 2. Lean 4 + Mathlib proofs

`cd lean && lake build && ./scripts/check_no_sorry.sh` → **51 theorems, no `sorry`/`admit`, no new axioms.** `#print axioms` shows only `propext`, `Classical.choice` and `Quot.sound`. Proved:
- **Per-op VJP rules:** linear, matmul, bmm, add, mul, scale, SiLU, SwiGLU, GELU (erf and tanh), embedding, RMSNorm, LayerNorm, RoPE, masked softmax, attention, GQA, cross-entropy and scatter. Plus gather/scatter for all layout ops, and rsqrt/div pointwise on their domains.
- **Whole programs:** reverse-mode soundness for any straight-line program built from these ops (`Gradsmith.program_isVJP`, `Gradsmith.program_hasGradientAt`).

### 3. Test suite (CPU, `uv run pytest`)

**135 passed.** The tests cover:
- **Each rule in isolation:** float64 vs autograd (tolerance 1e-10) *and* vs central finite differences of the generated forward (no autograd involved).
- **Property-based (Hypothesis):** whole tiny-Llama configs varying layers, GQA ratios, tied embeddings, seq len 1 and ignored targets. Plus fused vs unfused and float32 vs float64.
- **Each zoo architecture:** official code, fp64 and fp32.
- **A golden snapshot** of the generated code.
- **A Lean link test:** every theorem name the Python rules cite is resolved by Lean itself.
- **Mutation testing: 134 / 134 mutants killed.** Every VJP rule is broken in many small ways: negate or scale a cotangent, flip a sign, shift the causal mask, change an exponent, drop a transpose. Each broken version must be caught by the checks. A control test checks that an unchanged rule is *not* flagged.

### 4. Fused Triton kernels (RTX A6000)

`scripts/remote_run.sh python -m pytest tests/gpu` → **9 passed.** Each kernel's error against a float64 reference must be at most 2× eager PyTorch's own error at the same dtype (fp32 and bf16). Hypothesis sweeps vary the shapes (non-powers of 2, seq len 1, GQA 1/2/4, head dim 64/128).

bf16, forward + backward (`python bench/kernels.py`):

| kernel | shape | eager | torch.compile | gradsmith | vs eager | vs compile |
|---|---|---|---|---|---|---|
| rmsnorm | 8192×4096 | 6.37 ms | 0.73 ms | 0.53 ms | 12.1× | 1.39× |
| add + rmsnorm | 8192×4096 | 7.15 ms | 1.20 ms | 0.81 ms | 8.9× | 1.48× |
| swiglu | 8192×11008 | 3.70 ms | 2.11 ms | 2.11 ms | 1.75× | 1.00× |
| rope | q 4×32×2048×128 + k | 3.27 ms | 0.52 ms | 0.53 ms | 6.2× | 0.97× |
| attention (causal GQA) | B4 H32/8 S2048 D128 | 6.67 ms | 6.58 ms | 6.80 ms | 0.98× | 0.97× |
| linear + cross-entropy | 8192×4096, V=32000 | 56.6 ms | 53.1 ms | 58.9 ms | 0.96× | 0.90× |

Attention uses about 3× less peak memory than eager/SDPA (162 vs 546 MB) and is on par in speed with SDPA's FlashAttention-2.

## Reproduce

```bash
uv sync --all-groups                                   # torch, pytest, hypothesis, transformers
git clone https://github.com/karpathy/nanoGPT third_party/nanoGPT
uv run pytest                                          # CPU suite (~1 min)
cd lean && lake exe cache get && lake build && ./scripts/check_no_sorry.sh
scripts/remote_setup.sh                                # GPU box: venv with torch+triton
scripts/remote_run.sh python -m pytest tests/gpu -q
scripts/remote_run.sh env HF_HUB_CACHE=/path/with/space python scripts/verify_models.py --suite small
scripts/remote_run.sh env HF_HUB_CACHE=/path/with/space python scripts/verify_models.py --suite pretrained
```

## Limitations

- The generated code calls PyTorch ops. The Triton kernels exist and are tested, but `compile()` does not emit them yet.
- No per-model Lean proof is generated yet. The model is covered by `program_isVJP` together with the per-op theorems; a generated `Model.lean` that instantiates it for the exact graph is still to do.
- Static shapes only. No dropout during training (p must be 0, or the model in eval mode). Cross-entropy supports `reduction="mean"` only.

