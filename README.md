# gradsmith

**Give it a PyTorch model. Get back its backward pass as plain PyTorch code: no autograd, every gradient rule proven in Lean 4.**

- **Plain backprop.** One `.py` file with `forward()` and `backward()` that needs nothing but `torch`. Read it, diff it, edit it.
- **Proof-backed.** Every gradient rule has a Lean 4 + Mathlib theorem showing it is the true derivative.
- **Fused kernels, opt in.** Triton kernels for RMSNorm, RoPE, SwiGLU, attention and linear + cross-entropy, kept as a separate layer.

## Why

Agents now write our backward passes. Dropping autograd for a hand-written `forward_backward` used to be too much work. Now a coding agent writes it in minutes, with every stash and recompute trick included. "The agent wrote the backward math and I don't fully follow it" is becoming normal.

The hard part is no longer writing the backward pass; it's trusting it. A wrong gradient doesn't crash. It just trains a slightly worse model. gradsmith checks the math: every gradient rule is proven in Lean, and the generated backward comes with checks against autograd, finite differences and deliberately broken rules.

## Install

Python 3.12 and PyTorch 2.6 or newer.

```bash
git clone https://github.com/ahmadmustafaanis/gradsmith && cd gradsmith
pip install -e .              # plain backprop: needs only torch
pip install -e ".[triton]"    # optional: fused kernels (Linux + NVIDIA GPU)
```

## Quick start

```python
import gradsmith

cm = gradsmith.compile(model, (tokens, targets))   # model(tokens, targets) returns a scalar loss
cm.emit("raw_model.py")                            # the generated code, yours to keep

loss, grads = cm.value_and_grad(tokens, targets)   # use instead of loss.backward()
for name, p in model.named_parameters():
    p.grad = grads[name]
optimizer.step()
```

This is what the generated backward looks like (from a Llama block):

```python
# mul_10 = rmsnorm  (raised: rmsnorm)
mul_10__br = torch.rsqrt(add_5.pow(2).mean(-1, keepdim=True) + 1e-05)
mul_10__bgw = d_mul_10 * p_norm_weight
d_add_5 = mul_10__br * mul_10__bgw - (mul_10__br ** 3 / 64.0) * add_5 * (mul_10__bgw * add_5).sum(-1, keepdim=True)
d_p_norm_weight = sum_to(d_mul_10 * add_5 * mul_10__br, (64,))
# mul_8 = swiglu  (raised: swiglu)
mul_8__bs = torch.sigmoid(linear_4)
d_linear_4 = d_mul_8 * linear_5 * mul_8__bs * (1.0 + linear_4 * (1.0 - mul_8__bs))
d_linear_5 = d_mul_8 * linear_4 * mul_8__bs
```

The header of each file lists the Lean theorem behind every op it uses. Call `cm.proof_status()` to get the same list in Python.

## Check your own backward

Wrote a backward pass by hand, or had an agent write it? Check it against gradsmith:

```python
def forward_backward(params, tokens, targets):   # params: {name: tensor}, no autograd inside
    ...
    return loss, grads                           # grads: {name: tensor}

print(gradsmith.check(forward_backward, model, (tokens, targets)))
```

It compares every gradient with gradsmith's reference in float64, over several random parameter
draws, and runs finite differences on your own code. If something is wrong, it names the line:

```
gradsmith.check: WRONG  (4/11 gradients match, 3 random trials, float64)
  wrong gradients:
    blocks.1.w1.weight [64, 32]: wrong, rel. error 4.5e-01, finite differences 1.8e+00 at [10, 20]: yours 0.0349377, true -0.0312472
    ...
  the bug is in one of these lines (values feeding only wrong gradients):
    mlp_lm.py:117  da = dh * b * s * (1 + (1 - s))
    mlp_lm.py:120  grads[f"blocks.{i}.w1.weight"] = da.reshape(B * T, -1).T @ n.reshape(B * T, -1)
```

[`gradsmith/examples/mlp_lm.py`](gradsmith/examples/mlp_lm.py) has a hand-written example.

**`lean=True` proves it instead of testing it.** gradsmith cuts your backward into one segment
per op (RMSNorm, linear, SwiGLU, residual add, embedding, cross-entropy). For each segment, Lean
proves that your forward and backward code equal a rule that is already proven correct. Your
factoring doesn't matter, and stashed or recomputed values are fine.

```python
gradsmith.check(forward_backward, model, (tokens, targets), lean=True)
```
```
gradsmith.check: CORRECT and PROVEN  (11/11 gradients match, 3 random trials, float64)
  lean: PROVEN — 16 segments, the backward pass is the true gradient over ℝ
```

This catches bugs that numbers can't. A branch like `torch.where(a > 50, 0, ...)` never fires on
test data, so every number matches, but the proof fails and names the segment and your lines:

```
gradsmith.check: NOT PROVEN (numerically correct on the sampled inputs, but Lean rejects it)
    segment 4 (swiglu mul_2): backward not proven; your code for it:
      mlp_lm.py:118  db = torch.where(a > 50, torch.zeros_like(a), dh * a * s)
```

What is proven: each segment's math, and that reverse mode over those segments gives the true
gradient. What is checked numerically rather than proven: how your code wires the segments
together, and floating point. The Lean mode needs this repo's `lean/` project built, and handles
the ops listed above. Anything else is reported as "proof not attempted", never as proven.

## Fused kernels (opt in)

```python
cm = gradsmith.compile(model, (tokens, targets), kernels="triton")
```

This is the same program, except that matched ops call fused kernels:

| op | kernel |
|---|---|
| RMSNorm, RoPE, SwiGLU | Triton, forward + backward |
| causal attention (GQA) | Triton flash attention; a mask that isn't causal falls back to plain code |
| final linear + cross-entropy | Triton, chunked, never materialises the full logits |
| LayerNorm, GELU | PyTorch's own fused ATen kernels |

`gradsmith.generate(model, inputs, kernels="triton")` returns the source without running it, so you can generate on any machine.

## Examples

| file | what it shows | needs |
|---|---|---|
| [`examples/00_train_your_model.py`](examples/00_train_your_model.py) | define your own model, get its backward as a file, train with that file alone (no autograd) | CPU |
| [`examples/01_plain_backprop.py`](examples/01_plain_backprop.py) | generate, save, train 5 steps, compare with autograd | CPU |
| [`examples/02_huggingface.py`](examples/02_huggingface.py) | a Hugging Face Llama, and the Lean theorem behind each op | CPU, `transformers` |
| [`examples/03_fused_kernels.py`](examples/03_fused_kernels.py) | plain vs fused vs eager step time | NVIDIA GPU |

**Tested architectures:** Llama 3 (incl. RoPE scaling), Mistral (sliding window), Llama 4 text (MoE, chunked attention, QK-norm) and GPT-2 / nanoGPT (LayerNorm, GELU, tied weights). Models are traced through `torch.export`. If an op has no rule and a gradient must flow through it, compile fails with an error; it never silently drops a gradient.

## Is it correct?

| | how |
|---|---|
| **Proven** (Lean 4 + Mathlib, 65 theorems, no `sorry`) | Every rule's backward is the adjoint of the true derivative over ℝ. Reverse mode over any graph built from proven ops gives the true gradient. |
| **Tested** | Floating point and kernels: 168 CPU tests and 21 GPU tests. They check against autograd, finite differences and float64 references, and 133/133 deliberately broken rules are caught. |
| **Real models** | GPT-2, Llama 3.2 1B and Mistral 7B weights match autograd to about 5e-6 in fp32. |
| **Not covered** | Llama 4's complex-number RoPE has no proof. Cross-entropy proofs assume no ignored targets. The kernels themselves are tested, not proven. |

## Speed

One training step (forward + backward) on an RTX A6000, in milliseconds (lower is better):

| model | dtype | eager | torch.compile | gradsmith plain | gradsmith + kernels |
|---|---|---|---|---|---|
| GPT-2 124M, 8×1024 | bf16 | 101 | **85** | 365 | 115 |
| Llama 3.2 1B, 4×1024 | bf16 | 417 | 365 | 666 | **353** |
| Mistral 7B (4 layers), 2×2048 | bf16 | 277 | 360 | 421 | **247** |
| Llama 4 Scout (1 MoE layer), 1×2048 | bf16 | **438** | failed | 515 | 525 |

How to read this:
- **Plain code** is slower than eager: it calls the same PyTorch ops without autograd's fused native kernels. Its value is code you can read and check.
- **With kernels**, it is 1.12–1.18× faster than eager on Llama and Mistral, about equal to `torch.compile` on Llama, and slower on GPT-2 and Llama 4's MoE. There's no MoE kernel yet.
- **Precision:** fp32 numbers, memory use and per-model gradient checks are in [results/](results/).
- **One known gap:** on Llama 3.2 1B in bf16, the RMSNorm weight gradients have up to 2.8× eager's bf16 error. Every other gradient stays within 2×.

## Limitations

- **Shapes:** static only; the code is generated for the example inputs' shapes.
- **Training features:** no dropout during training; cross-entropy with `reduction="mean"` only.
- **Lean proofs:** a proof is per op plus a generic graph theorem. No `Model.lean` is generated for each specific model yet.

## Development

```bash
uv sync --all-groups && uv run pytest                      # CPU suite, ~1 min
cd lean && lake exe cache get && lake build && ./scripts/check_no_sorry.sh
scripts/remote_run.sh python -m pytest tests/gpu -q        # GPU box over ssh
scripts/remote_run.sh python scripts/bench_step.py --model llama3_1b --dtype bfloat16
python scripts/render_results.py                           # full result tables
```

[lean/README.md](lean/README.md) explains the proof layer.
