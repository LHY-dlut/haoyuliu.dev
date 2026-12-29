---
title: "Understanding LoRA and QLoRA from low-rank updates"
description: A scannable, formula-backed guide to LoRA and QLoRA—low-rank geometry, the two-step gradient relay, Transformer injection targets, real VRAM math, NF4 quantization, and a six-step debugging checklist.
date: 2026-12-28
lang: en
translationKey: lora
series: Large language models
---

## Why rewrite seven billion weights when a thin revision slip suffices

In [What full fine-tuning actually rewires](/en/notes/full-fine-tuning/), we saw how mixed-precision full fine-tuning of a 7B model statically swallows **112 GB** of VRAM—plus a brand-new multi-GB checkpoint per task.

Pause for one second: **does a model that has already read half the internet really need every single synapse rewritten just to output clean JSON or follow a shopping budget?**

**LoRA** (Low-Rank Adaptation, Hu et al. 2021) works like a revision slip tucked inside a printed textbook:

- **Full fine-tuning** → take a red pen to the entire book
- **LoRA** → **keep the book untouched (freeze $W_0$)** and write only the task edits on a thin slip you can swap per task

---

## Core architecture: a narrow low-rank bypass

For a linear layer $y = W_0 x$ of size $4096 \times 4096$, a full update $\Delta W$ contains **16.78 million** free numbers in one layer alone.

LoRA freezes $W_0$, factors the update into two skinny matrices, scales it by $\alpha / r$, and adds it back:

$$
y = W_0 x + \frac{\alpha}{r} B A x
$$

- $W_0 \in \mathbb{R}^{d_{\mathrm{out}} \times d_{\mathrm{in}}}$: frozen pretrained matrix (zero gradients, zero updates)
- $A \in \mathbb{R}^{r \times d_{\mathrm{in}}}$: down-projection bottleneck ($r \ll \min(d_{\mathrm{in}}, d_{\mathrm{out}})$)
- $B \in \mathbb{R}^{d_{\mathrm{out}} \times r}$: up-projection back to output space
- $\alpha / r$: fixed scaling knob controlling bypass strength

![LoRA parallel low-rank bypass during training and zero-overhead linear weight merge at inference.](/images/notes/lora/en/lora-architecture.svg)

*Figure 1: Training freezes $W_0$ and updates only $A$ and $B$; once Dropout turns off at inference, the linear bypass merges directly into $W_0$.*

> **One-line mental model**: the frozen trunk computes $W_0 x$, while the narrow bypass runs Dropout → $A$ → $B$ → $\alpha / r$ and gently steers the output.

---

## What "low rank" means—and why 1/128 of the weights can steer a giant model

### Rank = number of truly independent knobs

Consider a $3 \times 3$ matrix:

$$
\begin{bmatrix}
1 & 2 & 3 \\
2 & 4 & 6 \\
3 & 6 & 9
\end{bmatrix}
$$

Nine numbers, yet rows 2 and 3 are simple multiples of row 1—only **1 independent direction** exists, so its rank is $1$.

Writing $B$ as $r$ column vectors $\mathbf{b}_i$ and $A$ as $r$ row vectors $\mathbf{a}_i^\top$, LoRA builds $\Delta W$ by summing $r$ rank-1 outer products:

$$
\Delta W = B A = \sum_{i=1}^{r} \mathbf{b}_i \mathbf{a}_i^\top
$$

![Low-rank matrix geometry, rank-1 outer-product superposition, and shared-base multi-adapter serving topology.](/images/notes/lora/en/low-rank-subspace.svg)

*Figure 2: Two skinny strips $B$ and $A$ compose $r$ independent steering directions (left), while multiple tasks share one frozen backbone (right).*

Because the base model already knows language, task adaptation mostly shifts a compact subspace of format and decision preferences ($\operatorname{rank}(BA) \le r$).

> **Two myths to avoid**: (1)LoRA **never assumes $W_0$ itself is low-rank**—only the *delta* $\Delta W$; (2)LoRA does **not** run full fine-tuning and compress via SVD afterward—it constrains the update to $BA$ directly during gradient descent.

### Quick parameter math (plus the GQA catch)

One adapted $d_{\mathrm{in}} \to d_{\mathrm{out}}$ linear layer adds:

$$
N_{\mathrm{LoRA}} = r(d_{\mathrm{in}} + d_{\mathrm{out}})
$$

On a $4096 \times 4096$ matrix (16.78M weights), size scales linearly with $r$:

- $r = 4$ → 32,768 (**$0.195\%$**) · $r = 8$ → 65,536 (**$0.391\%$**)
- $r = 16$ → 131,072 (**$0.781\%$**, exactly **$1/128$**) · $r = 64$ → 524,288 (**$3.125\%$**)

Across 32 layers of a 7B model adapting $Q$ and $V$ at $r = 16$: standard attention yields **8.39M** params (~$0.12\%$ of 7B), whereas modern **GQA** (e.g., $V$ at $1024 \times 4096$) drops to **6.82M**. Always inspect actual projection shapes before estimating adapter size.

---

## Why random A + zero B works: a two-step gradient relay

Standard linear LoRA initializes **$A$ randomly** (Gaussian in the paper; Kaiming Uniform in PEFT) and **$B = 0$**.

Zeroing $B$ guarantees $BA = 0$ at step 0, so training begins identically to the pretrained base $y = W_0 x$. Why not zero *both* $A$ and $B$? Check the chain-rule gradients:

$$
\frac{\partial \mathcal{L}}{\partial B} = \frac{\alpha}{r}\,\frac{\partial \mathcal{L}}{\partial y}(Ax)^\top, \qquad \frac{\partial \mathcal{L}}{\partial A} = \frac{\alpha}{r}\,B^\top \frac{\partial \mathcal{L}}{\partial y}\,x^\top
$$

- **Both zero ($A=0, B=0$)**: both gradients vanish identically—training freezes permanently
- **Random $A$, zero $B$**: Step 1 has $Ax \neq 0$, waking **$B$** first; once the optimizer moves $B \neq 0$, Step 2's $B^\top \neq 0$ wakes **$A$** right behind it!

![Two-step gradient relay for LoRA initialization: zero-noise start at step 0, B breaks zero at step 1, and both A and B update from step 2 onward.](/images/notes/lora/en/init-gradient-relay.svg)

*Figure 3: Random $A$ and zero $B$ launch via a clean two-step relay; initializing both to zero deadlocks both gradients at the origin.*

> **Why not zero $A$ and random $B$?** It also starts at zero without deadlocking, but Hayou et al. (NeurIPS 2024) showed the dynamics are asymmetric—random $A$, zero $B$ generally tolerates higher stable learning rates and performs better on average.

---

## Which Transformer levers to adapt

Each LLaMA / Qwen decoder block exposes seven 2D linear projections:

![Seven linear projection injection sites inside a LLaMA / Qwen Transformer decoder layer.](/images/notes/lora/en/transformer-injection.svg)

*Figure 4: Minimal baselines start with `q_proj` and `v_proj`; when memory allows, adapting all seven linear projections delivers higher reliability.*

- **Attention**: `q_proj` (what to query), `k_proj` (indexing keys), `v_proj` (content to fetch), `o_proj` (multi-head merge)
- **SwiGLU MLP**: `gate_proj` (SiLU gate), `up_proj` (width expansion), `down_proj` (projection back)

Practical tiers: `q_proj + v_proj` for minimal experiments, `q/k/v/o` for full attention, or **`target_modules="all-linear"`** across all seven layers when VRAM permits (consistently strongest in QLoRA and Raschka's benchmarks).

> **Two real gotchas**: (1)Layers **never share** $A$ or $B$ (32 layers × Q/V = 64 independent pairs); 1D `RMSNorm` scales have no matrix rank and are simply unfrozen if needed. (2)In my multimodal Qwen3.5-2B shopping RL pipeline, short-name `"proj"` matching accidentally targeted the vision encoder's `Conv3d` layer—always export exact full module paths.

---

## Five hyperparameter knobs without the guesswork

Reliable starting baseline: `r = 16`, `lora_alpha = 32`, `lora_dropout = 0.05`, `bias = "none"`, learning rate $1\times 10^{-4}$.

- **Rank $r$ (capacity ceiling)**: too small (4) underfits complex tasks; huge ranks (64–128+) overfit small sets and grow linearly in memory. Compare 8 / 16 / 32 on a fixed dev set.
- **Scaling $\alpha$ (bypass volume)**: forward multiplier $s = \alpha / r$. If base outputs 10 and bypass outputs 2, $s = 0.5, 1, 2, 4$ yield 11, 12, 14, 18.
- **$\alpha$ vs. learning rate**: learning rate governs optimizer step size during training and **vanishes at inference**; $\alpha / r$ sits inside the forward pass and **persists through inference and merging**.
- **`lora_dropout`**: applies solely to bypass input $y = W_0 x + \frac{\alpha}{r}BA\cdot\operatorname{Dropout}(x)$, off at inference; try 0.05–0.1 on small datasets.
- **`bias` & LR**: `bias="none"` keeps unloading lossless; LoRA typically uses ~5–10× larger learning rates than full FT ($5\times 10^{-5}$ to $2\times 10^{-4}$ for SFT).

---

## VRAM math and the frozen-layer gradient relay

Does cutting $99\%$ of trainable parameters cut $99\%$ of VRAM? **Not even close.**

Static VRAM on a **7B mixed-precision AdamW** run (16 bytes per trainable weight):

- **7B Full FT** → 14 (weights) + 14 (grads) + 28 (FP32 master) + 56 (Adam moments) = **112 GB**
- **7B LoRA (10M trainable)** → 14 GB frozen base + 160 MB adapter states ≈ **14.16 GB**
- **7B QLoRA (4-bit base)** → static footprint drops into the **~4 GB** tier

![Static VRAM comparison across full fine-tuning, LoRA, and QLoRA at 7B scale alongside gradient flow through frozen layers.](/images/notes/lora/en/memory-and-backprop.svg)

*Figure 5: LoRA removes base gradients and optimizer states (left), yet activations remain and backward gradients still traverse every frozen layer (right).*

### Two surprises explained by Figure 5

**(1)Long-sequence activations dominate real runs**

Static math excludes intermediate activations. My Qwen3.5-2B shopping SFT had ~4.2 GB static LoRA state yet peaked at **89 GiB** on a 96 GB GPU over 8K–12K trajectories. When OOM hits, reduce batch size with gradient accumulation, enable **Gradient Checkpointing** and **FlashAttention**, or shorten sequence length—shrinking $r$ rarely fixes activation OOM.

**(2)Frozen layers skip $\nabla_{W_0}$, never $\nabla_x$**

If Layer 1 holds LoRA, error signals still propagate backward through frozen Layers 3 and 2. Skipping $\nabla_{W_0}$ saves optimizer memory, but computing $\nabla_x$ through the frozen trunk means step time never speeds up 100×.

---

## QLoRA: squeezing the frozen backbone into 4 bits

**QLoRA** combines a **4-bit frozen backbone** with **high-precision LoRA updates**, fitting 65B fine-tuning onto one 48 GB GPU via three ideas:

![NF4 normal-quantile levels versus uniform 4-bit quantization alongside double quantization and BF16 compute flow.](/images/notes/lora/en/qlora-nf4.svg)

*Figure 6: NF4 aligns its 16 codes to standard-normal quantiles (left), paired with double quantization and on-the-fly BF16 dequantization (right).*

- **NF4 (4-bit NormalFloat)**: pretrained weights roughly follow $\mathcal{N}(0, \sigma^2)$; spacing 16 codes by normal quantiles packs resolution densely around zero and lowers quantization error.
- **Double Quantization**: quantizing the per-64-weight FP32 scaling constants themselves shaves another ~0.37 bits/parameter.
- **Paged Optimizers**: transparently pages optimizer spikes to CPU memory via unified memory to prevent long-sample OOM crashes.

> **Key distinction**: QLoRA does **not** train in 4-bit—weights sit in NF4 storage and dequantize to BF16 on the fly for matmuls, while LoRA and AdamW stay high-precision. Use standard LoRA when VRAM allows; reach for QLoRA when memory-constrained.

---

## From twenty lines of PyTorch to PEFT deployment

### Minimal `LoRALinear` (using associativity $B(Ax)$ to skip dense matmuls)

```python
import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    def __init__(
        self,
        base: nn.Linear,
        r: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.A = nn.Linear(base.in_features, r, bias=False)
        self.B = nn.Linear(r, base.out_features, bias=False)
        nn.init.zeros_(self.B.weight)       # Zero-noise start
        self.scale = alpha / r

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.scale * self.B(self.A(self.dropout(x)))
```

### QLoRA with Hugging Face `peft`

```python
import torch
from transformers import AutoModelForCausalLM, BitsAndBytesConfig
from peft import (
    LoraConfig,
    TaskType,
    get_peft_model,
    prepare_model_for_kbit_training,
)

quant_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
)

base_model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen2.5-7B-Instruct",
    quantization_config=quant_config,
)
base_model = prepare_model_for_kbit_training(base_model)

lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules="all-linear",
    bias="none",
)

model = get_peft_model(base_model, lora_config)
model.print_trainable_parameters()
model.save_pretrained("./lora_adapter")
```

Two serving paths once trained:

- **Mounted adapters**: one shared base, hot-swappable per task, tiny storage, slight bypass latency
- **Merged weights**: `model.merge_and_unload()` folds $W_{\mathrm{merged}} = W_0 + \frac{\alpha}{r}BA$ once for **zero inference latency** (float discrepancy ~$10^{-7}$)

> **Two merge hazards**: (1)Never add float deltas straight into 4-bit QLoRA weights—merge into the full-precision base first, then re-quantize; (2)tiny low-LR RL updates (e.g., $10^{-6}$ for 20 steps) can suffer BF16 rounding if merged naively.

---

## Where LoRA fits—and its three major upgrades

- **SFT / DPO / GRPO vs. LoRA**: orthogonal axes—combine freely
- **RAG vs. LoRA**: dynamic facts & citations go to RAG; format, tone, and tool discipline go to LoRA
- **Other PEFT methods**: serial Adapters add permanent nonlinearity; Prefix/Prompt Tuning eats context length; LoRA keeps context intact and merges cleanly
- **Upgrades**: **rsLoRA** ($\alpha/\sqrt{r}$ fixes high-rank scaling), **DoRA** (separates magnitude and low-rank direction), **AdaLoRA** (allocates rank budget dynamically per layer)

---

## Field handbook: six-step debug & ten-line cheat sheet

### Output didn't budge after training? Trace these six links

1. Call `print_trainable_parameters()` to confirm module names matched
2. Check grad norms right after `loss.backward()` (step 1: $\nabla_A = 0$ is normal, $\nabla_B$ must be non-zero)
3. Confirm LoRA parameters were registered in the optimizer
4. Inspect `labels` for accidental all-`-100` masking or truncated target answers
5. Verify the serving/eval script actually mounted `lora_adapter/`
6. Run a 20–30 sample overfit smoke test—if it cannot memorize a tiny batch, fix data/templates/gradients first

> **Falling train loss does not prove progress**: always benchmark Base, Prompt, LoRA, RAG, and RAG + LoRA on a held-out split with task metrics, and remember that freezing $W_0$ does *not* prevent catastrophic forgetting (mix general replay data and watch both general and domain metrics).

### Ten-line mental check

- LoRA constrains the update $\Delta W$, never claiming $W_0$ is low-rank
- Higher rank $r$ raises capacity yet overfits small sets quickly
- Zeroing both $A$ and $B$ deadlocks; random $A$ + zero $B$ launches cleanly in two steps
- $\alpha / r$ stays in the forward pass forever; learning rate exits after training
- Prefer `all-linear` when VRAM permits; layers never share $A$ or $B$
- $99\%$ fewer parameters does not mean $99\%$ less VRAM—long activations dominate
- Frozen layers skip $\nabla_{W_0}$ yet still pass $\nabla_x$ backward
- Merging removes bypass latency; QLoRA merges into precision base first
- Frozen backbones can still forget—mix general replay data
- LoRA composes freely with SFT, DPO, GRPO, and RAG

Continue to the full agent RL case study: [From 0% to 90% blind accuracy: shopping-agent RL](/en/notes/shopping-rl/).

## References

- Companion notes: [What full fine-tuning actually rewires](/en/notes/full-fine-tuning/), [Shopping-agent RL end-to-end](/en/notes/shopping-rl/)
- Edward J. Hu et al., [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685) (ICLR 2022)
- Tim Dettmers et al., [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314) (NeurIPS 2023)
- Soufiane Hayou et al., [The Impact of Initialization on LoRA Finetuning Dynamics](https://arxiv.org/abs/2406.08447) (NeurIPS 2024)
- [rsLoRA](https://arxiv.org/abs/2312.03732) · [DoRA](https://arxiv.org/abs/2402.09353) · [AdaLoRA](https://arxiv.org/abs/2303.10512) · [Hugging Face PEFT](https://huggingface.co/docs/peft/en/package_reference/lora) · Sebastian Raschka, [Practical Tips for Finetuning LLMs Using LoRA](https://magazine.sebastianraschka.com/p/practical-tips-for-finetuning-llms)
