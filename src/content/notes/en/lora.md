---
title: Understanding LoRA and QLoRA through low-rank updates
description: A deep yet lively guide to LoRA and QLoRA—walking through low-rank geometry, the two-step gradient relay, GPU memory reality, NF4 quantization, code, and practical debugging.
date: 2026-12-28
lang: en
translationKey: lora
series: Large language models
---

## Why you rarely need to reshuffle seven billion weights

In the companion note [What full fine-tuning actually rewires](/en/notes/full-fine-tuning/), we did the uncomfortable math: unlocking every weight of a 7B model under mixed-precision AdamW consumes ~112 GB of static GPU memory before counting long-context activations, and every separate business domain forces you to store and host another full multi-gigabyte copy.

Pause and ask an intuitive question: **when a pretrained LLM already reads fluently, writes code, and reasons across domains, does adapting it to emit strict JSON or call shopping tools inside `ShopSimulator` really require rewriting all seven billion synapses?**

Proposed by Microsoft researchers in 2021, **LoRA** (Low-Rank Adaptation) answers with an everyday analogy: treat the pretrained model as a finished textbook. Full fine-tuning marks up every page in red ink; LoRA **keeps the textbook spotless (freezing $W_0$)** and slips a thin sheet of task-specific notes beside it. At inference time you consult both, and different domains simply swap their own lightweight sheets while sharing one base model.

## Core architecture: bolting a narrow bypass onto a dense matrix

Zoom in on one linear layer (omitting bias). Pretrained inference computes $y = W_0 x$. Full fine-tuning moves the weight to $W = W_0 + \Delta W$, where $\Delta W$ alone holds **16.78 million** numbers for a $4096 \times 4096$ matrix.

LoRA replaces that dense update with **two narrow matrices**, $\Delta W = BA$—a down-projection $A \in \mathbb{R}^{r \times d_{\mathrm{in}}}$ squeezing into a bottleneck $r \ll \min(d_{\mathrm{in}}, d_{\mathrm{out}})$ and an up-projection $B \in \mathbb{R}^{d_{\mathrm{out}} \times r}$ mapping back out—scaled by $\alpha / r$:

$$
y = W_0 x + \frac{\alpha}{r} B A x
$$

![Parallel low-rank LoRA bypass during training and linear weight merging at inference.](/images/notes/lora/en/lora-architecture.svg)

*Figure 1: During training, $W_0$ stays frozen while only the low-rank bypass ($A$ and $B$) updates. At inference, once dropout turns off, the linear bypass merges cleanly into $W_0$.*

In one sentence: **the frozen base computes $W_0 x$ as usual, while the parallel LoRA bypass acts as a lightweight steering rudder—applying optional dropout, projecting through $A$ and $B$, scaling by $\alpha / r$, and adding the correction to get $y$.**

## What "low rank" actually means, and how 1/128 of the weights can steer a model

### Rank as independent tuning knobs

Forget dry textbook proofs: **rank simply counts how many independent directions of information live inside a matrix.** In

$$
\begin{bmatrix}
1 & 2 & 3 \\
2 & 4 & 6 \\
3 & 6 & 9
\end{bmatrix}
$$

rows 2 and 3 are merely multiples of row 1—only one independent direction exists, so its rank is $1$.

In LoRA, writing $B \in \mathbb{R}^{4096 \times 16}$ as 16 columns $\mathbf{b}_1, \dots, \mathbf{b}_{16}$ and $A \in \mathbb{R}^{16 \times 4096}$ as 16 rows $\mathbf{a}_1^\top, \dots, \mathbf{a}_{16}^\top$ reveals the product as a sum of $r$ independent rank-1 outer products:

$$
\Delta W = B A = \sum_{i=1}^{r} \mathbf{b}_i \mathbf{a}_i^\top
$$

![Matrix shape factorization showing a dense update built from r rank-1 directions, alongside one frozen base serving multiple task LoRA adapters.](/images/notes/lora/en/low-rank-subspace.svg)

*Figure 2: Sculpting a dense update from $r$ rank-1 outer products (left), while multiple specialized tasks share one frozen base model (right).*

Even though $BA$ lands back at $4096 \times 4096$, squeezing through $r = 16$ forces $\operatorname{rank}(BA) \le 16$. Think of $A$ as a probe extracting a compact bundle of task cues and $B$ as the brush recombining them into an output nudge. Because general semantics already live inside $W_0$, downstream shifts like formatting or tool habits empirically cluster in a low-dimensional subspace.

> Watch out for the classic trap: **LoRA never claims the pretrained weight $W_0$ itself is low-rank**—$W_0$ can be full rank. The empirical hypothesis is strictly about the **update $\Delta W$**, and it is empirical rather than a guarantee that tiny $r$ fits every task.

This also separates **LoRA from SVD**: SVD takes an *already-computed* dense matrix and truncates small singular values; standard LoRA never pays for full fine-tuning to obtain $\Delta W$ first, instead learning $A$ and $B$ directly via gradient descent.

### Counting parameters (and checking for GQA)

For a $d_{\mathrm{in}} \to d_{\mathrm{out}}$ linear layer, LoRA needs only $N_{\mathrm{LoRA}} = r(d_{\mathrm{in}} + d_{\mathrm{out}})$ trainable weights. On a $4096 \times 4096$ matrix ($16{,}777{,}216$ params), $r = 16$ takes $16 \times 8192 = 131{,}072$ parameters—exactly **$1/128$** ($0.78125\%$). Doubling $r$ doubles the count linearly: $r = 4, 8, 16, 32, 64, 128$ map to $0.195\%, 0.391\%, 0.781\%, 1.563\%, 3.125\%,$ and $6.25\%$.

Across a 32-layer 7B model on $Q$ and $V$ ($4096 \times 4096$ each) with $r = 16$, that totals $32 \times 2 \times 16 \times 8192 = 8{,}388{,}608$ (~8.39M, $\approx 0.12\%$). Under modern **GQA** (grouped-query attention), however, $V$ often has smaller output dimension—say $1024 \times 4096$ while $Q$ stays $4096 \times 4096$—dropping the total to $32 \times 16 \times [(4096+4096)+(4096+1024)] = 6{,}815{,}744$. Always inspect actual projection shapes before estimating adapter size.

## Why random A and zero B never stall: a two-step gradient relay

Standard linear LoRA initializes **$A$ randomly** (Gaussian in the paper; Kaiming uniform by default in PEFT) and **$B$ to all zeros**. Zeroing $B$ guarantees $BA = 0$ at step 0, preserving $y = W_0 x$ with zero untrained noise.

Why not zero **both** $A$ and $B$? For $y = ab$, $\partial y/\partial a = b$ and $\partial y/\partial b = a$—zeroing both kills both derivatives. The matrix chain rule tells the exact same story:

$$
\frac{\partial \mathcal{L}}{\partial B} = \frac{\alpha}{r}\,\frac{\partial \mathcal{L}}{\partial y}(Ax)^\top, \qquad \frac{\partial \mathcal{L}}{\partial A} = \frac{\alpha}{r}\,B^\top \frac{\partial \mathcal{L}}{\partial y}\,x^\top
$$

Think of it as a two-step relay race:

![Three-frame storyboard showing how random A and zero B execute a two-step gradient relay: step 0 clean start, backward 1 moves B off zero, backward 2 wakes A up for joint training.](/images/notes/lora/en/init-gradient-relay.svg)

*Figure 3: Standard initialization starts noise-free, lets $B$ break off zero on step 1, and wakes $A$ up on step 2; zeroing both deadlocks training at the origin.*

Run a tiny PyTorch test with random inputs and MSE loss and you will see it verbatim: after backward pass 1, `A.weight.grad.norm()` is `0` while `B.weight.grad.norm()` is nonzero; after one optimizer step and backward pass 2, both become nonzero. Initializing both randomly breaks step-0 equivalence, while flipping to zero $A$ and random $B$ also trains ($A$ moves first), though Hayou et al. (NeurIPS 2024) showed that random $A$ with zero $B$ permits larger stable learning rates and stronger average convergence in their settings.

## Which levers inside a Transformer block should you adapt?

A modern LLaMA or Qwen decoder block houses seven primary 2D linear projections across two workshops—**self-attention** and the **SwiGLU MLP**:

![LoRA injection sites across the seven linear projections of a LLaMA/Qwen Transformer decoder block.](/images/notes/lora/en/transformer-injection.svg)

*Figure 4: Minimal baselines often start with `q_proj` and `v_proj`; when memory permits, modern practice frequently adapts all seven linear projections.*

In self-attention, `q_proj` asks what to look for, `k_proj` labels each token for matching, `v_proj` supplies the information carried forward, and `o_proj` blends all heads back together; in SwiGLU MLP, `gate_proj` (via SiLU) gates features, `up_proj` expands into a wider space, and `down_proj` projects back down.

Classic setups adapted `q_proj` and `v_proj` because $\operatorname{Attention}(Q,K,V)=\operatorname{softmax}(QK^\top/\sqrt{d_k})V$ lets $Q$ steer *where* to attend and $V$ steer *what* gets aggregated under a tight budget—not because $K$ is useless. Today, QLoRA and Sebastian Raschka's benchmarks show that expanding from `q/v` to `q/k/v/o` or all seven projections (`target_modules="all-linear"`) often improves complex tasks.

In my `Qwen3.5-2B` shopping RL project, GRPO runs `all-linear` (`r=16, lora_alpha=32`). One real lesson from that repo: because `Qwen3.5-2B` has a multimodal backbone even on text-only shopping, short wildcard names like `proj` risked matching visual `Conv3d` layers until we derived exact module paths from the saved $A/B$ keys. Remember also that layers **never share** $(A, B)$ pairs (32 layers on $Q, V$ = 64 independent pairs = 128 matrices), and 1D normalization vectors (`RMSNorm`/`LayerNorm`) lack 2D structure so they are left frozen or unfrozen directly.

## Tuning the knobs without guesswork

A reliable starting point is `r=16`, `lora_alpha=32`, `lora_dropout=0.05`, `bias="none"`, and learning rate `1e-4`.

- **Rank $r$** sets update capacity: too small ($4$) underfits complex tasks; too large ($64, 128+$) adds VRAM and risks overfitting on small datasets with diminishing returns. Compare $r \in \{8, 16, 32\}$ and target-module sets under fixed data and metrics.
- **Scaling $\alpha$** acts like a volume knob via $s = \alpha / r$: if the base outputs $10$ and the unscaled LoRA branch outputs $2$, then $s = 0.5, 1, 2, 4$ yield $11, 12, 14,$ and $18$. Too large destabilizes training or erodes general skills; too small makes updates faint. Never confuse **$\alpha$ with learning rate**: learning rate sets optimizer step size only during training, whereas $\alpha / r$ lives directly in the forward pass and stays active at inference (or merge).
- **`lora_dropout`** applies strictly to the LoRA branch input ($y = W_0 x + \frac{\alpha}{r}BA\cdot\operatorname{Dropout}(x)$, off at inference), **`bias="none"`** guarantees detaching the adapter restores $W_0$ identically, and LoRA learning rates typically start higher than full SFT ($5\times 10^{-5}\text{–}2\times 10^{-4}$ vs. $1\times 10^{-5}\text{–}5\times 10^{-5}$).

## GPU memory reality and backprop through frozen layers

Training $1\%$ of the weights does **not** take $1\%$ of the VRAM. Six buckets occupy memory: weights (FP32 = 4 B, FP16/BF16 = 2 B, INT8 = 1 B, 4-bit = 0.5 B + metadata), trainable gradients, optimizer states (mixed-precision AdamW uses 12 B per trainable weight for FP32 master + 1st/2nd moments), **intermediate activations**, temporary buffers, and CUDA overhead.

For a **7B model** under mixed-precision AdamW (16 B per trainable param): full fine-tuning takes **$112\ \mathrm{GB}$** statically ($\sim 126\ \mathrm{GB}$ with FP32 grads), LoRA drops static memory to **$14.16\ \mathrm{GB}$** (14 GB frozen BF16 base + 160 MB for 10M LoRA weights), and QLoRA drops it to **$\sim 4\ \mathrm{GB}$ class**.

![Static GPU memory breakdown for a 7B model under full fine-tuning, LoRA, and QLoRA, alongside forward and backward gradient flow through frozen layers.](/images/notes/lora/en/memory-and-backprop.svg)

*Figure 5: LoRA slashes base gradients and optimizer states (left), yet activations remain and backpropagation must still flow through frozen layers (right).*

Two practical realities follow straight from Figure 5. First, **activations can still trigger OOM**: on 8k–12k multi-step shopping trajectories, even 2B LoRA SFT peaked at **89 GiB** on a 96 GB RTX 6000. Diagnose the bottleneck first—for activations, cut micro-batch size with **gradient accumulation**, cap sequence length, enable **gradient checkpointing**, and use **FlashAttention**; for base weights, use **QLoRA**; trim `r`/`target_modules` only when adapter states matter; shard across GPUs with **ZeRO / FSDP**. Second, **frozen layers still backpropagate**: they skip **weight gradients** ($\nabla_{W_0}$) but must compute **input gradients** ($\nabla_x$) so error reaches earlier LoRA layers, which is why step speed never scales up $100\times$.

## QLoRA: packing the frozen base into 4 bits using normal geometry

Even under LoRA, a 7B BF16 base needs 14 GB and a 65B base needs 130 GB. **QLoRA** stores the frozen base in 4-bit precision while training high-precision LoRA adapters—fitting a 65B fine-tune onto a single 48 GB GPU.

![Comparison of NF4 normal quantile levels against uniform 4-bit quantization, alongside double quantization and mixed-precision compute flow.](/images/notes/lora/en/qlora-nf4.svg)

*Figure 6: NF4 aligns its 16 codes with normal quantiles (left), paired with double quantization and on-the-fly BF16 compute (right).*

Three mechanisms drive QLoRA: **NF4** (NormalFloat 4) places its $2^4 = 16$ quantization levels at theoretical $\mathcal{N}(0,\sigma^2)$ quantiles—denser near zero where weights cluster, sparser in the tails—beating uniform 4-bit grids; **Double Quantization** quantizes the per-block FP32 scaling constants themselves ($32/64 = 0.5\text{ bit}$ overhead trimmed by $\sim 0.37\text{ bit}$/param); and **Paged Optimizers** use NVIDIA Unified Memory to offload optimizer states to CPU RAM during sudden long-sequence spikes. Remember: **QLoRA does not train in 4-bit**—base weights live in NF4, dequantize on the fly to BF16 for matmuls, and update high-precision adapters, trading a bit of dequantization overhead for dramatically lower VRAM.

## Code and deployment

### A minimal PyTorch LoRA linear layer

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
        # 1. Freeze pretrained weight W_0
        self.base = base.requires_grad_(False)
        # 2. Branch-only dropout (disabled at inference)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        # 3. Down-proj A (default Kaiming uniform) and up-proj B
        self.A = nn.Linear(base.in_features, r, bias=False)
        self.B = nn.Linear(r, base.out_features, bias=False)
        # 4. Zero-init B so step-0 output matches base_model exactly
        nn.init.zeros_(self.B.weight)
        # 5. Scaling factor alpha / r
        self.scale = alpha / r

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        lora_out = self.B(self.A(self.dropout(x)))
        return base_out + self.scale * lora_out
```

Using `self.B(self.A(x))` leverages associativity $(BA)x = B(Ax)$, avoiding materializing a dense $d_{\mathrm{out}} \times d_{\mathrm{in}}$ matrix on every step.

### PEFT, QLoRA, and weight merging

```python
import torch
from transformers import AutoModelForCausalLM, BitsAndBytesConfig
from peft import (
    LoraConfig,
    PeftModel,
    TaskType,
    get_peft_model,
    prepare_model_for_kbit_training,
)

# 1. Four core QLoRA flags (paged_adamw_32bit goes in TrainingArguments)
quant_config = BitsAndBytesConfig(
    load_in_4bit=True,                      # Load frozen base in 4-bit
    bnb_4bit_quant_type="nf4",              # NormalFloat 4 quantization
    bnb_4bit_use_double_quant=True,         # Quantize per-block scales
    bnb_4bit_compute_dtype=torch.bfloat16,  # Dequantize to BF16 for matmul
)

base_model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen2.5-7B-Instruct",
    quantization_config=quant_config,
)
base_model = prepare_model_for_kbit_training(base_model)

# 2. Configure and inject LoRA
lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    bias="none",
)

model = get_peft_model(base_model, lora_config)
model.print_trainable_parameters()

# 3. Save lightweight adapter (adapter_config.json + adapter_model.safetensors)
model.save_pretrained("./lora_adapter")
```

At serving time, **unmerged serving** (`PeftModel.from_pretrained`) lets multiple tasks share one base with minor bypass overhead, while **merged serving** (`model.merge_and_unload()`) collapses the linear bypass into $W_{\mathrm{merged}} = W_0 + \frac{\alpha}{r}BA$ for zero extra latency (matching unmerged outputs within $\sim 10^{-7}$). For QLoRA, always merge into a matching high-precision base before re-quantizing; and when evaluating exported FSDP checkpoints, verify the adapter is actually attached and check that tiny short-step updates are not lost to BF16 rounding.

## Landscape, extensions, and engineering field notes

**SFT, DPO, PPO, and GRPO** set the training objective (causal LM SFT keeps next-token cross-entropy with `labels = -100` on prompts/observations/padding), while **LoRA/QLoRA** choose which weights move—they compose freely. **RAG** handles volatile facts and citations, **LoRA** shapes behavior and formatting, and production systems often pair both. Compared with series **Adapter Tuning** (nonlinear, unmergeable) and **Prompt / Prefix Tuning** (consumes context, unmergeable), LoRA adds neither context length nor merged latency. Notable upgrades include **rsLoRA** ($\alpha/\sqrt{r}$ scaling for high-rank stability), **DoRA** (splitting magnitude and low-rank direction), and **AdaLoRA** (dynamically allocating rank across layers by importance, e.g., $r = 8, 28, 12$ instead of uniform $16$).

In real runs, **falling training loss never guarantees better business outcomes**: overfitting, noisy labels, excessive LR or epochs, chat-template mismatch, broken `-100` masks, answer truncation, catastrophic forgetting, or metric mismatch can all degrade quality. Benchmark Base, Prompt, LoRA, RAG, and RAG + LoRA on true task metrics (F1, JSON validity, tool execution success, Pass@k, throughput, and VRAM). If fine-tuning shows zero change, walk the signal chain in six steps: check `print_trainable_parameters()`, inspect gradients right after `backward()` (step-1 $\nabla_A=0$ is expected; $\nabla_B$ must be nonzero), confirm optimizer registration, audit `labels`/truncation/templates, verify inference loads the right adapter, and overfit 20–30 clean samples as a smoke test. Finally, remember **catastrophic forgetting still happens** because inference runs $W_0 + \Delta W$: mix general instruction data, moderate LR/epochs/$r/\alpha$, use early stopping, and monitor general benchmarks alongside domain scores.

## References

- Companion note: [What full fine-tuning actually rewires: from neural synapses to a shopping agent](/en/notes/full-fine-tuning/)
- Edward J. Hu et al., [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685) (ICLR 2022) and [microsoft/LoRA](https://github.com/microsoft/LoRA)
- Tim Dettmers et al., [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314) (NeurIPS 2023)
- Soufiane Hayou et al., [The Impact of Initialization on LoRA Finetuning Dynamics](https://arxiv.org/abs/2406.08447) (NeurIPS 2024)
- Damjan Kalajdzievski, [A Rank Stabilization Scaling Factor for Fine-Tuning with LoRA](https://arxiv.org/abs/2312.03732) (rsLoRA)
- Shih-Yang Liu et al., [DoRA: Weight-Decomposed Low-Rank Adaptation](https://arxiv.org/abs/2402.09353) (ICML 2024)
- Qingru Zhang et al., [AdaLoRA: Adaptive Budget Allocation for Parameter-Efficient Fine-Tuning](https://arxiv.org/abs/2303.10512) (ICLR 2023)
- Hugging Face documentation: [PEFT LoRA](https://huggingface.co/docs/peft/en/package_reference/lora), [Quantization guide](https://huggingface.co/docs/peft/en/developer_guides/quantization), [TRL SFTTrainer](https://huggingface.co/docs/trl/en/sft_trainer), and [Model memory anatomy](https://huggingface.co/docs/transformers/en/model_memory_anatomy)
- Sebastian Raschka, [Practical Tips for Finetuning LLMs Using LoRA](https://magazine.sebastianraschka.com/p/practical-tips-for-finetuning-llms)
