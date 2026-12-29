---
title: Understanding LoRA and QLoRA through low-rank updates
description: A beginner-friendly, end-to-end guide to LoRA and QLoRA—starting from full fine-tuning, walking through low-rank math, initialization, GPU memory, code, and practical debugging.
date: 2026-12-28
lang: en
translationKey: lora
series: Large language models
---

## Why LoRA exists: starting from full fine-tuning

If you are still getting comfortable with what model parameters are and what full fine-tuning actually modifies, start with the companion note [Understanding full fine-tuning from scratch through a shopping agent](/en/notes/full-fine-tuning/). In short: a pretrained LLM holds billions of floating-point weights $W_0$, and **full fine-tuning** unlocks every single one of them on downstream data to learn $W = W_0 + \Delta W$.

Suppose you want to turn `Qwen 7B` (or the `Qwen3.5-2B` model in my shopping agent project) into a reliable domain assistant—understanding industry terms, applying budget and refund rules, emitting valid JSON, or calling tools step by step inside `ShopSimulator`. Full fine-tuning works, yet it carries two steep bills:

- **High training VRAM**: A 7B model holds ~7 billion parameters. Training must also store gradients, FP32 master weights, and AdamW first/second moments for every updated weight—exceeding 110 GB statically before counting long-context activations.
- **Heavy multi-task storage**: Full fine-tuning rewrites the entire checkpoint. Serving e-commerce, legal, and medical assistants separately means storing and hosting three full copies of the base model.

That motivates a simple question: **when a pretrained model already understands language and reasoning, does adapting it to one downstream workflow really require moving freely across all seven billion weights?**

Proposed by Microsoft researchers in 2021, **LoRA (Low-Rank Adaptation)** answers no, and has become the standard parameter-efficient fine-tuning (PEFT) technique. Picture the pretrained model as a finished textbook:

- Full fine-tuning lets you erase and rewrite every page in the book;
- LoRA **leaves the textbook untouched (freezing $W_0$)** and tucks a thin sheet of task-specific notes beside it.

At inference time, you read both together. Different tasks—e-commerce, legal, medical, or separate shopping policies—each keep their own small adapter file while sharing one frozen base model.

## Core mechanics: factorizing the weight update

Zoom in on a single linear layer inside a Transformer (omitting bias). The pretrained forward pass is simply

$$
y = W_0 x
$$

After full fine-tuning, the weight becomes $W = W_0 + \Delta W$, giving $y = (W_0 + \Delta W)x$. For a $4096 \times 4096$ weight matrix, $\Delta W$ alone contains roughly **16.78 million** free numbers.

LoRA replaces that dense $\Delta W$ with the product of **two narrow matrices**, $\Delta W = BA$, and scales the branch by $\alpha / r$. That produces the one equation to remember across all of LoRA:

$$
y = W_0 x + \frac{\alpha}{r} B A x
$$

![Parallel low-rank LoRA bypass during training and linear weight merging at inference.](/images/notes/lora/en/lora-architecture.svg)

*Figure 1: During training, $W_0$ stays frozen while only the low-rank bypass ($A$ and $B$) updates. At inference, once dropout is disabled, the linear bypass merges cleanly into $W_0$.*

In plain words: **the original layer computes $W_0 x$ as usual, while the parallel LoRA bypass applies optional dropout, projects down with $A$, projects back up with $B$, scales by $\alpha / r$, and adds the correction to get $y$.** Each symbol plays a clear role:

- $W_0$: original pretrained weight matrix, **frozen** during training;
- $A$: down-projection matrix compressing high-dimensional inputs into a small bottleneck, **trainable**;
- $B$: up-projection matrix mapping the bottleneck back to output space, **trainable**;
- $r$: bottleneck dimension (rank), chosen as a hyperparameter;
- $\alpha$: scaling hyperparameter forming $\alpha / r$, governing how strongly the LoRA branch shifts the output.

## What "low rank" means, and how many parameters it saves

### Understanding rank without formal proofs

You do not need linear algebra proofs to grasp **rank**: it simply counts **how many genuinely independent directions of information a matrix holds**. Look at this $3 \times 3$ matrix:

$$
\begin{bmatrix}
1 & 2 & 3 \\
2 & 4 & 6 \\
3 & 6 & 9
\end{bmatrix}
$$

It has nine entries, yet row 2 is twice row 1 and row 3 is three times row 1. Only one independent direction exists, so its rank is $1$.

Now return to LoRA. Take $W_0 \in \mathbb{R}^{4096 \times 4096}$ and set $r = 16$:

$$
A \in \mathbb{R}^{16 \times 4096}, \qquad B \in \mathbb{R}^{4096 \times 16}
$$

The input passes from $4096 \to 16 \to 4096$. Although $BA \in \mathbb{R}^{4096 \times 4096}$ matches the original matrix shape, squeezing through 16 dimensions guarantees $\operatorname{rank}(BA) \le 16$. Intuitively, $A$ extracts a compact bundle of task-specific features and $B$ recombines them into an output correction.

Why can so few directions be enough? For tasks like sentiment classification or structured shopping tool calls, the base model already knows what words like "happy," "refund," or "budget" mean; fine-tuning mainly adjusts decision boundaries and output conventions—changes that empirically concentrate in a low-dimensional subspace.

> Watch out for a common misconception: **LoRA does not claim the pretrained weight $W_0$ itself is low-rank**—$W_0$ can be full rank. The empirical hypothesis applies specifically to the **update $\Delta W$** needed for downstream adaptation, and it is an empirical observation rather than a guarantee that tiny $r$ works for every task.

This also separates **LoRA from SVD**: SVD decomposes an *already-computed* dense matrix by truncating small singular values. Standard LoRA never runs expensive full fine-tuning to obtain $\Delta W$ first; it learns $A$ and $B$ directly via gradient descent.

### Step-by-step parameter accounting

For a linear layer with input dimension $d_{\mathrm{in}}$ and output dimension $d_{\mathrm{out}}$, full fine-tuning updates $d_{\mathrm{in}} d_{\mathrm{out}}$ weights, whereas LoRA updates only $A$ ($r \times d_{\mathrm{in}}$) and $B$ ($d_{\mathrm{out}} \times r$):

$$
N_{\mathrm{LoRA}} = r(d_{\mathrm{in}} + d_{\mathrm{out}})
$$

Work through the classic $4096 \times 4096$ example with $r = 16$:

$$
N_{\mathrm{full}} = 4096 \times 4096 = 16{,}777{,}216
$$

$$
N_{\mathrm{LoRA}} = 16 \times 4096 + 4096 \times 16 = 131{,}072
$$

That is $131{,}072 / 16{,}777{,}216 = 0.78125\%$—exactly **$1/128$** of the original layer. Because the count scales linearly with $r$, doubling the rank doubles the trainable parameters: on the same $4096 \times 4096$ matrix, $r = 4$ gives $32{,}768$ ($0.195\%$), $r = 8$ gives $65{,}536$ ($0.391\%$), $r = 16$ gives $131{,}072$ ($0.781\%$), $r = 32$ gives $262{,}144$ ($1.563\%$), $r = 64$ gives $524{,}288$ ($3.125\%$), and $r = 128$ reaches $1{,}048{,}576$ ($6.25\%$).

Scaling up to a 32-layer 7B model (hidden size $4096$) with $r = 16$ on $Q$ and $V$ ($4096 \times 4096$ each):

$$
32 \times 2 \times 16 \times (4096 + 4096) = 8{,}388{,}608
$$

Roughly **8.39 million** trainable parameters—about $0.12\%$ of the 7B model. One real-world detail: modern LLMs (LLaMA 3, Qwen) typically use **grouped-query attention (GQA)**, where $K$ and $V$ have smaller output dimensions than $Q$. If $Q$ is $4096 \times 4096$ while $V$ is $1024 \times 4096$, the same setup drops to

$$
32 \times 16 \times \bigl[(4096 + 4096) + (4096 + 1024)\bigr] = 6{,}815{,}744
$$

Always verify layer count, exact projection shapes (GQA or MHA), and target modules before quoting an adapter size.

## Why A is random and B starts at zero

Standard linear LoRA uses asymmetric initialization: **$A$ is initialized randomly** (Gaussian in the paper; Kaiming uniform by default in Hugging Face PEFT), while **$B$ is initialized to all zeros**.

Zeroing $B$ guarantees $\Delta W = BA = 0$ at step 0, so $y = W_0 x$. Training starts cleanly from the exact pretrained model without injecting random untrained noise.

Why not initialize **both** $A$ and $B$ to zero? Start with the scalar product $y = ab$: $\partial y/\partial a = b$ and $\partial y/\partial b = a$. If both start at zero, both derivatives vanish and gradient descent never moves. Writing out the matrix chain rule for loss $\mathcal{L}$ gives:

$$
\frac{\partial \mathcal{L}}{\partial B} = \frac{\alpha}{r}\,\frac{\partial \mathcal{L}}{\partial y}(Ax)^\top, \qquad \frac{\partial \mathcal{L}}{\partial A} = \frac{\alpha}{r}\,B^\top \frac{\partial \mathcal{L}}{\partial y}\,x^\top
$$

Watch standard initialization ($A$ random, $B = 0$) unfold in slow motion:

1. **Step 0 (before training)**: $A$ is nonzero random, $B = 0$, so $BA = 0$ and initial outputs match $W_0 x$.
2. **Backward pass 1**: Because $B^\top = 0$, **$\nabla_A = 0$ exactly**; because $Ax \neq 0$, **$\nabla_B$ is generally nonzero**.
3. **Optimizer step 1**: $A$ stays put while **$B$ moves away from zero**.
4. **Backward pass 2 onward**: Both $A$ and $B$ are now nonzero, so both receive active gradients and train jointly.

You can confirm this in ten lines of PyTorch with random inputs and MSE loss: after backward pass 1 under standard init, `A.weight.grad.norm()` is `0` while `B.weight.grad.norm()` is nonzero; after one optimizer step and backward pass 2, both norms become nonzero. The other three combinations behave just as predicted:

- **Zero $A$, zero $B$**: Both gradient norms remain `0`, deadlocking training.
- **Random $A$, random $B$**: Both train immediately, but step-0 outputs are perturbed by random $BA$.
- **Zero $A$, random $B$**: Also starts with $BA = 0$ and lets $A$ move first on step 1. The dynamics are not strictly symmetric, however: Hayou et al. (NeurIPS 2024) found that in their settings, random $A$ with zero $B$ allows larger stable learning rates and better average performance.

## Where to inject LoRA inside a Transformer

In a modern decoder block such as LLaMA or Qwen, seven primary 2D linear projections sit inside two sub-blocks—**self-attention** and the **SwiGLU MLP**:

![LoRA injection sites across the seven linear projections of a LLaMA/Qwen Transformer decoder block.](/images/notes/lora/en/transformer-injection.svg)

*Figure 2: The classic minimal setup targets `q_proj` and `v_proj`; modern practice often expands to all seven linear projections when VRAM allows.*

What each projection does in plain terms:

- **Self-attention (4 projections)**: `q_proj` builds the Query (what the current token looks for); `k_proj` builds the Key (how tokens advertise themselves for matching); `v_proj` builds the Value (what content actually gets aggregated); `o_proj` merges all attention heads back to the hidden size.
- **SwiGLU MLP (3 projections)**: `gate_proj` passes through SiLU to gate features; `up_proj` expands into a wider intermediate space; after elementwise multiplication, `down_proj` projects back to the hidden size.

### From Q and V to all linear layers

In $\operatorname{Attention}(Q,K,V)=\operatorname{softmax}(QK^\top/\sqrt{d_k})V$, shifting $Q$ changes *where* attention looks, and shifting $V$ changes *what* information flows forward. Under a tight parameter budget in the original GPT-3 experiments, splitting budget across $Q$ and $V$ outperformed single-matrix adaptation—a budget trade-off, not a claim that $K$ is unimportant.

In practice, three progressive configurations cover most projects: (1) `["q_proj", "v_proj"]` for lightweight baselines; (2) all four attention projections `["q_proj", "k_proj", "v_proj", "o_proj"]`; and (3) all seven attention + MLP projections (or `target_modules="all-linear"` in PEFT), which both the QLoRA paper and Sebastian Raschka's benchmarks show often improves complex tasks.

In my `Qwen3.5-2B` shopping RL project, GRPO runs with `target_modules="all-linear"` (`r=16, lora_alpha=32`). One real lesson from that repo: `Qwen3.5-2B` has a multimodal backbone even when used for text-only shopping, so short wildcard suffixes like `proj` risked accidentally matching visual `Conv3d` layers during export until we generated exact module paths from the saved $A/B$ keys.

Two structural notes: adapters are **never shared across layers** (32 layers on $Q, V$ means $32 \times 2 = 64$ independent pairs = 128 matrices); and while LoRA extends to embeddings or convolutions, 1D normalization vectors (`RMSNorm` / `LayerNorm`) lack 2D matrix structure and are simply left frozen or unfrozen directly.

## Hyperparameters: how to choose them and why

A common PEFT baseline starts with `r=16`, `lora_alpha=32`, `lora_dropout=0.05`, `bias="none"`, and learning rate `1e-4`. Understanding what each knob does beats copying defaults blindly.

### Rank r

$r$ sets the capacity ceiling of $\Delta W$. Too small (e.g., $4$) risks underfitting complex tasks; pushing $r$ high ($64$, $128+$) increases parameters and VRAM, invites overfitting on small datasets, and hits diminishing returns. Bigger is not automatically better—start at $r = 16$ and test against $r = 8$ and $r = 32$ under fixed data and evaluation metrics.

### Scaling parameter alpha

With scaling $s = \alpha / r$, pairs like $(8, 16)$, $(16, 32)$, and $(32, 64)$ all give $s = 2$, while $(16, 16)$ gives $1$ and $(16, 64)$ gives $4$. A quick numeric example makes the effect obvious: suppose the frozen base outputs $10$ and the unscaled LoRA branch outputs $2$. Then $s = 0.5, 1, 2, 4$ produce final outputs of $11, 12, 14,$ and $18$. Holding $A, B$ fixed, larger $\alpha$ amplifies the adapter's pull—too large risks instability or general-capability loss, while too small makes adaptation faint. Dividing by $r$ tempers scale shifts as rank changes (imperfectly, which motivated rsLoRA).

Do not confuse **$\alpha$ with learning rate**: $\alpha / r$ scales the LoRA branch, **enters the forward pass**, and **remains active at inference (or weight merge)**; learning rate governs optimizer step size only during training and plays zero role at inference.

### Dropout, bias, and learning rate

**`lora_dropout`** (typically `0.0`, `0.05`, or `0.1`, helpful on small datasets) applies solely to the LoRA branch input,

$$
y = W_0 x + \frac{\alpha}{r} B A \cdot \operatorname{Dropout}(x)
$$

leaving the base path untouched and turning off at inference. **`bias`** defaults to `"none"` (vs. `"all"` or `"lora_only"`) so detaching the adapter restores the original base output exactly.

**Learning rate** can generally start higher than full SFT ($5\times 10^{-5}\text{–}2\times 10^{-4}$, baseline `1e-4`, vs. $1\times 10^{-5}\text{–}5\times 10^{-5}$ for full SFT). To justify a final configuration in a real project, run a controlled ablation comparing Base, $r \in \{8, 16, 32\}$ on $Q/V$, and $r=16$ on all seven projections while logging validation metrics, peak VRAM, wall time, and general benchmarks.

## GPU memory accounting and backprop through frozen layers

Training $1\%$ of the parameters does **not** use $1\%$ of the GPU memory. Six buckets share VRAM during training: **model weights** (FP32 = 4 B, FP16/BF16 = 2 B, INT8 = 1 B, INT4/NF4 = 0.5 B plus metadata), **gradients** (trainable weights only), **optimizer states** (AdamW stores FP32 1st/2nd moments = 8 B plus FP32 master weights = 4 B per trainable weight), **intermediate activations**, temporary buffers, and CUDA runtime overhead.

For a **7B model under mixed-precision AdamW** (16 bytes per trainable parameter):

- **Full fine-tuning (static)**: $14\text{ GB}$ BF16 weights + $14\text{ GB}$ BF16 grads + $28\text{ GB}$ FP32 master + $28\text{ GB}$ 1st moment + $28\text{ GB}$ 2nd moment = **$112\text{ GB}$** ($\sim 126\text{ GB}$ with FP32 grads).
- **LoRA (static)**: $14\text{ GB}$ frozen BF16 base + $10\text{M} \times 16\text{ B} = 0.16\text{ GB}$ = **$14.16\text{ GB}$**.
- **QLoRA (static)**: $\sim 3.5\text{ GB}$ NF4 base + metadata + $0.16\text{ GB}$ = **$\sim 4\text{ GB}$ class**.

![Static GPU memory breakdown for a 7B model under full fine-tuning, LoRA, and QLoRA, alongside forward and backward gradient flow through frozen layers.](/images/notes/lora/en/memory-and-backprop.svg)

*Figure 3: LoRA eliminates base gradients and optimizer states (left), yet activations remain and backpropagation must still traverse frozen layers (right).*

### Why LoRA can still OOM—and how to fix it

Static memory excludes **activations**, which swell rapidly with batch size and sequence length (quadratically under vanilla attention). In my `Qwen3.5-2B` shopping project, 8k–12k multi-step trajectories pushed peak VRAM to **89 GiB** on a 96 GB RTX 6000 even with 2B LoRA SFT.

Always diagnose the dominant bucket before tuning: if long-sequence activations dominate, cutting $r$ from 16 to 8 barely helps—instead shrink micro-batch size with **gradient accumulation**, cap sequence length, enable **gradient checkpointing**, and use **FlashAttention**. If base weights dominate, switch to **QLoRA**; trim `r` or `target_modules` when adapter states dominate; shard across GPUs with **ZeRO / FSDP** when scaling out.

### Why frozen layers still participate in backpropagation

Whenever early layers carry LoRA adapters (Figure 3, right), error signals from the loss must travel backward through frozen middle layers to reach them. Distinguish **weight gradients** ($\nabla_{W_0}$, skipped and unsaved for frozen weights) from **input gradients** ($\nabla_x$, required by the chain rule to pass error backward). Because base forward matmuls and backward input-gradient propagation still run, LoRA does not speed up step time $100\times$ just because it trains $1\%$ of the weights.

## QLoRA: compressing the frozen base to 4 bits

To bring large models onto single GPUs (the QLoRA paper fine-tuned a 65B model on one 48 GB card), **QLoRA** combines a **4-bit quantized frozen base** with **high-precision LoRA adapters**:

![Comparison of NF4 normal quantile levels against uniform 4-bit quantization, alongside double quantization and mixed-precision compute flow.](/images/notes/lora/en/qlora-nf4.svg)

*Figure 4: NF4 places its 16 codes at normal quantiles and dequantizes on the fly to BF16 during compute.*

Three mechanisms power QLoRA:

- **NF4 (4-bit NormalFloat)**: Four bits give only $2^4 = 16$ codes. Because pretrained weights roughly follow $\mathcal{N}(0, \sigma^2)$, NF4 places its 16 levels at theoretical normal quantiles—dense near zero, sparse in the tails—reducing quantization error compared with an evenly spaced 4-bit grid.
- **Double quantization**: Storing one FP32 scale per 64 weights adds $32 / 64 = 0.5\text{ bit}$ per parameter. Quantizing those scaling constants themselves (e.g., to FP8 + a second-level scale) saves roughly $0.37\text{ bit}$ per parameter.
- **Paged optimizers**: Uses NVIDIA Unified Memory to page optimizer states to CPU RAM during transient sequence-length memory spikes, preventing OOM at the cost of occasional transfer overhead.

Importantly, **QLoRA does not train in 4-bit**: base weights sit in NF4, dequantize on the fly to BF16 for matmuls, and update high-precision LoRA parameters. Because dequantization adds compute, QLoRA lowers VRAM rather than beating standard LoRA on wall-clock speed.

## Implementation and inference deployment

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

Computing `self.B(self.A(x))` exploits matrix associativity $(BA)x = B(Ax)$: projecting down to $r$ and back up avoids materializing a dense $d_{\mathrm{out}} \times d_{\mathrm{in}}$ matrix on every step.

### PEFT and QLoRA in production code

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

# 1. Four core QLoRA flags (paged_adamw_32bit is set in TrainingArguments)
quant_config = BitsAndBytesConfig(
    load_in_4bit=True,                      # Load base weights in 4-bit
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

At deployment, choose between **unmerged serving** (`PeftModel.from_pretrained`, sharing one base across many swappable task adapters with slight branch overhead) and **merged serving** (`model.merge_and_unload()`), which folds the linear bypass into $W_{\mathrm{merged}} = W_0 + \frac{\alpha}{r}BA$ for zero extra inference latency (matching unmerged outputs within $\sim 10^{-7}$ floating-point tolerance). For QLoRA, merge into a matching high-precision base first, verify quality, and re-quantize afterward—never add floats directly onto 4-bit codes. Also double-check evaluation loaders: forgetting to attach `lora_adapter` silently evaluates the unadapted base, and tiny short-step updates should be checked against BF16 rounding when merging.

## Landscape position and extensions

- **SFT / DPO / PPO / GRPO vs. LoRA / QLoRA**: The first group sets the training objective (causal LM SFT keeps next-token cross-entropy while masking prompt/observation/padding positions with `labels = -100`); LoRA/QLoRA choose which parameters update, composing freely with all of them.
- **RAG vs. LoRA**: Use **RAG** for volatile facts, live prices, and grounded citations; use **LoRA** for output formatting, domain habits, and tool-use policies; combine **RAG + LoRA** when you need both.
- **Other PEFT siblings**: Classic series **Adapter Tuning** inserts nonlinear blocks that cannot merge away; **Prompt Tuning** and **Prefix Tuning** consume sequence or attention context and also stay separate at inference. LoRA avoids both costs. (Hugging Face calls saved LoRA weights a `LoRA Adapter` generically—distinct from series Adapter Tuning.)
- **Extensions**: **rsLoRA** scales by $\alpha/\sqrt{r}$ (`use_rslora=True`) for stability at high ranks; **DoRA** splits updates into trainable magnitude + low-rank direction (`use_dora=True`); **AdaLoRA** dynamically reallocates rank budget across layers by importance (e.g., $r=8, 28, 12$ instead of uniform $16$).

## Practical engineering, debugging, and quick self-check

A solid fine-tuning pipeline cleans and deduplicates raw data, scrubs PII, checks train/test leakage, enforces identical chat templates at train and inference time, avoids truncating target answers, and verifies `-100` label masks. Remember that **falling training loss does not guarantee better task performance**: overfitting, noisy labels, excessive learning rate or epochs, template mismatch, broken label masks, catastrophic forgetting, or objective-metric mismatch can all hurt real metrics. Compare Base, Prompt, LoRA, RAG, and RAG + LoRA on task-specific metrics (F1, JSON validity, tool execution success, Pass@k, latency/VRAM).

**Six-step debug order when fine-tuning shows zero change**: (1) check `model.print_trainable_parameters()`; (2) inspect gradient norms after `loss.backward()` before zeroing (step-1 $\nabla_A = 0$ is expected, $\nabla_B$ must be nonzero); (3) verify LoRA weights are in the optimizer; (4) audit `labels`, truncation, and chat templates; (5) confirm inference loads the intended adapter checkpoint; (6) overfit 20–30 clean samples as a smoke test.

**Catastrophic forgetting still occurs** under LoRA because inference evaluates $W_0 + \Delta W$: mitigate it by mixing general instruction data, lowering LR/epochs/$r/\alpha$, adding dropout, using early stopping, and tracking general benchmarks alongside domain scores.

**Ten quick self-check takeaways**:

- LoRA constrains the **update $\Delta W$**, not the pretrained matrix $W_0$;
- $r$ caps update rank and is not monotonically "bigger is better";
- Zeroing both $A$ and $B$ locks gradients at zero; zero $A$ with random $B$ trains, yet random $A$ with zero $B$ is generally more stable;
- $\alpha$ is not learning rate—$\alpha/r$ acts in forward and inference, while LR acts only in the optimizer;
- LoRA extends beyond $Q, V$ to $K, O$, and MLP layers, with **independent** parameters per module;
- $99\%$ fewer trainable weights does not mean $99\%$ less VRAM because base weights and activations stay;
- Frozen layers still backpropagate input gradients $\nabla_x$ to earlier adapters;
- Merged LoRA adds no extra branch latency, while dynamic unmerged serving adds small bypass cost;
- QLoRA stores the base in 4-bit NF4, dequantizes to BF16 for compute, and updates high-precision LoRA weights;
- LoRA can still forget general skills and composes freely with SFT, DPO, GRPO, and RAG.

## References

- Companion note: [Understanding full fine-tuning from scratch through a shopping agent](/en/notes/full-fine-tuning/)
- Edward J. Hu et al., [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685) (ICLR 2022) and [microsoft/LoRA](https://github.com/microsoft/LoRA)
- Tim Dettmers et al., [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314) (NeurIPS 2023)
- Soufiane Hayou et al., [The Impact of Initialization on LoRA Finetuning Dynamics](https://arxiv.org/abs/2406.08447) (NeurIPS 2024)
- Damjan Kalajdzievski, [A Rank Stabilization Scaling Factor for Fine-Tuning with LoRA](https://arxiv.org/abs/2312.03732) (rsLoRA)
- Shih-Yang Liu et al., [DoRA: Weight-Decomposed Low-Rank Adaptation](https://arxiv.org/abs/2402.09353) (ICML 2024)
- Qingru Zhang et al., [AdaLoRA: Adaptive Budget Allocation for Parameter-Efficient Fine-Tuning](https://arxiv.org/abs/2303.10512) (ICLR 2023)
- Hugging Face documentation: [PEFT LoRA](https://huggingface.co/docs/peft/en/package_reference/lora), [Quantization guide](https://huggingface.co/docs/peft/en/developer_guides/quantization), [TRL SFTTrainer](https://huggingface.co/docs/trl/en/sft_trainer), and [Model memory anatomy](https://huggingface.co/docs/transformers/en/model_memory_anatomy)
- Sebastian Raschka, [Practical Tips for Finetuning LLMs Using LoRA](https://magazine.sebastianraschka.com/p/practical-tips-for-finetuning-llms)
