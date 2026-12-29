---
title: Understanding LoRA and QLoRA through low-rank updates
description: Freezing pretrained weights and learning only a low-dimensional update—architecture, initialization, memory accounting, QLoRA, and engineering practice.
date: 2026-12-28
lang: en
translationKey: lora
series: Large language models
---

## From full fine-tuning to a low-rank bypass

Suppose you want to turn a pretrained 7B language model into a domain specialist—one that follows a strict JSON schema, speaks industry terminology, and applies company refund rules without drifting off script. The direct route is full fine-tuning, updating all seven billion weights together.

The bill goes well beyond the weights themselves. Training also holds gradients, optimizer states, and intermediate activations in GPU memory, quickly outgrowing a single card. More importantly, it raises a structural question: when a model already understands language, reasoning, and text generation, does adapting it to one downstream task really require moving freely across all seven billion parameters?

LoRA (Low-Rank Adaptation) starts from the premise that it does not. Think of keeping a well-written textbook intact and slipping a thin sheet of task-specific notes beside its pages. The base model stays frozen; only the lightweight revision is learned, and different tasks can swap their own sheets while sharing one copy of the textbook.

Consider a standard linear layer without bias, whose pretrained forward pass is $y = W_0 x$. Full fine-tuning produces $W = W_0 + \Delta W$, where $\Delta W$ matches the full shape of $W_0$—roughly 16.78 million free parameters for a single $4096 \times 4096$ matrix. LoRA freezes $W_0$ and factorizes the update into two narrow matrices, $\Delta W = BA$, where $A \in \mathbb{R}^{r \times d_{\mathrm{in}}}$ projects the input down to a small bottleneck $r \ll \min(d_{\mathrm{in}}, d_{\mathrm{out}})$ and $B \in \mathbb{R}^{d_{\mathrm{out}} \times r}$ projects it back up, scaled by $\alpha / r$:

$$
y = W_0 x + \frac{\alpha}{r} B A x
$$

![Parallel low-rank LoRA bypass during training and linear weight merging at inference.](/images/notes/lora/en/lora-architecture.svg)

*Figure 1: During training, $W_0$ stays frozen while only the low-rank bypass ($A$ and $B$) updates. At inference, once dropout is disabled, the linear bypass can be merged directly into $W_0$.*

## Low rank and the parameter budget

### Rank intuition and a common misconception

The rank of a matrix counts how many genuinely independent directions of information it contains. Take this $3 \times 3$ example:

$$
\begin{bmatrix}
1 & 2 & 3 \\
2 & 4 & 6 \\
3 & 6 & 9
\end{bmatrix}
$$

Although it has nine entries, the second and third rows are scalar multiples of the first; only one independent row direction exists, so its rank is $1$. In LoRA, multiplying $B \in \mathbb{R}^{4096 \times 16}$ by $A \in \mathbb{R}^{16 \times 4096}$ restores the original $4096 \times 4096$ shape, yet passing through the 16-dimensional bottleneck forces $\operatorname{rank}(BA) \le 16$. Intuitively, $A$ extracts a compact set of task-relevant features from the input, and $B$ recombines them into a correction on the output.

> A subtle point is easy to get wrong: LoRA does **not** assume the pretrained weight matrix $W_0$ itself is low-rank—$W_0$ can be full rank. The empirical hypothesis is about the **update** $\Delta W$: because general linguistic competence is already encoded in $W_0$, the shift needed to adapt to a downstream task often lies in a subspace of much lower intrinsic dimension.

This also clarifies how LoRA relates to singular value decomposition (SVD). SVD takes an already-computed dense matrix and truncates small singular values to form a low-rank approximation. Standard LoRA never runs full fine-tuning to obtain $\Delta W$ first; it learns $A$ and $B$ directly via gradient descent. The low-rank assumption is empirical rather than universal, and a tiny $r$ is not guaranteed to suffice for every complex task.

### Counting the parameters

For a linear layer with input dimension $d_{\mathrm{in}}$ and output dimension $d_{\mathrm{out}}$, full fine-tuning updates $d_{\mathrm{in}} d_{\mathrm{out}}$ weights, whereas LoRA updates only $A$ and $B$:

$$
N_{\mathrm{LoRA}} = r(d_{\mathrm{in}} + d_{\mathrm{out}})
$$

For a $4096 \times 4096$ matrix ($16{,}777{,}216$ parameters), setting $r = 16$ requires $16 \times (4096 + 4096) = 131{,}072$ trainable parameters—exactly $1/128$, or $0.781\%$, of the original layer. Because the count scales linearly with $r$, doubling the rank doubles the trainable fraction: $r = 4$ gives $0.195\%$, $r = 8$ gives $0.391\%$, $r = 32$ gives $1.563\%$, and $r = 64$ gives $3.125\%$.

Across a 32-layer 7B model with hidden size $4096$, injecting $r = 16$ into the $Q$ and $V$ projections alone (each $4096 \times 4096$) yields

$$
32 \times 2 \times 16 \times (4096 + 4096) = 8{,}388{,}608
$$

trainable parameters—about 8.39 million, or roughly $0.12\%$ of the model. One practical detail worth checking is grouped-query attention (GQA), where $K$ and $V$ project to fewer dimensions than $Q$. If $Q$ is $4096 \times 4096$ while $V$ is $1024 \times 4096$, the same configuration drops to $32 \times 16 \times (8192 + 5120) = 6{,}815{,}744$ parameters. Always check actual projection shapes and target modules before estimating an adapter's footprint.

## Why A is random and B starts at zero

Standard linear LoRA uses an asymmetric initialization: $A$ is initialized randomly (Gaussian in the original paper; Kaiming uniform by default in Hugging Face PEFT), while $B$ is initialized to all zeros.

Zeroing $B$ serves an immediate purpose: at step 0, $\Delta W = BA = 0$, so $y = W_0 x$. Training starts cleanly from the pretrained model's exact behavior instead of injecting untrained noise on the first forward pass.

Why not initialize $A$ to zero as well? Consider the scalar product $y = ab$, where $\partial y/\partial a = b$ and $\partial y/\partial b = a$: if both start at zero, both derivatives vanish. Writing out the matrix chain rule for loss $\mathcal{L}$ on the LoRA branch gives

$$
\frac{\partial \mathcal{L}}{\partial B} = \frac{\alpha}{r}\,\frac{\partial \mathcal{L}}{\partial y}(Ax)^\top, \qquad \frac{\partial \mathcal{L}}{\partial A} = \frac{\alpha}{r}\,B^\top \frac{\partial \mathcal{L}}{\partial y}\,x^\top
$$

All four initialization choices follow directly from these two expressions:

- **Random $A$, zero $B$ (standard)**: At step 0, $BA = 0$. On the first backward pass, $B = 0$ makes $\nabla_A = 0$, while nonzero $Ax$ produces a nonzero $\nabla_B$. The optimizer moves $B$ away from zero, and from the second step onward both $A$ and $B$ receive nonzero gradients and train together.
- **Zero $A$, zero $B$**: Both $Ax = 0$ and $B^\top = 0$, so both gradients stay identically zero; standard gradient descent never leaves the origin.
- **Zero $A$, random $B$**: This also starts at $BA = 0$ and lets $A$ move first on step 1. The two choices are not strictly symmetric in optimization dynamics, however: Hayou et al. (NeurIPS 2024) showed that in their analysis and experiments, initializing $A$ randomly and $B$ to zero permits a larger stable learning rate and performs better on average.
- **Random $A$, random $B$**: Both matrices receive gradients immediately, at the cost of perturbing the pretrained model's initial outputs from the very first step.

## Target modules and hyperparameter trade-offs

### Choosing which linear layers to adapt

In a modern decoder block such as LLaMA or Qwen, seven primary 2D linear projections carry most of the weights: `q_proj`, `k_proj`, `v_proj`, and `o_proj` in self-attention, and `gate_proj`, `up_proj`, and `down_proj` in the SwiGLU feed-forward network.

![LoRA injection sites across the seven linear projections of a LLaMA/Qwen Transformer decoder block.](/images/notes/lora/en/transformer-injection.svg)

*Figure 2: The classic minimal setup targets `q_proj` and `v_proj`; when memory permits, modern practice often covers all seven linear projections.*

Early LoRA recipes focused on $Q$ and $V$. Looking at $\operatorname{Attention}(Q,K,V)=\operatorname{softmax}(QK^\top/\sqrt{d_k})V$, adapting $Q$ alters what each token queries, while adapting $V$ changes what information gets aggregated into the output. In the original paper's GPT-3 budget studies, splitting a fixed parameter budget across $Q$ and $V$ outperformed concentrating it in a single projection—a budget trade-off rather than a claim that $K$ does not matter.

Subsequent work, including the QLoRA paper and Sebastian Raschka's empirical fine-tuning benchmarks, showed clear gains from adapting broader sets of layers. A minimal `q_proj` and `v_proj` setup remains useful for fast baselines; expanding to all four attention projections gives fuller control over attention; and covering all seven attention and MLP projections (`target_modules="all-linear"` in PEFT) is now the common default when GPU memory allows.

Two structural facts are worth keeping straight. First, adapters are **not** shared across layers: a 32-layer model adapting $Q$ and $V$ maintains $32 \times 2 = 64$ independent $(A, B)$ pairs (128 trainable matrices). Second, while LoRA extends naturally to embeddings or convolutions, normalization layers such as RMSNorm and LayerNorm store 1D vectors rather than 2D matrices; standard low-rank factorization offers little benefit there, so they are either left frozen or unfrozen directly if needed.

### Rank, scaling, regularization, and learning rate

**Rank $r$** sets the capacity ceiling of $\Delta W$. Too small a rank (such as $4$) can underfit complex tasks across both training and validation splits; pushing $r$ very high ($64$, $128$, and beyond) increases parameter and memory cost, invites overfitting on small datasets, and typically hits diminishing returns. A sensible workflow starts at $r = 16$ and compares $r \in \{8, 16, 32\}$ alongside target-module choices under fixed data and evaluation metrics.

**Scaling factor $s = \alpha / r$** controls how strongly the LoRA branch contributes relative to $W_0 x$. Holding $A$ and $B$ fixed, larger $\alpha$ amplifies the adapter's shift—too large risks instability or eroding general capabilities, while too small makes the correction faint and slow to show up. Dividing by $r$ helps moderate scale changes as rank varies (a common baseline pairs $\alpha = 2r$, e.g., $r = 16, \alpha = 32$), though $1/r$ does not make all ranks strictly equivalent—the observation that led to rsLoRA. Be careful not to conflate $\alpha$ with the **learning rate**: the learning rate governs optimizer step size only during training, whereas $\alpha / r$ enters the forward pass directly and remains active at inference (or gets folded into the merged weights).

**Dropout and bias** define clean behavioral boundaries. `lora_dropout` (commonly $0.05$ or $0.1$ on small datasets) acts only on the LoRA branch input,

$$
y = W_0 x + \frac{\alpha}{r} B A \cdot \operatorname{Dropout}(x)
$$

leaving the base path untouched and turning off at inference. `bias` defaults to `"none"` rather than `"all"` or `"lora_only"`; keeping base biases frozen guarantees that detaching the LoRA adapter restores the original base model identically.

**Learning rate** for LoRA can generally start higher than for full fine-tuning, because optimization moves inside a small, freshly initialized subspace. Where full-parameter SFT typically starts around $1\times 10^{-5}$ to $5\times 10^{-5}$, LoRA and QLoRA SFT often begin between $5\times 10^{-5}$ and $2\times 10^{-4}$ (Hugging Face TRL examples commonly use $1\times 10^{-4}$), then adjust to the model and task.

## Memory accounting and backpropagation through frozen layers

A surprisingly persistent myth claims that training $1\%$ of the parameters requires $1\%$ of the GPU memory. To see why that fails, break training memory into its four main buckets (alongside temporary buffers and CUDA runtime overhead): **model parameters** (4 bytes per parameter in FP32, 2 bytes in FP16/BF16, 1 byte in INT8, and 0.5 bytes plus quantization metadata in 4-bit), **gradients** (stored only for trainable weights), **optimizer states** (for mixed-precision AdamW, FP32 first and second moments take 8 bytes per trainable parameter, plus 4 bytes for FP32 master weights), and **intermediate activations** saved from the forward pass.

For a 7B model under standard mixed-precision AdamW (BF16 weights, BF16 gradients, FP32 master weights, and FP32 first/second moments—16 bytes per trainable parameter), full fine-tuning consumes statically

$$
7\times 10^{9} \times (2 + 2 + 4 + 4 + 4)\ \mathrm{Bytes} \approx 112\ \mathrm{GB}
$$

and around 126 GB if gradients are kept in FP32—all **before** counting a single byte of activations. Under LoRA, the frozen BF16 base occupies 14 GB with no base gradients or optimizer states; 10 million trainable LoRA parameters at 16 bytes each add just 160 MB, putting static memory around $14.16\ \mathrm{GB}$.

![Static GPU memory breakdown for a 7B model under full fine-tuning, LoRA, and QLoRA, alongside forward and backward gradient flow through frozen layers.](/images/notes/lora/en/memory-and-backprop.svg)

*Figure 3: LoRA removes base gradients and optimizer states (left), but activations remain and backpropagation must still pass through frozen layers (right).*

### Why LoRA can still run out of memory

Static weights and states exclude **intermediate activations**—hidden states, attention intermediates, and MLP tensors that grow with micro-batch size, sequence length, layer count, and hidden dimension. Under vanilla attention, intermediate attention tensors scale quadratically with sequence length, so extending context from 2048 to 8192 can trigger OOM even when $r$ is unchanged.

When debugging OOM, identify which bucket dominates before touching hyperparameters. If long-sequence activations are the culprit, trimming $r$ from 16 to 8 barely moves the needle. Address activations by shrinking micro-batch size paired with gradient accumulation, capping sequence length, enabling gradient checkpointing (trading recomputation for memory), and switching to FlashAttention; address base weight footprint with QLoRA; trim $r$ or `target_modules` only when adapter states matter; and shard across GPUs with ZeRO or FSDP when scaling out.

### Why frozen layers still participate in backpropagation

Whenever LoRA is injected into early layers of the network, gradients from the loss must travel backward through every frozen layer in between. Imagine adapters at layers 1 and 4 with layers 2 and 3 frozen: updating layer 1 requires propagating error signals from layer 4 back through layers 3 and 2.

The key distinction is between **weight gradients** ($\nabla_{W_0}$, needed to update a layer's own weights—skipped and never stored for frozen layers) and **input gradients** ($\nabla_x$, required by the chain rule to pass error signals backward to earlier layers). Because the frozen base still executes full forward passes and backward input-gradient propagation, LoRA dramatically cuts memory and checkpoint size, but step time does not speed up in proportion to the parameter reduction ratio.

## QLoRA: compressing the frozen base to 4 bits

Even with LoRA, a BF16 7B base still takes 14 GB, and a 65B model will not fit on a single GPU. QLoRA (Quantized LoRA) pushes the memory ledger one step further: store the frozen base in 4-bit precision while training high-precision LoRA adapters. With this design, the QLoRA paper demonstrated fine-tuning a 65B model on a single 48 GB GPU.

![Comparison of NF4 normal quantile levels against uniform 4-bit quantization, alongside double quantization and mixed-precision compute flow.](/images/notes/lora/en/qlora-nf4.svg)

*Figure 4: NF4 places its 16 levels at normal distribution quantiles and dequantizes on the fly to BF16 during computation.*

Three tightly coupled techniques make QLoRA work:

- **NF4 (4-bit NormalFloat)**: Four bits offer only $2^4 = 16$ distinct codes. Uniform quantization spaces those codes evenly across the range, spending as much resolution on rare extreme values as on the crowded region around zero. Pretrained weights empirically follow approximately zero-centered normal distributions $\mathcal{N}(0, \sigma^2)$; NF4 places its 16 levels at theoretical normal quantiles so each bin holds equal probability mass—finer near zero, sparser in the tails—reducing quantization error whenever weights match that distribution.
- **Double quantization**: Blockwise quantization stores one scaling constant per block of weights. One FP32 constant per 64 weights adds $32 / 64 = 0.5\ \mathrm{bit}$ per parameter of metadata overhead. Double quantization quantizes the scaling constants themselves (e.g., to FP8 with a second-level scale), saving roughly $0.37\ \mathrm{bit}$ per parameter in the paper's measurements—substantial at tens of billions of parameters.
- **Paged optimizers**: Transient memory spikes—often triggered by unusually long sequences—can abruptly crash training. Paged optimizers use NVIDIA Unified Memory to migrate optimizer states automatically between GPU VRAM and CPU RAM during spikes, trading occasional transfer overhead for resilience against OOM.

One nuance is crucial: **QLoRA does not train the model in 4-bit.** Three precisions operate simultaneously—the frozen base resides in memory as NF4, is dequantized on the fly to a compute dtype such as BF16 for matrix multiplication, and passes gradients into high-precision (BF16, FP16, or FP32) LoRA weights and optimizer states. Because on-the-fly dequantization adds work, QLoRA targets memory reduction rather than faster wall-clock speed than standard LoRA.

## Implementation and inference deployment

### A minimal PyTorch LoRA linear layer

Stripped of distributed and quantization boilerplate, a standard LoRA linear layer takes around twenty lines of PyTorch:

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
        nn.init.zeros_(self.B.weight)  # A keeps default Kaiming uniform init
        self.scale = alpha / r

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lora_out = self.B(self.A(self.dropout(x)))
        return self.base(x) + self.scale * lora_out
```

Writing `self.B(self.A(x))` instead of forming `B.weight @ A.weight` first uses matrix associativity, $(BA)x = B(Ax)$: projecting down to $r$ and back up avoids materializing a dense $d_{\mathrm{out}} \times d_{\mathrm{in}}$ matrix on every training step.

### Configuring LoRA and QLoRA with PEFT

In practice, Hugging Face `peft` and `bitsandbytes` handle module injection, 4-bit loading, and adapter serialization:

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
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    bias="none",
)

model = get_peft_model(base_model, lora_config)
model.print_trainable_parameters()

# Saves only adapter_config.json + adapter_model.safetensors
model.save_pretrained("./lora_adapter")
```

For standard LoRA, drop `quantization_config` and `prepare_model_for_kbit_training` and load the base model in BF16. Paged optimizers (such as `paged_adamw_32bit`) are configured separately in the trainer's `TrainingArguments`.

### Dynamic adapter serving versus merging weights

Once training finishes, deployment splits into two patterns. Keeping the adapter **unmerged** preserves $y = W_0 x + \frac{\alpha}{r} BAx$ at inference: multiple applications share one frozen base, swap lightweight adapters per request, and update tasks independently, at the cost of a small extra bypass computation and adapter-aware serving infrastructure.

When latency matters most, disabling dropout makes the entire bypass strictly linear, so distributivity folds it directly back into the base weights:

$$
W_{\mathrm{merged}} = W_0 + \frac{\alpha}{r} B A
$$

Calling `model.merge_and_unload()` in PEFT exports a plain linear model with zero extra inference branch overhead. For QLoRA, note that floating-point updates cannot simply be added onto raw 4-bit codes; the reliable workflow merges the adapter into a matching high-precision base model, verifies output quality, and then re-quantizes for serving if required.

## Where LoRA sits in the fine-tuning landscape

### SFT, alignment, RAG, and other PEFT methods

SFT, LoRA, DPO, and RAG are often compared side by side, yet they operate along orthogonal axes. **SFT, DPO, PPO, and GRPO** define the training objective and supervision signal—for causal LM SFT, the loss remains next-token cross-entropy, typically masking prompt and padding positions with `labels = -100` (PyTorch's ignore index) so gradients apply only to assistant responses. **LoRA and QLoRA** define which parameters get updated without changing the loss function, so they compose freely into Full SFT, LoRA SFT, QLoRA SFT, or LoRA DPO and GRPO.

**RAG and LoRA** likewise complement rather than replace each other. RAG supplies fast-changing, verifiable external knowledge (policies, live prices, source citations) without retraining; LoRA internalizes response formats, domain conventions, tone, and tool-calling behavior. Many production systems pair RAG for fresh context with LoRA to teach the model how to use that context reliably.

Within parameter-efficient fine-tuning (PEFT), LoRA's inference ergonomics explain its dominance. Classic bottleneck **Adapter Tuning** inserts small nonlinear modules in series, which cannot be merged away at inference; **Prompt Tuning** and **Prefix Tuning** prepend learnable virtual tokens or attention key/value prefixes, consuming sequence or attention budget and likewise remaining separate at serving time. LoRA adds neither context length nor merged inference latency. (Note the naming overlap: Hugging Face calls saved LoRA weights a `LoRA Adapter` in the generic sense, distinct from classic series Adapter Tuning.)

### Notable LoRA variants

Three concise extensions address specific edge cases of standard LoRA:

- **rsLoRA (Rank-Stabilized LoRA)**: Replaces $\alpha / r$ with $\alpha / \sqrt{r}$ (`use_rslora=True` in PEFT), preventing the scaling factor from over-damping updates at larger ranks so higher-$r$ adapters train stably and utilize their added capacity.
- **DoRA (Weight-Decomposed LoRA)**: Decomposes weight updates into a trainable scalar magnitude vector and a low-rank directional component (`use_dora=True`), narrowing the behavioral gap between LoRA and full fine-tuning.
- **AdaLoRA**: Rather than assigning one uniform $r$ across every layer and projection, dynamically reallocates the rank budget during training based on measured importance so more critical modules receive higher rank.

## Practical pitfalls during training

Understanding the equations is only half the story; real fine-tuning runs usually succeed or fail on data hygiene, evaluation design, and debugging discipline.

**Falling training loss does not guarantee better task performance.** Before training, scrub private data, deduplicate examples, check train/test leakage, ensure long sequences do not truncate target answers, and verify that training and inference share the exact same chat template. Even with clean data, dropping cross-entropy loss only shows the model fits the training objective—it can mask overfitting or objective mismatch. Prove LoRA's value against clear baselines (raw base model, prompt engineering, RAG, LoRA, and RAG + LoRA) using task-grounded metrics such as JSON validity, entity-level F1, tool-execution success rate, or unit-test Pass@k.

**Freezing the base model does not prevent catastrophic forgetting.** Even though $W_0$ never changes on disk, inference evaluates $W_0 + \Delta W$, and aggressive low-rank shifts can easily overwrite general habits—making every reply sound like customer support or forcing ordinary conversation into rigid JSON. Standard mitigations include mixing a share of general instruction data into the training set, moderating learning rate, epochs, and $r$, using early stopping, and tracking general benchmarks alongside domain metrics.

**When fine-tuning seems to have no effect, debug along the signal chain.** First check `model.print_trainable_parameters()` to verify `target_modules` actually matched the model's layer names. Next inspect trainable gradient norms right after `loss.backward()` and before zeroing gradients (keeping in mind that $\nabla_A = 0$ on step 1 is expected). Confirm the optimizer registered the adapter weights, verify `labels` are not all `-100`, and check that inference actually loads the intended adapter checkpoint. Finally, run a small-data overfit test on 20–30 clean samples: if the run cannot memorize a tiny set, the fault lies in data formatting, masking, or gradient wiring rather than model capacity.

## References

- Edward J. Hu et al., [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685) (ICLR 2022) and [microsoft/LoRA](https://github.com/microsoft/LoRA)
- Tim Dettmers et al., [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314) (NeurIPS 2023)
- Soufiane Hayou et al., [The Impact of Initialization on LoRA Finetuning Dynamics](https://arxiv.org/abs/2406.08447) (NeurIPS 2024)
- Damjan Kalajdzievski, [A Rank Stabilization Scaling Factor for Fine-Tuning with LoRA](https://arxiv.org/abs/2312.03732) (rsLoRA)
- Shih-Yang Liu et al., [DoRA: Weight-Decomposed Low-Rank Adaptation](https://arxiv.org/abs/2402.09353) (ICML 2024)
- Qingru Zhang et al., [AdaLoRA: Adaptive Budget Allocation for Parameter-Efficient Fine-Tuning](https://arxiv.org/abs/2303.10512) (ICLR 2023)
- Hugging Face documentation: [PEFT LoRA](https://huggingface.co/docs/peft/en/package_reference/lora), [Quantization guide](https://huggingface.co/docs/peft/en/developer_guides/quantization), [TRL SFTTrainer](https://huggingface.co/docs/trl/en/sft_trainer), and [Model memory anatomy](https://huggingface.co/docs/transformers/en/model_memory_anatomy)
- Sebastian Raschka, [Practical Tips for Finetuning LLMs Using LoRA](https://magazine.sebastianraschka.com/p/practical-tips-for-finetuning-llms)
