---
title: "What full fine-tuning actually rewires: from neural synapses to a shopping agent"
description: A scannable, formula-backed walkthrough of full fine-tuning—neural mechanics, action-only masking, the 16-byte VRAM equation on a 96 GB GPU, and when to switch to LoRA.
date: 2026-12-27
lang: en
translationKey: full-fine-tuning
series: Large language models
---

## Why a fluent model still stumbles when buying a baking mold

Drop a raw pretrained Qwen3.5-2B into ShopSimulator and ask it to buy an approved baking mold under 15.5 yuan.

In plain chat it writes articulate shopping advice. Ask it to call `search_products`, verify variant prices, notice Option A costs 19 yuan over budget, and switch to the 12-yuan Option B—and it scores **$0.0\%$** strict success on Final-200 (mean reward $-0.1105$).

The model understands language fine; its reflex is simply *continuing plausible prose* rather than following a strict tool protocol. **Fine-tuning** nudges pretrained weights $W_0$ toward task-ready behavior:

$$
W = W_0 + \Delta W
$$

- $W_0$: frozen pretrained knowledge (~2B parameters)
- $\Delta W$: task update learned via gradient descent
- **Full fine-tuning**: unlocks **every single synaptic weight** across every layer so the entire network moves together

![Full fine-tuning updates every synaptic edge in the neural network, whereas LoRA freezes the dense mesh and steers outputs through a narrow terracotta bottleneck.](/images/notes/full-fine-tuning/en/neural-synapse-update.svg)

*Figure 1: Full fine-tuning lights up and rewrites every connection (left); LoRA keeps the dense mesh silent and steers outputs through a narrow low-rank bypass (right).*

> **One-line contrast**: full fine-tuning is an all-hands overhaul where every edge carries gradients and optimizer states; LoRA bolts a lightweight steering bypass onto a frozen highway.

---

## Slow-motion replay: inside one step of full fine-tuning

A multi-step shopping trace interleaves user demand, agent tool call, verbose catalog JSON, and final checkout.

![One step of full fine-tuning on a multi-step shopping agent trajectory with action-only masking.](/images/notes/full-fine-tuning/en/full-ft-loop.svg)

*Figure 2: Cross-entropy loss applies strictly to agent actions; full fine-tuning then propagates gradients across every layer and rewrites all weights.*

Each training step executes four linked beats:

**1. Forward pass (predict & cache)**

The sequence flows through every Transformer layer while caching intermediate **activations** in VRAM for backpropagation.

**2. Action-only loss masking (grade decisions, not catalog JSON)**

Over $85\%$ of a shopping trace is verbose ShopSimulator JSON. Setting prompt and observation `labels` to `-100` lets the model read full page context while incurring loss **solely on its own actions**.

**3. Backpropagation (layer-by-layer blame)**

The chain rule walks backward from the scalar loss, computing $\nabla_W = \frac{\partial \mathcal{L}}{\partial W}$ for **every weight** in the network.

**4. AdamW update (two bookkeepers per parameter)**

Mixed-precision AdamW stores two momentum buffers plus an FP32 master weight copy per trainable parameter so tiny updates do not vanish under BF16 rounding.

### The core loop in twenty lines of PyTorch

Without distributed wrappers, every weight stays trainable (`requires_grad = True`) and AdamW owns all of `model.parameters()`:

```python
import torch

# Full fine-tuning: unlock every layer and hand all weights to AdamW
for param in model.parameters():
    param.requires_grad_(True)

optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)

for batch in dataloader:
    optimizer.zero_grad()
    # Prompt and ShopSimulator JSON tokens in labels are masked to -100
    outputs = model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        labels=batch["labels"],
    )
    loss = outputs.loss        # 1 & 2. Forward pass + action-only loss
    loss.backward()            # 3. Backprop gradients for ALL weights
    optimizer.step()           # 4. AdamW overwrites every weight
```

Running this over Reward v3–verified teacher traces lifts Qwen3.5-2B from **$0.0\%$** to **$60.5\%$** strict success on historical Final-200.

---

## Two steep memory bills: how 2B still crowds a 96 GB GPU

### Bill 1: static parameter & optimizer states (16 bytes per parameter)

Under mixed-precision AdamW, **every trainable parameter statically reserves 16 bytes**:

$$
16\ \text{Bytes/param} = \underbrace{2\ \mathrm{B}}_{\text{BF16 weight}} + \underbrace{2\ \mathrm{B}}_{\text{BF16 grad}} + \underbrace{4\ \mathrm{B}}_{\text{FP32 master}} + \underbrace{8\ \mathrm{B}}_{\text{AdamW moments}}
$$

Multiply by parameter count:

- **Qwen3.5-2B full FT** → **~32 GB** static
- **7B full FT** → **~112 GB** static (already exceeds a single 80/96 GB card)
- **Qwen3.5-9B full FT** (planned scale-up) → **~144 GB** static, requiring multi-GPU ZeRO / FSDP

![Two-stage shopping agent post-training pipeline and static memory comparison between full fine-tuning and LoRA at 2B and 9B scale.](/images/notes/full-fine-tuning/en/full-ft-vs-lora-shopping.svg)

*Figure 3: Two-stage SFT → GRPO pipeline (left) and static states plus long-context activations on real hardware (right).*

### Bill 2: long-context activations & multi-checkpoint storage

Multi-step shopping runs stretch to 8K–9.2K tokens in SFT and 12,288 in GRPO.

- **Measured on one 96 GB RTX 6000**: even LoRA SFT (~4.2 GB static) peaked at **89 GiB** across 448 long traces—leaving zero room to add ~28 GB of full-FT static states on top.
- **Storage**: full FT duplicates multi-GB checkpoints per task, whereas LoRA shares one frozen base across lightweight adapters.

---

## Separating four terms: SFT, GRPO, full FT, and LoRA

These four labels live on **two orthogonal axes**:

**Axis 1 · What signal teaches the model (paradigm)**

- **SFT**: imitates verified teacher trajectories via next-token cross-entropy
- **GRPO**: runs live rollouts inside ShopSimulator and optimizes terminal rewards ($+1.0$ compliant buy, $+0.8$ verified abstain, $-1.0$ over-budget buy)

**Axis 2 · Which weights move (update mechanism)**

- **Full fine-tuning**: rewrites every weight in the model
- **LoRA**: freezes the base and trains low-rank bypass matrices

> **How our pipeline chains them**: LoRA SFT first teaches Qwen3.5-2B to shop → we **merge** the adapter into a clean SFT base → we attach a fresh LoRA adapter for online veRL GRPO.

---

## When to pay for full FT vs. when to switch to LoRA

- **Choose full FT** when you have hundreds of thousands to millions of samples and a major domain shift (new language, continued pretraining, new modality).
- **Choose LoRA** when curated data numbers in the hundreds or thousands (like our budget-recovery contrast pairs) or GPU memory is tight—full FT's excess capacity easily overfits small sets and triggers **catastrophic forgetting**, forcing conservative learning rates ($1\times 10^{-5}$ to $5\times 10^{-5}$).

> **Universal data rule**: filter overlong traces whole—**never truncate**. Eight cross-product recovery traces ran 8,391–9,225 tokens; slicing them at 8,192 would amputate the final `buy_now` or abstention decision.

Next in this series: [LoRA and QLoRA in practice](/en/notes/lora/) explains how modifying under $1\%$ of weights steers a giant model, and [From 0% to 90% blind accuracy: shopping-agent RL](/en/notes/shopping-rl/) walks through the complete SFT → GRPO → GiGPO pipeline.

## References

- Hugging Face docs: [Model Memory Anatomy](https://huggingface.co/docs/transformers/en/model_memory_anatomy), [TRL SFTTrainer](https://huggingface.co/docs/trl/en/sft_trainer)
- Edward J. Hu et al., [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685) (ICLR 2022)
- ShopSimulator paper: [ShopSimulator: Evaluating Long-Horizon Shopping Agents](https://arxiv.org/pdf/2601.18225)
- Companion notes: [LoRA and QLoRA in practice](/en/notes/lora/), [Shopping-agent RL end-to-end](/en/notes/shopping-rl/)
