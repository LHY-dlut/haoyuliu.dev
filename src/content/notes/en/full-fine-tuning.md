---
title: Understanding full fine-tuning from scratch through a shopping agent
description: A step-by-step introduction to model parameters, what happens inside one full fine-tuning step, GPU memory math, and how it fits a multi-step shopping RL project.
date: 2026-12-27
lang: en
translationKey: full-fine-tuning
series: Large language models
---

## Two basics first: what are parameters, and what does fine-tuning change?

When you first start working with large language models, "full fine-tuning" can sound intimidating. Strip away the jargon, and the core idea is straightforward.

**Model parameters** are simply the giant collection of floating-point weight matrices inside a neural network. The "2B" in `Qwen3.5-2B` means roughly two billion numbers; "7B" means seven billion; "9B" means nine billion. When you enter a prompt, the text is tokenized into integer IDs, turned into vectors, and passed through dozens of Transformer layers. Each layer multiplies activations by weight matrices $W$, runs attention and nonlinearities, and eventually predicts the probability distribution of the next token.

During **pretraining**, researchers tune those billions of numbers on massive corpora of web pages, books, and code until they settle at a strong general-purpose starting point, $W_0$. With $W_0$, the model reads fluently, writes code, and holds a conversation.

Yet general fluency is not the same as reliably executing a structured workflow. Take my own **budget-constrained multi-step shopping agent post-training project**: we want `Qwen3.5-2B` to shop inside `ShopSimulator`—calling `search_products`, opening product pages to verify specifications and real prices, switching to an approved cheaper alternative when the first option exceeds the budget, and abstaining with verified evidence only after checking that both approved options are over budget.

Drop the raw pretrained `Qwen3.5-2B` straight into `ShopSimulator`, and the gap is immediate. It can write polite shopping advice in prose, yet it fails to execute valid multi-step tool calls: on the `Final-200` benchmark, the raw baseline scores **$0.0\%$** strict success (mean reward $-0.1105$).

**Fine-tuning** takes a curated set of task examples and nudges those pretrained weights $W_0$ toward the target behavior, producing new weights:

$$
W = W_0 + \Delta W
$$

Here $\Delta W$ is the learned update. The word **full** in **full fine-tuning** is completely literal: **zero layers are frozen, and every single one of those billions of parameters is allowed to update.**

## What happens inside one step of full fine-tuning

Many tutorials breeze past "compute loss, backprop, update weights," leaving beginners unsure what is actually happening in GPU memory. Let us walk through a single training step on one shopping trajectory.

Suppose a user asks for a baking mold under 15.5 yuan, where two approved options cost 19 yuan and 12 yuan. A teacher model has already demonstrated a valid solution inside `ShopSimulator`. Formatted into one training sequence, the trajectory alternates between four kinds of segments: the user's request, agent action 1 (`search_products`), the JSON page returned by `ShopSimulator`, and agent action 2 (selecting the 12-yuan variant and buying).

![One step of full fine-tuning on a multi-step shopping agent trajectory with action-only masking.](/images/notes/full-fine-tuning/en/full-ft-loop.svg)

*Figure 1: On a multi-step shopping trajectory, cross-entropy loss is computed only on the agent's actions; full fine-tuning then backpropagates through the entire network and updates every weight.*

One training step consists of four linked stages:

1. **Forward pass**: The sequence runs through all layers using the entire weight set $W$, predicting the next token at every position. Along the way, the framework stores each layer's intermediate tensors—called **activations**—in GPU memory so gradients can be computed afterward.
2. **Loss and action-only masking**: Predicted probabilities are compared against the ground-truth tokens via cross-entropy loss. In interactive agent trajectories, one engineering rule is essential—**Action-only Masking**: set `labels = -100` (PyTorch's ignore index) on the user prompt and every `ShopSimulator` JSON observation. The model still reads the full context, yet loss applies exclusively to the agent's own tool calls and purchase decisions, so it learns how to act rather than memorizing raw webpage JSON.
3. **Backpropagation**: Starting from the scalar loss, the chain rule walks backward from the last layer to the first, computing the gradient $\nabla_W = \frac{\partial \mathcal{L}}{\partial W}$ for **every single weight** in the network—telling each number whether to move slightly up or down.
4. **Optimizer step**: Modern LLM training almost always uses **AdamW**, which tracks both a first moment (running average of gradients) and a second moment (running average of squared gradients) for every trainable parameter, then updates all weights using the learning rate $\eta$.

Repeating those four steps over 1,000 strict `Reward v3`-verified teacher trajectories (e.g., 800 train and 200 validation) transforms the raw `0.0%` `Qwen3.5-2B` baseline into an agent that searches, inspects options, and terminates reliably—jumping to `60.5%` strict success on the project's historical benchmark.

### Seeing the full fine-tuning loop in plain PyTorch

Without distributed wrappers, a minimal full fine-tuning loop takes only a handful of lines—every parameter keeps `requires_grad = True`, and AdamW manages all of `model.parameters()`:

```python
import torch

# Full fine-tuning: every weight stays trainable and goes to AdamW
for param in model.parameters():
    param.requires_grad_(True)

optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)

for batch in dataloader:
    optimizer.zero_grad()
    # User prompt & ShopSimulator JSON tokens in labels are set to -100
    outputs = model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        labels=batch["labels"],
    )
    loss = outputs.loss        # 1 & 2. Forward pass + action-only loss
    loss.backward()            # 3. Backprop gradients for ALL weights
    optimizer.step()           # 4. AdamW overwrites every weight
```

The code looks deceptively simple; the real bottleneck hides in the memory bill and deployment footprint.

## Why full fine-tuning is expensive: two bills from the shopping project

Beginners often ask: "A 2B model in BF16 is only about 4 GB on disk, and a 7B model is only 14 GB—why does full fine-tuning run out of memory on a 24 GB or even an 80 GB GPU?"

Because **weights are only a fraction of what sits in VRAM during training**. Under standard mixed-precision AdamW, every trainable parameter statically consumes four buckets of memory:

- **BF16 weights**: $2\ \mathrm{Bytes}$ for fast forward and backward compute;
- **BF16 gradients**: $2\ \mathrm{Bytes}$ to store $\nabla_W$ ($4\ \mathrm{Bytes}$ if gradients stay in FP32);
- **FP32 master weights**: $4\ \mathrm{Bytes}$, kept at high precision so tiny learning-rate steps do not vanish under BF16 rounding;
- **AdamW first and second moments**: $4 + 4 = 8\ \mathrm{Bytes}$.

Add them up, and **each trainable parameter takes roughly 16 bytes of static VRAM** (18 bytes with FP32 gradients). Plugging in concrete model sizes makes the scaling crystal clear:

- **Qwen3.5-2B full fine-tuning**: $2\times 10^9 \times 16\ \mathrm{Bytes} \approx 32\ \mathrm{GB}$ static;
- **7B full fine-tuning**: $7\times 10^9 \times 16\ \mathrm{Bytes} \approx 112\ \mathrm{GB}$ static (already larger than a single 80 GB or 96 GB GPU before activations);
- **Qwen3.5-9B full fine-tuning** (the project's planned scale-up): $9\times 10^9 \times 16\ \mathrm{Bytes} \approx 144\ \mathrm{GB}$ static, requiring multi-GPU sharding (ZeRO / FSDP).

![Two-stage shopping agent post-training pipeline and static memory comparison between full fine-tuning and LoRA at 2B and 9B scale.](/images/notes/full-fine-tuning/en/full-ft-vs-lora-shopping.svg)

*Figure 2: From SFT imitation to online GRPO refinement (left); on top of static parameter states, long-horizon trajectories create massive activation memory (right).*

The second bill is **intermediate activations**. Unlike short single-turn chats of a few hundred tokens, a 6-to-10-step shopping trajectory reading full `ShopSimulator` product pages routinely reaches `8,192` to `9,200+` tokens, and our GRPO window opens up to `4096 prompt + 8192 response = 12,288` tokens.

Activation memory grows sharply with sequence length and batch size. On our project's real hardware (a single 96 GB NVIDIA RTX 6000), even `Qwen3.5-2B` with LoRA SFT—whose static footprint is only ~4.2 GB—peaked at **89 GiB** across 448 long trajectories. Switching to full fine-tuning adds ~28 GB of static state right on top of that, leaving almost zero headroom on one card, and scaling to `Qwen3.5-9B` would not fit on a single GPU at all.

There is also a **storage and multi-task cost**. Full fine-tuning overwrites the entire checkpoint: maintaining separate models for general shopping, budget-recovery experiments, and customer support means storing and serving multiple full multi-gigabyte copies instead of sharing one base model.

## How SFT, full fine-tuning, LoRA, and GRPO fit together

It is easy to blur SFT, full fine-tuning, LoRA, and GRPO together. Mapping them onto the shopping project separates the two orthogonal axes cleanly:

- **Axis 1 — What signal teaches the model (stage / algorithm)**:
  - **SFT (Supervised Fine-Tuning)** learns by imitating demonstrations: we collect valid trajectories with `deepseek-v4-flash`, filter them with deterministic `Reward v3`, and train `Qwen3.5-2B` via cross-entropy loss to search, inspect specs, and buy.
  - **GRPO (Online Reinforcement Learning)** learns by trial and reward: once SFT establishes valid tool habits, online GRPO samples multiple rollouts per prompt inside `ShopSimulator` and uses deterministic terminal rewards (`+1.0` for buying an approved in-budget SKU, `+0.8` for verified abstention when both approved options exceed budget, `-1.0` for buying over budget, `-0.2` for stopping after checking only one option) to sharpen boundary decisions.
- **Axis 2 — Which weights get updated (parameterization)**:
  - Both SFT and GRPO can run with **full fine-tuning** (updating every weight) or with **LoRA** (freezing the base and updating low-rank bypasses).

In our actual shopping pipeline, the two stages chain together: we first run LoRA SFT on the demonstrations and **merge** the adapter into the base to create a clean `SFT merged` checkpoint, then attach a fresh LoRA adapter on top of that merged base for `veRL` online GRPO.

## When to choose full fine-tuning vs. LoRA

Full fine-tuning is not obsolete; it simply offers the **highest capacity ceiling at the highest cost**. Choosing between full fine-tuning and LoRA usually comes down to four practical trade-offs:

- **Dataset scale and domain shift**: When you have hundreds of thousands or millions of clean examples and need to teach a distribution far removed from pretraining (a new language, new modality alignment, or continued pretraining), full fine-tuning removes any low-rank capacity bottleneck.
- **Overfitting and forgetting on small data**: When curated data counts in the hundreds or low thousands (like our budget-recovery combinations), full fine-tuning's huge degrees of freedom make it easy to memorize examples and erode general reasoning (catastrophic forgetting). That is why full fine-tuning typically requires a much smaller learning rate ($1\times 10^{-5}$ to $5\times 10^{-5}$) than LoRA.
- **Data hygiene discipline**: Under either method, never silently truncate the answer at the end of a long trajectory. In our shopping project, 8 cross-product recovery trajectories ran `8,391–9,225` tokens—past the `8,192` window—so we filtered them out rather than slicing off the final purchase decision.
- **Hardware and serving constraints**: When VRAM is tight, trajectories are long, or multiple tasks must share one base model, parameter-efficient adaptation is the natural starting point.

With the mechanics and real costs of full fine-tuning laid out, the motivation for the next note is clear: continue to [Understanding LoRA and QLoRA through low-rank updates](/en/notes/lora/) to see how freezing $W_0$ and learning a low-rank bypass adapts a model with under $1\%$ trainable parameters.

## References

- Hugging Face documentation: [Model Memory Anatomy](https://huggingface.co/docs/transformers/en/model_memory_anatomy) and [TRL SFTTrainer](https://huggingface.co/docs/trl/en/sft_trainer)
- Edward J. Hu et al., [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685) (ICLR 2022)
- ShopSimulator paper: [ShopSimulator: Evaluating Long-Horizon Shopping Agents](https://arxiv.org/pdf/2601.18225)
- Companion note: [Understanding LoRA and QLoRA through low-rank updates](/en/notes/lora/)
