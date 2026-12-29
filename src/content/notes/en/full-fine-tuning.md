---
title: "What full fine-tuning actually rewires: from neural synapses to a shopping agent"
description: Using a real multi-step shopping RL project, neural schematics, and GPU memory math to explain how full fine-tuning works, why action-only masking matters, and when to switch to LoRA.
date: 2026-12-27
lang: en
translationKey: full-fine-tuning
series: Large language models
---

## Why a fluent model still stumbles when buying a baking mold

Drop a freshly pretrained `Qwen3.5-2B` into my `ShopSimulator` environment, and a revealing scene unfolds. Hand it a straightforward task—buy an approved baking mold under 15.5 yuan—and it happily writes an articulate paragraph of shopping advice like an armchair reviewer. Ask it to actually invoke `search_products`, open candidate product pages, notice that Option A costs 19 yuan over budget, and switch to the 12-yuan Option B, and it falls apart: on the `Final-200` benchmark, the raw pretrained baseline scores a stark **$0.0\%$** strict success rate (mean reward $-0.1105$).

The model is not struggling with language. Pretraining on vast corpora of web pages, books, and code has already shaped its ~2 billion floating-point weights ($W_0$) into a capable reader and writer. Its reflex, however, is to *continue plausible prose*, not to follow a strict tool protocol or verify real SKU prices before checking out.

Turning that general fluency into a dependable skill calls for **fine-tuning**: nudging $W_0$ along task gradients to $W = W_0 + \Delta W$. **Full fine-tuning** is the most direct version—unlocking **every single synaptic weight** from the first layer to the last so the entire network moves together.

![Full fine-tuning updates every synaptic edge in the neural network, whereas LoRA freezes the dense mesh and steers outputs through a narrow terracotta bottleneck.](/images/notes/full-fine-tuning/en/neural-synapse-update.svg)

*Figure 1: In neural-network terms, full fine-tuning lights up and rewrites every connection (left), whereas LoRA leaves the dense pretrained mesh silent and routes updates through a narrow low-rank shortcut (right).*

Figure 1 captures the contrast at a glance. Full fine-tuning is an all-hands overhaul where every edge receives gradients and optimizer states; LoRA bolts a lightweight steering bypass onto the highway while leaving the main lanes untouched.

## Slow-motion replay: inside one step of full fine-tuning

Tutorials often compress training into three abstractions—"forward, backward, step." Watching a single real shopping trajectory flow through the loop makes the mechanics concrete.

A multi-step shopping example is not a neat single-turn Q&A; it is an interleaved sequence of user demand, agent tool call (`search_products`), verbose product-page JSON returned by `ShopSimulator`, and the agent's final selection and purchase.

![One step of full fine-tuning on a multi-step shopping agent trajectory with action-only masking.](/images/notes/full-fine-tuning/en/full-ft-loop.svg)

*Figure 2: Cross-entropy loss applies exclusively to the agent's own actions; full fine-tuning then propagates gradients across every layer and rewrites all weights.*

Each training step executes four linked phases:

1. **Forward pass**: The trajectory flows through every Transformer layer, predicting the next token at every position while caching intermediate tensors (**activations**) in VRAM for the backward pass.
2. **Loss and action-only masking**: Cross-entropy measures how far predicted probabilities sit from the teacher's demonstration. One rule is non-negotiable for interactive agents: mask the user prompt and every `ShopSimulator` JSON observation with `labels = -100` (PyTorch's ignore index). The model reads the full page context yet incurs loss **only on its own actions**, learning decision policy rather than memorizing raw webpage JSON.
3. **Backpropagation**: Starting from the scalar loss, the chain rule walks backward from the final layer to the first, computing $\nabla_W = \frac{\partial \mathcal{L}}{\partial W}$ for **every weight** in the model.
4. **Optimizer step**: Modern LLM runs rely almost universally on **AdamW**, which acts like two personal bookkeepers per parameter—one smoothing gradient direction (first moment) and one scaling step size (second moment)—often paired with an FP32 master copy so small learning-rate steps are not rounded away in BF16.

Running this loop over 1,000 strict `Reward v3`-verified teacher trajectories lifts `Qwen3.5-2B` from `0.0%` baseline to `60.5%` strict success on the historical benchmark.

### The full fine-tuning loop in plain PyTorch

Without distributed wrappers, the core loop is disarmingly brief—every parameter stays trainable (`requires_grad = True`), and AdamW owns all of `model.parameters()`:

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

The code looks effortless; the GPU memory monitor tells the other half of the story.

## Two steep memory bills: how even a 2B model crowds a 96 GB GPU

Why does a 2B model (only ~4 GB in BF16) or a 7B model (~14 GB) blow past 24 GB or 80 GB GPUs under full fine-tuning?

Because those AdamW bookkeepers take real space. Under standard mixed-precision AdamW, **every trainable parameter statically reserves ~16 bytes**: 2 bytes for BF16 weights, 2 bytes for BF16 gradients (4 bytes if FP32), 4 bytes for FP32 master weights, and 8 bytes for AdamW first and second moments. Multiply by model size:

- **Qwen3.5-2B full FT**: $2\times 10^9 \times 16\ \mathrm{Bytes} \approx 32\ \mathrm{GB}$ static;
- **7B full FT**: $7\times 10^9 \times 16\ \mathrm{Bytes} \approx 112\ \mathrm{GB}$ static (already exceeding a single 80 GB or 96 GB card before activations);
- **Qwen3.5-9B full FT** (our planned scale-up): $9\times 10^9 \times 16\ \mathrm{Bytes} \approx 144\ \mathrm{GB}$ static, requiring multi-GPU ZeRO or FSDP.

![Two-stage shopping agent post-training pipeline and static memory comparison between full fine-tuning and LoRA at 2B and 9B scale.](/images/notes/full-fine-tuning/en/full-ft-vs-lora-shopping.svg)

*Figure 3: From SFT imitation to online GRPO refinement (left), and static states plus long-context activations on real hardware (right).*

The second bill—**long-context activations**—hurts even more in multi-step agents. Reading 6–10 turns of `ShopSimulator` pages routinely pushes single trajectories to `8,192–9,200+` tokens, and our GRPO rollout window runs to `4096 prompt + 8192 response = 12,288`. On a single 96 GB NVIDIA RTX 6000, even `Qwen3.5-2B` LoRA SFT (~4.2 GB static) peaked at **89 GiB** across 448 long trajectories. Adding ~28 GB of full-FT static states on top leaves zero breathing room on one card, and 9B full FT will not fit at all.

Full fine-tuning also multiplies storage: every specialized checkpoint (general shopping, budget recovery, customer support) is another full multi-gigabyte copy rather than a tiny swappable adapter on one shared base.

## Fitting SFT, full fine-tuning, LoRA, and GRPO onto one map

Separating two orthogonal questions keeps the jargon straight:

- **What teaches the model (stage / objective)**: **SFT** (Supervised Fine-Tuning) imitates verified teacher trajectories (`deepseek-v4-flash` filtered by `Reward v3`) via cross-entropy loss. **GRPO** (online reinforcement learning) lets the agent act inside `ShopSimulator`, sampling multiple rollouts per prompt and reinforcing boundary decisions with deterministic terminal rewards (`+1.0` in-budget purchase, `+0.8` verified abstention when both approved options exceed budget, `-1.0` over-budget purchase, `-0.2` premature stop after checking only one option).
- **Which parameters move (parameterization)**: Both SFT and GRPO can run with **full fine-tuning** or with **LoRA**.

In our actual pipeline, the two stages hand off cleanly: we run LoRA SFT first, **merge** the adapter into the base to produce a clean `SFT merged` checkpoint, and then attach a fresh LoRA adapter on top for `veRL` online GRPO.

## When to pay for full fine-tuning—and when to choose LoRA

Full fine-tuning remains the highest-capacity option when you have hundreds of thousands of clean examples and need a major shift away from pretraining (a new language, new modality alignment, or continued pretraining). On small curated datasets of hundreds or low thousands of examples, however, moving billions of free parameters makes memorization and **catastrophic forgetting** easy—which is why full fine-tuning demands tiny learning rates ($1\times 10^{-5}$ to $5\times 10^{-5}$).

And under either method, never silently truncate the answer tail of a long trajectory: in our shopping recovery set, 8 cross-product trajectories reached `8,391–9,225` tokens past the `8,192` window, so we filtered them out rather than slicing off the final purchase or abstention decision.

With full fine-tuning's mechanics and real costs clear, the next question is irresistible: how can updating less than $1\%$ of a model's weights steer it reliably on downstream tasks? Continue to [Understanding LoRA and QLoRA through low-rank updates](/en/notes/lora/) for the full story.

## References

- Hugging Face documentation: [Model Memory Anatomy](https://huggingface.co/docs/transformers/en/model_memory_anatomy) and [TRL SFTTrainer](https://huggingface.co/docs/trl/en/sft_trainer)
- Edward J. Hu et al., [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685) (ICLR 2022)
- ShopSimulator paper: [ShopSimulator: Evaluating Long-Horizon Shopping Agents](https://arxiv.org/pdf/2601.18225)
- Companion note: [Understanding LoRA and QLoRA through low-rank updates](/en/notes/lora/)
