---
title: What changes in full fine-tuning?
description: Starting from an over-budget shopping mistake, trace cross-entropy, gradients, and memory costs—and separate what SFT changes from what full fine-tuning opens up.
date: 2026-12-27
lang: en
translationKey: full-fine-tuning
series: Large language models
study: true
---

The shopper has a **15.50 yuan** budget and accepts either of two baking molds. The product currently open costs 19 yuan, the second one has not even been checked yet, and the agent is about to click **Buy now**.

Adding a reminder to the prompt might make it go back in this session. The harder question is what it takes for the model to choose to go back on its own in a fresh conversation, once that reminder is gone.

## What survives a conversation?

At bottom, a language model assigns probabilities to whatever comes next. A tool call is just another sequence of tokens, so in this context `buy_now` and `prev_page` are simply two competing continuations.

If we pair this page with a demonstrated `prev_page` action and train the model to put more probability mass on that continuation, we are doing **supervised fine-tuning** (SFT).

The word *full*, on the other hand, has nothing to do with the data format—it only specifies which parameters are allowed to move.

![On the left all connections can be trained. On the right the backbone is frozen and a narrow branch can change.](/images/notes/full-fine-tuning/en/neural-synapse-update.svg)

*Fig. 1 Red marks trainable connections: full fine-tuning opens the entire network, whereas LoRA opens only a small side branch.*

Write the initial weights as $W_0$ and the trained weights as $W$, so their difference is the parameter update $\Delta W$:

$$
W = W_0 + \Delta W
$$

In **full fine-tuning**, the optimizer is allowed to update every weight across the network—embeddings, attention projections, feed-forward layers, and normalization parameters alike—even if any individual weight happens not to move on a given step.

That separates two questions that often get conflated:

- **What provides the training signal?** SFT learns from demonstrations, whereas reinforcement learning can learn from an outcome reward at the end of an episode.
- **Which parameters are allowed to change?** Full fine-tuning opens the whole model, while LoRA freezes the base weights and learns a much smaller update alongside them.

My shopping project actually used **LoRA SFT**. Below, we will borrow one of its shopping trajectories and walk through what happens if we open all the weights instead.

### When all you have is ten thousand product manuals

When I first started reading about fine-tuning, "feed the model more domain data" sounded like a complete plan. Once you sit down to write the training script, though, you immediately have to answer a sharper question: **given a prefix, what exactly should the model predict next?**

Take a silicone mold manual and hide the temperature rating at the end of a sentence. Predicting the continuation teaches domain vocabulary and product specifications, using the same next-token objective as pre-training.

Running that objective on an existing base model is called **continued pre-training** (CPT). Even if the model reads "heat resistant to 230 degrees" ten thousand times, however, it still may not know which button to click when a search listing only shows a price range.

Organizing the data differently changes the skill being taught: feed in the shopper's request and the store page, and set the target to the demonstrated tool call. Training on paired instructions and good responses is a common form of SFT known as **instruction tuning**.

![An existing model can learn from domain text, demonstrations, preference pairs or interaction with a store.](/images/notes/full-fine-tuning/en/training-paths.svg)

*Fig. 2 The red path traces the stages used in the shopping project; the side branches correspond to other common sources of training signal.*

A supervisor can also judge rather than demonstrate—comparing a recording that overspent against one that went back to check the price, and marking which is better. Those preference pairs can be used directly in Direct Preference Optimization (DPO) or to train a reward model (RM).

When humans supply those rankings, we are in the territory of reinforcement learning from human feedback (RLHF); when another model scores outputs against a rubric, it becomes RLAIF. In a shopping simulator, the environment itself can verify whether an order exceeded the budget, so programmatic rules can serve as the reward—which is what I later learn from with GRPO.

Broadly, **post-training** refers to everything done after pre-training to shape capabilities and behavior, while **alignment** emphasizes bringing that behavior in line with human intent and constraints. Real projects mix and match these stages rather than running through every one of them.

When reviewing the **Interview** blocks below, I try to answer aloud for half a minute before opening the solution. Linked items adapt public interview collections (keeping their original company tags), while unlinked ones are my own exercises; the PDF prints every answer in full.

> **Interview 01** Can I choose between SFT and full fine-tuning? What can follow SFT?
>
> They are not mutually exclusive because they sit on two different axes: one chooses the training objective (demonstration cross-entropy, a preference loss, or an online reward), while the other chooses which parameters can update (the entire model versus a small adapter such as LoRA).
>
> Because those axes are independent, both full SFT and LoRA SFT are standard combinations. In the shopping project, I first imitate trajectories with LoRA SFT and then train a fresh LoRA adapter with online RL—what changes between the two stages is the data and learning signal, not the parameterization.
>
> [Adapted from interview reports · Alibaba](https://github.com/ninetyhe-90/ai-engineering-interview-questions-company-wise-zh-cn/blob/54e9baa6d7ae2f8ea2ca72fd75cef7d876da3374/README.md#L1564)

> **Interview 02** Prices change daily. Do I need continued pre-training, RAG or SFT?
>
> Start by replaying the failure to see whether the agent lacks information or fails to act on information it already has. If it does not know today's price, give it a live lookup tool; if it misses a returns policy buried in a long manual, fetch the relevant passage with RAG; if a short business rule changes often, test it in the prompt first.
>
> Only when the store page already displays the real price and the model still clicks the wrong button does it make sense to collect demonstrations for SFT. Extra epochs cannot manufacture a missing quote.
>
> [Adapted from interview reports · Alibaba](https://github.com/ninetyhe-90/ai-engineering-interview-questions-company-wise-zh-cn/blob/54e9baa6d7ae2f8ea2ca72fd75cef7d876da3374/README.md#L1572)

## Putting a number on the mistake

To keep the arithmetic manageable by hand, treat *Back* and *Buy* as two single choices (a real model generates each tool call one token at a time).

Suppose the model assigns only 20% probability to the right action, *Back*. Writing that probability as $p$, the cross-entropy loss at this position is:

$$
\ell = -\log p
$$

With natural logs, $-\log 0.2 \approx 1.61$. If the next checkpoint raises the probability of *Back* to 80%, the loss drops to $-\log 0.8 \approx 0.22$.

<study-example kind="loss"></study-example>

There is a small property worth checking: which improvement reduces the loss more—moving the right answer from 0.01 to 0.02, or from 0.4 to 0.8?

**They reduce it by the exact same amount.** Both changes double the probability, so both subtract $\log 2$ from the loss. When the model is confidently wrong in the low-probability tail, even a tiny absolute gain carries a large gradient signal.

### From raw scores to probabilities

What the model's final layer actually outputs is a vector of unnormalized scores called **logits**. Working backward from the example above: if *Back* scores 0 and *Buy* scores $\log 4$, taking exponentials gives 1 and 4, and Softmax normalizes them by their sum to produce $1/5$ and $4/5$—our 20% and 80%.

$$
p_i=\frac{e^{z_i-m}}{\sum_j e^{z_j-m}},
\quad m=\max_j z_j
$$

Subtracting the maximum $m$ keeps the calculation numerically stable. Adding 1,000 to every score leaves their relative preference unchanged, yet exponentiating directly would overflow; subtracting $m$ scales numerator and denominator by the same factor so the largest exponential is always 1.

In practice, training loops use log-softmax or a fused cross-entropy kernel directly, avoiding the precision loss of rounding a near-zero probability before taking its logarithm.

> **Interview 03** Two models answer 90 of the same 100 questions correctly. Do they have the same cross-entropy?
>
> Not necessarily. On a binary choice, raising the right answer's probability from 0.51 to 0.99 leaves accuracy untouched while dropping the loss from about 0.67 to 0.01; conversely, being overly confident on a mistake—pushing the right answer from 0.1 down to 0.001—adds roughly 4.61 to the loss.
>
> In a tool-calling agent, most tokens are structural formatting, while the decision that blows the budget may occupy only a handful of tokens. That is why I always track task success separately from mean cross-entropy.

### Why keep the store's reply in the input?

Written out step by step, a shopping episode alternates between several roles:

1. The shopper approves either mold, up to 15.50 yuan.
2. The agent searches, opens A, and selects a variant.
3. The store returns the actual price of A: 19 yuan.
4. The agent goes back, opens B, verifies 12 yuan, and buys it.

![A shopping transcript split into context and actions, above a four-stage loop from prediction to update.](/images/notes/full-fine-tuning/en/full-ft-loop.svg)

*Fig. 3 The top half shows which tokens contribute to the loss; the bottom half traces how the resulting error propagates back to the weights.*

Drop step 3 from the input and the agent has no reason to go back; ask the model to predict step 3 verbatim and it wastes capacity memorizing product IDs and page templates.

The standard fix in **action-only SFT** is to feed the full transcript as input while applying training targets only to the assistant's action tokens. Letting $T$ denote those supervised positions and $p_t$ the probability assigned to the target token at step $t$, the mean loss is:

$$
\mathcal L=-\frac{1}{|T|}\sum_{t\in T}\log p_t
$$

In code, every non-target position gets `labels` set to `-100` so cross-entropy skips it. Even so, the later probabilities $p_t$ still condition on the entire prefix, including that 19 yuan quote.

> As a quick sanity check, imagine replacing 19 with 14 in the input while leaving everything else untouched. The loss mask does not move by a single token, yet going back is no longer the only reasonable target.

### Does seeing the whole demonstration let the model peek ahead?

A tokenizer typically splits a single tool call across multiple tokens, and the chat template inserts role headers, line breaks, and turn boundaries between user, assistant, and tool turns. We can compress all of that into six cells to inspect the alignment.

![Inputs, unshifted labels and prediction targets. The assistant header predicts Back, which predicts the end of the turn.](/images/notes/full-fine-tuning/en/shift-and-mask.svg)

*Fig. 4 Focus on B: it sits in input cell four, so output cell three is responsible for predicting it.*

Writing the prompt and store pages together as $x$, an autoregressive model factors the full continuation $y_1,\ldots,y_n$ into a product of conditional probabilities:

$$
p(y\mid x)=\prod_{t=1}^n p(y_t\mid x,y_{<t})
$$

During training, every prefix $y_{<t}$ is taken straight from the ground-truth demonstration—a setup known as **teacher forcing**. Because all prefixes are known up front, a single forward pass computes losses across the entire sequence in parallel.

At inference time, however, the model has to condition on whatever it generated itself. Picking the wrong variant can lead to a store page it never saw during training. This mismatch between ground-truth training prefixes and self-generated test prefixes is called **exposure bias**.

Three masks with similar names show up in almost every training script, and keeping them distinct saves a lot of debugging:

- The **causal mask** stops each position from attending to future tokens, so the position predicting B cannot see B itself.
- A **padding mask** flags real tokens versus PAD filler; a 2D `attention_mask` usually carries this information while causality is enforced inside the model.
- A **loss mask** selects which positions contribute to cross-entropy, letting the model read a price quote without being graded on predicting it.

> **Interview 04** If the user's labels are -100, how does the model still know the budget?
>
> Because `-100` only lives in `labels` to tell cross-entropy to ignore those targets. The budget tokens remain intact inside `input_ids`, so later assistant positions attend to them normally.
>
> One practical pitfall here is label shifting: standard causal LMs shift logits and labels internally by one position. If you write a manual loss, align the first $T-1$ logits with the last $T-1$ labels—and make sure you do not pre-shift labels before passing them into a model that shifts them a second time.
>
> [Adapted from interview reports · Meituan](https://github.com/ninetyhe-90/ai-engineering-interview-questions-company-wise-zh-cn/blob/54e9baa6d7ae2f8ea2ca72fd75cef7d876da3374/README.md#L1770)

> **Interview 05** How can training leak answers despite a causal mask?
>
> A causal mask only blocks future tokens—it cannot hide shortcuts already sitting in the prefix. If a ground-truth answer, a reward field, or a judge-only product ID accidentally gets rendered into the current page, the model can read it legally and exploit it.
>
> The quickest check is to decode the exact token sequence fed to the model and inspect it directly, while also verifying that train and test splits do not share underlying tasks. A smoothly falling loss only proves the targets are predictable from the inputs you supplied.

### Packing two short orders into one window

Suppose one order takes 700 tokens and another takes 300. Padding each to 1,024 forces the model to process 2,048 positions, whereas **sequence packing** places both into a single window with just 24 padding tokens left over.

That speedup comes with a catch. If the first shopper has a 50 yuan budget and the second only has 15.50, letting the second conversation attend back across the boundary allows the model to confuse the two budgets.

Whenever examples must remain independent, pass explicit segment boundaries to a block-causal or variable-length attention kernel, reset position IDs per segment, and mask out next-token predictions across the boundary. Inserting an EOS token by itself does not sever attention mathematically.

> **Interview 06** How would you audit multi-turn SFT data without reading a mountain of JSON?
>
> Sample a trajectory with at least two tool responses, print the start and end indices of every supervised span, and decode those exact target tokens. Verify role headers, tool arguments, and stop tokens, and filter or fail any example whose valid target count is zero.
>
> If packing is enabled, turn off dropout, modify a price in the first packed order, and check whether the second order's logits move—under strict isolation they should stay bit-for-bit identical. Finally, inspect truncated long examples separately to confirm you are not slicing off the closing purchase or walk-away decisions.

When verifying templates and masks, I keep the [Hugging Face chat template guide](https://huggingface.co/docs/transformers/en/chat_templating) and the [MiniMind SFT walkthrough](https://github.com/Tongyun1/from-minimind-to-more/blob/8d1490bcae4e0bfd1fda1a4e195d9034f29fa048/%E7%AE%97%E6%B3%95%E7%AF%87%EF%BC%9AMinimind%E7%9A%84SFT.md) handy. The very first thing I check is whether training and inference open the assistant turn with the exact same token sequence.

## Following the error back to a single weight

The loss is a single scalar while the model has billions of weights, so how does the optimizer know which way to nudge any particular parameter?

Reduce the network to one weight $w$ controlling the score of *Back* via $z=wx$, fixing *Buy* at 0 and setting the input feature to $x=2$:

$$
p=\frac{e^z}{1+e^z}
$$

At $w=0$, both options start at 50%. Differentiating $-\log p$ with respect to $w$ by the chain rule gives:

$$
\frac{\partial\ell}{\partial w}
=(p-1)x=-1
$$

Because the derivative is negative, increasing $w$ slightly reduces the loss. One plain gradient descent step with learning rate $\eta=0.1$ updates the weight to:

$$
w'=w-\eta\frac{\partial\ell}{\partial w}=0.1
$$

Substituting back gives $z'=0.2$, nudging the probability of *Back* from 50% to roughly **55%**.

In a full network, **backpropagation** applies the same chain rule layer by layer in reverse. Doing so requires intermediate forward values—activations—which is why activation checkpointing trades extra compute during the backward pass to keep fewer of those tensors in memory.

### Why do unchosen tokens still get gradients?

Returning to the example where *Back* had probability 0.2, suppose the target is token $k$. Expanding the cross-entropy in terms of raw logits (omitting the numerical shift for clarity):

$$
\ell=-z_k+\log\sum_j e^{z_j}
$$

When we differentiate with respect to any score $z_i$, the first term contributes $-1$ only when $i=k$, while the second term involves every token in the vocabulary and differentiates to its own probability $p_i$:

$$
\frac{\partial\ell}{\partial z_i}
=p_i-\mathbf 1[i=k]
$$

Here the two gradients are $-0.8$ and $+0.8$: stepping against the gradient pushes *Back* up and *Buy* down simultaneously. The $p-1$ factor in the one-weight calculation above is simply the target entry of this vector.

> **Interview 07** What happens to the loss if I add 10 to every logit? Can you see it in the gradient?
>
> The loss does not change because Softmax is invariant to adding a constant across all logits. You can see the same invariance directly in the gradient: summing $p_i - \mathbf 1[i=k]$ across all $i$ gives $1 - 1 = 0$, meaning the directional derivative along the all-ones vector is identically zero.
>
> That makes a cheap sanity check whenever you implement a custom backward pass for standard single-label cross-entropy.

### Reading the training loop

The pencil-and-paper example used plain gradient descent, whereas real LLM training typically uses AdamW to adapt each parameter's step size from its gradient history. Assuming a causal LM and batches whose labels are already masked:

```python
from torch.optim import AdamW

model.train()
model.requires_grad_(True)
opt = AdamW(model.parameters(), lr=2e-5)

for ids, mask, labels in dataloader:
    opt.zero_grad(set_to_none=True)
    loss = model(
        input_ids=ids,
        attention_mask=mask,
        labels=labels,
    ).loss
    loss.backward()
    opt.step()
```

- `model(...)` runs the forward pass and computes the loss measuring how far the prediction sits from the target.
- `backward()` fills in the gradients showing how each weight affects that loss.
- `step()` applies the actual parameter update (a quick debugging trick is to comment out `step()` and confirm the loss stops changing on the same batch).

Notice that the decision to run full fine-tuning happens **before** the loop, in the setup lines that unfreeze the model and build `AdamW`. Freeze the base model and pass only adapter parameters to the optimizer, and the body of the loop barely changes at all.

### What AdamW remembers across batches

Suppose one trajectory mistakenly buys A over budget, and the next misses an affordable A. Following only the current batch's gradient makes the weights whipsaw back and forth.

Stochastic gradient descent (SGD) steps directly along the current batch gradient, and Momentum smooths it with a running average of past directions. Adam adds a second tracker: **how large are the gradients this parameter typically receives?**

Denoting the step-$t$ gradient by $g_t$, both running averages update elementwise:

$$
\begin{aligned}
m_t&=\beta_1m_{t-1}+(1-\beta_1)g_t\\
v_t&=\beta_2v_{t-1}+(1-\beta_2)g_t^2
\end{aligned}
$$

The first moment $m_t$ keeps the sign, while the second raw moment $v_t$ squares first and averages afterward—people often loosely call it variance, though it never subtracts the squared mean.

![With alternating signs, the running direction oscillates. The running mean of squares approaches one.](/images/notes/full-fine-tuning/en/adam-moments.svg)

*Fig. 5 Direction tracking on the left, magnitude scale on the right; both red curves start from zero.*

Because both buffers initialize at zero, early estimates are biased toward zero. With a first gradient of 2 and standard $\beta_1=0.9,\ \beta_2=0.999$, we get $m_1=0.2$ and $v_1=0.004$; bias correction rescales them back to 2 and 4:

$$
\hat m_t=\frac{m_t}{1-\beta_1^t},\qquad
\hat v_t=\frac{v_t}{1-\beta_2^t}
$$

AdamW then divides the corrected direction by the square-root scale, multiplies by the learning rate $\eta$, and applies decoupled weight decay with coefficient $\lambda$:

$$
\begin{aligned}
u_t&=\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}\\
w_t&=(1-\eta\lambda)w_{t-1}-\eta u_t
\end{aligned}
$$

Ignoring the tiny $\epsilon$, $u_1$ on that first step is nearly 1: even though the raw gradient was 2, the adaptive step size is close to a single learning rate. From the second step onward, gradient history starts shaping the updates.

> **Interview 08** Where do L2 regularization and AdamW weight decay part ways?
>
> Adding $\lambda\|w\|^2/2$ to the loss adds $\lambda w$ to the gradient. In plain SGD, expanding the step yields the exact same multiplicative shrinkage factor $1-\eta\lambda$.
>
> Inside Adam, however, that extra $\lambda w$ term enters both moment estimates and gets rescaled by $\sqrt{\hat v_t}$, distorting the decay strength. AdamW decouples shrinkage from the adaptive moments altogether, as written out in the [PyTorch AdamW documentation](https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html).

> **Interview 09** Can a weight change after a step with an all-zero gradient?
>
> Yes. Existing momentum can continue moving the weight, and AdamW weight decay still shrinks it. There is also an important implementation difference between a zero-filled gradient tensor and `grad=None`: standard PyTorch AdamW skips parameters with `grad=None`, but still steps on an explicit zero tensor.
>
> Whenever I verify that a module is genuinely frozen, I check `requires_grad`, the optimizer parameter groups, and actual before-and-after weight differences. That same distinction comes back when verifying LoRA initialization.

### How many orders make up one update?

Suppose each GPU holds 2 trajectories per forward pass, 4 data-parallel workers process distinct batches, and we accumulate gradients over 8 microsteps before updating. The effective batch size is $2\times4\times8=64$ orders.

Here the factor of 4 specifically counts data-parallel replicas—if four GPUs split a single example via model parallelism, counting it four times would misstate the batch size.

**Gradient accumulation** sums gradients across successive backward passes without zeroing them or stepping early. Once the accumulation window finishes, global-norm gradient clipping caps the vector length at a threshold $c$:

$$
g\leftarrow g\,\min\left(1,\frac{c}{\|g\|_2+\epsilon}\right)
$$

This preserves the update direction while trimming oversized steps. If dynamic FP16 loss scaling is active, make sure gradients are unscaled before computing the norm and clipping.

> **Interview 10** Is averaging two microbatch losses equivalent to training them together?
>
> Not in general. Suppose one microbatch has 10 supervised tokens with mean loss 1, and the second has 90 supervised tokens with mean loss 3: averaging the two microbatch means gives 2, whereas pooling all 100 tokens gives 2.8.
>
> To match a true token-level average, sum the losses over valid tokens across the whole accumulation window and divide by the total valid token count, checking whether your distributed wrapper sums or averages gradients across ranks. Equal weight per example is also a valid objective, as long as it is chosen intentionally.

A learning rate scheduler shapes step sizes over the run: warmup ramps the rate from near zero so early optimizer statistics and newly added weights can settle, and cosine decay tapers it down toward the end.

One easy mistake is configuring 100 warmup optimizer steps under 8-way gradient accumulation, yet calling `scheduler.step()` on every microbatch—which finishes warmup after roughly 13 real weight updates. Always verify what the x-axis of the learning rate plot actually counts.

> **Interview 11** Training suddenly produces NaN. Would you immediately lower the learning rate?
>
> No—first pinpoint where the very first non-finite value appears. If it starts at the input, check for empty label masks or malformed samples; if it overflows in the forward pass, inspect dtype, masks, and normalization layers; if it breaks during backward, log the unclipped gradient norm and loss scale; and if weights only turn NaN after `step()`, check the learning rate, optimizer state, and checkpoint loading.
>
> Saving the offending batch together with the pre-step state and replaying it locally finds the root cause much faster than tweaking four hyperparameters at once.

## How much memory does a 4 GB model need during training?

A 2B-parameter model stored in 2-byte BF16 occupies roughly 4 GB on disk. During training, however, the weights are only a small fraction of what sits on the GPU.

### What gets cut in half in half precision?

A floating-point number works like binary scientific notation: exponent bits control the dynamic range, while mantissa (fraction) bits control the resolution between neighboring values.

- **FP32** uses 1 sign bit, 8 exponent bits, and 23 fraction bits.
- **FP16** shrinks the exponent to 5 bits and keeps 10 fraction bits, capping its largest finite value at 65,504.
- **BF16** keeps all 8 exponent bits of FP32 but leaves only 7 fraction bits—wide range, coarser spacing.

Consider writing 1.0001 back into a BF16 weight. The next representable value above 1 is $1+2^{-7}=1.0078125$, so round-to-nearest wipes out that small update completely.

That is why many mixed-precision implementations maintain an FP32 master copy of the weights: small updates accumulate cleanly at high precision, while the lower-precision copy accelerates the forward pass.

> **Interview 12** Both formats use two bytes. Why is loss scaling more common with FP16?
>
> FP16's narrow exponent range leaves small gradients prone to underflowing to zero. Loss scaling multiplies the loss by a large factor before backpropagation so gradients stay representable, then divides them back down before clipping and stepping; dynamic scaling can also skip steps with non-finite gradients and back off the scale factor automatically.
>
> BF16 matches FP32's exponent range and rarely needs loss scaling, though its coarse mantissa still causes rounding error—sensitive reductions, normalizations, and optimizer states often stay in FP32, and hardware/kernel support still needs checking.
>
> [Adapted from interview reports · Meituan](https://github.com/ninetyhe-90/ai-engineering-interview-questions-company-wise-zh-cn/blob/54e9baa6d7ae2f8ea2ca72fd75cef7d876da3374/README.md#L1758)

### Persistent model and optimizer state

Under a common mixed-precision layout, each parameter takes 2 bytes for the working weight, 2 bytes for the gradient, 4 bytes for the FP32 master copy, and 4 bytes each for AdamW's first and second moments:

$$
2+2+4+4+4=16\ \mathrm{B}
$$

Those last two terms are the easiest to overlook, yet they are what let AdamW separate a steady gradient direction from an occasional spike.

At 16 bytes per parameter (in decimal GB), persistent model state alone comes to about **32 GB for 2B, 112 GB for 7B, and 144 GB for 9B**. Dropping the master copy, changing gradient precision, or sharding states will shift those numbers accordingly.

![Two stages of LoRA shopping training and a comparison of static model state at two model sizes.](/images/notes/full-fine-tuning/en/full-ft-vs-lora-shopping.svg)

*Fig. 6 The bars on the right count static model state only; the left side outlines the two-stage LoRA pipeline used in the shopping project.*

### Can four 24 GB GPUs train a 7B model together?

Dividing 112 GB across four GPUs looks like 28 GB each, which is already tight—and in standard Distributed Data Parallel (DDP), it does not divide at all because **every worker keeps a full copy**.

Each GPU processes a different batch and synchronizes gradients with an all-reduce during the backward pass. Throughput scales with the number of cards, while the per-GPU static model state stays at roughly 112 GB.

![Moving from DDP to ZeRO stage three partitions optimizer state, then gradients, then parameters across four GPUs.](/images/notes/full-fine-tuning/en/zero-shards.svg)

*Fig. 7 Follow a single GPU down each column: a component's footprint starts dividing by four only when its cell turns red.*

Splitting the 16 bytes into weights (2), gradients (2), and master weight plus moments (12), the [three stages of ZeRO](https://arxiv.org/abs/1910.02054) reduce persistent memory per GPU step by step:

1. **ZeRO-1** shards optimizer state: $(2+2+12/4)\times7=49$ GB.
2. **ZeRO-2** also shards gradients: $(2+14/4)\times7=38.5$ GB.
3. **ZeRO-3** shards parameters as well: $16\times7/4=28$ GB.

Even at ZeRO-3, four 24 GB GPUs cannot hold a 7B model under these assumptions, and a 14B model would push unsharded state to roughly 224 GB. Doing this back-of-the-envelope budget before renting GPUs saves a lot of trial and error.

> **Interview 13** What if each GPU has 32 GB? Does the 28 GB estimate guarantee a successful step?
>
> Still no. That 28 GB covers static shards only: during computation, ZeRO-3 typically all-gathers a layer's full weights before using them and reduce-scatters the gradients afterward, and activations, communication buffers, and temporary tensors all stack on top of the baseline.
>
> In practice, I run a single longest training example and log peak memory after forward, backward, and the first optimizer step (since some optimizers lazily allocate state on step one). If memory is still tight, CPU offload can buy headroom at the expense of host-device transfer overhead.
>
> [Adapted from interview reports · Topic index](https://github.com/ninetyhe-90/ai-engineering-interview-questions-company-wise-zh-cn/blob/54e9baa6d7ae2f8ea2ca72fd75cef7d876da3374/README.md#L310)

### What each parallelism strategy actually splits

**Data parallelism** (DP) splits the batch across workers. Full-sharding frameworks such as PyTorch FSDP additionally shard parameters, gradients, and optimizer states across ranks, following the same idea as ZeRO-3.

**Tensor parallelism** (TP) splits individual layers across multiple GPUs—for example, partitioning a wide linear projection by columns and synchronizing outputs to match the next layer's layout.

**Pipeline parallelism** (PP) places earlier and later layers on different devices. While GPU 1 processes microbatch 2, GPU 2 can process microbatch 1, leaving idle gaps—pipeline bubbles—at the start and end of each schedule.

> **Interview 14** Eight GPUs, TP of 2, PP of 2, microbatch size 3 and four accumulation steps. How large is one update?
>
> With only these three parallelism dimensions, one full model replica spans $2\times2=4$ GPUs, leaving a data-parallel degree of 2. Each optimizer update therefore processes $3\times2\times4=24$ distinct examples.
>
> Because some frameworks subdivide a batch further into pipeline microchunks, it is always worth checking how the config defines batch size—or simply tagging examples with unique IDs and counting how many distinct IDs enter one step.

### Dynamic memory that grows with sequence length

Static state is only half the story. Consider a 20,000-token sequence with a vocabulary of about 248,000 tokens. Materializing FP32 logits for every token at every position consumes:

$$
20{,}000\times248{,}000\times4\ \mathrm B
$$

That comes to **19.84 GB** (about 18.5 GiB) for the logits tensor alone, before counting intermediate activations, temporary workspaces, or allocator caching.

That explains a surprising number in the [upstream training record](https://github.com/LHY-dlut/shopping-agent-budget-recovery/blob/97411333bd5b9b75049f668251a1a37d23a54c0c/upstream/README.en.md), where a LoRA SFT run over 448 examples still peaked at 89 GiB on a single GPU. The 448 is the dataset size, not a batch size—the peak came from long-context dynamic tensors.

When an OOM hits, the stage where it fails narrows down the fix:

- **At model load**: revisit base precision, quantization, or model sharding.
- **On long sequences**: lower the per-GPU microbatch size and combine gradient accumulation with activation checkpointing.
- **Only during validation**: check whether the evaluation code materializes full logits unnecessarily, and switch to a fused cross-entropy kernel if only the loss is needed.

Truncating sequences also cuts memory immediately, but always inspect what gets cut off—trimming a shopping transcript right after the price check discards the very switch decision you want the model to learn.

### Double the context, quadruple one specific cost

With ten positions, causal self-attention compares $1+2+\cdots+10=55$ token pairs; doubling the length to twenty jumps to 210 pairs.

In standard dense self-attention with head dimension $d$ and causal mask $M$, each head computes:

$$
\begin{aligned}
S&=\frac{QK^\top}{\sqrt d}+M\\
O&=\operatorname{softmax}(S)V
\end{aligned}
$$

Because $S$ has shape $L\times L$, materializing it takes $O(L^2)$ memory per head, whereas the vocabulary logits above scale linearly with $L$.

[FlashAttention](https://arxiv.org/abs/2205.14135) avoids writing $S$ to main GPU memory by tiling $K$ and $V$ into fast on-chip SRAM, updating each row's running maximum, normalization denominator, and weighted sum block by block. Whenever a new tile raises a row's maximum, the accumulated sums are rescaled to the updated reference.

It is the exact same max-subtraction trick used for stable Softmax earlier, except the reference point updates online as tiles stream through.

> **Interview 15** Does FlashAttention make attention linear?
>
> No—it is important to separate FLOPs, peak memory, and memory traffic. Dense attention still computes $O(L^2)$ pairwise interactions, so the arithmetic stays quadratic. What FlashAttention eliminates is repeatedly reading and writing the full $L\times L$ score and probability matrices to HBM, cutting intermediate memory footprint and memory bandwidth overhead.
>
> It computes the same exact attention up to floating-point accumulation order. Activation checkpointing is an orthogonal trade-off that recomputes forward tensors during backward; even with both enabled, large-vocabulary logits can still dominate peak memory on their own.
>
> [Adapted from interview reports · Meituan](https://github.com/ninetyhe-90/ai-engineering-interview-questions-company-wise-zh-cn/blob/54e9baa6d7ae2f8ea2ca72fd75cef7d876da3374/README.md#L1760)

> **Interview 16** Why don't we keep a growing KV cache during training as we do in generation?
>
> Autoregressive decoding adds a tiny number of tokens per step, so caching keys and values for the old prefix avoids recomputing them repeatedly. Standard teacher forcing processes the entire sequence in parallel, and the next step brings both a brand-new batch and freshly updated weights, leaving nothing useful to reuse.
>
> Forward activations saved for backpropagation serve a completely different purpose from inference prefix caching. When debugging training memory, verify `use_cache` is disabled and inspect which tensors autograd actually saves for backward.

## When is full fine-tuning worth it?

Before opening all the weights, I start with a small controlled check: can LoRA cleanly overfit a few dozen verified demonstrations? If not, the bottleneck is almost certainly in the chat template, label masking, or gradient flow—multiplying trainable parameters by a hundred will not recover targets that were masked out.

If the model fits the small set easily yet still picks the wrong item on unseen pages, break down the errors by case. Did the training demonstrations ever show two unaffordable options? Did the same pair of products appear under different budgets with different correct actions?

Only once the data genuinely covers those branches—and expanding LoRA's rank and target layers still hits a capacity ceiling—does full fine-tuning earn a head-to-head comparison, tracked alongside compute cost and regression checks on general skills.

Getting the agent to prefer *Back* over *Buy* may well require many weights to move together. **The real question is how many independent directions of change those weights actually need.**

That is what [LoRA and QLoRA](/en/notes/lora/) works out next. If you want to jump straight to evaluating buying, switching, and walking away, head to the [shopping agent study](/en/notes/shopping-rl/).

### Why fine-tuning can break familiar skills

Suppose an agent improves from 6/10 to 9/10 on ten new orders, while slipping from 9/10 to 6/10 on ten older ones. The combined score stays flat at 75%, hiding both shifts completely.

Repeated gradient updates on a narrow task can erode prior capabilities, a failure mode known as **catastrophic forgetting**. To catch it early, split old skills into clear slices—general QA, tool syntax, routine purchases, and tight-budget cases—and replay the exact same inputs before and after training.

> **Interview 17** How do you distinguish overfitting from forgetting? What would you change?
>
> Watch how matched validation sets move: if training performance on the new task keeps climbing while in-distribution validation worsens, suspect overfitting; if new-task validation improves while older capabilities drop under identical evaluation conditions, suspect forgetting. Both frequently happen at the same time.
>
> To mitigate them, compare lower learning rates, fewer epochs, replay mixtures containing older tasks, and narrower sets of trainable layers, using both new and old metrics for early stopping. With LoRA you can always detach the adapter to recover the base model, but the attached model can still suffer regression on old tasks.
>
> [Adapted from interview reports · Topic index](https://github.com/ninetyhe-90/ai-engineering-interview-questions-company-wise-zh-cn/blob/54e9baa6d7ae2f8ea2ca72fd75cef7d876da3374/README.md#L304)

> **Interview 18** The fine-tuned assistant calls the same tool repeatedly. Where do you start?
>
> Freeze the inputs, decoding settings, and model checkpoint, then decode the full sequence around role boundaries and stop tokens. If stop tokens were left unsupervised, the model may simply not know when to finish; conversely, if the training demonstrations were full of repeated searches, it may have learned that habit faithfully.
>
> Next, swap the tool output in the history for a clear success page. If the loop still persists, verify that tool results actually enter the context and that stopping actions are supervised. Only after ruling out data and formatting do I vary sampling settings alone to separate decoding artifacts from model behavior.
>
> [Adapted from interview reports · Meituan](https://github.com/ninetyhe-90/ai-engineering-interview-questions-company-wise-zh-cn/blob/54e9baa6d7ae2f8ea2ca72fd75cef7d876da3374/README.md#L1773)

> **Interview 19** What does the SFT loss optimize? If it keeps falling while shopping accuracy stalls, which checkpoint wins?
>
> Here SFT minimizes mean negative log-likelihood over the assistant's target tokens. When loss keeps falling while task success stalls, break validation trajectories down by stage—formatting, search, variant selection, budget checking, and stopping—because getting sharper on frequent syntax tokens easily lowers average cross-entropy even when rare high-stakes branches have not improved at all.
>
> Pick checkpoints using pre-defined validation metrics and hard guardrails (such as an upper bound on overspending), and keep an independent blind set strictly for final reporting rather than iterating on it to pick winners.
>
> [Adapted from interview reports · DiDi](https://github.com/ninetyhe-90/ai-engineering-interview-questions-company-wise-zh-cn/blob/54e9baa6d7ae2f8ea2ca72fd75cef7d876da3374/README.md#L1627)

## Write it from memory

All three snippets below run on CPU with plain PyTorch. Predict the output of each one before running it.

### Triggering an exponential overflow

```python
import torch

def stable_softmax(z):
    z = z.float()
    m = z.amax(dim=-1, keepdim=True)
    a = (z - m).exp()
    return a / a.sum(-1, keepdim=True)

z = torch.tensor([1000., 1001.])
p = stable_softmax(z)
torch.testing.assert_close(
    p, z.softmax(-1)
)
```

Calling `z.exp()` directly on these values produces two infinities, whereas subtracting the maximum yields probabilities near 0.269 and 0.731. Adding 10 to both entries should leave the assertion passing.

### Tracing gradients without built-in cross-entropy

```python
def action_ce(logits, labels):
    scores = logits[:, :-1].float()
    targets = labels[:, 1:]
    use = targets.ne(-100)
    if not use.any():
        raise ValueError("empty target")
    lp = scores[use].log_softmax(-1)
    idx = targets[use].unsqueeze(1)
    return -lp.gather(1, idx).mean()

labels = torch.tensor([
    [-100, -100, -100, 1, 0, -100]
])
z = torch.zeros(1, 6, 2)
z.requires_grad_()
loss = action_ce(z, labels)
loss.backward()
active = z.grad.abs().sum(-1).ne(0)
print(round(loss.item(), 4))
print(active[0].nonzero().flatten())
```

Expect **0.6931** and indices **2 and 3**. Only two positions incur a direct prediction loss, though upstream embeddings and attention weights still receive gradients flowing back through them.

Try setting every label to `-100` as well—raising an explicit error is far safer than letting an empty-target batch slip silently through training.

### Zero gradient vs. no gradient

```python
from torch.optim import AdamW

w = torch.nn.Parameter(torch.ones(1))
opt = AdamW([w], lr=0.1,
            weight_decay=0.1)
w.grad = torch.zeros_like(w)
opt.step()
print(round(w.item(), 2))

opt.zero_grad(set_to_none=True)
opt.step()
print(round(w.item(), 2))
```

Both prints return **0.99**: weight decay ran on the first step despite the zero gradient, whereas the second step skipped the parameter because `grad` was `None`. What changes if `set_to_none` is switched to `False`?

## Ten minutes before an interview

<study-review></study-review>

- **Minutes 1–2.** Walk from the [two axes](#ask-01) to [when retrieval beats training](#ask-02), keeping one concrete case where fine-tuning is unnecessary.
- **Minutes 3–5.** Sketch the [label shift](#ask-04), derive the [cross-entropy gradient](#ask-07), and explain the [accumulation denominator](#ask-10).
- **Minutes 6–8.** State your assumptions up front for [half precision](#ask-12), [per-GPU sharded state](#ask-13), and [long-context peaks](#ask-15).
- **Final two minutes.** Sanity-check your evaluation plan against [forgetting](#ask-17) and [falling loss with flat task success](#ask-19).

### Explain it aloud

**30 seconds.** Use the 19-yuan quote to distinguish SFT, full fine-tuning, and LoRA. Check whether a listener can tell which term describes the training signal and which two describe trainable parameters.

**Two minutes.** Start from a demonstration of going back and trace it through chat templating, label shifting, cross-entropy, backpropagation, and weight updates. If interrupted, explain why changing an ungraded 19-yuan quote to 14 yuan still changes the gradient.

**Three minutes.** Suppose someone wants to full fine-tune a 7B model on four 24 GB GPUs. Begin with the 16-byte assumption, walk down through ZeRO-3, propose a workable alternative, and state the trade-off it introduces.

**Five minutes.** Given a dataset containing only successful orders, design an evaluation that proves the agent actually checks prices—covering the same product under different budgets, different products under the same budget, regression on old skills, and a blind test set—and name the result that would make you abandon your hypothesis.

## Further reading

- In [PyTorch's cross-entropy documentation](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html), trace how `ignore_index` interacts with the mean-loss denominator.
- [Hugging Face's memory breakdown](https://huggingface.co/docs/transformers/en/model_memory_anatomy) catalogs costs beyond static model state; try re-running the 2B estimate with a different gradient precision.
- The [project's SFT recipe](https://github.com/LHY-dlut/shopping-agent-budget-recovery/blob/97411333bd5b9b75049f668251a1a37d23a54c0c/upstream/docs/sft.md) outlines a three-stage curriculum—check how many times the earliest examples are revisited across stages.
