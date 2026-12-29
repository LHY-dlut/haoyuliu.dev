---
title: What changes in full fine-tuning?
description: A shopping agent is about to spend 19 yuan on a 15.50 yuan budget. Follow one correction from a probability to a gradient, then count the bytes needed to train the whole network.
date: 2026-12-27
lang: en
translationKey: full-fine-tuning
series: Large language models
study: true
---

The shopper has **15.50 yuan** to spend on a baking mold. Either of two models will do. The one on screen costs 19 yuan. Nobody has checked the other one yet.

The agent is about to press **Buy now**.

I can add a reminder to the prompt telling it to go back. What would it take for the agent to make that choice tomorrow, in a fresh conversation, after I remove the reminder?

## What survives a conversation?

A language model assigns probabilities to what comes next. A tool call is a sequence of tokens too. At this point in the conversation, `buy_now` and `prev_page` lead to very different outcomes.

Pair the page with a teacher's example of going back. Train the model to assign more probability to the teacher's continuation in this context. That is **supervised fine-tuning**, or SFT.

Where does the word *full* come in?

![On the left all connections can be trained. On the right the backbone is frozen and a narrow branch can change.](/images/notes/full-fine-tuning/en/neural-synapse-update.svg)

*Fig. 1 Red marks trainable connections. Full fine-tuning opens the entire network. LoRA opens a small branch.*

Call the initial parameters $W_0$ and the trained parameters $W$. Write their difference as $\Delta W$.

$$
W = W_0 + \Delta W
$$

In **full fine-tuning**, the optimizer can adjust embeddings, attention projections, feed-forward weights and normalization parameters throughout the network. An individual weight may stay put on a particular step.

It helps to keep two questions separate.

- **Where does the signal come from?** SFT uses demonstrations. Reinforcement learning can use a reward at the end of an episode.
- **Which parameters can change?** Full fine-tuning opens the whole model. LoRA freezes the base and learns a smaller update.

My shopping project used **LoRA SFT**. For the next few minutes, borrow one of its shopping scenarios and imagine opening all the weights.

### Suppose all I have is ten thousand product manuals

“Feed the model more data” sounded like a training plan until I sat down to write the script. After a particular prefix, **what should the model predict?**

Stop a description of a silicone mold just before its temperature rating. Predicting what comes next is the familiar language modeling objective from pre-training.

Starting with an existing model and reading more domain text this way is called **continued pre-training** (CPT). The model might see “heat resistant to 230 degrees” ten thousand times without learning which button to press when the listing gives a price range.

Change the data. Give it the request and the store page, followed by a teacher's tool call. Training on instructions paired with good responses is a common form of SFT called **instruction tuning**.

![An existing model can learn from domain text, demonstrations, preference pairs or interaction with a store.](/images/notes/full-fine-tuning/en/training-paths.svg)

*Fig. 2 Follow the red path to trace the shopping project. The two side roads lead to other kinds of training data.*

A teacher can also compare two recordings. One agent exceeds the budget. The other goes back to check a price. The teacher picks the better of the two. That gives us a preference pair for Direct Preference Optimization (DPO) or for training a reward model (RM).

Human judgments are a common starting point for reinforcement learning from human feedback (RLHF). A model judging against a rubric can supply AI feedback (RLAIF). Here the store itself can tell whether the agent overspent. I use GRPO to learn from checks like that.

**Post-training** covers ways to change a model's capabilities and behavior after pre-training. **Alignment** describes the goal of bringing that behavior closer to people's intentions and constraints. A project can combine several paths or skip some altogether.

I try to answer each interview question aloud first. Linked questions adapt a public collection of interview reports, with company labels taken from that collection. The rest are my own exercises. The PDF includes every answer.

> **Interview 01** Can I choose between SFT and full fine-tuning? What can follow SFT?
>
> Draw two axes. One describes the objective, such as cross-entropy on demonstrations, a preference loss or an online reward. The other describes the parameters allowed to change, from all the weights to a few small matrices.
>
> Both full SFT and LoRA SFT make sense. The shopping agent first imitates trajectories with LoRA. A fresh adapter then learns through online interaction. The training signal and the data have changed.
>
> [Adapted from interview reports · Alibaba](https://github.com/ninetyhe-90/ai-engineering-interview-questions-company-wise-zh-cn/blob/54e9baa6d7ae2f8ea2ca72fd75cef7d876da3374/README.md#L1564)

> **Interview 02** Prices change daily. Do I need continued pre-training, RAG or SFT?
>
> Replay the failure. Give the agent a live tool for today's price. For a returns policy buried in a long manual, use retrieval-augmented generation (RAG) to fetch the relevant passage. A short rule that changes frequently is worth trying in the prompt.
>
> If the page already shows the real price and the agent keeps pressing the wrong button, collect demonstrations. More epochs cannot supply a missing quote.
>
> [Adapted from interview reports · Alibaba](https://github.com/ninetyhe-90/ai-engineering-interview-questions-company-wise-zh-cn/blob/54e9baa6d7ae2f8ea2ca72fd75cef7d876da3374/README.md#L1572)

## Put a number on the mistake

For a pencil-and-paper example, treat *Back* and *Buy* as two individual choices. A real model generates each call one token at a time.

Suppose the model gives the correct choice, *Back*, a probability of just 20%. Call it $p$. The cross-entropy loss at this position is

$$
\ell = -\log p
$$

Using natural logs, $-\log 0.2 \approx 1.61$. Raise the probability to 80% and the loss falls to $-\log 0.8 \approx 0.22$.

<study-example kind="loss"></study-example>

Which change cuts the loss more, going from 0.01 to 0.02 or from 0.4 to 0.8?

**They tie.** Both double the probability, so both subtract $\log 2$ from the loss. Even a tiny absolute gain can count for a lot when the model was confidently wrong.

### Where did the probability come from?

The model produces raw scores called **logits**. Suppose Back scores 0 and Buy scores $\log 4$. Their exponentials are 1 and 4. Softmax divides each by the sum, giving $1/5$ and $4/5$. There is our 20%.

$$
p_i=\frac{e^{z_i-m}}{\sum_j e^{z_j-m}},
\quad m=\max_j z_j
$$

Why subtract the largest score? Add 1,000 to both scores. Their relative strength stays the same, but exponentiation can overflow. Subtracting the maximum multiplies numerator and denominator by the same factor. The largest exponential is now exactly 1.

In training I use log-softmax or a fused cross-entropy operation. Rounding a tiny probability to zero before taking its logarithm would be expensive.

> **Interview 03** Two models answer 90 of the same 100 questions correctly. Do they have the same cross-entropy?
>
> In a binary choice, moving the correct probability from 0.51 to 0.99 leaves accuracy unchanged and cuts the loss from about 0.67 to 0.01. Moving it from 0.1 to 0.001 on a mistake adds about 4.61 to that loss.
>
> A tool call has many formatting tokens. The decision that breaks a budget may take only a few. I track order success separately from mean loss.

### Why keep the store's reply?

Read the transcript as alternating voices.

1. The shopper approves either mold, up to 15.50 yuan.
2. The agent searches, opens A and selects a variant.
3. The store reports the actual price of A, 19 yuan.
4. The agent goes back, opens B, verifies 12 yuan and buys it.

![A shopping transcript split into context and actions, above a four-stage loop from prediction to update.](/images/notes/full-fine-tuning/en/full-ft-loop.svg)

*Fig. 3 Read the top row for the positions that count toward the loss. Read the bottom row for how the error reaches the weights.*

Remove the third line and the agent loses its reason to go back. Ask the agent to reproduce the entire line and it spends part of training predicting product IDs and page formatting.

**Action-only SFT** keeps the full transcript in the input and sets training targets only on the assistant's actions.

Collect those target positions in a set $T$. If $p_t$ is the probability of the teacher's token given the preceding context, the mean loss is

$$
\mathcal L=-\frac{1}{|T|}\sum_{t\in T}\log p_t
$$

Positions with `labels` set to `-100` are skipped in this average. The probabilities at later positions still depend on the 19 yuan quote.

> Change 19 to 14 in the input. Is going back still the only sensible demonstration? The mask can stay exactly the same while the best target changes.

### Does seeing the whole demonstration give away the answer?

A tokenizer may split one action into several tokens. The chat template also adds role headers, newlines and turn boundaries. Let's compress all that into six cells.

![Inputs, unshifted labels and prediction targets. The assistant header predicts Back, which predicts the end of the turn.](/images/notes/full-fine-tuning/en/shift-and-mask.svg)

*Fig. 4 Follow B. It occupies input cell four, but output cell three has to predict it.*

Write the request and the page as $x$. A complete reply $y_1,\ldots,y_n$ factors into conditional probabilities.

$$
p(y\mid x)=\prod_{t=1}^n p(y_t\mid x,y_{<t})
$$

During training the previous tokens $y_{<t}$ come from the demonstration. This is **teacher forcing**. All the prefixes are known in advance, so one forward pass can train many positions in parallel.

At inference the model has to live with its own choices. Pick the wrong variant and the next page might be one it never encountered in training. The gap between training prefixes and self-generated prefixes is called **exposure bias**.

Three masks play different roles here.

- The **causal mask** prevents a position from reading the future. The position predicting B cannot see B itself.
- A **padding mask** marks real input positions. A 2D `attention_mask` often carries this information. Causality is handled inside the model.
- A **loss mask** decides which targets count. The model can read a quote without having to predict it.

> **Interview 04** If the user's labels are -100, how does the model still know the budget?
>
> The ignored value lives in the labels. The budget tokens remain in the input, where later assistant positions can attend to them.
>
> A typical causal LM shifts internally. In a manual loss, align the first $T-1$ logits with the last $T-1$ labels. Shifting the labels yourself and passing them through a second internal shift puts the target two positions ahead.
>
> [Adapted from interview reports · Meituan](https://github.com/ninetyhe-90/ai-engineering-interview-questions-company-wise-zh-cn/blob/54e9baa6d7ae2f8ea2ca72fd75cef7d876da3374/README.md#L1770)

> **Interview 05** How can training leak answers despite a causal mask?
>
> The mask only blocks the future. An answer key, a reward field or a judge-only product ID rendered into the current page is already in the visible prefix.
>
> Decode the actual model input. Then check whether train and test share task sources. A beautiful loss curve tells me the targets were predictable given those inputs.

### Two short orders in one context window

Pad a 700-token order and a 300-token order to 1,024 each and the model processes 2,048 positions. **Packing** them into one window leaves only 24 padding positions.

The first shopper has 50 yuan. The second has 15.50. If the second conversation can attend to the first, the model might borrow the wrong wallet.

For independent examples, pass segment boundaries to a block-causal or variable-length attention implementation. Check position IDs and next-token targets across the join. An EOS marker by itself cannot cut an attention edge.

> **Interview 06** How would you audit multi-turn SFT data without reading a mountain of JSON?
>
> Take an example with two tool results. Print the start and end of each supervised span and decode its targets. Verify roles, arguments and stop tokens. Count valid targets and reject empty examples.
>
> With dropout off, alter the first packed order and compare the second order's logits. They should be insensitive to that edit if isolation is required. Inspect truncated examples separately so the training set still teaches how to finish.

I keep the [chat template guide](https://huggingface.co/docs/transformers/en/chat_templating) and [MiniMind SFT walkthrough](https://github.com/Tongyun1/from-minimind-to-more/blob/8d1490bcae4e0bfd1fda1a4e195d9034f29fa048/%E7%AE%97%E6%B3%95%E7%AF%87%EF%BC%9AMinimind%E7%9A%84SFT.md) nearby. My first check is whether training and deployment start the assistant turn with the same tokens.

## Follow the error back to one weight

The loss is a single number. A model has billions of parameters. How does the optimizer decide which way to move one of them?

Give *Back* a score $z=wx$ and fix the score for *Buy* at zero. Let the input feature be $x=2$ so we can do the arithmetic by hand.

$$
p=\frac{e^z}{1+e^z}
$$

At $w=0$ the two choices are equally likely. Differentiate $-\log p$ with respect to $w$. The chain rule gives

$$
\frac{\partial\ell}{\partial w}
=(p-1)x=-1
$$

The negative derivative tells us that increasing $w$ a little should reduce the loss. Take one plain gradient descent step with learning rate $\eta=0.1$.

$$
w'=w-\eta\frac{\partial\ell}{\partial w}=0.1
$$

Now $z'=0.2$. The probability of going back has moved from 50% to about **55%**. That is what one update left behind.

A network applies the chain rule backward through many layers. This is **backpropagation**. It needs intermediate values, or activations, from the forward pass. Activation checkpointing saves a subset and recomputes others on demand.

### Why do unchosen words receive gradients?

Go back to the example in which Back had probability 0.2. Let the teacher choose token $k$. Rewrite the loss in terms of the scores.

$$
\ell=-z_k+\log\sum_j e^{z_j}
$$

The first term contributes $-1$ only at $i=k$. Every token enters the denominator in the second term. Its derivative with respect to each score is the corresponding probability.

$$
\frac{\partial\ell}{\partial z_i}
=p_i-\mathbf 1[i=k]
$$

The two gradients are $-0.8$ and $+0.8$. A step against the gradient lifts Back and lowers Buy. The $p-1$ in the one-weight calculation is the first component of this vector.

> **Interview 07** What happens to the loss if I add 10 to every logit? Can you see it in the gradient?
>
> Softmax is invariant to a common shift, so the loss stays fixed. Sum the gradient components. The probabilities sum to 1, the indicator subtracts 1 and the result is zero. The directional derivative along the all-ones vector vanishes.
>
> That is a cheap test of a hand-written backward pass for this single-label cross-entropy.

### Read the training loop

We used gradient descent on paper. The code uses AdamW, which adjusts the step for each parameter using its gradient history. Assume a causal language model and batches with the action labels already masked.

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

- `model(...)` runs the forward pass and measures the error.
- `backward()` computes how the loss responds to changes in the parameters.
- `step()` writes the update. Try leaving out that line and running the same batch again.

The choice to do full fine-tuning is made **before** the loop. Freeze the base and give the optimizer only the adapters and almost all of the loop can stay as written.

### What does AdamW remember between orders?

One order bought A above budget. The next passed up an affordable A. If I look only at the latest mistake, I might immediately push Buy back up.

Stochastic gradient descent (SGD) follows the gradient of the current batch. Momentum remembers earlier directions. Adam asks one more question. **How big are the gradients that this particular weight usually receives?**

Write the present gradient as $g_t$. All operations here are elementwise.

$$
\begin{aligned}
m_t&=\beta_1m_{t-1}+(1-\beta_1)g_t\\
v_t&=\beta_2v_{t-1}+(1-\beta_2)g_t^2
\end{aligned}
$$

The first moment $m$ retains the sign. The second raw moment $v$ squares first. Calling it the variance would miss the subtraction of the squared mean.

![With alternating signs, the running direction oscillates. The running mean of squares approaches one.](/images/notes/full-fine-tuning/en/adam-moments.svg)

*Fig. 5 Direction on the left, scale on the right. Both red curves start at zero.*

Starting at zero biases early estimates toward zero. Suppose the first gradient is 2 and $\beta_1=0.9,\ \beta_2=0.999$. Then $m_1=0.2$ and $v_1=0.004$. Bias correction restores them to 2 and 4.

$$
\hat m_t=\frac{m_t}{1-\beta_1^t},\qquad
\hat v_t=\frac{v_t}{1-\beta_2^t}
$$

Divide the corrected direction by the scale and apply the learning rate $\eta$. AdamW also decays the weight separately, with coefficient $\lambda$.

$$
\begin{aligned}
u_t&=\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}\\
w_t&=(1-\eta\lambda)w_{t-1}-\eta u_t
\end{aligned}
$$

Ignoring a tiny $\epsilon$, that first $u_1$ is close to 1. The raw gradient was 2 but the adaptive step is about one learning rate. From the next step on, history matters.

> **Interview 08** Where do L2 regularization and AdamW weight decay part ways?
>
> Adding $\lambda\|w\|^2/2$ to the loss adds $\lambda w$ to the gradient. For plain SGD, expansion gives the same shrinkage factor $1-\eta\lambda$.
>
> In Adam the extra gradient also enters the two moments and goes through adaptive scaling. AdamW moves shrinkage outside those estimates. Compare the [AdamW update](https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html).

> **Interview 09** Can a weight change after a step with an all-zero gradient?
>
> Yes. Old momentum can still push it and weight decay can still shrink it. A zero tensor and `grad=None` are different tests. Standard PyTorch AdamW skips the latter.
>
> To audit a freeze I inspect `requires_grad`, optimizer parameter groups and actual changes in the weights. This distinction will return when we initialize LoRA.

### How many orders make one update?

Suppose each GPU fits two trajectories, four data-parallel workers see different data, and we accumulate eight times. The effective batch size is $2\times4\times8=64$ orders.

The 4 counts data replicas. If four devices cooperate on the same example, counting it four times would inflate the batch.

**Gradient accumulation** adds gradients from successive backward passes. Keep gradients and weights in place until the window is complete. Then gradient clipping can limit the global norm to a threshold $c$.

$$
g\leftarrow g\,\min\left(1,\frac{c}{\|g\|_2+\epsilon}\right)
$$

The vector keeps its direction. Long vectors get shorter. When using dynamic FP16 loss scaling, unscale the gradient before this operation.

> **Interview 10** Is averaging two microbatch losses equivalent to training them together?
>
> Imagine 10 and 90 supervised tokens with mean losses of 1 and 3. The simple average is 2. The mean across all tokens is 2.8.
>
> To match a token mean, sum valid token losses and normalize by the valid count over the update window. Across devices, account for whether the framework sums or averages gradients. Equal weight per example is another legitimate objective if chosen explicitly.

A learning rate scheduler decides how far to move. Warmup gradually raises the rate as initial statistics and new parameters settle. Cosine decay makes the steps smaller later.

If warmup is specified as 100 optimizer steps, but the scheduler advances on every microbatch with eight-way accumulation, warmup ends after roughly 13 real updates. Read the horizontal axis first.

> **Interview 11** Training suddenly produces NaN. Would you immediately lower the learning rate?
>
> Find the first non-finite value. For bad inputs, check empty targets and unusual examples. For a forward overflow, inspect precision, masks and normalization. For backward failures, inspect the unclipped gradient norm and loss scale. If weights go bad only after the update, check the rate, optimizer state and checkpoint restore.
>
> Save the batch and pre-step state. Replaying it is much more informative than changing four settings together.

## How much memory does a 4 GB model need?

Two billion BF16 weights at two bytes each take about 4 GB. What else has to fit on the GPU?

### What gets cut in half in half precision?

Think of scientific notation. The exponent controls how far the point can move. The fraction controls how finely we can distinguish nearby values.

- **FP32** has eight exponent bits, 23 fraction bits and a sign bit.
- **FP16** has five exponent bits and ten fraction bits. Its largest finite value is 65,504.
- **BF16** keeps eight exponent bits and seven fraction bits. Its range is wide and its nearby ticks are farther apart.

Try writing 1.0001 back to a BF16 weight. The next representable number above 1 is $1+2^{-7}=1.0078125$. Rounding to nearest makes that hard-earned update disappear.

Some mixed-precision implementations keep a high-precision master weight for precisely this reason. Tiny updates can accumulate on the fine scale while a lower-precision copy handles the forward pass.

> **Interview 12** Both formats use two bytes. Why is loss scaling more common with FP16?
>
> The narrow exponent range makes small FP16 gradients vulnerable to underflow. Multiply the loss by a large factor, backpropagate the scaled gradients and divide them back down before clipping and stepping. Dynamic scaling can skip an update with non-finite gradients and lower the factor.
>
> BF16 has roughly the exponent range of FP32 and usually needs no such help. Rounding is still real. Sensitive reductions, normalization or state updates may require higher precision. Check hardware and kernel support too.
>
> [Adapted from interview reports · Meituan](https://github.com/ninetyhe-90/ai-engineering-interview-questions-company-wise-zh-cn/blob/54e9baa6d7ae2f8ea2ca72fd75cef7d876da3374/README.md#L1758)

### Parameters and optimizer state

Consider a mixed-precision setup with two bytes each for the model weight and gradient, four for an FP32 master copy, and two FP32 buffers for AdamW.

$$
2+2+4+4+4=16\ \mathrm{B}
$$

Those last two fours are easy to forget. The first moment tracks the direction of recent gradients. The second tracks a moving average of squared gradients. Together they let the optimizer respond differently to a persistent direction and an occasional spike.

That gives **32 GB at 2B, 112 GB at 7B and 144 GB at 9B** in decimal units. Gradient precision, master copies and state sharding all affect the estimate.

![Two stages of LoRA shopping training and a comparison of static model state at two model sizes.](/images/notes/full-fine-tuning/en/full-ft-vs-lora-shopping.svg)

*Fig. 6 The bars cover model state alone. The left side shows the two LoRA stages used in the shopping project.*

### Can four 24 GB GPUs train a 7B model together?

Split 112 GB among four people and each carries 28 GB. Standard Distributed Data Parallel (DDP) gives **each worker a full copy**.

Each replica reads different orders. All-reduce combines gradients so replicas update consistently. We can process more data, yet a single GPU still holds about 112 GB of model state.

![Moving from DDP to ZeRO stage three partitions optimizer state, then gradients, then parameters across four GPUs.](/images/notes/full-fine-tuning/en/zero-shards.svg)

*Fig. 7 Pick one GPU in each column and follow it down. Its share starts falling only when the cell turns red.*

Regroup the 16 bytes. Weights take 2, gradients take 2, and the master weight plus both moments take 12. Work through [the three stages of ZeRO](https://arxiv.org/abs/1910.02054) to get the persistent cost per GPU.

1. **ZeRO-1** partitions optimizer state. $(2+2+12/4)\times7=49$ GB.
2. **ZeRO-2** also partitions gradients. $(2+14/4)\times7=38.5$ GB.
3. **ZeRO-3** partitions parameters as well. $16\times7/4=28$ GB.

Under these assumptions even the third stage falls short. For 14B the unsharded state alone would reach about 224 GB. I like to do this calculation before renting the GPUs.

> **Interview 13** What if each GPU has 32 GB? Does the 28 GB estimate guarantee a successful step?
>
> A layer may temporarily all-gather its weights. Reduce-scatter can sum the gradients and give each worker its shard. Activations, communication buffers and temporary tensors all contribute to the peak.
>
> Run a longest example and measure forward, backward and the first update separately. Some optimizers allocate state only at the first step. CPU offload is another option if memory is tight, at the cost of transfers and waiting.
>
> [Adapted from interview reports · Topic index](https://github.com/ninetyhe-90/ai-engineering-interview-questions-company-wise-zh-cn/blob/54e9baa6d7ae2f8ea2ca72fd75cef7d876da3374/README.md#L310)

### What exactly did we split?

**Data parallelism** (DP) divides the orders. In full-shard mode, PyTorch FSDP can also partition parameters, gradients and optimizer states across processes, much like ZeRO-3.

**Tensor parallelism** (TP) lets several GPUs work on the same layer. They might multiply by different columns of a large matrix, then exchange or reduce results according to the layout of the next layer.

**Pipeline parallelism** (PP) places early and late layers on different devices. As the first device starts its second microbatch, the next device can process the first one. Idle slots while the pipeline fills and drains are called bubbles.

> **Interview 14** Eight GPUs, TP of 2, PP of 2, microbatch size 3 and four accumulation steps. How large is one update?
>
> Assuming only these three kinds of parallelism, four GPUs cooperate on each model replica. That leaves two data replicas. The update sees $3\times2\times4=24$ distinct examples.
>
> If a framework further splits an input batch into pipeline chunks, check its batch definition. Tag each example and count the IDs consumed by an update.

### What grows with the transcript?

Take 20,000 positions and a vocabulary of roughly 248,000 entries. Materialize an FP32 score for every word at every position and the logits alone take

$$
20{,}000\times248{,}000\times4\ \mathrm B
$$

That is **19.84 GB**, or about 18.5 GiB, before intermediate activations, workspaces and memory reserved by the allocator.

This helps explain a figure in the [upstream training record](https://github.com/LHY-dlut/shopping-agent-budget-recovery/blob/97411333bd5b9b75049f668251a1a37d23a54c0c/upstream/README.en.md). A LoRA SFT run on 448 examples peaked at 89 GiB on one GPU. The 448 counts the dataset, not a single batch.

When memory runs out, the timing is a useful clue.

- **At model load**, check the precision of the base, quantization and sharding.
- **On long examples**, try smaller microbatches, gradient accumulation and activation checkpointing.
- **During validation**, check whether the full logit tensor is being retained. A fused cross-entropy implementation can help when only the loss is needed.

A shorter context saves memory too. Inspect the final few lines first. Cut the transcript just after checking the price and you lose the very decision to switch products.

### Double the context. Which cost quadruples?

With ten price quotes, letting each position look back through itself requires $1+2+\cdots+10=55$ pairs. With twenty positions it takes 210.

A dense self-attention head compares queries $Q$ with keys $K$ and weights values $V$ by the resulting similarities. Let $d$ be the head dimension and $M$ the causal constraint.

$$
\begin{aligned}
S&=\frac{QK^\top}{\sqrt d}+M\\
O&=\operatorname{softmax}(S)V
\end{aligned}
$$

Both dimensions of $S$ are the sequence length $L$. Materializing it costs $L^2$ entries per head. The vocabulary logits we counted earlier grow linearly with $L$. These are separate expenses.

[FlashAttention](https://arxiv.org/abs/2205.14135) reads keys and values in tiles. For each row it maintains a maximum, a normalizer and a weighted sum. If a later tile contains a larger maximum, the old sums are rescaled.

That is the same trick as subtracting the maximum in stable softmax. Here the reference point can move while we read.

> **Interview 15** Does FlashAttention make attention linear?
>
> Separate arithmetic, storage and data movement. Dense attention still compares a quadratic number of position pairs. A tiled, fused implementation avoids repeatedly writing the full score and probability matrices to GPU memory. It reduces intermediate storage and memory traffic.
>
> It computes the same attention up to floating-point ordering. Activation checkpointing makes a separate trade, recomputing some forward values during backward. Even with both enabled, vocabulary logits can remain a bottleneck.
>
> [Adapted from interview reports · Meituan](https://github.com/ninetyhe-90/ai-engineering-interview-questions-company-wise-zh-cn/blob/54e9baa6d7ae2f8ea2ca72fd75cef7d876da3374/README.md#L1760)

> **Interview 16** Why don't we keep a growing KV cache during training as we do in generation?
>
> Autoregressive decoding adds a few new tokens at a time. Caching previous keys and values avoids recomputing the prefix. Ordinary teacher forcing processes the whole sequence in parallel. The next batch brings new inputs and possibly new weights.
>
> Saving activations for backward and reusing a prefix at inference serve different purposes. For a training memory problem, check `use_cache` and inspect the tensors saved for backward.

## Would I open all the weights?

I would start with a small controlled comparison. Can LoRA fit a few dozen clean demonstrations? If it cannot, I check templates, labels and gradients first. A hundred times more trainable parameters cannot recover a target that was masked out.

If the model fits the examples but keeps buying the wrong item on new pages, I inspect the errors. Did the demonstrations ever show two unaffordable items? Did the same pair appear under different budgets with different correct actions?

Once those cases are covered, I try increasing the rank and the set of adapted layers. If capacity still looks limiting, full fine-tuning becomes a useful comparison. I also measure cost and retest the original skills for forgetting.

Many weights may need to move together for the agent to prefer *Back* over *Buy*. **How many independent directions of change does that take?**

That is the question behind [LoRA and QLoRA](/en/notes/lora/). To see how I evaluated buying, switching and walking away, go straight to the [shopping agent study](/en/notes/shopping-rl/).

### Why did the model start missing familiar questions?

Imagine the agent goes from six correct answers to nine on ten new orders and from nine to six on ten old ones. Aggregate accuracy stays at 75%. The total conceals both changes.

Repeated updates on a new task can erode old skills. Severe degradation is called **catastrophic forgetting**. I keep separate sets for general questions, tool syntax, ordinary purchases and insufficient budgets, then replay matched inputs before and after training.

> **Interview 17** How do you distinguish overfitting from forgetting? What would you change?
>
> If new-task training performance keeps improving while matched validation deteriorates, suspect overfitting. If new-task validation improves and old capabilities erode under the same evaluation, suspect forgetting. Both can happen together.
>
> Compare lower rates, fewer epochs, replay of old examples and a smaller set of trainable layers. Consider both kinds of ability when early stopping. Removing LoRA can recover the base model, while the attached adapter can still degrade old tasks.
>
> [Adapted from interview reports · Topic index](https://github.com/ninetyhe-90/ai-engineering-interview-questions-company-wise-zh-cn/blob/54e9baa6d7ae2f8ea2ca72fd75cef7d876da3374/README.md#L304)

> **Interview 18** The fine-tuned assistant calls the same tool repeatedly. Where do you start?
>
> Fix inputs, decoding settings and model version. Decode role boundaries and termination tokens. A missing stop target can teach the model to keep writing. A dataset dominated by repeated searches can also teach repetition.
>
> Replace the tool result with a clear success page. If the loop continues, check whether the page reached the context and whether stopping was supervised. Then vary sampling alone to isolate decoding effects.
>
> [Adapted from interview reports · Meituan](https://github.com/ninetyhe-90/ai-engineering-interview-questions-company-wise-zh-cn/blob/54e9baa6d7ae2f8ea2ca72fd75cef7d876da3374/README.md#L1773)

> **Interview 19** What does the SFT loss optimize? If it keeps falling while shopping accuracy stalls, which checkpoint wins?
>
> Here we minimize mean negative log-likelihood over assistant targets. Break validation down by formatting, retrieval, variant choice, budget judgment and stopping. Better syntax alone can lower cross-entropy while rare critical decisions go nowhere.
>
> Define the main validation metric and unacceptable regressions, such as an overspending threshold, in advance. Choose the checkpoint on validation and reserve an independent blind set for the final report.
>
> [Adapted from interview reports · DiDi](https://github.com/ninetyhe-90/ai-engineering-interview-questions-company-wise-zh-cn/blob/54e9baa6d7ae2f8ea2ca72fd75cef7d876da3374/README.md#L1627)

## Write it from memory

Run the three snippets in order with PyTorch on a CPU. Predict each output before pressing Run.

### Make the exponential overflow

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

Directly computing `z.exp()` here produces two infinities. After subtracting the maximum, the probabilities are about 0.269 and 0.731. Add 10 to both scores and the check should still pass.

### Find the gradients without a built-in cross-entropy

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

Expect **0.6931** and indices **2 and 3**. Only two positions directly incur a prediction loss. Upstream embeddings and attention weights can still receive gradients through them.

Try setting every label to `-100`. I want an explicit failure here if the batch contains no target at all.

### Compare zero gradient with missing gradient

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

Both prints give **0.99**. Decay happened in the first step. The second skipped the parameter. What changes if you set `set_to_none` to `False`?

## Ten minutes before an interview

<study-review></study-review>

- **Minutes 1–2**. Explain the [two axes](#ask-01) and [when to retrieve](#ask-02). Give one counterexample to the need for training.
- **Minutes 3–5**. Draw the [label shift](#ask-04), derive the [loss gradient](#ask-07) and defend the [accumulation denominator](#ask-10).
- **Minutes 6–8**. State assumptions for [precision](#ask-12), [state per device](#ask-13) and [long-context peaks](#ask-15).
- **Final two minutes**. Test your evaluation against [forgetting](#ask-17) and [falling loss with flat order success](#ask-19).

### Explain it aloud

**30 seconds.** Use the 19-yuan quote to distinguish SFT, full fine-tuning and LoRA. Can a listener identify which term describes the training data and which two describe trainable parameters?

**Two minutes.** Start with a demonstration of going back. Walk through templating, shifting, cross-entropy, backward and the update. If interrupted, explain why changing an ignored quote to 14 yuan can change the gradient.

**Three minutes.** A friend has four 24 GB cards for a 7B model. Start with the 16-byte assumption. Work down to ZeRO-3, propose one feasible change and name its cost.

**Five minutes.** Given only successful orders, design a test of price checking. Include the same product with different budgets, new products at the same budget, a regression set and a blind evaluation. End with a result that would make you abandon your explanation.

## Further reading

- In [PyTorch's cross-entropy documentation](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html), follow `ignore_index` into the denominator of the mean loss.
- [Hugging Face's memory breakdown](https://huggingface.co/docs/transformers/en/model_memory_anatomy) covers costs beyond model state. Try redoing the 2B estimate with a different gradient precision.
- The [project's SFT recipe](https://github.com/LHY-dlut/shopping-agent-budget-recovery/blob/97411333bd5b9b75049f668251a1a37d23a54c0c/upstream/docs/sft.md) describes a three-stage curriculum. How many times does the model see the earliest examples?
