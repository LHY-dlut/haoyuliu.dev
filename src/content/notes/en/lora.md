---
title: LoRA and QLoRA in two small matrices
description: Can 131,072 trainable numbers steer a matrix with almost 17 million entries? Work through one forward pass, check two gradients in PyTorch and follow the adapter into deployment.
date: 2026-12-28
lang: en
translationKey: lora
series: Large language models
study: true
---

Back to [the shopping example](/en/notes/full-fine-tuning/). The budget is 15.50 yuan. The mold on screen costs 19. We want the agent to go back and inspect the alternative that costs 12.

Suppose we want to raise the score of *Back* and lower the score of *Buy*. Do we need to learn two independent rules?

Try computing a single number for how strongly the situation calls for another price check. Let that number raise one score and lower the other.

**One signal can move several outputs together.** That is a useful starting point for Low-Rank Adaptation, or LoRA.

## Follow one input through the branch

Write the input to a linear layer as a column vector $x$. The base weight $W_0$ does its usual work. A narrow branch runs alongside it. Add the results at the end.

$$
y=W_0 x+sB(Ax),\qquad s=\frac{\alpha}{r}
$$

![The same input flows through the frozen weight and two trainable matrices before the results are added.](/images/notes/lora/en/lora-architecture.svg)

*Fig. 1 Read the branch from right to left in the equation. A goes first, then B. The right panel shows how to merge the two paths for inference.*

Set the scale $s$ to 1. Take two inputs and two outputs. Set $x=(3,1)^\top$. These are illustrative numbers, with no claim that a real model stores a dedicated budget feature.

$$
A=\begin{bmatrix}1&-1\end{bmatrix},
\quad B=\begin{bmatrix}1\\-1\end{bmatrix}
$$

First, $Ax=3-1=2$. Two input numbers have become one. The width of that intermediate representation is the rank parameter $r$, here equal to 1.

Next, $B$ sends the 2 to both outputs.

$$
B(Ax)=\begin{bmatrix}2\\-2\end{bmatrix}
$$

If the base scores for *Back* and *Buy* were 1 and 3, they are now **3 and 1**. The ranking has flipped.

These are scores before softmax. They can be negative and need not sum to one.

### What freedom did we give up?

Can we give *Back* two extra points while leaving *Buy* unchanged?

With this $B$ fixed, whatever number $u$ comes out of $A$, the correction has the form $(u,-u)$. Our desired $(2,0)$ falls off that line.

Training can rotate the line by changing $B$. As long as $r=1$, though, the corrections for different inputs to this layer must all share one direction.

### How many independent opinions do I need?

Try two users. The first cares about price, the second about dispatch time. If I want corrections of $(2,-2)$ and $(1,1)$ on these two inputs, one line is too narrow.

There is a small trap here. If these two numbers are all the logits of a binary classifier, softmax cancels the second change completely. Think of them as **two hidden features** that later layers will use.

Linked interview questions adapt a public collection of interview reports. Company labels follow its categories. The others are exercises I set myself. When I get stuck, I start by writing down the shapes.

> **Interview 01** If both outputs can move, why not just learn a bias for each one?
>
> A bias $b$ adds the same constants to every input. The low-rank branch $BAx$ depends on the input. A 19-yuan quote and a 12-yuan quote can elicit corrections of different sizes or even opposite signs.
>
> Matching a single example is easy. Try several independent inputs and the two functions reveal their differences.

## When can 131,072 numbers be enough?

Look at this matrix.

$$
\begin{bmatrix}
1&2&3\\
2&4&6\\
3&6&9
\end{bmatrix}
$$

All nine entries are nonzero, yet every row is a multiple of the first. A single direction and three multipliers recover the entire matrix. Its rank is one.

Now split $B$ into columns $b_i$ and $A$ into rows $a_i^\top$. Leaving out the scale for a moment, their product becomes

$$
BA=\sum_{i=1}^{r} b_i a_i^\top
$$

Each term adds at most one direction. Directions can overlap, so $\operatorname{rank}(BA)\le r$.

![A wide update factored into two narrow matrices, alongside several adapters sharing one base model.](/images/notes/lora/en/low-rank-subspace.svg)

*Fig. 2 On the left, follow the shapes of the matrices. On the right, each task can keep a separate pair of factors.*

The assumption concerns **the update** $\Delta W=sBA$. The original $W_0$ may have full rank. Training learns $A$ and $B$ directly, without first running full fine-tuning and then computing a singular value decomposition.

Is a small rank enough? The [LoRA paper](https://arxiv.org/abs/2106.09685) found that it worked well on several tasks. A different language or a larger distribution shift is a fresh empirical question.

### Suppose I already knew the full fine-tuning solution

Imagine unlimited GPU time. I fine-tune every weight and call the resulting change in one layer $D$. If I can keep a single direction, which one should I choose?

Write the singular value decomposition.

$$
D=U\Sigma V^\top=\sum_i\sigma_i u_i v_i^\top
$$

Read from the right. $v_i^\top x$ measures a component of the input, $\sigma_i$ scales it and $u_i$ sends it in an output direction. Sort the singular values in descending order. The first $r$ terms give a best approximation of rank at most $r$ in Frobenius norm.

Try a diagonal matrix.

$$
D=\begin{bmatrix}4&0\\0&1\end{bmatrix},
\qquad D_1=\begin{bmatrix}4&0\\0&0\end{bmatrix}
$$

![The complete update turns a circle into an ellipse. The rank-one version turns it into a segment and sends the vertical unit vector to the origin.](/images/notes/lora/en/singular-directions.svg)

*Fig. 3 Follow the red arrow. The zero in the second diagonal entry could matter on exactly the question that rarely comes up.*

The squared Frobenius norm is the sum of squared entries. We kept 16 out of 17, about **94.1%**. Yet for the input along the second axis, the desired correction is $(0,1)$ and the approximation returns $(0,0)$.

If just one test order requires walking away because both variants are too expensive, how much would an average score tell me about that skill?

> **Interview 02** Why might low rank work? Can I choose rank by keeping 95% of the spectral energy?
>
> Pre-training supplies reusable features. A new task may call for a few coordinated changes. Spectral decay is one clue. The example also shows how a small matrix error can hide a large error on a critical input.
>
> In practice I rarely have the full update. I compare ranks on fixed data, coverage and evaluation, tracking overspending, premature exits and regressions on ordinary orders. If using an existing full update for SVD, identify the layer and training run it came from.
>
> [Adapted from interview reports · Topic index](https://github.com/ninetyhe-90/ai-engineering-interview-questions-company-wise-zh-cn/blob/54e9baa6d7ae2f8ea2ca72fd75cef7d876da3374/README.md#L295)

A related term is **intrinsic dimension**. [One line of research](https://arxiv.org/abs/2012.13255) constrains changes across a model to a low-dimensional parameter space and asks how many degrees of freedom recover a target performance. Here we constrained the rank of an individual matrix. Those experiments answer different questions.

### How many ways can I write the same branch?

Double $B$ and halve $A$. The model notices nothing. More generally, insert any invertible $r\times r$ matrix $C$ in the middle.

$$
(BC)(C^{-1}A)=BA
$$

This is a change of basis. The coordinates inside the bottleneck change while the visible function stays fixed. When both factors have rank $r$, the resulting rank-$r$ matrix of size $m\times n$ has $r(m+n-r)$ degrees of freedom. That is $r^2$ fewer than the number of stored entries in the factors.

> **Interview 03** Why might averaging the A factors and the B factors of two trained adapters fail?
>
> Take $(A,B)$ and $(-A,-B)$. They give identical updates. Their separate factor averages are both zero. One sign flip is enough for a counterexample.
>
> To represent a weighted sum of updates, stack the A factors vertically and concatenate scaled B factors horizontally. The rank bound becomes the sum of the ranks. Include each adapter's scale. Compressing back to the original rank may introduce error and calls for a new evaluation.

### Count one layer, then a whole network

Let the input and output widths be $d_{\rm in}$ and $d_{\rm out}$. The first factor has $r$ rows and the second has $r$ columns. Ignoring biases, their combined parameter count is

$$
N_{\rm LoRA}=r(d_{\rm in}+d_{\rm out})
$$

A $4096\times4096$ projection contains 16,777,216 entries. With $r=16$, the branch learns $16\times8192=131{,}072$ numbers, exactly **1/128** as many.

<study-example kind="rank"></study-example>

That ratio belongs to a particular layer. Imagine a 32-layer decoder with branches on the query projection Q and the value projection V. Can you just multiply by 64?

- With **multi-head attention**, yes, if both projections are square and have the dimensions above. The result is 8,388,608 trainable parameters.
- With **grouped-query attention** (GQA), several queries share keys and values. If V has only 1,024 outputs, its branch needs just $16\times5120$ parameters.

The second total is $32\times16\times(8192+5120)$, or **6,815,744**. The difference exceeds a million parameters. Check the actual projection shapes before estimating adapter size.

> What about the two-by-two example at the start? Its original matrix has four entries. The two rank-one factors also have four. The tiny example shows the constraint on direction. Large dimensions make the savings visible.

### A head count is not a layer count

Suppose there are 32 query heads of width 128. Together they make $32\times128=4096$. Where did the value projection's 1,024 come from?

![Eight queries connect to eight, two or one group of keys and values.](/images/notes/lora/en/kv-sharing.svg)

*Fig. 4 Each line connects a query to the keys and values it reads. Count the red blocks before counting parameters.*

- **Multi-head attention** (MHA) gives each query head its own keys and values.
- **Multi-query attention** (MQA) shares one pair across all the queries.
- **Grouped-query attention** (GQA) takes a middle course. With 32 queries in eight groups, K and V each need $8\times128=1024$ output dimensions.

Go one step further. For a single sequence, cache the keys and values of $L$ layers over $T$ positions, with $h_{kv}$ KV heads of width $d$ and $b$ bytes per value. A conventional dense cache needs

$$
M_{\rm KV}=2LTh_{kv}db
$$

Take $L=32,T=4096,d=128,b=2$. Reducing the KV head count from 32 to 8 cuts that cache from **2 GiB to 512 MiB**. This is generation history. Optimizer state during training is a separate expense.

> **Interview 04** What do GQA, MQA and MLA save compared with MHA? Where does LoRA fit?
>
> [Grouped sharing](https://arxiv.org/abs/2305.13245) reduces independent KV heads, cache size and decoding bandwidth. More sharing leaves fewer independent representations. Measure the quality and speed trade-off.
>
> [MLA](https://arxiv.org/abs/2405.04434) jointly compresses keys and values into a latent representation, with a separate treatment of positional information. LoRA constrains trainable weight changes. Adding LoRA to ordinary attention leaves the KV cache shape alone.
>
> [Adapted from interview reports · ByteDance](https://github.com/ninetyhe-90/ai-engineering-interview-questions-company-wise-zh-cn/blob/54e9baa6d7ae2f8ea2ca72fd75cef7d876da3374/README.md#L1367)

> **Interview 05** What changes if the model fuses Q, K and V into one projection?
>
> Inspect the shape. Concatenating the three outputs in our GQA example gives a $6144\times4096$ matrix. One pair of rank-16 factors costs $16\times10240=163{,}840$ parameters. The outputs share the input projection A.
>
> Giving Q, K and V separate pairs at that rank would cost 294,912. Selective updates to Q and V require support for targeting the relevant slices. A name filter for a nonexistent `q_proj` will miss the layer entirely.

## Why does A get no gradient at first?

A conventional linear LoRA layer starts with random $A$ and zero $B$. The original paper used a Gaussian initialization for $A$. PEFT's standard linear initialization uses Kaiming uniform.

That gives $BA=0$ and leaves the base output unchanged. If all we want is a zero update, why not initialize both matrices to zero?

Let $g=\partial\mathcal L/\partial y$ be the gradient arriving at the output. Ignoring dropout, the two derivatives fit on two short lines.

$$
\begin{aligned}
\nabla_B\mathcal L &= s\,g(Ax)^\top \\
\nabla_A\mathcal L &= s\,B^\top g x^\top
\end{aligned}
$$

In the first line, $B$ needs a signal from $A$. In the second, $A$ needs a path back through $B$.

![A zero B leaves the initial output intact. After an update to B, a gradient can reach A.](/images/notes/lora/en/init-gradient-relay.svg)

*Fig. 5 There must be an optimizer step between the two backward passes. Accumulating gradients alone leaves B at zero.*

Use $Ax=2$ again, with upstream gradient $g=(1,-1)^\top$. Start this time with $B=0$.

$$
\nabla_B\mathcal L=\begin{bmatrix}2\\-2\end{bmatrix},
\qquad \nabla_A\mathcal L=0
$$

So a zero gradient for $A$ on the first backward pass is expected. Look again after the optimizer has moved $B$.

Try changing the initial conditions mentally.

- **Both zero.** Both derivatives lose a factor, and ordinary gradient descent stalls.
- **Both random.** Learning can usually start, but the branch already changes the base output at step zero.
- **Zero A, random B.** The initial output is unchanged and A moves first. The two choices behave differently during training, as explored in [this initialization study](https://arxiv.org/abs/2406.08447).

### Derive both gradients with a pencil

Call the intermediate vector $h=Ax$. The branch contributes $s\sum_j B_{ij}h_j$ to output $i$. Nudge just $B_{ij}$ and that output changes at rate $s h_j$. Multiply by the incoming gradient $g_i$ to get

$$
\frac{\partial\mathcal L}{\partial B_{ij}}=s g_i h_j
$$

Arrange the entries in a matrix. It is an outer product. Go back one more step. The error passes through $B^\top$ and reaches $h$ as $sB^\top g$. Its outer product with input $x$ gives the gradient of $A$.

> **Interview 06** If one example gives B a gradient of rank at most one, must the trained B also have rank one?
>
> A single vector input gives one outer product. A different token can change both input features and upstream error. Summing many such products can add independent directions and increase rank.
>
> A mean over valid tokens introduces the same denominator in the gradient. Keep the rank of B separate from the rank of $BA$, which is always bounded by the bottleneck width.

> **Interview 07** A had zero gradient on the first backward pass. Why did it change in the checkpoint?
>
> Check whether the gradient was a zero tensor or `None`. With weight decay enabled, standard AdamW can shrink a randomly initialized A given a zero tensor. If resuming training, inspect old momentum as well.
>
> If you only accumulated eight microbatches without stepping, B could remain zero and A could receive zero task gradient eight times in a row. Test initialization with fresh state, no decay, no dropout and two optimizer steps.

## Which projections should change?

A product page contains titles, recent quotes and the budget. To choose what to do next, the model has to find relevant information and carry useful content forward.

In a conventional decoder, these two roles suggest queries Q and values V. That makes `q_proj` and `v_proj` a reasonable first experiment.

![Four attention projections and three feed-forward projections in a decoder block.](/images/notes/lora/en/transformer-injection.svg)

*Fig. 6 Follow seven common projection sites. Real architectures can fuse projections or mix in other attention mechanisms.*

Why would K help too? Attention scores depend on $QK^\top$. Changing keys or queries can change where the model looks. The head outputs then come together through `o_proj`.

In the feed-forward block, `gate_proj` controls what passes, `up_proj` expands the representation and `down_proj` maps it back to the residual stream. All three can take adapters.

Ordinary LoRA gives each targeted module its own $A,B$ pair. In a 32-layer model with Q and V adapted, expect 64 pairs. To widen the search, try `all-linear` and print the names it actually matched.

**An export bug in the shopping project** made this concrete. Qwen3.5-2B also has a vision encoder and linear attention modules. Saving a suffix as broad as `proj` could match a convolution in the vision encoder on reload.

I reconstructed **284 complete module paths** from the weight keys. With A and B at each site, I could verify that all 568 tensors had actually been loaded for evaluation.

### Which layer compares the prices?

I would love to circle one head and call it the budget head. Showing that it can read a price still leaves a gap in the argument that it caused the final purchase.

Consider a common SwiGLU feed-forward layer. Let $x$ denote its input and $\odot$ elementwise multiplication.

$$
\begin{aligned}
a&=\operatorname{SiLU}(W_{\rm gate}x)\\
u&=W_{\rm up}x\\
y&=W_{\rm down}(a\odot u)
\end{aligned}
$$

The gate and up projections run in parallel. Even after attention has brought 19 and 15.50 to one position, the way later layers combine those numbers matters.

Try an ablation. Start with Q and V, extend to every attention projection, then include the feed-forward layers. Record matched paths, trainable counts and wall time. If broader coverage wins, repeat the comparison with similar parameter budgets.

> **Interview 08** With the same parameter budget, would you double rank or cover more layers?
>
> Start with errors on a fixed validation set. If the current targets are narrow, compare low rank in more places with higher rank in fewer places. Match budgets using actual shapes, keep the data fixed and give each setting similar tuning opportunities.
>
> Test fit on training examples, then generalization to new products. A lower loss cannot isolate a cause if coverage, rank and scaling all changed.
>
> [Adapted from interview reports · Meituan](https://github.com/ninetyhe-90/ai-engineering-interview-questions-company-wise-zh-cn/blob/54e9baa6d7ae2f8ea2ca72fd75cef7d876da3374/README.md#L1768)

> **Interview 09** What do `target_modules`, `modules_to_save` and `bias` control?
>
> The first selects branches. The second is often used to train and save another whole module, such as a new classification head. The third controls which existing biases can change. See the [PEFT parameter guide](https://huggingface.co/docs/peft/en/package_reference/lora).
>
> Unfreezing a vocabulary-sized output head can dominate the budget. List all names and shapes with `requires_grad=True`, then reload what was saved.

### Change one thing at a time

My first SFT comparison would use $r=16$, $\alpha=32$, branch dropout of 0.05, `bias="none"` and a learning rate of $10^{-4}$. These are starting points. Tune the online RL run separately.

**Start with scale.** Let the base output be 10 and the unscaled branch output be 2. At $s=0.5,1,2,4$ the totals are 11, 12, 14 and 18.

This separates scaling from learning rate. After training, changing $\alpha$ can still change inference. Changing an optimizer's learning rate has no effect on a forward pass.

**Then test rank.** Take $r$ from 16 to 32 while holding $\alpha$ at 32 and the scale drops from 2 to 1. To keep the scale fixed while studying capacity, raise $\alpha$ to 64 as well.

**Finally check regularization.** Dropout acts on the branch input and switches off in evaluation mode. With `bias="none"` the original biases stay frozen. If you trained an output head separately, unloading the adapter may still leave a changed model.

### Why change the denominator when rank grows?

Write one component of $BAx$ as a sum of $r$ small contributions. For a thought experiment, suppose they are independent, centered and have equal variance. Their total variance grows with $r$, so the typical magnitude grows with $\sqrt r$.

Multiplication by $\alpha/r$ now shrinks the typical magnitude like $1/\sqrt r$. The $\alpha/\sqrt r$ factor of [rsLoRA](https://arxiv.org/abs/2312.03732) cancels that term. Real contributions may be correlated. The calculation is an intuition for the scaling rule.

> **Interview 10** Quadruple rank from 16 to 64 at fixed alpha. What happens to the two scale factors?
>
> The standard coefficient falls to one quarter, the rsLoRA coefficient to one half. The branch itself gained 48 directions, so its actual output need not follow either ratio.
>
> Switching an existing rank-16 adapter to rsLoRA at the same alpha immediately multiplies the coefficient by four. Record the starting point and consider retuning the rate.

[LoRA+](https://arxiv.org/abs/2402.12354) starts from the asymmetry between A and B. It gives the factors different learning rates to encourage useful updates to both. Changing the forward scale would be a separate intervention.

[AdaLoRA](https://arxiv.org/abs/2303.10512) asks a budget question. If layers share an allowance, can the most important matrices keep more directions? It estimates importance and reallocates capacity during training.

> **Interview 11** DoRA and PiSSA both involve decompositions. What does each one split?
>
> [DoRA](https://arxiv.org/abs/2402.09353) separates weight magnitude and direction. A low-rank update helps learn the direction, with magnitude adjusted separately. [PiSSA](https://arxiv.org/abs/2404.02948) initializes the trainable components from principal singular components of the pre-trained weights and freezes the residual.
>
> PiSSA is a reminder that several initializations can preserve the initial function. If the two paths sum to the old weight, the branch can start nonzero. The B-first reasoning from standard LoRA does not transfer unchanged.

## Where did the memory go?

Use [the previous note's assumptions](/en/notes/full-fine-tuning/) of 16 bytes per trainable parameter and two per frozen BF16 weight.

For a 7B model, full fine-tuning takes about 112 GB in model state. With ten million trainable adapter parameters the sum is

$$
14\ \mathrm{GB}+0.16\ \mathrm{GB}=14.16\ \mathrm{GB}
$$

The base takes 14 GB. The weights, gradients and optimizer state of the branches together take about 160 MB. Halving the rank would save only about 80 MB here.

![Static memory for full fine-tuning, LoRA and QLoRA, with the backward path through a frozen layer.](/images/notes/lora/en/memory-and-backprop.svg)

*Fig. 7 The bars exclude activations. On the right, follow the arrows on either side of the frozen layer.*

> **Interview 12** Can all the roughly 10 GB left on a 24 GB card go to examples in this 7B LoRA estimate?
>
> Check units first. The estimate uses decimal GB and the tool may show GiB. Confirm the base precision, whether embeddings are unfrozen and whether the optimizer maintains extra copies. Activations, temporary matrices and communication buffers also need space.
>
> Run two examples of very different lengths through an optimizer update and compare peaks. If only the long one fails, look first for terms that grow with length. A smaller rank may save only tens of MB.
>
> [Adapted from interview reports · Topic index](https://github.com/ninetyhe-90/ai-engineering-interview-questions-company-wise-zh-cn/blob/54e9baa6d7ae2f8ea2ca72fd75cef7d876da3374/README.md#L310)

### Does a frozen layer still need derivatives?

Take a single layer $y=W_0x$. If an adapter earlier in the network can learn, it needs to know how the loss changes with $x$.

$$
\nabla_x\mathcal L=W_0^\top g
$$

The frozen $W_0$ still appears on the right. We can skip its own weight gradient and still need it to propagate the error to the previous layer. The forward pass also remains.

This is why training 99% fewer parameters does not make training a hundred times faster. If long sequences exhaust memory, look at microbatch size, activation checkpointing and fused cross-entropy before shrinking the rank again.

Put the two paths together with dropout disabled.

$$
\nabla_x\mathcal L=W_0^\top g+sA^\top B^\top g
$$

The first term follows the original path and the second follows the branch. Freezing the original weight removes its own parameter gradient.

> **Interview 13** Could we put the entire frozen base under `torch.no_grad()` to save memory?
>
> Wrapping a model that contains trainable branches also removes their graphs. Even wrapping a single frozen linear layer can sever part of the input gradient that should travel through the main path.
>
> If a frozen prefix has no inputs or earlier parameters requiring gradients, that particular segment may be safe. Trace all paths from the loss to the earliest trainable parameter before choosing the boundary.

## Storing a base model in four bits

The frozen weights dominate those 14 GB. Could we keep a short index for each one and reconstruct an approximate value only when we need it?

That is the idea behind **QLoRA**. Four bits give us 16 possibilities. Where should those 16 levels go?

![NF4 levels clustered near zero, with block scales undergoing a second quantization step.](/images/notes/lora/en/qlora-nf4.svg)

*Fig. 8 Look at the spacing of the levels on the left, then follow storage and compute precision on the right.*

**NF4.** If many weights cluster near zero and few sit at the extremes, evenly spaced levels put several codes where they see little use. NF4 uses quantiles of a normal distribution to place more levels in dense regions.

**Double quantization.** Each block of weights needs a scale. One FP32 scale per 64 weights adds $32/64=0.5$ bits per weight. Quantizing the scales themselves saves about 0.37 bits per parameter on average in the paper.

**Paged optimizers.** Unified memory can move some optimizer state between CPU and GPU under pressure. It can soften memory spikes. Frequent transfers also cost time.

At 7B, the raw four-bit payload is about 3.5 GB. Allow extra space for metadata, unquantized modules and adapters. Matrix multiplication can use BF16 while the branch trains in floating point. If the base already fits comfortably, benchmark the throughput before choosing quantization.

### Make a ruler that gets the answer wrong

NF4 spaces its values unevenly. To see the motivation, try a **uniform** ruler first. Use 15 symmetric codes from $-7$ to $7$, leaving one four-bit code unused.

Take the largest absolute value in a block and divide it by 7 for the step size $s_q$. Assume at least one entry is nonzero.

$$
\begin{aligned}
q&=\operatorname{clip}(\operatorname{round}(w/s_q),-7,7)\\
\hat w&=s_q q
\end{aligned}
$$

![With a block maximum of 7 the value 0.3 rounds to zero. With a maximum of 0.7 it lands on the third tick.](/images/notes/lora/en/quantization-blocks.svg)

*Fig. 9 Changing one neighbor makes 0.3 disappear or come back. This ruler illustrates uniform quantization.*

One outlier can stretch the grid until nearby small values suffer. Per-tensor, per-channel and group-wise quantization share a ruler over different scopes. Finer partitions typically require more scales and possibly more zero points.

Affine quantization assigns an integer code $z$ to real zero. This is the **zero point**. Fit $[-1,2]$ into $[0,15]$. The step is 0.2 and the zero point is 5. The value 0.6 is encoded as $0.6/0.2+5=8$.

Subtract the zero point before rescaling, $\hat w=s_q(q-z)$. Here 8 means 0.6. A string of integer codes is useless without its interpretation.

> **Interview 14** With block scaling in place, why does NF4 still need 16 unevenly spaced values?
>
> The scale handles the width of the block. The codebook decides where to spend the available ticks. Uniform steps can be too coarse in a dense region around zero. NF4 draws on normal quantiles to place representative values and includes an exact zero.
>
> A normalized block need not follow that distribution exactly. NF4, FP4 and a uniform integer grid all use short codes with different reconstruction rules. Evaluate them on the actual task and hardware.
>
> [Adapted from interview reports · Topic index](https://github.com/ninetyhe-90/ai-engineering-interview-questions-company-wise-zh-cn/blob/54e9baa6d7ae2f8ea2ca72fd75cef7d876da3374/README.md#L298)

### What is a quantile?

Draw a [normal curve](/en/notes/normal-distribution/). Make a cut leaving one quarter of the area to its left. The position of that cut is the 25th percentile. If $\Phi$ maps a position to cumulative probability, $\Phi^{-1}(p)$ goes back to a position.

Near the highest density, a small increase in area takes only a short move along the axis. In the tails it takes a much longer move. That is the intuition behind allocating ticks by probability. The real NF4 codebook also handles zero and normalization. Our 15-code integer grid was a separate exercise.

> **Interview 15** Where do the savings of about 0.37 bits per weight from double quantization come from?
>
> One FP32 scale per 64 weights costs 0.5 bits per weight. Store each scale in 8 bits and add one secondary FP32 scale per 256 scales. The overhead is about $8/64+32/(64\times256)=0.127$ bits per weight.
>
> The difference is about 0.373 bits. These are the leading terms with the paper's block sizes. Files can also include offsets, padding and other modules. Across seven billion eligible parameters the difference would be about 0.33 GB after dividing bits by eight.

### Which precision does a gradient pass through?

Read four-bit codes and block scales, reconstruct approximate weights $\widehat W_0$ from the codebook and multiply in a suitable compute precision. A kernel can reconstruct tiles on demand without a permanent floating-point copy of the entire base.

During backward, input gradients pass through $\widehat W_0^\top$. The trainable $A,B$ remain floating-point parameters. **The optimizer never has to learn how to update a four-bit integer on this path.**

> **Interview 16** Is QLoRA quantization-aware training? Where does PTQ fit?
>
> Post-training quantization (PTQ) starts from trained weights. Some methods need calibration data. Quantization-aware training (QAT) commonly simulates deployment rounding and clipping in the forward pass. A straight-through estimator (STE) can approximate the backward pass through nondifferentiable operations. See this [PyTorch QAT example](https://pytorch.org/blog/quantization-aware-training/).
>
> QLoRA keeps the quantized base fixed and learns a floating-point change alongside it. The target parameters differ from common QAT setups. A later merge followed by requantization needs its own evaluation.
>
> [Adapted from interview reports · Apple](https://github.com/ninetyhe-90/ai-engineering-interview-questions-company-wise-zh-cn/blob/54e9baa6d7ae2f8ea2ca72fd75cef7d876da3374/README.md#L1195)

> **Interview 17** Why did the shopping project use ordinary LoRA? Can it claim a win over QLoRA?
>
> The project used ordinary LoRA on Qwen3.5-2B. When the base fits, this is a convenient starting point for inspecting loading and merging. QLoRA could shrink the weights. Activations and vocabulary outputs on long trajectories still need a separate estimate.
>
> I have no matched full fine-tuning, LoRA and QLoRA experiment proving an accuracy ranking. I would fix the examples and evaluation, then report peak memory, valid tokens per second, budget violations and regressions on old tasks.
>
> [Adapted from interview reports · JD.com](https://github.com/ninetyhe-90/ai-engineering-interview-questions-company-wise-zh-cn/blob/54e9baa6d7ae2f8ea2ca72fd75cef7d876da3374/README.md#L1685)

## Run two backward passes

No large checkpoint is needed. Wrap an ordinary floating-point `nn.Linear` with this small PyTorch layer and you can check the derivation on a CPU.

```python
import torch
from torch import nn

class LoRALinear(nn.Module):
    def __init__(
        self, base, r=8, alpha=16, p=0.0
    ):
        super().__init__()
        base.requires_grad_(False)
        self.base = base
        self.drop = nn.Dropout(p)
        d = base.in_features
        k = base.out_features
        self.A = nn.Linear(
            d, r, bias=False
        )
        self.B = nn.Linear(
            r, k, bias=False
        )
        self.to(base.weight)
        nn.init.zeros_(self.B.weight)
        self.s = alpha / r

    def forward(self, x):
        h = self.A(self.drop(x))
        delta = self.s * self.B(h)
        return self.base(x) + delta
```

The forward pass applies $A$ and then $B$. Computing $BA$ first on every forward pass would materialize a dense matrix the size of the base weight.

Now take two steps. A simple mean squared output gives us a loss for testing the gradient path.

```python
torch.manual_seed(7)
base = nn.Linear(4, 3)
m = LoRALinear(base, r=2, alpha=4)
x = torch.randn(8, 4)
opt = torch.optim.SGD(
    m.parameters(), lr=0.01
)

assert torch.equal(m(x), m.base(x))
for step in range(2):
    opt.zero_grad()
    m(x).square().mean().backward()
    a = m.A.weight.grad.norm().item()
    b = m.B.weight.grad.norm().item()
    print(step, a, b)
    opt.step()

m.eval()
delta = m.B.weight @ m.A.weight
w = base.weight + m.s * delta
y = nn.functional.linear(
    x, w, base.bias
)
torch.testing.assert_close(m(x), y)
```

Running this on a CPU with PyTorch 2.12.1 and the default floating-point precision gave the following gradient norms.

- First backward pass, **0** for A and about **0.57572** for B.
- After one update, about **0.00682** for A and **0.56228** for B.

The final assertion passed. The largest absolute output difference after merging was about $5.96\times10^{-8}$. On a different device or release, check when the gradients appear before comparing decimal places.

### Write it from memory and check two predictions

Cover the `LoRALinear` class and rewrite it. Require four things. The initial output matches the base, the base parameters receive no gradient, B can receive a gradient first, and merging preserves the output within tolerance.

Run the next two snippets together in a fresh CPU session. The first uses [SVD](https://docs.pytorch.org/docs/stable/generated/torch.linalg.svd.html) to check the geometric counterexample without training.

```python
import torch

D = torch.diag(torch.tensor([4., 1.]))
U, S, Vh = torch.linalg.svd(D)
B = U[:, :1] * S[:1]
A = Vh[:1, :]
approx = B @ A
keep = approx.square().sum()
print(float(keep / D.square().sum()))
print(approx @ torch.tensor([0., 1.]))
```

Look for about 0.9412 and a zero vector. Keep the second direction instead. The response to the vertical input recovers. How much of the overall energy remains?

The second snippet turns two easy slips into checks. It returns reconstructed floats. There is no packed four-bit storage or quantized kernel here.

```python
def count_lora(layers, r, width, kv):
    q = r * (width + width)
    v = r * (width + kv)
    return layers * (q + v)

n = count_lora(32, 16, 4096, 1024)
assert n == 6_815_744

def roundtrip(w):
    s = w.abs().max() / 7
    if s.item() == 0:
        return w.clone()
    q = (w / s).round().clamp(-7, 7)
    return q * s

for top in (7., 0.7):
    w = torch.tensor([0.3, top])
    first = roundtrip(w)[0].item()
    print(round(first, 2))
```

Expect **6,815,744** parameters and reconstructed values of **0.0** and **0.3**. Replace the last weight with 70 and see what happens to the small one.

### Move to a quantized model

This single-device example uses Qwen2.5-7B to illustrate standard linear layers. It requires Transformers, PEFT, bitsandbytes and a BF16-capable device. The shopping project used ordinary LoRA on Qwen3.5-2B.

```python
import torch
from torch import bfloat16
from transformers import (
    AutoModelForCausalLM as LM,
    BitsAndBytesConfig,
)
from peft import (
    LoraConfig, get_peft_model,
    prepare_model_for_kbit_training,
)

quant = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=bfloat16,
)
name = "Qwen/Qwen2.5-7B-Instruct"
base = LM.from_pretrained(
    name, quantization_config=quant,
)
base = prepare_model_for_kbit_training(
    base
)
cfg = LoraConfig(
    task_type="CAUSAL_LM",
    r=16, lora_alpha=32,
    lora_dropout=0.05,
    target_modules="all-linear",
    bias="none",
)
model = get_peft_model(base, cfg)
model.print_trainable_parameters()
```

**So far the model has seen no demonstrations.** Supply a `dataloader` that yields input IDs, attention masks and labels encoded with the model's chat template. Use `-100` for labels outside the assistant's targets.

```python
model.train()
params = [p for p in model.parameters()
          if p.requires_grad]
opt = torch.optim.AdamW(params, lr=1e-4)
device = model.device

for ids, mask, labels in dataloader:
    opt.zero_grad(set_to_none=True)
    loss = model(
        input_ids=ids.to(device),
        attention_mask=mask.to(device),
        labels=labels.to(device),
    ).loss
    loss.backward()
    opt.step()

model.save_pretrained("./lora_adapter")
```

> **Interview 18** How can you tell whether the program honored the four-bit configuration?
>
> Inspect the loaded layer types, configuration and actual storage. Print every trainable parameter to catch an accidentally unfrozen base. Check compute precision, storage and optimizer state separately.
>
> Run two updates on a small nonempty batch. Verify finite loss, A/B gradients and parameter changes. Save, reload and compare fixed inputs. A printed trainable percentage establishes only one of these facts.

## Reloading and merging

The saved directory contains adapter weights and configuration. To deploy, reload the same base revision and tokenizer. Below, `base` refers to that fresh copy.

```python
from peft import PeftModel

agent = PeftModel.from_pretrained(
    base, "./lora_adapter"
).eval()
```

Separate adapters work well when one base serves several tasks. For a single task, switch off dropout and apply the distributive law.

$$
W_0 x+sBAx=(W_0+sBA)x
$$

Merging computes the matrix in parentheses once and saves it. The final assertion in the small experiment checks that the two routes agree within floating-point tolerance.

Precision matters in deployment. A tiny change added to a BF16 weight can round away. QLoRA introduces another difference because the dequantized base approximates the original full-precision weights.

I keep the **unmerged** result as a reference, fix the inputs and compare logits and actual tool calls after merging. If deployment requires another quantization pass, I repeat the comparison on that version.

![The attached path uses a dequantized base. The merged path adds the same update to the original base. The third path quantizes the result again.](/images/notes/lora/en/merge-precision.svg)

*Fig. 10 The first comparison changes the base. The second adds a quantization step. One change at a time makes the discrepancy easier to locate.*

Subtract the two easy-to-confuse outputs. With identical branches and ignoring arithmetic rounding for a moment,

$$
y_{\rm merged}-y_{\rm attached}
=(W_0-\widehat W_0)x
$$

The answers can differ even if the merge code is perfect. Use the same base to test distributivity. Use the exact production weights to test deployment.

> **Interview 19** The merged result differs by only a thousandth. How would you show users cannot tell?
>
> Check the margin between the two leading candidates. A gap of a ten-thousandth can make a thousandth enough to flip the action. Compare score errors and top-choice flips on matched prefixes, then replay full orders and locate the first divergence.
>
> Look closely at exact budget equality, tied prices and pairs that both exceed budget. Measure prefill, token-by-token decode and peak memory on the target device too.
>
> [Adapted from interview reports · Mistral AI](https://github.com/ninetyhe-90/ai-engineering-interview-questions-company-wise-zh-cn/blob/54e9baa6d7ae2f8ea2ca72fd75cef7d876da3374/README.md#L798)

> **Interview 20** Do ten stores with ten adapters require ten copies of the base model?
>
> A compatible model version, vocabulary and serving framework can let requests share the frozen weights and select adapters at runtime. Independent branches carry routing and compute costs. Merging removes the linear branch for a fixed task, but distinct merged versions need separate weights or a switching mechanism.
>
> Two adapters can also produce different keys and values. When reusing cached prefixes, isolate them by every adapter identity that can affect those results.

### What if nothing seems to have changed?

1. **Modules.** Did a target name accidentally match the vision branch?
2. **Targets.** Decode the supervised tokens. Is the final switch or stop still there?
3. **Gradients.** Inspect both matrices after backward and before clearing gradients, on both sides of an optimizer step.
4. **Weights.** Are the branch parameters registered with the optimizer? Compare a fixed slice before and after an update.
5. **Loading.** Toggle the adapter on a fixed input and compare raw scores. Scores can move while the top choice stays the same.
6. **Tiny subset.** Try fitting twenty or thirty clean trajectories, then return to held-out tasks to measure generalization.

Loss can fall while old skills fade. I can remove the adapter to recover the frozen base, but production uses both paths. I mix in ordinary examples and retest old skills alongside new ones.

### Where else could this parameter budget go?

**Parameter-efficient fine-tuning** (PEFT) covers methods that adapt a model with relatively few trainable parameters. For each row in the picture, ask where the new numbers live after training.

![Four paths place trainable vectors at the input, in layer KV prefixes, in a nonlinear adapter or in a linear parallel branch.](/images/notes/lora/en/adapter-locations.svg)

*Fig. 11 Follow the red parts. Their location determines what remains to be done during inference.*

[Prompt tuning](https://arxiv.org/abs/2104.08691) places a row of trainable vectors before the input. They live in the embedding space but may have no natural translation into a human-readable prompt.

[Prefix tuning](https://arxiv.org/abs/2101.00190) supplies learnable prefixes to attention layers, often as keys and values. [P-Tuning v2](https://arxiv.org/abs/2110.07602) also brings continuous prompts into deeper layers. In an implementation, ask which layers receive those vectors and how they are generated.

[A serial adapter](https://arxiv.org/abs/1902.00751) adds a small module along the hidden-state path. A common design projects down, applies a nonlinearity, projects up and adds the input. That nonlinearity usually rules out the simple linear merge we used for LoRA.

> **Interview 21** How can a soft prompt have fewer parameters and still run more slowly?
>
> Soft input prompts add positions to process. Layer prefixes take extra KV space. A serial adapter adds operations. A merged linear LoRA branch can run inside the original single projection.
>
> Parameter count, context length and operator count affect different costs. Measure time to first token, decoding speed and peak memory at the intended concurrency and lengths.
>
> [Adapted from interview reports · Topic index](https://github.com/ninetyhe-90/ai-engineering-interview-questions-company-wise-zh-cn/blob/54e9baa6d7ae2f8ea2ca72fd75cef7d876da3374/README.md#L301)

> **Interview 22** For a recommendation ranking task tomorrow, would you reuse the shopping agent's rank and target layers?
>
> Start with the inputs and objective. A fresh ranking head must be trained and saved. If user features fit existing representations well, compare soft prompts and LoRA. For a major distribution change, try broader coverage or full fine-tuning.
>
> Change the evaluation too. Split by time to avoid future leakage. Check ranking quality, cold-start users and online latency. Order success is the wrong metric for that question.
>
> [Adapted from interview reports · Tencent](https://github.com/ninetyhe-90/ai-engineering-interview-questions-company-wise-zh-cn/blob/54e9baa6d7ae2f8ea2ca72fd75cef7d876da3374/README.md#L1485)

## One last shopping question

Prices change daily. Should we train a different adapter each morning?

Use live tools for prices and retrieval-augmented generation (RAG) for reference material. Reusable habits such as selecting a variant when the price is ambiguous or checking an alternative when the first item is too expensive are better candidates for training.

Demonstrations, preference pairs and online rewards can drive SFT, DPO and GRPO respectively. LoRA determines which parameters receive the signal.

Compare the [LoRA paper](https://arxiv.org/abs/2106.09685), the [QLoRA paper](https://arxiv.org/abs/2305.14314) and the [PEFT quantization guide](https://huggingface.co/docs/peft/en/developer_guides/quantization).

Back to the cart. [Why can learning to buy make it harder to walk away?](/en/notes/shopping-rl/)

## Ten minutes before an interview

<study-review></study-review>

- **Minutes 1–2**. Explain the constraint through the [lost direction](#ask-02). Give a counterexample to [averaging factors](#ask-03).
- **Minutes 3–4**. Draw [GQA](#ask-04), count [fused projection parameters](#ask-05) and derive the two [outer products](#ask-06).
- **Minutes 5–7**. Connect [coverage](#ask-08), [rank and scaling](#ask-10) and [backward through frozen layers](#ask-13). Design a one-variable comparison.
- **Minutes 8–10**. Work out [double quantization](#ask-15). Defend [the project choice](#ask-17), [merge checks](#ask-19) and the cost of [soft prompts](#ask-21).

### Explain it aloud

**30 seconds.** Without using the words “dimensionality reduction,” explain how one signal changes multiple outputs. Check that you applied the rank constraint to the update.

**Two minutes.** Start with a $4096\times4096$ matrix and go from shapes to the first gradients. Swap the initialization to random B and zero A. What reverses?

**Three minutes.** You have one 24 GB card and long orders. Estimate persistent memory for full fine-tuning, LoRA and QLoRA. Name one cost that still grows with length and say how to measure its peak.

**Five minutes.** Reconstruct the 284 paths and 568 tensors from the shopping project. If performance drops after reload, isolate the base, template, attachment, precision and complete trajectories. Finish by separating observed facts from proposed comparisons.
