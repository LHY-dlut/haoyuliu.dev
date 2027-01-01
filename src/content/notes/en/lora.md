---
title: LoRA and QLoRA in two small matrices
description: Why can 131,072 trainable weights often steer a matrix with nearly 17 million entries? Trace one forward pass by hand, verify both gradients in PyTorch, and follow the adapter into deployment.
date: 2026-12-28
lang: en
translationKey: lora
series: Large language models
study: true
---

Continuing from [the shopping example](/en/notes/full-fine-tuning/): the budget is 15.50 yuan, the baking mold on screen costs 19 yuan, and we want the agent to go back and inspect the 12-yuan alternative instead.

Suppose we already know the direction we want to push—raising the score of *Back* and lowering the score of *Buy*. Does linking those two outputs require learning two completely independent rules?

Not necessarily. You can compute a single scalar measuring how strongly the current page calls for another price check, and let that scalar drive both outputs at once—pushing one up while pulling the other down.

**Using a handful of shared signals to steer many outputs together** is the core intuition behind Low-Rank Adaptation (LoRA).

## Tracing one input through the branch

Write a linear layer's input as a column vector $x$. The frozen base weight $W_0$ computes its usual projection, while a narrow side branch runs in parallel and adds its correction at the output:

$$
y=W_0 x+sB(Ax),\qquad s=\frac{\alpha}{r}
$$

![The same input flows through the frozen weight and two trainable matrices before the results are added.](/images/notes/lora/en/lora-architecture.svg)

*Fig. 1 Read the branch from right to left in the formula: input passes through A, then B. The right panel shows how the two paths merge into a single matrix multiply for inference.*

Set the scale $s$ to 1 and work through a toy two-input, two-output layer with $x=(3,1)^\top$ (these numbers are only for tracing the arithmetic, not a claim that real LLMs contain a single dedicated "budget neuron"):

$$
A=\begin{bmatrix}1&-1\end{bmatrix},
\quad B=\begin{bmatrix}1\\-1\end{bmatrix}
$$

First, $Ax=3-1=2$, compressing two numbers into one. That bottleneck width is the rank parameter $r$—here $r=1$.

Next, $B$ maps that scalar back to the two outputs:

$$
B(Ax)=\begin{bmatrix}2\\-2\end{bmatrix}
$$

If the base model originally scored *Back* and *Buy* at 1 and 3, adding the branch turns them into **3 and 1**, flipping the choice.

Remember that these are pre-softmax scores: they can be negative and do not need to sum to 1.

### What freedom did the bottleneck remove?

Now ask for a slightly different adjustment: raise *Back* by 2 while leaving *Buy* untouched.

With $B$ held fixed as above, no matter what scalar $u$ matrix $A$ outputs, the branch can only produce vectors of the form $(u,-u)$—our target $(2,0)$ does not lie on that line.

Training can rotate the line by changing $B$, yet as long as $r=1$, every correction this layer makes across different inputs must still lie along a single output direction. That directional constraint is what low rank actually restricts.

### How many independent directions do we need?

Suppose one shopper prioritizes price while another prioritizes shipping speed, and we want corrections of $(2,-2)$ and $(1,1)$ on those two inputs. A single line cannot span both.

One quick caveat: if those two numbers were the entire logits vector of a binary classifier, a uniform shift like $(1,1)$ would cancel out inside Softmax anyway. Think of them instead as **two intermediate hidden features** passed on to later layers.

In the **Interview** blocks below, linked questions adapt public interview collections (keeping their original company labels), while unlinked ones are my own exercises. Whenever a matrix derivation gets tangled, writing out the tensor shapes on paper usually untangles it.

> **Interview 01** If both outputs can move, why not just learn a bias for each one?
>
> A bias vector $b$ adds the exact same constant shift to every input, whereas a low-rank branch $BAx$ adapts its correction to $x$. That lets the same layer apply different magnitudes—or even opposite signs—when it sees a 19-yuan quote versus a 12-yuan quote.
>
> Matching a single fixed example with a bias is trivial, but once you evaluate across several linearly independent inputs, the two functions separate immediately.

## Why 131,072 numbers can be enough

Consider this $3\times3$ matrix:

$$
\begin{bmatrix}
1&2&3\\
2&4&6\\
3&6&9
\end{bmatrix}
$$

All nine entries are nonzero, yet every row is just a scalar multiple of the first. One base direction and three multipliers reconstruct the entire matrix, so its rank is 1.

Splitting $B$ into columns $b_i$ and $A$ into rows $a_i^\top$ (ignoring the scale factor for a moment), their product is a sum of $r$ rank-one outer products:

$$
BA=\sum_{i=1}^{r} b_i a_i^\top
$$

Each term contributes at most one independent direction—and terms can even overlap—so $\operatorname{rank}(BA)\le r$.

![A wide weight update factored into two narrow matrices and written as a sum of r rank-one outer products.](/images/notes/lora/en/low-rank-subspace.svg)

*Fig. 2 Top: factor shapes and parameter compression. Bottom: the same update written as a sum of $r$ rank-one outer products.*

The low-rank constraint applies only to **the update** $\Delta W=sBA$; the base weight $W_0$ itself can remain full rank. Learning $A$ and $B$ avoids the cost of running full fine-tuning first and compressing the difference with SVD afterward.

Whether a small rank suffices is always an empirical question. The [original LoRA paper](https://arxiv.org/abs/2106.09685) showed that very small ranks work well on many benchmarks, whereas a new language or a sharper distribution shift may demand a different rank.

### Suppose we already knew the full fine-tuning update

For a thought experiment, imagine unlimited compute: we run full fine-tuning and denote one layer's learned weight change by $D$. If we are only allowed to keep a single direction, which one captures the most of $D$?

Take its singular value decomposition (SVD):

$$
D=U\Sigma V^\top=\sum_i\sigma_i u_i v_i^\top
$$

Reading right to left, $v_i^\top x$ measures how much of the input aligns with direction $i$, $\sigma_i$ scales that projection, and $u_i$ routes it to an output direction. Ordering singular values from largest to smallest, keeping the top $r$ terms yields a best rank-$r$ approximation in Frobenius norm.

A tiny diagonal matrix makes the catch obvious:

$$
D=\begin{bmatrix}4&0\\0&1\end{bmatrix},
\qquad D_1=\begin{bmatrix}4&0\\0&0\end{bmatrix}
$$

![The complete update turns a circle into an ellipse. The rank-one version turns it into a segment and sends the vertical unit vector to the origin.](/images/notes/lora/en/singular-directions.svg)

*Fig. 3 Watch the red arrow: the zeroed-out lower-right entry can correspond to a rare but critical test case.*

The squared Frobenius norm is simply the sum of squared entries. Here $D_1$ retains 16 out of 17—roughly **94.1%** of the total energy—yet for an input aligned with the vertical axis, the true update is $(0,1)$ while the approximation outputs $(0,0)$.

In a shopping evaluation where only a handful of tasks require walking away because both items exceed the budget, an average score can look great even if truncation erased that behavior entirely.

> **Interview 02** Why might low rank work? Can I choose rank by keeping 95% of the spectral energy?
>
> Pre-training already builds rich reusable representations, so adapting to a downstream task often requires only a small number of coordinated directions; fast spectral decay is a useful clue. Still, the diagonal example shows that a tiny overall matrix error can completely wipe out performance on a rare, high-stakes input direction.
>
> In real LoRA runs you rarely have the full fine-tuning delta anyway. The practical approach is to hold data, target layers, and evaluation fixed while sweeping a few ranks—tracking overspending, premature walk-aways, and regression on ordinary orders separately. If you do run SVD on an existing full delta, always state which layer and training run it came from.
>
> [Adapted from interview reports · Topic index](https://github.com/ninetyhe-90/ai-engineering-interview-questions-company-wise-zh-cn/blob/54e9baa6d7ae2f8ea2ca72fd75cef7d876da3374/README.md#L295)

You will also hear **intrinsic dimension** cited in this context. [That line of work](https://arxiv.org/abs/2012.13255) restricts changes across the entire network to a single low-dimensional subspace to ask how many global degrees of freedom reach target accuracy, whereas LoRA bounds the rank of individual weight matrices—related ideas, but distinct experiments.

### Non-uniqueness of the factorization

Double $B$ and halve $A$, and the model behaves identically. More generally, inserting any invertible $r\times r$ matrix $C$ in the middle preserves the product:

$$
(BC)(C^{-1}A)=BA
$$

Changing $C$ simply changes coordinates inside the bottleneck without changing the external function. When both factors have rank $r$, an $m\times n$ rank-$r$ matrix has $r(m+n-r)$ true degrees of freedom—$r^2$ fewer than the raw number of entries stored in $A$ and $B$.

> **Interview 03** Why might averaging the A factors and the B factors of two trained adapters fail?
>
> Consider $(A,B)$ and $(-A,-B)$: both produce the exact same update $BA$, yet averaging their $A$'s and $B$'s separately yields zero for both matrices. A single sign flip breaks naive factor averaging.
>
> To represent a weighted sum of updates exactly, stack the $A$ factors vertically and concatenate the scaled $B$ factors horizontally (including each adapter's $\alpha/r$ scale), giving a combined rank bound equal to the sum of the individual ranks. Compressing back to the original rank introduces approximation error and requires re-evaluation.

### Counting one layer, then a full network

For a linear layer with input width $d_{\rm in}$ and output width $d_{\rm out}$, $A$ has $r$ rows and $B$ has $r$ columns. Omitting biases, the branch adds:

$$
N_{\rm LoRA}=r(d_{\rm in}+d_{\rm out})
$$

For a $4096\times4096$ projection with 16,777,216 weights, choosing $r=16$ leaves $16\times8192=131{,}072$ trainable parameters—exactly **1/128** of the original matrix.

<study-example kind="rank"></study-example>

Scaling that estimate up to a 32-layer model with adapters on Q and V requires checking the architecture before multiplying by 64:

- Under **standard multi-head attention**, if Q and V are both $4096\times4096$ square matrices, multiplying by 64 gives 8,388,608 parameters.
- Under **grouped-query attention** (GQA), multiple query heads share key and value projections; if V only has 1,024 outputs, its branch costs $16\times5120$ parameters instead.

In the GQA case, the network total drops to $32\times16\times(8192+5120)=$ **6,815,744**—more than a million parameters lower. Always inspect the actual tensor shapes in the model config before quoting parameter counts.

> What about the $2\times2$ toy layer from the opening? Its original matrix had 4 entries, and the two rank-1 factors also had 4. Tiny dimensions clarify the directional geometry; parameter savings only emerge once layer widths grow into the thousands.

### Reading model configs without mixing up heads and layers

With 32 query heads of dimension 128 each, the concatenated query width is $32\times128=4096$. Where does a 1,024-wide value projection come from?

![Eight queries connect to eight, two or one group of keys and values.](/images/notes/lora/en/kv-sharing.svg)

*Fig. 4 Lines show which key-value group each query head reads. Count the red KV blocks before estimating parameters.*

- **Multi-head attention (MHA)** gives every query head its own K and V projections.
- **Multi-query attention (MQA)** shares a single K/V pair across all query heads.
- **Grouped-query attention (GQA)** sits in between: grouping 32 query heads into 8 groups means K and V each need $8\times128=1024$ output dimensions.

For a single sequence of length $T$ across $L$ layers with $h_{kv}$ KV heads of width $d$ and $b$ bytes per entry, a standard dense KV cache takes:

$$
M_{\rm KV}=2LTh_{kv}db
$$

Plugging in $L=32,T=4096,d=128,b=2$, cutting KV heads from 32 down to 8 shrinks the cache from **2 GiB to 512 MiB**. Keep in mind that KV cache is an inference-time history buffer, completely separate from training-time optimizer state.

> **Interview 04** What do GQA, MQA and MLA save compared with MHA? Where does LoRA fit?
>
> [GQA and MQA](https://arxiv.org/abs/2305.13245) reduce the number of independent KV heads, shrinking KV cache capacity and decoding memory bandwidth at the cost of fewer independent representations—a trade-off that has to be benchmarked for quality and speed.
>
> [MLA](https://arxiv.org/abs/2405.04434) jointly compresses keys and values into a low-dimensional latent vector while handling positional information separately. LoRA only constrains training-time weight updates; attaching LoRA to standard attention does not shrink the KV cache.
>
> [Adapted from interview reports · ByteDance](https://github.com/ninetyhe-90/ai-engineering-interview-questions-company-wise-zh-cn/blob/54e9baa6d7ae2f8ea2ca72fd75cef7d876da3374/README.md#L1367)

> **Interview 05** What changes if the model fuses Q, K and V into one projection?
>
> Check the fused tensor shape first. Concatenating Q, K, and V in the GQA example above creates a single $6144\times4096$ linear layer: one rank-16 branch costs $16\times10240=163{,}840$ parameters, with all three outputs sharing a single input projection $A$.
>
> Separate rank-16 adapters on Q, K, and V would cost 294,912 parameters instead. If you only want to adapt Q and V inside a fused layer, your library needs slice-level support—passing a nonexistent module name like `q_proj` silently matches nothing.

## Why A receives no gradient on the first backward pass

Run one backward pass on a fresh LoRA module and print `A.grad`: every entry is zero. That is not a broken autograd hook; it is built into the initialization.

Standard linear LoRA initializes $A$ randomly (Gaussian in the original paper, Kaiming uniform by default in PEFT) and sets $B$ to all zeros. That keeps $BA=0$ at step zero, leaving the pretrained model's initial outputs untouched. Why not set both $A$ and $B$ to zero?

Writing the upstream output gradient as $g=\partial\mathcal L/\partial y$ and omitting dropout, the two factor gradients are:

$$
\begin{aligned}
\nabla_B\mathcal L &= s\,g(Ax)^\top \\
\nabla_A\mathcal L &= s\,B^\top g x^\top
\end{aligned}
$$

Look at both equations side by side: $B$ needs a nonzero signal from $Ax$ to get a gradient, while $A$ needs a nonzero $B^\top$ to transmit error backward.

![A zero B leaves the initial output intact. After an update to B, a gradient can reach A.](/images/notes/lora/en/init-gradient-relay.svg)

*Fig. 5 An actual optimizer step must happen between the two backward passes; accumulating gradients without stepping leaves B stuck at zero.*

Reusing $Ax=2$ with $g=(1,-1)^\top$ and starting from $B=0$ gives:

$$
\nabla_B\mathcal L=\begin{bmatrix}2\\-2\end{bmatrix},
\qquad \nabla_A\mathcal L=0
$$

Seeing an all-zero gradient on $A$ during the very first backward pass is therefore completely expected. Once `opt.step()` moves $B$ away from zero, $A$ starts receiving gradients on the very next step.

The same two equations immediately show what happens under alternative initializations:

- **Both zero**: both gradients vanish identically, so plain gradient descent never moves.
- **Both random**: training can start right away, but the branch injects random noise into the base model from step zero.
- **Zero A, random B**: initial outputs still match the base model, except now $A$ moves first; the two symmetric choices exhibit different training dynamics, as studied in [this initialization analysis](https://arxiv.org/abs/2406.08447).

### Deriving both gradients by hand

Let $h=Ax$ be the intermediate bottleneck vector. The branch adds $s\sum_j B_{ij}h_j$ to output $i$, so perturbing $B_{ij}$ changes output $i$ at rate $s h_j$; multiplying by the upstream gradient $g_i$ gives:

$$
\frac{\partial\mathcal L}{\partial B_{ij}}=s g_i h_j
$$

Arranging all entries into a matrix yields the outer product $s\,g(Ax)^\top$. Stepping one layer further back, error passes through $B^\top$ to reach $h$ as $sB^\top g$, and its outer product with $x$ gives $\nabla_A\mathcal L$.

> **Interview 06** If one example gives B a gradient of rank at most one, must the trained B also have rank one?
>
> No. A single token produces one rank-one outer product, but each token in a sequence and each example in a batch brings a different $Ax$ and upstream error $g$. Summing those outer products across the batch spans multiple independent directions and raises the rank of $B$.
>
> Averaging the loss over valid tokens simply scales the gradient by the same denominator. Also keep the rank of $B$ distinct from the rank of $BA$, which can never exceed the bottleneck width $r$.

> **Interview 07** A had zero gradient on the first backward pass. Why did it change in the checkpoint?
>
> First check whether `A.grad` was an explicit zero tensor or `None`: with weight decay turned on, standard AdamW still shrinks a randomly initialized $A$ when handed a zero tensor, and resuming from an older optimizer state can also apply stored momentum.
>
> Conversely, under 8-step gradient accumulation, $B$ stays zero until `opt.step()` runs, so $A$'s task gradient can legitimately stay zero for eight microbatches in a row. To test initialization cleanly, turn off weight decay and dropout and run two updates from a fresh optimizer.

## Which projections should get adapters?

A store page mixes product titles, past price quotes, and the shopper's budget; to decide what to do next, the model has to locate relevant evidence and carry it forward.

In a standard decoder block, those roles map naturally onto queries Q and values V, which is why `q_proj` and `v_proj` are a common baseline.

![Four attention projections and three feed-forward projections in a decoder block.](/images/notes/lora/en/transformer-injection.svg)

*Fig. 6 Seven standard projection sites along a decoder layer; specific architectures may fuse projections or mix in other attention mechanisms.*

Adapting K helps as well because attention weights come from $QK^\top$, and `o_proj` mixes the multi-head outputs back into the residual stream. In the feed-forward block, `gate_proj`, `up_proj`, and `down_proj` can all host adapters too.

Standard LoRA assigns an independent $(A,B)$ pair to every matched module—64 pairs for Q and V across 32 layers. When expanding to `all-linear`, always print the exact list of matched module names.

**I hit a concrete bug here in the shopping project.** Because Qwen3.5-2B also includes a vision encoder and linear-attention modules, saving a loose suffix like `proj` in the export config risked matching convolution layers inside the vision branch on reload.

Reconstructing **284 exact module paths** from the checkpoint keys—and verifying all 568 $A/B$ tensors loaded properly—gave me a much more reliable check than a wildcard string in a config file.

### Which layer actually compares prices?

It is tempting to point at one attention head and label it the "budget head," yet showing that a head reads a price does not prove it decides the purchase on its own.

Consider a standard SwiGLU feed-forward block (with input $x$ and elementwise product $\odot$):

$$
\begin{aligned}
a&=\operatorname{SiLU}(W_{\rm gate}x)\\
u&=W_{\rm up}x\\
y&=W_{\rm down}(a\odot u)
\end{aligned}
$$

Even after attention gathers 19 and 15.50 into the same token position, the way downstream feed-forward layers combine those signals nonlinearly shapes the final action.

A clean ablation checks Q/V first, then all attention projections, then attention plus feed-forward layers—recording matched paths, trainable parameter counts, and wall-clock time for each. If broader coverage wins, follow up with a parameter-matched comparison so you know the gain comes from placement rather than sheer parameter count.

> **Interview 08** With the same parameter budget, would you double rank or cover more layers?
>
> Start from error analysis on a fixed validation set. If current coverage is very narrow (such as Q/V only), I usually compare smaller rank across more linear layers against higher rank on fewer layers, matching total parameter budgets using true matrix shapes and giving both runs fair tuning.
>
> Check training fit first, then generalization to unseen products. Changing coverage, rank, and scaling simultaneously makes a lower loss curve impossible to attribute.
>
> [Adapted from interview reports · Meituan](https://github.com/ninetyhe-90/ai-engineering-interview-questions-company-wise-zh-cn/blob/54e9baa6d7ae2f8ea2ca72fd75cef7d876da3374/README.md#L1768)

> **Interview 09** What do `target_modules`, `modules_to_save` and `bias` control?
>
> They control three separate things: `target_modules` chooses where LoRA branches attach, `modules_to_save` unfreezes and saves entire extra modules alongside the adapter (such as a new classification head), and `bias` controls whether existing bias terms become trainable. Exact options are documented in the [PEFT LoRA reference](https://huggingface.co/docs/peft/en/package_reference/lora).
>
> Be especially careful with `modules_to_save`: unfreezing a vocabulary-sized output head can completely dwarf the adapter parameter budget. I always print all `requires_grad=True` names and shapes, then reload the saved checkpoint to double-check.

### Changing one hyperparameter at a time

A sensible SFT starting point is $r=16$, $\alpha=32$, branch dropout 0.05, `bias="none"`, and learning rate $10^{-4}$ (online RL runs typically need separate tuning).

**Scaling $s=\alpha/r$.** If the base path outputs 10 and the unscaled branch outputs 2, setting $s=0.5,1,2,4$ shifts the total output to 11, 12, 14, and 18.

That separates scaling from learning rate: modifying $\alpha$ after training still changes inference outputs, whereas changing an optimizer's learning rate has zero effect on a forward pass.

**Rank $r$.** Raising $r$ from 16 to 32 while leaving $\alpha$ at 32 simultaneously cuts $s$ from 2 to 1. To isolate the effect of rank capacity, raise $\alpha$ to 64 as well so $s$ stays constant.

**Regularization and biases.** Branch dropout sits on the input to $A$ and turns off during evaluation, while `bias="none"` keeps original biases frozen. Note that if you unfreeze and save an output head separately, unloading the LoRA weights alone will not restore the original base model.

### Why some variants divide by $\sqrt{r}$ instead of $r$

Write a single entry of $BAx$ as a sum of $r$ small terms. In a simplified thought experiment where those terms are independent, zero-mean, and equal-variance, the total variance scales with $r$, so the typical magnitude grows like $\sqrt{r}$.

Multiplying by $\alpha/r$ then shrinks the typical magnitude by $1/\sqrt{r}$, whereas [rsLoRA](https://arxiv.org/abs/2312.03732) scales by $\alpha/\sqrt{r}$ to cancel that factor out. Real trained components are correlated, so this calculation is an intuition rather than a strict proof.

> **Interview 10** Quadruple rank from 16 to 64 at fixed alpha. What happens to the two scale factors?
>
> The standard LoRA scale drops to one quarter, while the rsLoRA scale drops to one half. Remember that those ratios describe only the scalar prefix—the branch simultaneously gained 48 new directions, so the actual output norm need not scale identically.
>
> Also watch out when switching an existing $r=16$ setup to rsLoRA at the same $\alpha$: the effective scale immediately jumps by $4\times$. Align the initial scale first, then decide whether to retune the learning rate.

Other common LoRA variants target different bottlenecks:

- **[LoRA+](https://arxiv.org/abs/2402.12354)** addresses the gradient asymmetry between $A$ and $B$ by assigning different learning rates to the two factor matrices.
- **[AdaLoRA](https://arxiv.org/abs/2303.10512)** treats total rank as a shared budget, estimating layer importance during training and reallocating capacity to the matrices that matter most.

> **Interview 11** DoRA and PiSSA both involve decompositions. What does each one split?
>
> [DoRA](https://arxiv.org/abs/2402.09353) decomposes weights into magnitude and direction, using a low-rank update to adapt direction while tuning magnitude separately. [PiSSA](https://arxiv.org/abs/2404.02948) decomposes the pretrained weights via SVD, initializing the trainable branch from the principal singular components and freezing the residual.
>
> PiSSA is a good reminder that preserving initial outputs does not require starting from $BA=0$: as long as the two paths sum to the original weight, the branch can start nonzero, which also means standard LoRA's "B moves first" behavior no longer carries over directly.

## Where did the memory go?

Reusing [the previous note's accounting](/en/notes/full-fine-tuning/)—16 bytes per trainable parameter and 2 bytes per frozen BF16 weight—a 7B full fine-tune needs roughly 112 GB for static model state, whereas a LoRA run with 10 million trainable parameters needs:

$$
14\ \mathrm{GB}+0.16\ \mathrm{GB}=14.16\ \mathrm{GB}
$$

The frozen base accounts for 14 GB, while the adapters' weights, gradients, and AdamW states take only about 160 MB. Cutting the rank in half again saves barely 80 MB.

![Static memory for full fine-tuning, LoRA and QLoRA, with the backward path through a frozen layer.](/images/notes/lora/en/memory-and-backprop.svg)

*Fig. 7 The bar chart omits activations; on the right, notice that input gradients still propagate back through the frozen layer.*

> **Interview 12** Can all the roughly 10 GB left on a 24 GB card go to examples in this 7B LoRA estimate?
>
> Not nearly. First check decimal GB versus GiB, then confirm the base dtype, whether embeddings are frozen, and whether the optimizer keeps extra buffers. Whatever headroom remains still has to cover activations, large-vocabulary logits, workspaces, and communication buffers.
>
> Run one short example and one long example through an optimizer step and compare peak memory. If only the long example OOMs, target sequence-dependent terms (microbatch size, checkpointing, fused cross-entropy) rather than shaving tens of megabytes off the rank.
>
> [Adapted from interview reports · Topic index](https://github.com/ninetyhe-90/ai-engineering-interview-questions-company-wise-zh-cn/blob/54e9baa6d7ae2f8ea2ca72fd75cef7d876da3374/README.md#L310)

### Do frozen layers still participate in backpropagation?

Look at a single frozen linear layer $y=W_0x$. As long as an earlier layer contains a trainable adapter, backpropagation must still compute how the loss varies with $x$:

$$
\nabla_x\mathcal L=W_0^\top g
$$

Even though we skip computing and storing the weight gradient for $W_0$, we still run the forward pass and multiply by $W_0^\top$ to pass gradients upstream.

That explains why cutting trainable parameters by 99% does not make training 100x faster. Writing both paths together (with dropout off):

$$
\nabla_x\mathcal L=W_0^\top g+sA^\top B^\top g
$$

Error flows back along both the base and the branch; freezing $W_0$ eliminates only its own parameter gradient and optimizer state.

> **Interview 13** Could we put the entire frozen base under `torch.no_grad()` to save memory?
>
> Not safely. Wrapping a forward pass that contains trainable adapters inside `torch.no_grad()` strips the autograd graph from those adapters too, and even wrapping an individual frozen linear layer breaks the $W_0^\top g$ gradient path needed by upstream adapters.
>
> Only a purely frozen prefix with no earlier trainable parameters or differentiable inputs can be safely run without gradients. Always trace every path from the loss to the earliest trainable weight before placing a `no_grad` boundary.

## Compressing the frozen base into four bits

Since the frozen base dominates that 14.16 GB total, the next step is storing each weight as a compact 4-bit code and reconstructing an approximate float only when multiplying.

That is the design behind **QLoRA**. Four bits offer 16 possible codes, so the main design question becomes **where to place those 16 quantization levels**.

![Exact 16-level NF4 normal quantiles compared with uniform 4-bit ticks under a Gaussian bell curve, with margin notes on double quantization and compute precision.](/images/notes/lora/en/qlora-nf4.svg)

*Fig. 8 Left: NF4 packs more ticks near zero than uniform 4-bit. Right: double quantization savings and on-the-fly BF16 compute.*

- **NF4 (NormalFloat 4-bit)**: pretrained weights tend to cluster densely near zero and thin out at the extremes. Uniform spacing wastes codes in the sparse tails, whereas NF4 uses normal quantiles to pack more levels where weights actually live.
- **Double quantization**: each block of weights carries a scale factor—one FP32 scale per 64 weights adds $32/64=0.5$ bits per weight. Quantizing those scale factors themselves saves roughly 0.37 bits per parameter in the paper.
- **Paged optimizers**: unified memory pages optimizer state between GPU and CPU during memory spikes, preventing OOM crashes at the cost of extra transfer time if paging happens frequently.

For a 7B model, raw 4-bit weights occupy roughly 3.5 GB, plus quantization metadata, unquantized modules, and floating-point adapters. Compute can run in BF16 while adapters stay in floating point. If a BF16 base already fits comfortably in VRAM, benchmark actual throughput before turning on 4-bit quantization.

### Seeing the problem with a uniform ruler

To see why uneven spacing matters, try a **uniform symmetric** ruler first: 15 integer codes from $-7$ to $7$ (leaving one 4-bit code unused).

For a small block of weights, divide the largest absolute value by 7 to set the step size $s_q$ (assuming at least one nonzero entry):

$$
\begin{aligned}
q&=\operatorname{clip}(\operatorname{round}(w/s_q),-7,7)\\
\hat w&=s_q q
\end{aligned}
$$

![With a block maximum of 7 the value 0.3 rounds to zero. With a maximum of 0.7 it lands on the third tick.](/images/notes/lora/en/quantization-blocks.svg)

*Fig. 9 A single large neighbor stretches the grid enough to wipe 0.3 down to zero in uniform quantization.*

One outlier stretches the entire step size and degrades every smaller weight sharing the same scale. Per-tensor, per-channel, and group-wise quantization simply trade off how broadly a ruler is shared: finer groups preserve accuracy better while storing more scale factors.

For asymmetric ranges, affine quantization adds an integer **zero point** $z$ representing real zero. Mapping $[-1,2]$ onto $[0,15]$ yields step size 0.2 and zero point 5, encoding 0.6 as $0.6/0.2+5=8$.

Dequantization reverses the shift first: $\hat w=s_q(q-z)$. Without its scale and zero point, a raw integer code has no meaning.

> **Interview 14** With block scaling in place, why does NF4 still need 16 unevenly spaced values?
>
> Block scaling sets the overall range of a block, whereas the codebook determines how the 16 ticks are distributed inside that range. When most weights cluster tightly around zero, uniform ticks remain too coarse in the dense center; NF4 places ticks at normal quantiles while preserving an exact zero.
>
> Real normalized blocks do not always follow an exact Gaussian, so NF4, FP4, and uniform integer formats are simply different codebooks with different reconstruction rules that should be benchmarked on the target task and hardware.
>
> [Adapted from interview reports · Topic index](https://github.com/ninetyhe-90/ai-engineering-interview-questions-company-wise-zh-cn/blob/54e9baa6d7ae2f8ea2ca72fd75cef7d876da3374/README.md#L298)

### What is a quantile?

Picture a [normal distribution](/en/notes/normal-distribution/) curve and place a vertical cut leaving one quarter of the area to its left: that position is the 25th percentile. If $\Phi$ maps a value to its cumulative probability, $\Phi^{-1}(p)$ maps a probability back to its position.

Near the peak where density is highest, gaining a fixed slice of area takes only a tiny horizontal step; out in the tails, the same slice spans a much wider interval. Allocating ticks by equal probability naturally packs them tightly around zero. The real NF4 codebook adds special handling for exact zero and range normalization, so treat the 15-code integer ruler above purely as a conceptual warm-up.

> **Interview 15** Where do the savings of about 0.37 bits per weight from double quantization come from?
>
> Using the paper's block sizes, storing one FP32 scale per 64 weights costs $32/64=0.5$ bits per weight. Quantizing those scales to 8 bits and adding one FP32 secondary scale per 256 primary scales lowers the cost to $8/64+32/(64\times256)\approx0.127$ bits per weight.
>
> The savings come to about 0.373 bits per parameter—roughly 0.33 GB across 7B eligible weights after dividing bits by 8, before accounting for alignment, offsets, and unquantized layers.

### Which precisions a gradient actually touches

In the forward pass, the kernel reads 4-bit codes and block scales, reconstructs approximate weights $\widehat W_0$ on the fly, and multiplies them in BF16 without keeping a permanent full-precision copy of the base in VRAM.

During backpropagation, input gradients likewise pass through $\widehat W_0^\top$, while the trainable $A$ and $B$ matrices stay in floating point throughout. **The optimizer never has to update a 4-bit integer.**

> **Interview 16** Is QLoRA quantization-aware training? Where does PTQ fit?
>
> They sit at different stages: post-training quantization (PTQ) compresses an already-trained model, sometimes with a small calibration set, whereas quantization-aware training (QAT) simulates deployment rounding and clamping in the forward pass and uses a straight-through estimator (STE) during backward so weights learn to tolerate quantization (see this [PyTorch QAT walkthrough](https://pytorch.org/blog/quantization-aware-training/)).
>
> QLoRA freezes the quantized base and learns floating-point adapters alongside it rather than updating quantized base weights directly. If deployment merges the adapter back and requantizes, that final merged artifact needs its own evaluation.
>
> [Adapted from interview reports · Apple](https://github.com/ninetyhe-90/ai-engineering-interview-questions-company-wise-zh-cn/blob/54e9baa6d7ae2f8ea2ca72fd75cef7d876da3374/README.md#L1195)

> **Interview 17** Why did the shopping project use ordinary LoRA? Can it claim a win over QLoRA?
>
> The verifiable fact in the project is that Qwen3.5-2B fit comfortably in BF16, so ordinary LoRA gave a clean baseline with straightforward module verification and merging. QLoRA would shrink static base weights, while long-trajectory activations and vocabulary logits would still need separate accounting.
>
> I have not run a matched full fine-tuning, LoRA, and QLoRA ablation to claim an accuracy winner. To run a fair comparison, I would fix the dataset and evaluation and report peak VRAM, valid tokens per second, budget violation rate, and regression on general tasks side by side.
>
> [Adapted from interview reports · JD.com](https://github.com/ninetyhe-90/ai-engineering-interview-questions-company-wise-zh-cn/blob/54e9baa6d7ae2f8ea2ca72fd75cef7d876da3374/README.md#L1685)

## Verifying two backward passes in PyTorch

You do not need a large checkpoint to verify the math—wrapping a plain floating-point `nn.Linear` lets you run the entire check on CPU.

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

Notice that `forward` computes $Ax$ first and then multiplies by $B$; forming $BA$ explicitly on every forward pass would allocate a full dense matrix as large as the base weight.

Next, run two SGD steps against a simple mean-squared loss to watch the gradients hand off from $B$ to $A$:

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

Running on CPU with PyTorch 2.12.1 in default float32 produced:

- Step 0: **0** for A, and roughly **0.57572** for B.
- Step 1 (after one update): roughly **0.00682** for A, and **0.56228** for B.

The merge assertion also passed with a maximum absolute error near $5.96\times10^{-8}$. Across different PyTorch builds or hardware, verify that $A$'s gradient turns nonzero only on the second backward pass rather than matching trailing digits.

### Two quick self-checks

Cover `LoRALinear` and rewrite it from memory against four checks: step-zero output matches the base exactly, the base receives no gradients, $B$ receives a gradient on step zero before $A$ does, and merging matches the unmerged output within tolerance.

Then run the two CPU snippets below. The first reproduces the opening geometric counterexample directly via [SVD](https://docs.pytorch.org/docs/stable/generated/torch.linalg.svd.html):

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

Expect roughly 0.9412 and a zero vector. Try keeping only the second singular direction instead: the vertical response comes back, while how much total squared energy remains?

The second snippet checks the GQA parameter calculation and uniform quantization round-trip (returning reconstructed floats, without real 4-bit packing or quantized kernels):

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

This prints **6,815,744** parameters and reconstructed values of **0.0** and **0.3**. Bump the outlier to 70 and see what survives of 0.3.

### Scaling up to a real 4-bit checkpoint

The single-GPU example below uses Qwen2.5-7B to show standard linear layers with Transformers, PEFT, and bitsandbytes on a BF16-capable GPU (the shopping project itself used ordinary LoRA on Qwen3.5-2B):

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

At this point the adapter is only wired up and has not seen any training data. Plug in a `dataloader` formatted with the model's chat template (using `-100` on non-assistant labels):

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
> Do not stop at `print_trainable_parameters()`. Inspect the actual instantiated layer classes, quantization config, and memory footprint; list every `requires_grad=True` parameter to make sure no base weights unfroze; and verify storage format, compute dtype, and optimizer state independently.
>
> Then run two updates on a small nonempty batch to confirm finite loss, healthy $A/B$ gradients, and actual weight movement, followed by saving, reloading, and checking fixed inputs.

## Reloading and merging

The saved folder holds only the adapter weights and configuration. To deploy or evaluate, load the exact same base revision and tokenizer, then attach the adapter (`base` below refers to that freshly loaded model):

```python
from peft import PeftModel

agent = PeftModel.from_pretrained(
    base, "./lora_adapter"
).eval()
```

Keeping adapters separate works well when one base model serves multiple tasks. When serving a single task with dropout turned off, matrix distributivity collapses both paths into one:

$$
W_0 x+sBAx=(W_0+sBA)x
$$

Merging precomputes $W_0+sBA$ once and saves the resulting dense weights, eliminating extra adapter overhead at inference.

In production, however, precision nuances matter. Adding small updates into a BF16 weight can lose tiny changes to rounding, and in QLoRA the dequantized base used during training ($\widehat W_0$) is not identical to the original higher-precision base ($W_0$).

Because of that, I always keep an **attached (unmerged)** reference run, compare logits and actual tool calls on fixed inputs after merging, and repeat the check if the merged weights are quantized again for serving.

![The attached path uses a dequantized base. The merged path adds the same update to the original base. The third path quantizes the result again.](/images/notes/lora/en/merge-precision.svg)

*Fig. 10 The first comparison swaps the base matrix; the second adds requantization. Changing one step at a time keeps discrepancies easy to isolate.*

Assuming identical branches and ignoring rounding for a moment, the gap between the first two rows reduces to:

$$
y_{\rm merged}-y_{\rm attached}
=(W_0-\widehat W_0)x
$$

Outputs can shift even when the merge code itself has zero bugs. Use the exact same base tensor to verify distributivity, and use the exact production weights to sign off on deployment.

> **Interview 19** The merged result differs by only a thousandth. How would you show users cannot tell?
>
> A small absolute logit difference is not automatically harmless: if the top two actions are only $10^{-4}$ apart, a $10^{-3}$ shift flips the decision. Start by measuring logit error and top-choice flip rate on fixed prefixes, then replay full trajectories to locate the earliest divergence.
>
> Pay special attention to edge cases—prices sitting right on the budget boundary, tied candidates, and pairs where both items exceed budget—and benchmark prefill, token decode speed, and peak VRAM on the target hardware as well.
>
> [Adapted from interview reports · Mistral AI](https://github.com/ninetyhe-90/ai-engineering-interview-questions-company-wise-zh-cn/blob/54e9baa6d7ae2f8ea2ca72fd75cef7d876da3374/README.md#L798)

> **Interview 20** Do ten stores with ten adapters require ten copies of the base model?
>
> No—provided they share the same base revision, vocabulary, and a serving engine with multi-LoRA support, requests can share one frozen base and route to the right adapter dynamically at a modest routing and compute cost. Merging removes the extra linear branch for a single task, but distinct merged models require separate weight storage or switching infrastructure.
>
> One subtle catch: different adapters produce different keys and values, so any prefix KV cache reuse must isolate entries by every adapter ID that affects those layers.

### When training appears to do nothing

If a freshly trained adapter behaves identically to the base model, I walk through six checks in order:

1. **Module names**: confirm target linear layers actually matched and did not accidentally hit a vision module or match zero layers.
2. **Label masks**: decode the supervised tokens of one real example to verify the switch or walk-away action was not masked to `-100`.
3. **Gradients**: inspect both $A$ and $B$ after `backward()` and before `zero_grad()`, across at least one `opt.step()`.
4. **Optimizer registration**: verify adapter parameters are inside the optimizer and diff a fixed slice before and after stepping.
5. **Reloading**: toggle the adapter on and off on a fixed input and inspect raw logits—scores can shift even before the top token flips.
6. **Tiny overfit check**: verify the pipeline can fit 20–30 good trajectories before testing held-out generalization.

Watch out for the quieter failure mode too: falling training loss paired with eroding performance on general tasks. Even though detaching LoRA recovers the frozen base, production serves the sum of both paths, so mix in replay tasks and evaluate old and new skills together.

### Where else can a small parameter budget live?

**Parameter-efficient fine-tuning (PEFT)** covers a wider family of lightweight adaptation methods. The most direct way to read the diagram below is to ask where the newly learned parameters live once training finishes.

![Four paths place trainable vectors at the input, in layer KV prefixes, in a nonlinear adapter or in a linear parallel branch.](/images/notes/lora/en/adapter-locations.svg)

*Fig. 11 Red marks where new parameters attach, which directly determines what extra work remains at inference time.*

- **[Prompt tuning](https://arxiv.org/abs/2104.08691)** prepends a short sequence of trainable embeddings to the input—vectors in embedding space that need not correspond to any readable text prompt.
- **[Prefix tuning](https://arxiv.org/abs/2101.00190)** injects learnable key-value prefixes into attention layers, and **[P-Tuning v2](https://arxiv.org/abs/2110.07602)** similarly extends continuous prompts across deeper layers; when reading an implementation, check which layers receive them and how they are parameterized.
- **[Serial adapters](https://arxiv.org/abs/1902.00751)** insert a small bottleneck block (down-project, nonlinearity, up-project, residual add) directly into the hidden-state path. That intermediate nonlinearity prevents the simple linear merge that LoRA enjoys.

> **Interview 21** How can a soft prompt have fewer parameters and still run more slowly?
>
> Fewer parameters does not automatically mean lower inference latency. Soft input prompts lengthen the processed sequence, layer prefixes consume extra KV cache capacity, and serial adapters add extra sequential kernels—whereas a merged linear LoRA folds cleanly into the original matrix multiply.
>
> Parameter count, context length, and kernel count stress different hardware limits, so always benchmark time to first token, decode throughput, and peak memory at production lengths and concurrency.
>
> [Adapted from interview reports · Topic index](https://github.com/ninetyhe-90/ai-engineering-interview-questions-company-wise-zh-cn/blob/54e9baa6d7ae2f8ea2ca72fd75cef7d876da3374/README.md#L301)

> **Interview 22** For a recommendation ranking task tomorrow, would you reuse the shopping agent's rank and target layers?
>
> Not blindly—start from the inputs and head structure. If the ranking task adds a randomly initialized scoring head, that head must be trained and saved properly; if user features align closely with existing representations, compare soft prompts and lightweight LoRA first; if the distribution shift is large, test wider layer coverage or full fine-tuning.
>
> Evaluation has to change in lockstep: split strictly by time to prevent future leakage, and track ranking quality, cold-start cohorts, and online latency rather than shopping order accuracy.
>
> [Adapted from interview reports · Tencent](https://github.com/ninetyhe-90/ai-engineering-interview-questions-company-wise-zh-cn/blob/54e9baa6d7ae2f8ea2ca72fd75cef7d876da3374/README.md#L1485)

## One last shopping question

Store prices change every day—should you retrain a fresh LoRA adapter every morning?

No. Live tools handle changing prices and RAG handles reference documents; what belongs in model weights are reusable behavioral habits, such as selecting variants when a listing shows a price range or backing out to inspect an alternative when the first item exceeds budget.

Demonstrations, preference pairs, and online rewards drive SFT, DPO, and GRPO respectively, while LoRA simply decides which parameters receive those updates.

For primary references, compare the [LoRA paper](https://arxiv.org/abs/2106.09685), the [QLoRA paper](https://arxiv.org/abs/2305.14314), and the [PEFT quantization guide](https://huggingface.co/docs/peft/en/developer_guides/quantization).

With parameter and memory budgets clear, we head back to the cart next: [why learning to buy can make walking away harder](/en/notes/shopping-rl/).

## Ten minutes before an interview

<study-review></study-review>

- **Minutes 1–2.** Explain low-rank constraints via the [vanishing direction](#ask-02), and keep the counterexample to [naive factor averaging](#ask-03) ready.
- **Minutes 3–4.** Sketch [GQA](#ask-04), compute [fused projection counts](#ask-05), and derive both [outer-product gradients](#ask-06).
- **Minutes 5–7.** Connect [layer coverage](#ask-08), [rank and scaling](#ask-10), and [why frozen layers still backpropagate](#ask-13), alongside one single-variable experiment.
- **Minutes 8–10.** Compute [double quantization savings](#ask-15), defend [the project's LoRA choice](#ask-17) and [merge verification](#ask-19), and contrast inference costs against [soft prompts](#ask-21).

### Explain it aloud

**30 seconds.** Without saying "dimensionality reduction," explain how one signal steers multiple outputs, and check that you attached the rank constraint to the update rather than the base weights.

**Two minutes.** Take a $4096\times4096$ matrix from shape counting all the way to the first backward pass; then flip initialization to random $B$ and zero $A$, and state what reverses.

**Three minutes.** Given one 24 GB GPU and long shopping transcripts, estimate static memory for full fine-tuning, LoRA, and QLoRA, name what still scales with sequence length, and explain how you would measure peak VRAM.

**Five minutes.** Walk through verifying the 284 module paths and 568 tensors from the shopping project. If success drops after reload, isolate base weights, chat template, attachment, precision, and full trajectories step by step, clearly separating observed project results from proposed future ablations.
