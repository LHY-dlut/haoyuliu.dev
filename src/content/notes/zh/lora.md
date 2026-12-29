---
title: 从低秩更新出发，理解 LoRA 与 QLoRA
description: 面向初学者的完整笔记：从全参数微调与矩阵直觉讲起，一步步梳理 LoRA 原理、参数计算、初始化、显存账本、QLoRA、代码实现与排障方法。
date: 2026-12-28
lang: zh
translationKey: lora
series: 大模型
---

## 为什么需要 LoRA：先从全参数微调说起

如果你还不熟悉「模型参数」和「全参数微调」到底在做什么，可以先读上一篇配套笔记 [从零理解全参数微调：以多步购物 Agent 为例](/zh/notes/full-fine-tuning/)。这里我们先用一句话把起点接上：预训练好的大模型体内有几十亿个浮点数权重（记作 $W_0$），所谓**全参数微调**，就是拿着下游任务的数据，把这几十亿个数字全部放开重新训练，学出新的权重 $W = W_0 + \Delta W$。

假设现在有一个 `Qwen 7B`（或我们购物项目里的 `Qwen3.5-2B`），你希望它成为一个靠谱的业务助手——懂得电商或购物领域术语、按规范处理预算与退款、严格输出结构化 JSON，或者在 `ShopSimulator` 里一步步调工具完成搜索、核价与下单。全参数微调固然最直接，却有两笔沉重的账：

- **训练显存极高**：7B 模型约有 70 亿个参数，训练时不仅要存权重本身，还要为每个参数存梯度、FP32 主权重以及 AdamW 的一阶/二阶动量，还没算上长对话的中间激活值，静态显存就已超过 110 GB。
- **多任务成本高**：全参数微调会改写一整份模型文件；如果你同时有电商客服、法律问答、医疗咨询三个业务，就得分别保存和部署三份完整的 7B 模型。

这时不妨退一步想：**一个已经读过海量文本、具备语言理解与逻辑推理能力的大模型，为了学会某一个具体业务的规矩和输出格式，真的需要自由改动全部 70 亿个参数吗？**

2021 年微软研究团队提出的 **LoRA（Low-Rank Adaptation，低秩适配）** 给出了一个优雅的解法，它也是目前应用最广的参数高效微调（PEFT）方法。你可以把预训练模型想象成一本已经印好的厚教科书：

- 全参数微调相当于允许你在整本书的每一页上涂改重写；
- LoRA 相当于**保持原书一字不动（冻结 $W_0$）**，只在旁边夹进一份薄薄的修订笺，专门记下当前任务需要的改动。

用模型的时候，把「原书」和「修订笺」合在一起看；等到要切换不同业务时，电商、法律、医疗各自保存自己那份几十 MB 的 LoRA 权重即可，全部共享同一份原始预训练底座。

## LoRA 的核心原理：用两个小矩阵表示变化量

我们把镜头拉近到 Transformer 里的一个普通线性层（暂时忽略偏置项）。预训练模型原来的前向计算很简单，就是把输入向量 $x$ 乘上原始权重矩阵 $W_0$：

$$
y = W_0 x
$$

经过全参数微调之后，权重从 $W_0$ 变成了 $W = W_0 + \Delta W$，输出变成 $y = (W_0 + \Delta W)x$。这里的 $\Delta W$ 就是微调学到的权重变化量。如果 $W_0$ 是一个 $4096 \times 4096$ 的大矩阵，那么全参微调学出的 $\Delta W$ 同样是 $4096 \times 4096$，单这一层就有约 **1678 万** 个参数需要更新。

LoRA 的核心想法非常朴素：既然我们只需要学习「变化量」$\Delta W$，能不能不直接学一个巨大的 $4096 \times 4096$ 矩阵，而是用**两个细长的小矩阵** $A$ 和 $B$ 相乘来近似它，即 $\Delta W = BA$？再加上一个缩放系数 $\alpha / r$，就得到了整个 LoRA 最核心、最值得记住的公式：

$$
y = W_0 x + \frac{\alpha}{r} B A x
$$

![LoRA 在训练阶段的并行低秩旁路结构与推理阶段的线性权重合并示意。](/images/notes/lora/lora-architecture.svg)

*图 1：训练阶段冻结 $W_0$、只更新低秩旁路 $A$ 与 $B$；推理关闭 Dropout 后可线性合并。*

整条前向链路用一句话就能说清：**左边原模型照常算 $W_0 x$，右边 LoRA 旁路先经过可选的 Dropout，再用 $A$ 降维、用 $B$ 升维、乘上缩放系数 $\alpha / r$ 算出一个修正量，最后把两边的结果相加得到输出 $y$。** 公式里每个符号的分工也很明确：

- $W_0$：原始预训练权重矩阵，训练期间**完全冻结**；
- $A$：降维矩阵，把高维输入压缩到低维中间表示，**参与训练**；
- $B$：升维矩阵，把低维表示映射回输出维度，**参与训练**；
- $r$：低秩旁路的中间维度（秩），属于人为设置的超参数；
- $\alpha$：缩放超参数，与 $r$ 组成缩放系数 $\alpha / r$，控制 LoRA 分支对最终输出的影响幅度。

## 什么叫「低秩」，它到底省了多少参数

### 不用数学证明，也能听懂「秩」和「低秩」

初学线性代数的人看到「秩（Rank）」容易犯怵。其实不用背定理，你只需要记住它的直觉含义：**矩阵的秩，就是这个矩阵里真正互不重复、彼此独立的信息方向有多少个。**

看下面这个 $3 \times 3$ 矩阵：

$$
\begin{bmatrix}
1 & 2 & 3 \\
2 & 4 & 6 \\
3 & 6 & 9
\end{bmatrix}
$$

它看起来有 3 行 3 列共 9 个数，但稍微一瞄就能发现：第二行不过是第一行的 2 倍，第三行是第一行的 3 倍。也就是说，真正独立的信息方向只有 1 个，所以它的秩是 $1$。

回到 LoRA。假设原始矩阵 $W_0 \in \mathbb{R}^{4096 \times 4096}$，我们设定中间维度 $r = 16$。那么：

$$
A \in \mathbb{R}^{16 \times 4096}, \qquad B \in \mathbb{R}^{4096 \times 16}
$$

输入 $x$ 先经过 $A$ 从 $4096$ 维压成 $16$ 维，再经过 $B$ 从 $16$ 维拉回 $4096$ 维。虽然乘积 $BA \in \mathbb{R}^{4096 \times 4096}$ 恢复成了原来的尺寸，但因为所有信息都挤过了宽度只有 16 的窄通道，所以它最多只能表达 16 个独立方向，也就是 $\operatorname{rank}(BA) \le 16$。直觉上，你可以把 $A$ 理解成「从输入里挑出少量和当前任务最相关的特征」，把 $B$ 理解成「把这些特征重新组合成对输出的修正」。

为什么这么少的方向居然够用？拿情感分类或者购物工具调用来说，预训练模型早就明白「高兴」「失望」「价格」「预算」是什么意思，微调往往只是在教它：哪些表达算正面、遇到模糊情况怎么判、调用工具必须按什么 JSON 格式吐出来。这些调整集中在相对低维的子空间里，并不需要把底座全部重新洗牌。

> 这里有一个非常容易答反的误区：**LoRA 并不是在说大模型的原始权重 $W_0$ 本身是低秩的**——$W_0$ 完全可以是满秩矩阵。LoRA 依赖的是一个经验假设：预训练模型在适配下游任务时，所需要的**权重更新量 $\Delta W$** 往往具有较低的内在秩，因此可以用低秩乘积 $BA$ 有效近似。当然，这只是经验规律，不保证所有复杂任务在极小的 $r$ 下都能学好。

顺便理清一个常被拿来对比的概念：**LoRA 和奇异值分解（SVD）有什么关系？** SVD 是对一个**已经算出来的**稠密矩阵做分解，保留最大的若干奇异值来拼出低秩近似；标准 LoRA 绝不会先做一次昂贵的全参数微调得到完整 $\Delta W$ 再做 SVD，而是直接把结构设成 $BA$，通过梯度下降端到端地学出 $A$ 和 $B$。

### 一步步算清 LoRA 到底省了多少参数

假设某个线性层的输入维度是 $d_{\mathrm{in}}$，输出维度是 $d_{\mathrm{out}}$：

- 原始线性层参数量：$N_{\mathrm{full}} = d_{\mathrm{in}} \times d_{\mathrm{out}}$；
- LoRA 旁路参数量：$A$ 占 $r \times d_{\mathrm{in}}$，$B$ 占 $d_{\mathrm{out}} \times r$，合起来是

$$
N_{\mathrm{LoRA}} = r(d_{\mathrm{in}} + d_{\mathrm{out}})
$$

我们来亲手算一道最经典的例子。设某层权重是 $4096 \times 4096$，取 $r = 16$：

$$
N_{\mathrm{full}} = 4096 \times 4096 = 16{,}777{,}216
$$

$$
N_{\mathrm{LoRA}} = 16 \times 4096 + 4096 \times 16 = 131{,}072
$$

两者一除，可训练参数占比只有 $131{,}072 / 16{,}777{,}216 = 0.78125\%$，恰好是原矩阵的 **$1/128$**。由于 $N_{\mathrm{LoRA}}$ 和 $r$ 严格成正比，**秩每翻一倍，可训练参数量也跟着翻一倍**：在同一个 $4096 \times 4096$ 矩阵上，$r = 4$ 对应 $32{,}768$（$0.195\%$），$r = 8$ 对应 $65{,}536$（$0.391\%$），$r = 16$ 对应 $131{,}072$（$0.781\%$），$r = 32$ 对应 $262{,}144$（$1.563\%$），$r = 64$ 对应 $524{,}288$（$3.125\%$），$r = 128$ 则是 $1{,}048{,}576$（$6.25\%$）。

再放大到整张 7B 模型算一笔总账。假设模型有 32 层 Transformer，隐藏维度为 $4096$，每层只给 $Q$ 和 $V$ 两个 $4096 \times 4096$ 矩阵注入 $r = 16$ 的 LoRA，总可训练参数就是：

$$
32 \times 2 \times 16 \times (4096 + 4096) = 8{,}388{,}608
$$

大约 **839 万**个参数，只占 7B 模型的约 $0.12\%$。不过到了真实模型上还要多留一个心眼：如今主流大模型（如 LLaMA 3、Qwen 系列）普遍采用**分组查询注意力（GQA）**，$K$ 和 $V$ 的输出维度往往比 $Q$ 小。例如 $Q$ 仍是 $4096 \times 4096$，而 $V$ 缩小到了 $1024 \times 4096$，那么同样给 32 层的 $Q$、$V$ 加 $r = 16$ 的 LoRA，参数量就变成：

$$
32 \times 16 \times \bigl[(4096 + 4096) + (4096 + 1024)\bigr] = 6{,}815{,}744
$$

因此估算具体模型的 LoRA 参数量时，一定要先确认模型层数、各投影矩阵的实际维度（是否 GQA）以及注入位置。

## 为什么 A 随机初始化、B 初始化为零

标准线性层 LoRA 有一条非常巧妙的初始化规则：**$A$ 矩阵随机初始化**（原论文使用高斯分布，Hugging Face PEFT 线性层默认使用 Kaiming Uniform），**$B$ 矩阵全部初始化为 $0$**。

先看「为什么 $B$ 要归零」。把 $B = 0$ 代回核心公式 $y = W_0 x + \frac{\alpha}{r} B A x$，立刻有 $BA = 0$，于是 $y = W_0 x$。这保证了**刚把 LoRA 挂上去、还没开始训练的第 0 步，模型输出与原始预训练模型一模一样**，不会用毫无意义的随机噪声把底座原本的能力打乱，训练拥有一个极其平稳的起点。

紧接着初学者自然会问：**「既然想让起点为 0，那把 $A$ 和 $B$ 全设成 0 不行吗？」**

答案是**不行**。我们用初中就能看懂的标量乘法 $y = ab$ 建立直觉：它对 $a$ 求导得 $\frac{\partial y}{\partial a} = b$，对 $b$ 求导得 $\frac{\partial y}{\partial b} = a$。如果 $a$ 和 $b$ 一开始全等于 $0$，那么两个导数也双双等于 $0$——梯度全是零，优化器根本不知道该往哪儿走，参数永远卡死在零点。

放到矩阵链式法则下，记损失为 $\mathcal{L}$，LoRA 旁路中 $B$ 和 $A$ 各自的梯度分别是：

$$
\frac{\partial \mathcal{L}}{\partial B} = \frac{\alpha}{r}\,\frac{\partial \mathcal{L}}{\partial y}(Ax)^\top, \qquad \frac{\partial \mathcal{L}}{\partial A} = \frac{\alpha}{r}\,B^\top \frac{\partial \mathcal{L}}{\partial y}\,x^\top
$$

盯着这两条公式，把标准初始化（$A$ 随机、$B = 0$）的启动过程放慢动作看一遍，一切就豁然开朗了：

1. **训练开始前（第 0 步）**：$A$ 是非零随机数，$B = 0$，所以 $BA = 0$，模型初始输出不受干扰。
2. **第一次反向传播**：因为 $B^\top = 0$，所以 **$A$ 的梯度恰好为 $0$**；但因为 $A$ 随机且非零，$Ax$ 一般非零，因此 **$B$ 的梯度通常不为 $0$**。
3. **优化器第一步更新**：$A$ 原地不动，**$B$ 率先被更新成一个非零矩阵**。
4. **第二次反向传播起**：此时 $A$ 和 $B$ 都已经非零，两者的梯度全部生效，此后两个矩阵共同学习。

如果自己用 PyTorch 搭一个迷你 LoRA 层跑随机输入和 MSE 损失做验证，你会亲眼看到完全吻合的结果：采用「$A$ 随机、$B$ 全零」时，第一次反向传播后 $A$ 的梯度范数精确等于 `0`，而 $B$ 的梯度范数明显大于 `0`；执行一步更新后再做第二次反向传播，$A$ 和 $B$ 的梯度范数便双双变为非零。这也解释了另外两种组合的命运：

- **$A$ 全零、$B$ 全零**：第一次反向传播两个梯度范数全是 `0`，训练彻底无法启动。
- **$A$ 随机、$B$ 随机**：第一次反向传播两者都能立刻拿到非零梯度，但第 0 步 $BA \neq 0$，直接破坏了初始输出一致性。
- **$A$ 全零、$B$ 随机**：同样能满足初始 $BA = 0$，且第一步换成 $A$ 先拿到非零梯度、训练也能启动。不过两者在优化动力学上并不完全对称——Hayou 等人在 NeurIPS 2024 的研究（*The Impact of Initialization on LoRA Finetuning Dynamics*）指出，在其研究设定下，「$A$ 随机、$B$ 归零」通常允许使用更大的稳定学习率，平均收敛表现也更好。

## LoRA 应该加在 Transformer 的哪些位置

如果你对 Transformer 内部结构还不太熟，可以先对照下面这张 LLaMA / Qwen 类主流解码器层的结构图。每一层里主要有两大块——**自注意力模块（Attention）**和**门控前馈网络（SwiGLU MLP）**——一共藏着七个最常挂 LoRA 的二维线性投影矩阵：

![Transformer 解码器层（LLaMA / Qwen 结构）中七个线性投影的 LoRA 注入位置示意。](/images/notes/lora/transformer-injection.svg)

*图 2：经典最小方案常从 `q_proj`、`v_proj` 起步；在资源允许时，工程实践常扩展到全部七个线性投影。*

这七个矩阵各自管的事情其实很直观：

- **自注意力模块里的四个投影**：`q_proj` 生成 Query，决定当前 token 打算去「问」什么信息；`k_proj` 生成 Key，决定各个位置的信息如何被匹配；`v_proj` 生成 Value，决定最终被挑出来聚合传递的信息内容；`o_proj` 负责把多个注意力头的结果重新整合回隐藏维度。
- **SwiGLU MLP 里的三个投影**：`gate_proj` 经过 SiLU 激活后控制特征门控开关；`up_proj` 把特征投影到更高维的中间空间；两者逐元素相乘后，再由 `down_proj` 压回原来的隐藏维度。

### 为什么经典配置常选 Q 和 V，现在却常选全线性层

回头看注意力公式 $\operatorname{Attention}(Q,K,V)=\operatorname{softmax}(QK^\top/\sqrt{d_k})V$：调 $Q$ 相当于调整模型「更关注上下文里的哪一段」，调 $V$ 相当于调整「最终提炼出来的信息内容」。在 LoRA 原论文的 GPT-3 实验里，在固定总参数预算的前提下，把预算同时分给 $Q$ 和 $V$ 取得了非常稳健的表现。至于「为什么不训 $K$」——并不是 $K$ 不重要，而是 $Q$ 和 $K$ 共同决定注意力分数，预算吃紧时先改 $Q$ 就能撬动注意力分布，把另一半预算留给功能互补的 $V$ 更划算。

在实际项目里，常见的选择有由轻到重三档：

1. **轻量基线（只注 $Q$、$V$）**：`target_modules = ["q_proj", "v_proj"]`，参数最少，适合资源很紧或快速跑通第一版基线。
2. **完整注意力层**：`target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"]`，更全面地调节注意力分配与输出整合。
3. **全线性层覆盖（Attention + MLP）**：把上面七个投影全部纳入，或在 PEFT 支持的模型里直接写 `target_modules = "all-linear"`。QLoRA 原论文与 Sebastian Raschka 的大量对照实验都表明，扩大注入范围往往能明显提升复杂任务的适配上限。

比如在我自己的 `Qwen3.5-2B` 购物 Agent 后训练项目里，GRPO 阶段正是采用 `target_modules = "all-linear"`（`r = 16, lora_alpha = 32`）。这里顺带提一个我们在项目里真实踩过的工程细节：`Qwen3.5-2B` 虽然用来做纯文本购物任务，但底座本身是多模态架构，导出权重时如果只写简短的模块后缀（例如宽泛匹配 `proj`），容易误匹配到视觉编码器里的 `Conv3d` 卷积层，最后我们专门改成从已保存的 $A/B$ 权重键反推出精确的模块路径才彻底避开错配。

最后澄清两个容易问晕的细节：第一，**所有 Transformer 层之间不共享 $A$、$B$**——32 层模型若每层注 $Q$、$V$，就有 $32 \times 2 = 64$ 组各自独立的低秩分支（共 128 个可训练矩阵）；第二，LoRA 最常用于二维 `Linear` 层，也支持 Embedding 或卷积层，而 `LayerNorm` / `RMSNorm` 的可训练参数只是一维缩放向量，没有二维矩阵结构，套低秩分解收益有限，真要调整它们直接解冻即可。

## 超参数怎么选，为什么这么设

先看一段最常见的 PEFT 配置：设定 `r = 16`、`lora_alpha = 32`、`lora_dropout = 0.05`、`bias = "none"`，学习率从 `1e-4` 起步。新手千万不要只背「大家都是这么设的」，搞清每个旋钮背后的脾气，调参时心里才有底。

### 秩 r：容量的阀门

$r$ 直接限定了权重增量 $\Delta W$ 的最大秩。$r$ 太小（如 $4$）时，表达空间过窄，复杂任务容易欠拟合，训练集和验证集指标都起不来；$r$ 逐步放大到 $8$、$16$、$32$、$64$ 乃至 $128$ 以上，可训练参数和显存线性增长，但在小数据集上反而更容易过拟合，收益也会逐渐饱和。所以 **$r$ 并不是越大越好**——工程上最靠谱的做法，是先用 `r = 16` 建好基线，再在相同数据与评测口径下做对照实验。

### 缩放参数 alpha：控制旁路说话的「音量」

再看一遍缩放系数 $s = \alpha / r$：

- 当 $r = 8, \alpha = 16$，或 $r = 16, \alpha = 32$，或 $r = 32, \alpha = 64$ 时，缩放系数都是 $s = 2$；
- 当 $r = 16, \alpha = 16$ 时 $s = 1$；当 $r = 16, \alpha = 64$ 时 $s = 4$。

用一个具体的数字例子就能秒懂它在干什么：假设某一刻原始底座输出是 $10$，LoRA 旁路在缩放前的原始输出是 $2$。那么当 $s = 0.5$ 时，总输出是 $10 + 0.5 \times 2 = 11$；$s = 1$ 时是 $12$；$s = 2$ 时是 $14$；$s = 4$ 时直接变成 $18$。所以在 $A$、$B$ 固定时，$\alpha$ 越大，LoRA 旁路对最终输出的「话语权」越重。$\alpha$ 太大容易让模型过快偏离原有能力、训练不稳定；$\alpha$ 太小则修正量太弱，微调完几乎看不出变化。

至于为什么要除以 $r$，是因为改变秩的大小时，低秩旁路的输出和梯度尺度也会跟着漂移，除以 $r$ 是为了让不同秩下的训练尺度尽量可控（不过严格来说 $1/r$ 并不能保证所有秩完全等价，后面会提到的 rsLoRA 就是来修这一点的）。

初学者还极易把 **$\alpha$ 和学习率（Learning Rate）** 搞混，其实两者有四点本质差异：$\alpha$ 决定的是 LoRA 分支的缩放倍率，**直接参与前向计算**，且在**推理阶段（或权重合并时）依然生效**；学习率决定的是优化器每一步走多远，**不进入前向公式**，训练结束后推理时也不再起作用。

### Dropout、Bias 与学习率

**`lora_dropout`** 是作用在 LoRA 旁路输入端的正则化手段，公式写成：

$$
y = W_0 x + \frac{\alpha}{r} B A \cdot \operatorname{Dropout}(x)
$$

注意它只丢弃 LoRA 旁路的输入特征，原模型主干照常计算，且推理阶段自动关闭。常见取值是 `0.0`、`0.05`、`0.1`，数据量较小、验证集过拟合明显时可以适当调高。

**`bias`** 决定要不要顺带训练偏置项：`"none"` 完全不训偏置（最常用），`"all"` 训练全网偏置，`"lora_only"` 只训注入 LoRA 模块的偏置。之所以默认推荐 `"none"`，是因为只要原模型的权重和偏置都没动过，推理时关闭 LoRA 分支就能百分百恢复底座原本的输出。

**学习率** 方面，因为 LoRA 只在新初始化的低秩小空间里移动，通常可以尝试比全参数微调更大的初始步长：全参数 SFT 常见起点在 $1\times 10^{-5}$ 到 $5\times 10^{-5}$，而 LoRA 和 QLoRA SFT 往往可以从 $5\times 10^{-5}$ 到 $2\times 10^{-4}$ 试起（Hugging Face TRL 官方示例常用 `1e-4`）。

如果要在真实项目里证明自己的配置合理，最好的方法不是拍脑袋，而是做一组干净的**对照实验**：固定同一批训练数据、模板和验证集，依次比较原始底座 Baseline、`r = 8 / 16 / 32`（配 `alpha = 2r`）仅注 $Q/V$、以及 `r = 16` 注入全部七个线性层这几组配置，同时记录验证集任务指标、峰值显存、训练耗时和通用能力变化，据此拍板。

## 显存账本与冻结层的反向传播

很多人第一次学 LoRA 时，脑子里会自动划一个等号：「LoRA 只训练了不到 $1\%$ 的参数，显存应该也只需要全参的 $1\%$ 吧？」

**这是一个非常典型的误区。** 要搞清真相，先把大模型训练时显存里到底住着哪些东西拆开来看，一共六块：

1. **模型权重（Parameters）**：按精度算，FP32 每参数 4 字节，FP16 / BF16 每参数 2 字节，INT8 为 1 字节，INT4 / NF4 理论 0.5 字节外加少量量化元数据。
2. **参数梯度（Gradients）**：只需要为**可训练参数**保存，冻结的底座参数不需要存。
3. **优化器状态（Optimizer States）**：以 AdamW 为例，要为每个可训练参数保存 FP32 的一阶动量（4 字节）和二阶动量（4 字节），混合精度下通常还要额外存一份 FP32 主权重（4 字节）。
4. **中间激活值（Activations）**：前向传播留下来给反向传播算梯度用的中间张量（隐藏状态、注意力矩阵、MLP 中间结果），随 Batch Size、序列长度、层数、隐藏维和注意力实现剧烈变化。
5. **临时计算张量**与 **CUDA 框架开销**。

现在拿经典的 **7B 模型 + 混合精度 AdamW**（BF16 权重、BF16 梯度、FP32 主权重、FP32 一/二阶动量，每个可训练参数合计 16 字节）亲手算一次账：

- **全参数微调静态显存**：BF16 权重 $14\ \mathrm{GB}$ + BF16 梯度 $14\ \mathrm{GB}$ + FP32 主权重 $28\ \mathrm{GB}$ + Adam 一阶动量 $28\ \mathrm{GB}$ + Adam 二阶动量 $28\ \mathrm{GB}$ = **$112\ \mathrm{GB}$**（如果梯度也是 FP32，则是每参数 18 字节，约 $126\ \mathrm{GB}$）。
- **LoRA 静态显存**：7B 底座以 BF16 冻结加载占 $14\ \mathrm{GB}$（省掉了全部底座梯度、主权重和动量）；若可训练 LoRA 参数为 1000 万，按每参数 16 字节算仅需 $160\ \mathrm{MB}$，静态合计约 **$14.16\ \mathrm{GB}$**。
- **QLoRA 静态显存**：把冻结底座进一步压成 4-bit NF4（理论约 $3.5\ \mathrm{GB}$，另加少量量化元数据），加上同样的 LoRA 状态，静态落到约 **4 GB 级**。

![7B 模型在全参数微调、LoRA 与 QLoRA 下的静态显存对比，以及冻结层中的前向与反向梯度传播路径。](/images/notes/lora/memory-and-backprop.svg)

*图 3：LoRA 砍掉了底座参数梯度与优化器状态（左），但激活显存仍在，且反向传播仍须穿过冻结层（右）。*

### 为什么 LoRA 还是会爆显存，OOM 了怎么救

因为上面算出来的 14.16 GB 只是静态账本，**真正跑起来还要叠加中间激活值**。当上下文长度从 2048 拉到 8192，哪怕 $r$ 一点没改，激活显存也会飙升；若用的是朴素注意力实现，中间张量甚至按序列长度的平方增长。在我们自己的 `Qwen3.5-2B` 购物 Agent 项目里，这笔账极其真实：一条多步购物轨迹长达 8K–12K token，哪怕 2B 底座用 LoRA SFT 静态只有 4 GB 多，在单张 96 GB 的 RTX 6000 上实测峰值显存依然冲到了 **89 GiB**。

所以遇到 OOM 时，**第一步是先看清究竟哪一块撑爆了显存，再对症下药**：如果瓶颈在长序列激活，把 $r$ 从 16 降到 8 几乎救不了场，真正管用的是减小单卡 Batch Size 并用**梯度累积**维持等效批量、缩短最大序列长度、开启 **Gradient Checkpointing**（不存全部中间激活，反向时用重算换显存）以及换用 **FlashAttention**；如果瓶颈在底座权重本身，换 **QLoRA**；如果适配器本身占得多，再调小 `r` 或精简 `target_modules`；有多张卡时，用 **ZeRO** 或 **FSDP** 把训练状态切分到多卡上。

### 底座都冻结了，为什么还要反向传播

看图 3 的右半边：假设第 1 层和第 4 层装了 LoRA，中间第 2、3 层是完全冻结的底座。想要用最后的 Loss 去更新第 1 层的 LoRA，误差信号就必须从 Loss 出发，穿过第 4 层、第 3 层、第 2 层，一路接力传回第 1 层。

这里必须分清两个梯度：

- **权重梯度 $\nabla_{W_0}$**：用来改写这一层自己的权重，冻结层完全**不需要计算，也不需要保存**；
- **输入梯度 $\nabla_x$**：用来把误差继续传给上一层，只要前面还有可训练参数，冻结层就**必须计算它**。

正因为底座的前向矩阵乘和反向输入梯度传递都没有消失，所以 **LoRA 绝不会因为参数少了 99%，训练速度就飙升 100 倍**——它主要省的是显存、通信和存储，吞吐提升远小于参数缩减比例。

## QLoRA：把冻结的底座压进 4 bit

即便用了 LoRA，7B 的 BF16 底座仍要占去 14 GB，消费级显卡一加上激活显存还是吃紧；若是 65B 模型，光 BF16 底座就要 130 GB。**QLoRA（Quantized LoRA）** 把底座压缩做到了极致：**用 4-bit 量化存储冻结的基础模型 + 用较高精度训练 LoRA 分支**。凭借这一方案，QLoRA 原论文在单张 48 GB GPU 上跑通了 65B 模型的微调。

![NF4 正态分位点与均匀 4-bit 量化的刻度分布对比，以及双重量化与混合精度计算流程。](/images/notes/lora/qlora-nf4.svg)

*图 4：NF4 将 16 个 4-bit 编码按正态分位点排布，并在计算时按需反量化至 BF16。*

QLoRA 靠三项环环相扣的技术落地：

- **NF4（NormalFloat 4，4 位正态浮点量化）**：4 bit 只能表示 $2^4 = 16$ 个不同的编码。如果用普通的均匀量化把区间等距切开，稀疏的极端尾部会分走和密集中心一样多的刻度。然而预训练权重在统计上近似呈现以 $0$ 为中心的正态分布 $\mathcal{N}(0, \sigma^2)$，大量权重扎堆在 $0$ 附近。NF4 按照正态分布的理论分位点布置这 16 个非均匀刻度——靠近 $0$ 更密、远离 $0$ 更疏——让有限的编码更贴合真实权重分布，显著降低量化误差。
- **Double Quantization（双重量化）**：量化时通常把权重分块，每块配一个 FP32 缩放常数。如果每 64 个权重配一个 32-bit 常数，均摊到每个参数上就要多花 $32 / 64 = 0.5\ \mathrm{bit}$。双重量化把这些缩放常数本身也再量化一次（例如压成 FP8 加二级缩放），原论文报告平均每参数可再省下约 $0.37\ \mathrm{bit}$，在几百亿参数规模下非常可观。
- **Paged Optimizers（分页优化器）**：遇到偶发的超长序列时，显存可能突然冲出一个尖峰导致 OOM。分页优化器利用 NVIDIA 统一内存机制，在紧张时把优化器状态自动迁到 CPU 内存、要用时再迁回 GPU，以一定的数据传输开销换取训练不中断。

这里还有一个常见误解：**QLoRA 并不是全程用 4-bit 在做训练。** 它把三件事的精度拆开了——冻结底座以 **NF4** 存放在显存里；前向与反向需要做矩阵乘时，按需反量化到 **BF16** 等计算精度；可训练的 LoRA 参数与优化器状态则以 **BF16 / FP16 / FP32** 更新。也正因为多了「按需反量化」这一步，与标准 LoRA 相比，QLoRA 的优势在于**显存门槛更低**，代价是引入了少量量化误差和反量化耗时，**训练速度不一定比标准 LoRA 更快**——显存充裕时优先用标准 LoRA，单卡显存受限时再上 QLoRA。

## 代码实现与推理部署

### 手写一个最小 LoRA 线性层（逐行看懂）

脱离框架封装，标准 LoRA 线性层的核心代码只有二十多行，每一行都能和前面的公式一一对上：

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
        # 1. 冻结原始线性层权重 W_0
        self.base = base.requires_grad_(False)
        # 2. LoRA 旁路专用 Dropout（推理时自动关闭）
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        # 3. 降维矩阵 A（默认 Kaiming Uniform 随机初始化）与升维矩阵 B
        self.A = nn.Linear(base.in_features, r, bias=False)
        self.B = nn.Linear(r, base.out_features, bias=False)
        # 4. B 初始化为全零，确保第 0 步输出与原模型一致
        nn.init.zeros_(self.B.weight)
        # 5. 缩放系数 alpha / r
        self.scale = alpha / r

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        lora_out = self.B(self.A(self.dropout(x)))
        return base_out + self.scale * lora_out
```

注意 `forward` 里写的是 `self.B(self.A(...))`，而不是先拿 `B.weight @ A.weight` 乘出一个完整的 $d_{\mathrm{out}} \times d_{\mathrm{in}}$ 大矩阵再乘 $x$。这里巧妙利用了矩阵乘法的结合律 $(BA)x = B(Ax)$：先降维到 $r$、再升回输出维，既省计算量又省显存。

### 在实际工程中用 PEFT 跑通 LoRA、QLoRA 与合并

真实项目通常使用 Hugging Face `peft` 与 `bitsandbytes` 完成加载、注入、保存与合并。下面演示 QLoRA 完整流程（如果是标准 LoRA，删去 `quant_config` 和 `prepare_model_for_kbit_training`，正常以 BF16 加载即可）：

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

# 1. QLoRA 四个核心量化参数（分页优化器如 paged_adamw_32bit 在训练器中配置）
quant_config = BitsAndBytesConfig(
    load_in_4bit=True,               # 以 4-bit 加载冻结底座
    bnb_4bit_quant_type="nf4",       # 使用 NF4 正态浮点量化
    bnb_4bit_use_double_quant=True,  # 开启双重量化压缩缩放常数
    bnb_4bit_compute_dtype=torch.bfloat16,  # 矩阵乘反量化到 BF16 计算
)

base_model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen2.5-7B-Instruct",
    quantization_config=quant_config,
)
base_model = prepare_model_for_kbit_training(base_model)

# 2. 配置并注入 LoRA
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

# 3. 训练后只保存轻量适配器（目录内含 adapter_config.json 与 .safetensors）
model.save_pretrained("./lora_adapter")
```

训练完成后，`./lora_adapter` 目录下通常只有轻量的 `adapter_config.json`、`adapter_model.safetensors` 和说明文件。部署推理时有两条路线：

- **独立加载适配器**：先加载原始底座，再用 `PeftModel.from_pretrained(base_model, "./lora_adapter")` 挂上适配器，推理时按 $y = W_0 x + \frac{\alpha}{r} BAx$ 计算。优点是多个业务可以共用一个底座、随时热切换或单独更新，缺点是多了旁路计算延迟，且推理引擎需支持多适配器。
- **合并权重（Merge）**：推理关闭 Dropout 后，旁路完全线性，按矩阵乘法分配律可以提前把增量合进原权重：

$$
W_{\mathrm{merged}} = W_0 + \frac{\alpha}{r} B A
$$

调用 `merged = model.merge_and_unload()` 后保存即可像普通模型一样推理，不再有任何额外的 LoRA 分支计算开销（在小模型实测里，合并前后输出差异仅在 $10^{-7}$ 级别的浮点误差内）。

有两个实战里极容易踩的坑值得专门提醒：第一，**QLoRA 不能把浮点增量直接加到 4-bit 编码上**，稳妥做法是用对应版本的高精度底座加载并合并 LoRA，验完效果后再按部署需求重新量化；第二，我们在 `Qwen3.5-2B` 购物 GRPO 项目里也吃过教训——官方 FSDP 导出的是「底座 + 独立 `lora_adapter`」，评测时如果只加载根目录忘了挂 `lora_adapter`，跑出来的其实是没更新的旧底座，同时对学习率极小的短步更新也要核验在 BF16 合并下有没有被精度四舍五入吞掉。

## 在微调谱系中的位置与后续演进

### SFT、RL 算法、RAG 与其他 PEFT 方法怎么区分

刚学大模型时最容易把一堆缩写混在一起，其实它们解决的是不同层面的问题：

- **SFT / DPO / PPO / GRPO vs. LoRA / QLoRA**：前者决定的是「用什么目标和算法教模型」（监督模仿、偏好优化还是奖励强化），后者决定的是「训练时动哪些参数」。LoRA 本身**不改变任务的损失函数**——比如因果语言模型 SFT 依然用下一个 token 的交叉熵损失，只是数据处理时把用户输入、环境返回 JSON 和 padding 位置的 `labels` 设为 `-100`，让 Loss 只算在助手回复或 Agent 动作上。因此全参数 SFT、LoRA SFT、QLoRA SFT、LoRA DPO、LoRA GRPO 都可以自由组合。
- **RAG vs. LoRA**：如果你的痛点是公司规章经常改、商品价格实时变、回答必须给引用出处，优先选 **RAG**（外部检索或数据库工具），因为靠微调去背易变事实既贵又难维护；如果痛点是模型不守固定 JSON 格式、不会按业务步骤调工具、语气和领域习惯不对，优先选 **LoRA**。真实业务里往往是 **RAG + LoRA** 联手：RAG 负责把最新信息送到眼前，LoRA 负责教会模型怎么用好这些信息。
- **其他 PEFT 兄弟方法**：传统瓶颈 **Adapter Tuning** 在网络里串联带非线性激活的小型子网，推理时消不掉；**Prompt Tuning** 在输入前拼入可训练虚拟 token，**Prefix Tuning** 在多层注意力里加入可训练键值前缀，两者都会占用有效上下文或注意力预算，同样无法直接合并回原线性权重。LoRA 既不吃序列长度，又能线性合并零延迟，这正是它脱颖而出的原因。（注意：Hugging Face 把保存的 LoRA 权重也泛称为 `LoRA Adapter`，不要和传统的串联 Adapter Tuning 混淆。）

### 三个值得认识的 LoRA 改进版本

- **rsLoRA（Rank-Stabilized LoRA）**：把缩放系数从 $\alpha / r$ 改成 $\alpha / \sqrt{r}$（PEFT 中设 `use_rslora=True`），避免大 $r$ 时更新信号被压得过弱，让较高秩下的训练更稳定。
- **DoRA（Weight-Decomposed LoRA）**：把权重拆成「幅值（Magnitude）」和「方向（Direction）」两块，用低秩分支学方向、同时用可训练向量学幅值（PEFT 中设 `use_dora=True`），力求更贴近全参数微调的表现。
- **AdaLoRA**：标准 LoRA 给每一层都分配一刀切的秩（例如每层都 $r = 16$），但不同层对任务的重要度并不一样；AdaLoRA 根据权重更新的重要性，在总参数预算下动态给各模块重新分秩（比如浅层缩成 $r = 8$、关键中层提到 $r = 28$、另一些层给 $r = 12$）。

## 从数据到排障：工程实践中的真实问题

### 数据管道与「Loss 下降但效果变差」

一条靠谱的微调数据流水线，至少要走完：原始业务数据收集 → 隐私脱敏 → 清洗与去重 → 构造指令与回答 → 统一 Chat Template → 严格隔离划分训练/验证/测试集（防相似样本泄漏）→ Tokenizer 编码并检查**超长样本有没有把正确答案截断** → 构造 `-100` 掩码标签。

训练跑起来以后，新手最常遇到**训练 Loss 一路往下掉，实际测试效果反而变差**。记住一条铁律：**训练 Loss 下降只证明模型在迎合当前的交叉熵目标，不等于业务指标变好。** 背后常见有八类原因：验证集已经过拟合、训练样本里夹杂了低质量回答或错误标签、学习率太大导致参数震荡、训练轮数过多、训练与推理用的 Chat Template 不一致、`labels` 掩码写错、引发了灾难性遗忘，或者训练目标本身与业务指标存在错位。

要证明微调确实有效，应该把「原始底座」「底座 + 优化 Prompt」「底座 + LoRA」「底座 + RAG」「底座 + RAG + LoRA」放在同一批留出测试集上做对照，并按任务选用真指标：分类看 Accuracy / F1，信息抽取看实体级 F1，JSON 生成看格式合法率与字段准确率，工具调用看工具选择、参数准确率与执行成功率，代码生成看 Pass@k 与单测通过率，同时盯紧吞吐（Tokens/s）、延迟与峰值显存。

### 微调后模型完全没变化？按这六步逐段查

1. **查注入**：调用 `model.print_trainable_parameters()`，确认可训练参数量不是 0，目标模块名没有拼错。
2. **查梯度**：在 `loss.backward()` 之后、清空梯度之前打印可训练参数的梯度范数（牢记第一步 $A$ 梯度为 `0` 是正常的，$B$ 必须非零）。
3. **查优化器**：确认优化器里确实注册了 LoRA 参数，且真的执行了 `step()`。
4. **查数据与标签**：检查 `labels` 是不是误全设成了 `-100`，正确答案有没有在截断时被切掉，对话模板对不对。
5. **查推理加载**：确认推理时真的挂上了新训好的 Adapter、底座版本一致、没误关适配器或读错 Checkpoint。
6. **小样本过拟合冒烟测试**：抽二三十条最干净的样本单独训几轮——如果连极小数据集都背不下来，说明问题一定出在数据构造、模板或梯度链路上，先别急着调 `r` 或 `alpha`。

### 灾难性遗忘依然会发生

别以为「冻结了 $W_0$ 就绝对不会遗忘」。推理时起作用的是 $W_0 + \Delta W$，只要低秩更新足够猛，照样会把模型带偏——训完客服语料后聊啥都带客服腔，训完 JSON 抽取后日常寒暄也强行吐 JSON，通用问答能力下滑。

缓解遗忘的办法很务实：在领域数据里混入一定比例的通用指令数据，调低学习率、减少训练轮数并配合早停，适当收紧 $r$ 与 $\alpha$，增加 Dropout 正则化，每次评测同时看领域指标与通用指标；如果业务允许按需切换，保留独立 LoRA 适配器（配 `bias="none"`）还能在非本领域请求时直接卸载旁路，瞬间退回原汁原味的底座。

### 读完自测：十个最容易记反的小结论

读完这篇笔记，你可以试着合上正文，检验一下自己能不能立刻反应过来：

- LoRA 压缩的不是原始权重 $W_0$，而是限制了**权重增量 $\Delta W$** 的最大秩；
- $r$ 既不是原始权重的秩，也不是越大越好，要在适配容量、过拟合和成本之间取平衡；
- $A$、$B$ 不能同时初始化为零（梯度全零锁死）；$A$ 零 $B$ 随机可以启动，但初期优化动态不如 $A$ 随机 $B$ 零稳定；
- $\alpha$ 不等于学习率：$\alpha / r$ 进前向、留推理，学习率只在训练时控优化器步长；
- LoRA 不只能加在 $Q$、$V$ 上，$K$、$O$ 和 MLP 全线性层都能加，且各层各模块参数**独立不共享**；
- 参数少 $99\%$ 不等于显存省 $99\%$，底座权重和长序列激活照样吃显存；
- 冻结底座依然要反向传播，因为输入梯度 $\nabla_x$ 必须穿过冻结层传给浅层 LoRA；
- 合并权重后的 LoRA 通常不增加推理延迟，独立挂载多适配器才会增加旁路开销；
- QLoRA 不是全程 4-bit 训练，而是 4-bit 存底座、反量化到 BF16 算矩阵乘、高精度练适配器；
- LoRA 冻结 $W_0$ 仍可能灾难性遗忘，且它可以与 SFT、DPO、GRPO、RAG 自由组合。

## 参考资料

- 本站前置笔记：[从零理解全参数微调：以多步购物 Agent 为例](/zh/notes/full-fine-tuning/)
- Edward J. Hu et al., [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685) (ICLR 2022) & [microsoft/LoRA](https://github.com/microsoft/LoRA)
- Tim Dettmers et al., [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314) (NeurIPS 2023)
- Soufiane Hayou et al., [The Impact of Initialization on LoRA Finetuning Dynamics](https://arxiv.org/abs/2406.08447) (NeurIPS 2024)
- Damjan Kalajdzievski, [A Rank Stabilization Scaling Factor for Fine-Tuning with LoRA](https://arxiv.org/abs/2312.03732) (rsLoRA)
- Shih-Yang Liu et al., [DoRA: Weight-Decomposed Low-Rank Adaptation](https://arxiv.org/abs/2402.09353) (ICML 2024)
- Qingru Zhang et al., [AdaLoRA: Adaptive Budget Allocation for Parameter-Efficient Fine-Tuning](https://arxiv.org/abs/2303.10512) (ICLR 2023)
- Hugging Face 官方文档：[PEFT LoRA](https://huggingface.co/docs/peft/en/package_reference/lora)、[Quantization 微调指南](https://huggingface.co/docs/peft/en/developer_guides/quantization)、[TRL SFTTrainer](https://huggingface.co/docs/trl/en/sft_trainer)、[GPU 显存组成分析](https://huggingface.co/docs/transformers/en/model_memory_anatomy)
- Sebastian Raschka, [Practical Tips for Finetuning LLMs Using LoRA](https://magazine.sebastianraschka.com/p/practical-tips-for-finetuning-llms)
