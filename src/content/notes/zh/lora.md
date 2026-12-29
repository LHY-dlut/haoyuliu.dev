---
title: 从低秩更新出发，理解 LoRA 与 QLoRA
description: 一篇有深度又不枯燥的 LoRA 与 QLoRA 科普笔记：用神经网络图、低秩几何与梯度接力图讲透原理、初始化、显存账本、量化与实战排障。
date: 2026-12-28
lang: zh
translationKey: lora
series: 大模型
---

## 为什么不用把七十亿个参数重新洗牌

在上一篇 [全参数微调到底在改什么](/zh/notes/full-fine-tuning/) 里，我们算过一笔让人肉疼的账：想把一个预训练好的大模型调成懂业务、守规矩的专用助手——比如让 `Qwen 7B` 严丝合缝地输出 JSON，或者让 `Qwen3.5-2B` 在 `ShopSimulator` 里一步步搜商品、核预算、做换购和弃购——如果把全部权重解锁做全参数微调，光是 7B 的混合精度 AdamW 静态状态就要吃掉 112 GB 显存，更别提每多一个业务还得再存一整份十几 GB 的模型副本。

但停下来想一秒，这里藏着一个很反直觉的问题：**一个已经读过半个互联网、能写代码也能推理的大模型，为了学会某项具体业务的套路，真的需要把脑子里七十亿根突触全部推倒重来吗？**

2021 年微软团队提出的 **LoRA**（Low-Rank Adaptation，低秩适配），灵感简单得像个生活常识：把预训练模型当成一本已经印好的厚教科书。全参数微调是拿起红笔涂改整本书；LoRA 则是**保持原书一字不动（冻结 $W_0$）**，只在书页旁夹进一份薄薄的修订笺，专门记下当前任务需要的改动。用的时候两份合着读，换任务时只需抽换修订笺，把厚重的原书留给所有业务共享。

## 核心结构：给大矩阵装一条细长的低秩旁路

把镜头拉近到 Transformer 里的一个普通线性层（暂略偏置项）。预训练前向计算只是把输入向量 $x$ 乘上原始矩阵 $W_0$，得到 $y = W_0 x$。全参数微调之后，权重变成了 $W = W_0 + \Delta W$——如果 $W_0$ 是 $4096 \times 4096$，单这一层要学的变化量 $\Delta W$ 就高达 **1,678 万** 个参数。

LoRA 的妙笔在于：既然只是要学「变化量」$\Delta W$，何必真的去维护一个庞大的方阵？我们用**两个细长矩阵**的乘积来拼出它——先用降维矩阵 $A \in \mathbb{R}^{r \times d_{\mathrm{in}}}$ 把输入压进狭窄的 $r$ 维瓶颈，再用升维矩阵 $B \in \mathbb{R}^{d_{\mathrm{out}} \times r}$ 拉回输出维度，乘上缩放系数 $\alpha / r$，最后加回主路：

$$
y = W_0 x + \frac{\alpha}{r} B A x
$$

![LoRA 在训练阶段的并行低秩旁路结构与推理阶段的线性权重合并示意。](/images/notes/lora/lora-architecture.svg)

*图 1：训练时冻结 $W_0$、只更新右侧低秩旁路 $A$ 与 $B$；推理关闭 Dropout 后，旁路可直接线性合并回原权重。*

用一句话就能记住整条数据流：**左边底座稳稳算出 $W_0 x$，右边 LoRA 旁路像一套轻便舵机，经过可选 Dropout、$A$ 降维、$B$ 升维和 $\alpha / r$ 缩放，把修正量轻轻叠上去。** 冻结的是 $W_0$，真正跟着梯度跑的是 $A$ 和 $B$，而 $r$ 与 $\alpha$ 则是我们手里调节容量和力度的两个旋钮。

## 低秩到底是什么意思，为什么 1/128 的参数也能撬动大模型

### 把矩阵的「秩」想象成独立旋钮的数量

线性代数教材里的秩定义往往让人昏昏欲睡，换成工程直觉就一句话：**秩衡量的是矩阵里真正互不重复的独立方向有多少个。** 比如这个 $3 \times 3$ 矩阵：

$$
\begin{bmatrix}
1 & 2 & 3 \\
2 & 4 & 6 \\
3 & 6 & 9
\end{bmatrix}
$$

表面看有九个数，细看第二行是第一行的 2 倍，第三行是第一行的 3 倍——整张矩阵里真正独立的信息方向只有 1 个，所以它的秩是 $1$。

放到 LoRA 里，把 $B \in \mathbb{R}^{4096 \times 16}$ 写成 16 个列向量 $\mathbf{b}_1, \dots, \mathbf{b}_{16}$，把 $A \in \mathbb{R}^{16 \times 4096}$ 写成 16 个行向量 $\mathbf{a}_1^\top, \dots, \mathbf{a}_{16}^\top$，它们的乘积恰好展开成 16 个秩-1 外积之和：

$$
\Delta W = B A = \sum_{i=1}^{r} \mathbf{b}_i \mathbf{a}_i^\top
$$

![低秩分解的矩阵形状对比、秩-1 外积叠加几何直觉，以及一底座多适配器共享拓扑。](/images/notes/lora/low-rank-subspace.svg)

*图 2：用两个细长条 $B$ 和 $A$ 拼出 $r$ 个独立方向的叠加（左），同时让购物、法律、抽取多个业务共享同一份冻结底座（右）。*

图 2 左半边把这个画面画得清清楚楚：虽然 $BA$ 乘完恢复成了 $4096 \times 4096$，但它其实是把 $r$ 个独立调整方向叠在了一起，因此 $\operatorname{rank}(BA) \le r$。你可以把 $A$ 看作从输入里抓取少量任务特征的探针，把 $B$ 看作把这些特征合成为输出修正的画笔。对情感分类、JSON 规范或购物工具调用这类任务而言，底座早就懂语义，微调主要是在拨动有限的决策边界与格式偏好，这些调整往往天然落在一个低维子空间里。

> 有一个极容易答反的坑：**LoRA 从未假设原始权重 $W_0$ 本身是低秩的**——$W_0$ 完全可以是满秩矩阵。LoRA 依赖的经验假设只针对**增量 $\Delta W$**；而且这只是经验规律，不保证任意高难度任务在极小 $r$ 下都能充分拟合。

顺便把 **LoRA 和 SVD（奇异值分解）** 分清：SVD 是拿着一个已经存在的完整矩阵做分解、截断小奇异值来压缩它；标准 LoRA 绝不先花大价钱跑完一次全参微调算出 $\Delta W$ 再做 SVD，而是直接把结构约束成 $BA$，靠梯度下降一步步学出 $A$ 和 $B$。

### 亲手算一遍参数账（顺便防住 GQA 陷阱）

对维度为 $d_{\mathrm{in}} \to d_{\mathrm{out}}$ 的线性层，全参要学 $d_{\mathrm{in}} d_{\mathrm{out}}$ 个数，而 LoRA 只需学 $A$ 和 $B$：

$$
N_{\mathrm{LoRA}} = r(d_{\mathrm{in}} + d_{\mathrm{out}})
$$

以一个 $4096 \times 4096$ 矩阵（$16{,}777{,}216$ 参数）为例，当 $r = 16$ 时，LoRA 只有 $16 \times (4096 + 4096) = 131{,}072$ 个参数，占比仅 **$0.78125\%$**，恰好是 **$1/128$**。由于公式对 $r$ 严格线性，秩每翻一倍参数量就翻一倍：$r = 4$ 仅占 $0.195\%$（$32{,}768$），$r = 8$ 占 $0.391\%$（$65{,}536$），$r = 32$ 占 $1.563\%$（$262{,}144$），$r = 64$ 占 $3.125\%$（$524{,}288$），到 $r = 128$ 则是 $6.25\%$（$1{,}048{,}576$）。

放大到整张 32 层、隐藏维 $4096$ 的 7B 模型，若每层只给 $Q$ 和 $V$（各 $4096 \times 4096$）挂 $r = 16$ 的 LoRA，总参数量为 $32 \times 2 \times 16 \times 8192 = 8{,}388{,}608$，约 **839 万**（仅占 7B 的约 $0.12\%$）。不过现代架构（如 LLaMA 3、Qwen）普遍采用 **GQA**（分组查询注意力），$K$ 和 $V$ 的输出维度往往比 $Q$ 小——假设 $Q$ 仍是 $4096 \times 4096$ 而 $V$ 缩成 $1024 \times 4096$，总参数量就会变成 $32 \times 16 \times [(4096+4096) + (4096+1024)] = 6{,}815{,}744$。估算任何真实模型的适配器规模前，先看投影形状是不是 GQA，准没错。

## 为什么 A 随机、B 归零不会卡死：一场两步梯度接力

标准线性层 LoRA 的初始化看着有点「偏心」：**$A$ 用随机数初始化**（原论文用高斯分布，Hugging Face PEFT 线性层默认用 Kaiming Uniform），**$B$ 却整张矩阵填满 $0$**。

把 $B$ 归零的意图很好猜：训练开始前的第 0 步，$BA = 0$，于是 $y = W_0 x$。模型稳稳站在预训练底座的精确起点上，不会还没看样本就被一团随机噪声带偏。

可紧接着就会冒出一个经典追问：既然想让起点是 0，为什么不把 $A$ 和 $B$ **一起设成 0**？拿最简单的标量乘法 $y = ab$ 一试就露馅了：$\frac{\partial y}{\partial a} = b$、$\frac{\partial y}{\partial b} = a$，只要两个数同时为零，两个导数就一起熄火。放到矩阵链式法则下，记损失为 $\mathcal{L}$，两路梯度分别是：

$$
\frac{\partial \mathcal{L}}{\partial B} = \frac{\alpha}{r}\,\frac{\partial \mathcal{L}}{\partial y}(Ax)^\top, \qquad \frac{\partial \mathcal{L}}{\partial A} = \frac{\alpha}{r}\,B^\top \frac{\partial \mathcal{L}}{\partial y}\,x^\top
$$

这其实是一场精彩的两步接力赛：

![LoRA 标准初始化的两步梯度接力示意图：第 0 步零噪声起步，第 1 次反传 B 先破零，第 2 次反传 A 与 B 双双起跑。](/images/notes/lora/init-gradient-relay.svg)

*图 3：标准初始化靠第 1 步 $B$ 先脱离零点、第 2 步唤醒 $A$ 完成启动；若 $A$、$B$ 同为零则双梯度锁死在原点。*

如果你在 PyTorch 里搭一个迷你 LoRA 层、喂一组随机输入跑 MSE 损失，会亲眼看到和图 3 严丝合缝的现象：第 1 次 `backward()` 后，`A.weight.grad.norm()` 精确等于 `0`，而 `B.weight.grad.norm()` 明显非零；`optimizer.step()` 推着 $B$ 迈出第一步后，第 2 次 `backward()` 时 $A$ 和 $B$ 的梯度范数就双双亮了起来。

至于另外两种方案：如果 **$A$、$B$ 全随机**，起步立刻破坏了 $y = W_0 x$ 的一致性；如果反过来 **$A$ 全零、$B$ 随机**，虽然同样满足第 0 步 $BA = 0$ 且能让 $A$ 率先破零，但两者在优化动力学上并不对称——Hayou 等人（NeurIPS 2024）的理论分析与实验发现，在其研究设定下，「$A$ 随机、$B$ 归零」通常允许使用更大的稳定学习率，平均表现也更好。

## 挂在 Transformer 的哪几根杠杆上

以 LLaMA、Qwen 这类主流解码器架构为例，每个 Transformer 层里藏着七个最常挂 LoRA 的二维线性投影，分属**自注意力**和 **SwiGLU 前馈网络**两大车间：

![Transformer 解码器层（LLaMA / Qwen 结构）中七个线性投影的 LoRA 注入位置示意。](/images/notes/lora/transformer-injection.svg)

*图 4：经典最小基线常从 `q_proj` 与 `v_proj` 起步；在显存允许时，实战中常扩展到全部七个线性投影。*

把这七个矩阵想象成流水线上的不同工种，一下子就能记住：在自注意力里，`q_proj` 负责提出查询问题（当前 token 想找谁），`k_proj` 负责给每个位置挂上检索标签，`v_proj` 负责递出真正要被聚合的内容，`o_proj` 把多头结果汇总回主干；到了 SwiGLU MLP，`gate_proj` 经过 SiLU 充当特征阀门，`up_proj` 把特征投影到更宽的高维空间，两者逐元素相乘后再由 `down_proj` 压回隐藏维。

早期的经典配置喜欢只给 $Q$ 和 $V$ 加 LoRA。对照 $\operatorname{Attention}(Q,K,V)=\operatorname{softmax}(QK^\top/\sqrt{d_k})V$，拧 $Q$ 改变了「往哪儿看」，拧 $V$ 改变了「带走什么料」。原论文的 GPT-3 实验在固定总参数预算下证明，把预算拆给 $Q$ 和 $V$ 比押注单个矩阵更划算——不训 $K$ 并非 $K$ 无关紧要，只是预算有限时的取舍。

到了如今的工程实践，主流选择分三档：想极简试水就只注 `["q_proj", "v_proj"]`；想完整调教注意力就覆盖 `q / k / v / o` 四个投影；而在显存够用时，QLoRA 原论文和 Sebastian Raschka 的大量对照实验都指向同一个结论——**把七个线性层全挂上**（PEFT 中支持简写 `target_modules="all-linear"`）往往能拿到更稳的上限。

比如在我自己的 `Qwen3.5-2B` 购物 Agent 后训练项目里，GRPO 阶段就是 `all-linear`（`r = 16, lora_alpha = 32`）。这里顺带记一个真实踩过的坑：`Qwen3.5-2B` 虽用于纯文本购物，底座却是多模态架构，导出权重时若只用简短后缀匹配 `proj`，容易误伤视觉编码器里的 `Conv3d` 卷积层，后来我们改为直接从已保存的 $A/B$ 权重键反推精确模块路径才彻底解决。

另外别弄混两个常识：不同层之间**绝不共享** $A$、$B$（32 层注 $Q$、$V$ 就是 $32 \times 2 = 64$ 组独立旁路、共 128 个矩阵）；此外 LoRA 也能挂到 Embedding 或卷积层，而 `RMSNorm` / `LayerNorm` 只有一维缩放向量，没有二维矩阵结构，真要调它直接解冻即可。

## 超参数旋钮：怎么调才不是玄学

工程上最常用的起步配置是 `r = 16`、`lora_alpha = 32`、`lora_dropout = 0.05`、`bias = "none"`，学习率 `1e-4`。理解每个旋钮的手感，比死记数字重要得多。

**秩 $r$ 是容量的天花板**。设太小（如 $4$），复杂任务容易欠拟合，训练与验证指标一起趴窝；一路拉大到 $64$、$128$ 以上，参数和显存线性上涨，小数据集上反而更容易死记硬背（过拟合），边际收益很快见顶。所以 $r$ 绝不是越大越好，通常以 $r = 16$ 起步，固定数据与评测集做 $r = 8, 16, 32$ 的对照再定夺。

**$\alpha$ 控制的是 LoRA 旁路说话的「音量」**。缩放系数 $s = \alpha / r$——$(8, 16)$、$(16, 32)$、$(32, 64)$ 对应的都是 $s = 2$，而 $(16, 16)$ 是 $1$，$(16, 64)$ 则是 $4$。打个极直观的数字比方：假设底座算出 $10$，LoRA 旁路缩放前算出 $2$，那么当 $s$ 依次取 $0.5, 1, 2, 4$ 时，最终输出就分别是 $11, 12, 14, 18$。在 $A$、$B$ 固定时，$\alpha$ 越大旁路话语权越重——过大会把底座带偏、训得剧烈抖动，过小则修正信号太微弱。除以 $r$ 是为了在换秩时尽量稳住输出量级（虽非完全等价，后来 rsLoRA 专门改进了这点）。

这里一定要把 **$\alpha$ 和学习率** 彻底划清界限：学习率只决定训练期间优化器每步跨多大，**不进前向公式，推理时也彻底退场**；$\alpha / r$ 则**直接写在前向公式里**，哪怕训练结束、进入推理或权重合并，它依然一直在起作用。

**`lora_dropout`** 只作用在旁路输入端，即 $y = W_0 x + \frac{\alpha}{r} B A \cdot \operatorname{Dropout}(x)$，底座主路不受影响，推理时自动关闭；小数据集过拟合时常设 `0.05` 或 `0.1`。**`bias`** 有 `"none"`、`"all"`、`"lora_only"` 三档，默认推荐 `"none"`，因为只要底座偏置没被动过，卸载适配器就能分毫不差地退回原始模型。**学习率**方面，由于 LoRA 只在新开辟的低秩小空间里游走，步子通常可以比全参数微调迈得更大——全参 SFT 常用 $1\times 10^{-5}$ 到 $5\times 10^{-5}$，而 LoRA / QLoRA SFT 往往从 $5\times 10^{-5}$ 到 $2\times 10^{-4}$ 试起（TRL 官方示例常用 `1e-4`）。

## 显存账本与冻结层的梯度接力

新手最容易踩的一脚空：「LoRA 参数量只有全参的 $1\%$，那显存是不是也只需要全参的 $1\%$？」

**远远不是。** 大模型训练时显存里挤着六位房客：模型权重（FP32 占 4 B、FP16/BF16 占 2 B、INT8 占 1 B、4-bit 理论 0.5 B 加元数据）、可训练参数的梯度、优化器状态（混合精度 AdamW 为每个可训练参数存 FP32 主权重 4 B + 一/二阶动量各 4 B）、前向留存的**中间激活值**，外加临时计算张量和 CUDA 框架开销。

套进经典的 **7B 混合精度 AdamW**（每可训练参数静态合计 16 B）：全参数微调静态要吃 $14\ (\text{权重}) + 14\ (\text{梯度}) + 28\ (\text{FP32 主权重}) + 56\ (\text{Adam 动量}) = \mathbf{112\ \mathrm{GB}}$（FP32 梯度则约 $126\ \mathrm{GB}$）；换成 LoRA 后，底座 14 GB 冻结、不再需要梯度与动量，1000 万可训练参数仅需 160 MB，静态骤降到 **$14.16\ \mathrm{GB}$**；再进一步把底座压成 4-bit 的 QLoRA，静态便落进 **4 GB 级**。

![7B 模型在全参数微调、LoRA 与 QLoRA 下的静态显存对比，以及冻结层中的前向与反向梯度传播路径。](/images/notes/lora/memory-and-backprop.svg)

*图 5：LoRA 砍掉了底座参数梯度与优化器状态的大头（左），但激活显存仍在，且反向传播仍须穿过冻结层（右）。*

### 为什么开了 LoRA 还会 OOM，以及为什么速度不会快 100 倍

看懂图 5，两个最让人困惑的实战现象瞬间明朗。

第一，**静态显存里不含中间激活值**。一旦把序列从 2048 拉长到 8192，甚至像我自己的 `Qwen3.5-2B` 购物 Agent 项目那样跑 8K–12K 的多步轨迹，激活显存会瞬间反客为主——哪怕 2B 用 LoRA SFT 静态只有 4 GB 多，在单张 96 GB 的 RTX 6000 上峰值依然飙到 **89 GiB**。因此遇到 OOM 切忌盲目把 `r` 从 16 砍到 8：激活吃紧时，应优先缩小单卡 Batch Size 配合**梯度累积**、缩短最大序列长度、开启 **Gradient Checkpointing**（用重算换显存）和 **FlashAttention**；底座权重吃紧时换 **QLoRA**；适配器本身偏大再调小 `r` 或精简 `target_modules`；多卡环境则上 **ZeRO / FSDP**。

第二，看图 5 右半边：**底座明明冻结了，为什么反向传播还是得穿过它？** 因为只要靠前的第 1 层装了 LoRA，误差信号就必须从 Loss 出发，一路穿过中间冻结的第 3、第 2 层才能递给第 1 层。冻结层省掉的是更新自己用的**权重梯度 $\nabla_{W_0}$**（不算也不存），但把误差往回传的**输入梯度 $\nabla_x$** 一点都不能少。正因为底座的前向矩阵乘与反向输入梯度传递依然在跑，LoRA 的单步训练速度绝不会按参数缩减比例线性快出 100 倍。

## QLoRA：用正态分布的几何直觉，把底座压进 4 bit

即便用了 LoRA，7B 的 BF16 底座仍占 14 GB，65B 底座更是要 130 GB。**QLoRA** 顺着显存账本往前再迈一步：**4-bit 冻结底座存储 + 高精度 LoRA 训练**，直接在单张 48 GB 显卡上跑通了 65B 模型微调。

![NF4 正态分位点与均匀 4-bit 量化的刻度分布对比，以及双重量化与混合精度计算流程。](/images/notes/lora/qlora-nf4.svg)

*图 6：NF4 把 16 个 4-bit 刻度按正态分位点排布（左），再配合双重量化与按需反量化把显存门槛压到极致（右）。*

QLoRA 的三板斧里，第一斧 **NF4**（4 位正态浮点量化）最见统计学巧思：4 bit 总共只有 $2^4 = 16$ 个编码。如果像普通 INT4 那样把 $[-1, 1]$ 等距切开，稀稀拉拉的极端尾部就白白分走了大量刻度，而最拥挤的零点附近反而不够精细。既然预训练权重在统计上近似服从零均值正态分布 $\mathcal{N}(0, \sigma^2)$，NF4 干脆直接按标准正态分布的分位点布置这 16 个刻度——中心更密、尾部更疏，让每个区间承载近似相等的概率质量，显著压低量化误差。

第二斧 **Double Quantization**（双重量化）盯上了容易被忽视的「零头」：分块量化每 64 个权重配一个 FP32 缩放常数，均摊下来每参数多占 $32 / 64 = 0.5\ \mathrm{bit}$；把这些缩放常数再做一次二次量化（压成 FP8 加二级缩放），原论文测得平均每参数还能再抠出约 $0.37\ \mathrm{bit}$。第三斧 **Paged Optimizers**（分页优化器）则是给显存买一份保险：遇上超长样本冒出显存尖峰时，借 NVIDIA 统一内存自动把优化器状态暂存到 CPU 内存，避开 OOM 崩盘。

记住一个关键辨析：**QLoRA 并不是全程 4-bit 在训练。** 底座只以 NF4 静静躺在显存里，轮到矩阵乘时按需反量化成 BF16 参与计算，而 LoRA 参数与优化器状态全程以高精度更新。也正因多了反量化步骤，QLoRA 赢在显存门槛低，代价是引入了少量量化误差与反量化耗时，训练速度并不比标准 LoRA 更快——显存够用时优先标准 LoRA，单卡吃紧时再请 QLoRA 出场。

## 从手写二十行到 PEFT 部署落地

### 手写一个最小 LoRA 线性层

把框架封装拿掉，标准 LoRA 线性层的全部骨架就藏在这二十余行 PyTorch 里：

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
        # 1. 冻结原始权重 W_0
        self.base = base.requires_grad_(False)
        # 2. LoRA 旁路专用 Dropout（推理时自动关闭）
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        # 3. 降维 A（默认 Kaiming Uniform 随机初始化）与升维 B
        self.A = nn.Linear(base.in_features, r, bias=False)
        self.B = nn.Linear(r, base.out_features, bias=False)
        # 4. B 归零，保证训练起点与底座完全一致
        nn.init.zeros_(self.B.weight)
        # 5. 缩放系数 alpha / r
        self.scale = alpha / r

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        lora_out = self.B(self.A(self.dropout(x)))
        return base_out + self.scale * lora_out
```

留意 `forward` 里写的是 `self.B(self.A(...))`，而不是先拼出 `B.weight @ A.weight` 再乘 $x$——这里借用了矩阵乘法结合律 $(BA)x = B(Ax)$，先压成 $r$ 维再拉回，省掉了每一步物化 $d_{\mathrm{out}} \times d_{\mathrm{in}}$ 稠密大矩阵的巨额开销。

### 用 PEFT 跑通 QLoRA、保存与权重合并

实际工程里用 Hugging Face `peft` 与 `bitsandbytes` 几行就能落地（若是标准 LoRA，去掉 `quant_config` 和 `prepare_model_for_kbit_training` 直接加载 BF16 底座即可）：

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

# 1. QLoRA 四个核心参数（分页优化器 paged_adamw_32bit 在训练器里设置）
quant_config = BitsAndBytesConfig(
    load_in_4bit=True,                      # 4-bit 加载冻结底座
    bnb_4bit_quant_type="nf4",              # NF4 正态浮点量化
    bnb_4bit_use_double_quant=True,         # 双重量化压缩缩放常数
    bnb_4bit_compute_dtype=torch.bfloat16,  # 矩阵乘反量化至 BF16
)

base_model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen2.5-7B-Instruct",
    quantization_config=quant_config,
)
base_model = prepare_model_for_kbit_training(base_model)

# 2. 注入 LoRA 并核对可训练参数占比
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

# 3. 仅保存轻量适配器（adapter_config.json + adapter_model.safetensors）
model.save_pretrained("./lora_adapter")
```

训练完部署时有两条路可选：**独立挂载**（用 `PeftModel.from_pretrained` 在底座上按需挂不同业务的适配器，省存储、易热更新，代价是一点旁路延迟），或者**合并权重**——因为推理关闭 Dropout 后整个旁路严格线性，由分配律直接算一次 $W_{\mathrm{merged}} = W_0 + \frac{\alpha}{r} B A$，调用 `model.merge_and_unload()` 导出常规模型，零额外推理延迟（实测合并前后浮点误差仅约 $10^{-7}$）。

实战里有两处极容易阴沟翻船：一是 **QLoRA 不可把浮点增量直接硬加到 4-bit 编码上**，必须先合回同版本高精度底座、验完效果再重新量化；二是在多框架流水线（如我们 `veRL` FSDP 导出）中，导出产物常为「底座 + 独立 `lora_adapter`」，评测时千万别漏挂适配器，同时对极小学习率的短步训练还要核验 BF16 合并有没有把微小增量四舍五入抹掉。

## 在微调谱系中的位置与演进

把容易混为一谈的几个缩写放在一起对照，边界立刻清晰：

- **SFT / DPO / PPO / GRPO vs. LoRA / QLoRA**：前者决定「用什么训练目标和算法教模型」（因果语言模型 SFT 依然用下一词交叉熵，仅将用户输入、环境 JSON 与 padding 处的 `labels` 设为 `-100`），后者决定「动哪些参数」，LoRA 不改变损失函数，能与它们自由组合。
- **RAG vs. LoRA**：公司制度常改、商品价格实时变、回答要带来源引用，交给 **RAG**；固定 JSON 格式、领域腔调、多步工具调用习惯，交给 **LoRA**；真实业务往往是 **RAG 供数 + LoRA 塑形** 双剑合璧。
- **PEFT 家族里的兄弟方法**：早期串联的瓶颈 **Adapter Tuning** 夹带非线性激活，推理消不掉；**Prompt Tuning** 和 **Prefix Tuning** 在输入或注意力里塞入虚拟前缀，既吃上下文长度也不能线性合并。LoRA 兼顾了不占序列长度与合并零延迟。（顺带留心：Hugging Face 也把保存的 LoRA 权重泛称为 `LoRA Adapter`，别和串联 Adapter Tuning 弄混。）
- **三大主流改进**：**rsLoRA** 把缩放改成 $\alpha / \sqrt{r}$（`use_rslora=True`），治好了大秩下更新信号过弱的毛病；**DoRA** 把权重拆成可训练幅值与低秩方向（`use_dora=True`），进一步逼近全参表现；**AdaLoRA** 打破全网一刀切相同的 $r$，按重要性在预算内动态分秩（比如把不关键的层压到 $r = 8$，把关键层提拔到 $r = 28$）。

## 工程手记：从数据清洗到六步排障

原理懂透之后，项目里真正拉开差距的往往是数据管道、评估和排障习惯。

一条干净的数据链路要过完隐私脱敏、清洗去重、统一 Chat Template、严防训练/测试泄漏、绝不截断目标答案以及核对 `-100` 掩码这几关。训练跑起来后，最容易让人空欢喜的陷阱是**训练 Loss 一路下滑，实际效果反倒退步**——Loss 下降只证明模型记住了当前目标，背后可能是验证集过拟合、样本脏乱、学习率过高、训练轮数太多、训练与推理模板对不上、标签掩码写错、灾难性遗忘或目标与业务指标错位。证明微调真有效，务必拿原始底座、Prompt 优化、LoRA、RAG 和 RAG + LoRA 在同一留出集上做对照，并用贴近业务的硬指标说话（分类 F1、实体抽取 F1、JSON 合法率与字段准确率、工具执行成功率、代码 Pass@k，外加吞吐与峰值显存）。

**微调完输出纹丝不动？顺着信号链查这六步比猜超参快十倍**：先跑 `print_trainable_parameters()` 查模块名有没有配对成功；接着在 `loss.backward()` 之后、清梯度之前查梯度范数（牢记第 1 步 $\nabla_A = 0$ 正常，$\nabla_B$ 必须非零）；再核对优化器是否注册了 LoRA 参数；然后抽查 `labels` 是否误全设为 `-100` 或答案被截断；再看推理时是否真挂对了适配器；最后抽二三十条干净样本跑小样本过拟合冒烟测试——连极小数据集都记不住，问题十有八九出在数据、模板或梯度链路上。

还要提醒一句：**冻结底座并不等于免疫灾难性遗忘。** 推理真正生效的是 $W_0 + \Delta W$，幅度一猛照样会让模型聊啥都像客服或强行吐 JSON。混入一定比例的通用指令数据、收紧学习率与轮数并启用早停、适当调小 $r$ 与 $\alpha$、加一点 Dropout、同步监控通用与领域双指标，都是经久耐用的护栏。

合上这篇笔记前，不妨用十句快问快答检验一下直觉：LoRA 约束的是更新量 $\Delta W$ 而非原权重 $W_0$；$r$ 限制更新秩上限且并非越大越好；$A$、$B$ 同零会锁死，反过来 $A$ 零 $B$ 随机虽能动但不如 $A$ 随机 $B$ 零稳定；$\alpha$ 进前向留推理而学习率只管优化器步长；LoRA 可覆盖 $Q/K/V/O$ 与 MLP 全线性层且各层独立不共享；参数少 $99\%$ 不等于显存省 $99\%$；冻结层仍须反向回传输入梯度 $\nabla_x$；合并后零额外分支延迟而独立加载有旁路开销；QLoRA 是 4-bit 存底座、BF16 算矩阵乘、高精度练适配器；冻结底座照样可能遗忘，且 LoRA 与 SFT、DPO、GRPO、RAG 均可自由组合。

## 参考资料

- 本站前置笔记：[全参数微调到底在改什么：从神经网络突触到多步购物 Agent](/zh/notes/full-fine-tuning/)
- Edward J. Hu et al., [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685) (ICLR 2022) & [microsoft/LoRA](https://github.com/microsoft/LoRA)
- Tim Dettmers et al., [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314) (NeurIPS 2023)
- Soufiane Hayou et al., [The Impact of Initialization on LoRA Finetuning Dynamics](https://arxiv.org/abs/2406.08447) (NeurIPS 2024)
- Damjan Kalajdzievski, [A Rank Stabilization Scaling Factor for Fine-Tuning with LoRA](https://arxiv.org/abs/2312.03732) (rsLoRA)
- Shih-Yang Liu et al., [DoRA: Weight-Decomposed Low-Rank Adaptation](https://arxiv.org/abs/2402.09353) (ICML 2024)
- Qingru Zhang et al., [AdaLoRA: Adaptive Budget Allocation for Parameter-Efficient Fine-Tuning](https://arxiv.org/abs/2303.10512) (ICLR 2023)
- Hugging Face 官方文档：[PEFT LoRA](https://huggingface.co/docs/peft/en/package_reference/lora)、[Quantization 微调指南](https://huggingface.co/docs/peft/en/developer_guides/quantization)、[TRL SFTTrainer](https://huggingface.co/docs/trl/en/sft_trainer)、[GPU 显存组成分析](https://huggingface.co/docs/transformers/en/model_memory_anatomy)
- Sebastian Raschka, [Practical Tips for Finetuning LLMs Using LoRA](https://magazine.sebastianraschka.com/p/practical-tips-for-finetuning-llms)
