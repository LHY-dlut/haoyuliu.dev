---
title: 从低秩更新出发，理解 LoRA 与 QLoRA
description: 冻结预训练权重，只在低维子空间里学习增量：梳理 LoRA 的原理、初始化、显存账本、QLoRA 与工程实践。
date: 2026-12-28
lang: zh
translationKey: lora
series: 大模型
---

## 从全参数微调到低秩旁路

把一个已经预训练好的 7B 语言模型改造成特定业务的助手——比如遵守固定的 JSON 格式、熟悉领域术语、按业务规范处理退款——最直接的做法是全参数微调（Full Fine-tuning），让全部七十亿个参数一起参与梯度更新。

代价并不只在于权重本身。训练阶段除了模型参数，显存里还必须同时驻留梯度、优化器状态和中间激活值，单卡很快便捉襟见肘。更值得追问的是另一个问题：一个已经具备语言理解、推理和生成能力的模型，为了适应某个具体任务，真的需要自由地调整全部七十亿个参数吗？

LoRA（Low-Rank Adaptation，低秩适配）给出的回答是否定的。它像是在一本已经印好的教科书旁夹进一份薄薄的修订笺：书页本身保持原样，只把针对当前任务的改动记在修订笺上；等到换另一个任务时，只需抽换修订笺，底座本身仍然由多个业务共享。

对 Transformer 中一个普通的线性层（暂略偏置项），预训练前向计算为 $y = W_0 x$。全参数微调学到的新权重可以写成 $W = W_0 + \Delta W$，其中 $\Delta W$ 与 $W_0$ 尺寸完全相同——若 $W_0$ 是 $4096 \times 4096$ 的矩阵，单这一个更新量就包含约 1678 万个自由参数。LoRA 冻结原始权重 $W_0$，把更新量拆成两个细长矩阵的乘积 $\Delta W = BA$，其中 $A \in \mathbb{R}^{r \times d_{\mathrm{in}}}$ 负责降维，$B \in \mathbb{R}^{d_{\mathrm{out}} \times r}$ 负责升维，瓶颈维度 $r \ll \min(d_{\mathrm{in}}, d_{\mathrm{out}})$，并引入缩放系数 $\alpha / r$：

$$
y = W_0 x + \frac{\alpha}{r} B A x
$$

![LoRA 在训练阶段的并行低秩旁路结构与推理阶段的线性权重合并示意。](/images/notes/lora/lora-architecture.svg)

*图 1：训练阶段冻结 $W_0$、只更新低秩旁路 $A$ 与 $B$；推理关闭 Dropout 后可线性合并。*

## 低秩的意义与参数账本

### 秩的直觉，以及一个常见误解

矩阵的秩衡量的是其中真正线性独立的信息方向有多少。比如下面这个 $3 \times 3$ 矩阵：

$$
\begin{bmatrix}
1 & 2 & 3 \\
2 & 4 & 6 \\
3 & 6 & 9
\end{bmatrix}
$$

它虽然有九个元素，但第二行和第三行分别是第一行的两倍和三倍，独立方向只有一个，因此秩为 $1$。回到 LoRA，即使 $A \in \mathbb{R}^{16 \times 4096}$ 与 $B \in \mathbb{R}^{4096 \times 16}$ 相乘后恢复成了 $4096 \times 4096$ 的形状，由于信息必须经过宽度为 $r = 16$ 的瓶颈，更新矩阵的秩必然满足 $\operatorname{rank}(BA) \le 16$。直观上看，$A$ 从输入中提取少量与当前任务相关的特征，$B$ 再把这些低维特征重新组合为对输出的修正。

> 这里有一个很容易滑过去的误解：LoRA 并不是在假设原始权重 $W_0$ 本身是低秩的——$W_0$ 完全可以是满秩矩阵。它所依赖的经验假设针对的是**权重更新量** $\Delta W$：既然底座已经掌握了通用语义能力，适配下游任务时所需的有效调整往往落在一个维度远低于原空间的子空间里。

这同样能理清 LoRA 与奇异值分解（SVD）的关系。SVD 是对一个已经存在的完整矩阵做分解，保留最大的若干奇异值来构造低秩近似；标准 LoRA 并不先做一次全参数微调算出完整的 $\Delta W$ 再做 SVD，而是直接在低秩参数化下通过梯度下降联合学习 $A$ 和 $B$。当然，这一低秩假设是经验性的，并不能保证任意复杂任务在极小的 $r$ 下都能充分拟合。

### 算清参数量

对输入维度 $d_{\mathrm{in}}$、输出维度 $d_{\mathrm{out}}$ 的线性层，全参数微调需要更新 $d_{\mathrm{in}} d_{\mathrm{out}}$ 个参数，而 LoRA 只需更新 $A$ 和 $B$：

$$
N_{\mathrm{LoRA}} = r(d_{\mathrm{in}} + d_{\mathrm{out}})
$$

以一个 $4096 \times 4096$ 的方阵为例，原权重包含 $16{,}777{,}216$ 个参数。若取 $r = 16$，LoRA 只有 $16 \times (4096 + 4096) = 131{,}072$ 个可训练参数，仅占原矩阵的 $0.781\%$，恰好是 $1/128$。因为参数量与 $r$ 严格成正比，每将秩翻一倍，这一比例也随之翻倍：$r = 4$ 时约为 $0.195\%$，$r = 8$ 时为 $0.391\%$，$r = 32$ 与 $r = 64$ 则分别为 $1.563\%$ 和 $3.125\%$。

放到整网尺度上估算，假设一个 32 层的 7B 模型隐藏维为 $4096$，每层只给 $Q$、$V$ 两个 $4096 \times 4096$ 投影注入 $r = 16$ 的 LoRA，总可训练参数为：

$$
32 \times 2 \times 16 \times (4096 + 4096) = 8{,}388{,}608
$$

大约 839 万个参数，占整个 7B 模型约 $0.12\%$。不过在现代大模型里有一个值得留意的细节：若架构采用分组查询注意力（GQA），$K$、$V$ 的输出维度往往小于 $Q$。比如 $Q$ 仍为 $4096 \times 4096$，而 $V$ 缩为 $1024 \times 4096$，那么同样配置下的参数量就是 $32 \times 16 \times (8192 + 5120) = 6{,}815{,}744$。估算具体模型的适配器规模时，必须核对实际的投影维度和注入模块。

## 为什么 A 随机、B 归零

标准线性层 LoRA 采用一种不对称的初始化：$A$ 使用随机初始化（原论文取高斯分布，Hugging Face PEFT 的线性层默认使用 Kaiming Uniform），而 $B$ 初始化为全零。

把 $B$ 设为全零的理由很直接：在训练开始的第 0 步，$\Delta W = BA = 0$，前向输出严格满足 $y = W_0 x$。模型从预训练权重本身出发，不会在尚未看到任何样本之前就被随机旁路破坏原有能力。

但为什么不能顺手把 $A$ 也初始化为零？可以先看一个标量乘法 $y = ab$：它对 $a$ 的偏导是 $b$，对 $b$ 的偏导是 $a$，两者同时归零时梯度也双双归零。放到矩阵链式法则下，记损失为 $\mathcal{L}$，LoRA 分支上两个矩阵的梯度分别为：

$$
\frac{\partial \mathcal{L}}{\partial B} = \frac{\alpha}{r}\,\frac{\partial \mathcal{L}}{\partial y}(Ax)^\top, \qquad \frac{\partial \mathcal{L}}{\partial A} = \frac{\alpha}{r}\,B^\top \frac{\partial \mathcal{L}}{\partial y}\,x^\top
$$

这组公式把四种初始化方案的命运写得清清楚楚：

- **$A$ 随机、$B$ 全零（标准做法）**：第 0 步保持 $BA = 0$。第一次反向传播时，因为 $B = 0$，所以 $\nabla_A = 0$，但 $Ax$ 非零，因此 $\nabla_B$ 通常非零；优化器先更新 $B$ 使其脱离零点，到了第二次反向传播，$A$ 与 $B$ 便都能拿到有效梯度，随后共同学习。
- **$A$ 全零、$B$ 全零**：$Ax = 0$ 且 $B^\top = 0$，两个梯度同时恒为零，LoRA 分支被锁死在原点，普通梯度下降无法启动。
- **$A$ 全零、$B$ 随机**：同样满足初始 $BA = 0$，且第一步由 $A$ 先获得非零梯度、训练可以正常启动。不过两种对称形式在优化动力学上并不等价：Hayou 等人（NeurIPS 2024）的分析与实验表明，在其研究设定下，$A$ 随机、$B$ 归零通常能承受更大的稳定学习率，平均表现也更占优。
- **$A$ 随机、$B$ 随机**：第一步两者都能立即更新，却在训练伊始就往原模型输出里叠了一层随机扰动，失去了从预训练状态平滑起步的优势。

## 注入位置与超参数权衡

### 选哪些线性层

以 LLaMA、Qwen 等主流解码器架构为例，每个 Transformer 层内部包含七个主要的二维线性投影：自注意力模块里的 `q_proj`、`k_proj`、`v_proj`、`o_proj`，以及 SwiGLU 前馈网络里的 `gate_proj`、`up_proj`、`down_proj`。

![Transformer 解码器层（LLaMA / Qwen 结构）中七个线性投影的 LoRA 注入位置示意。](/images/notes/lora/transformer-injection.svg)

*图 2：经典方案常以 `q_proj` 与 `v_proj` 起步；在算力允许时，工程上常扩展至全部七个线性投影。*

早期的经典配置喜欢只给 $Q$ 和 $V$ 加上 LoRA。对照注意力公式 $\operatorname{Attention}(Q,K,V)=\operatorname{softmax}(QK^\top/\sqrt{d_k})V$，改动 $Q$ 能改变当前 token 倾向于查询哪些上下文，改动 $V$ 则直接影响最终被聚合传递出去的信息内容。LoRA 原论文在 GPT-3 上做的预算对比实验显示，在相同的可训练参数预算下，把预算分给 $Q$ 和 $V$ 往往比全押在单个矩阵上效果更好——但这并不意味着 $K$ 无关紧要，只是受限于预算时的优先级取舍。

随着后续实践积累（包括 QLoRA 原论文以及 Sebastian Raschka 的系统对照实验），扩大目标层覆盖面带来的收益愈发清晰：若只求轻量快速验证，可以从 `q_proj`、`v_proj` 建立基线；若希望更完整地调整注意力行为，可覆盖 `q/k/v/o` 四个投影；而在显存允许的多数实际任务中，将自注意力与 MLP 的全部七个线性层一并纳入（PEFT 中支持简写为 `target_modules="all-linear"`），通常能提供更充裕的适配容量。

有两个结构细节常被混淆。第一，不同层之间**不共享** $A$、$B$ 矩阵：32 层模型若每层注入 $Q$、$V$，就会有 $32 \times 2 = 64$ 组彼此独立的低秩分支（共 128 个可训练矩阵）。第二，LoRA 并非只能用于线性层，Embedding 或卷积权重同样可以做低秩适配；至于 RMSNorm、LayerNorm，其可训练参数本身是一维缩放向量，缺乏二维矩阵结构，一般不对其套用低秩分解，若确实需要微调归一化层，直接解冻即可。

### 秩、缩放系数与正则化

决定 LoRA 行为的超参数并不多，真正关键的是秩 $r$、缩放参数 $\alpha$、分支 Dropout、偏置策略以及学习率。

**秩 $r$** 控制权重增量 $\Delta W$ 的容量上限。$r$ 过小（例如 $4$），复杂任务容易欠拟合，训练集与验证集表现都难以抬升；$r$ 不断放大（$64$、$128$ 以上），可训练参数和显存随之增加，但在小数据集上反而更容易过拟合，且效果往往趋于饱和。因此 $r$ 并不是越大越好——工程上常把 $r = 16$ 当作初始基线，再在固定数据与评测口径下对比 $r = 8, 16, 32$ 与不同注入范围的验证集表现，权衡收益、显存和通用能力损耗。

**缩放系数 $s = \alpha / r$** 直接调节低秩分支相对于原分支的幅值。固定 $A$、$B$ 时，放大 $\alpha$ 会让 LoRA 的修正量在总输出里占更大比重：$\alpha$ 过大容易使模型过快偏离原有行为、增加训练波动或损伤通用能力；过小则修正信号微弱，收敛缓慢。除以 $r$ 的初衷是在改变秩时尽量稳住分支输出与梯度的量级（实践中常见 $\alpha = 2r$，如 $r = 16, \alpha = 32$），但这种 $1/r$ 缩放并不能让不同 $r$ 完全等价，这也是后来 rsLoRA 提出改进的原因。此外，切勿将 $\alpha$ 与**学习率**混为一谈：学习率只决定优化器在训练期间的更新步长，不出现在前向公式里，推理时也不再起作用；$\alpha / r$ 则直接参与前向计算，并在推理或权重合并时持续生效。

**分支 Dropout 与偏置** 属于细节但影响行为边界。`lora_dropout`（常见取 $0.05$ 或 $0.1$，小数据集防过拟合时尤其有用）只作用在 LoRA 旁路的输入端，即

$$
y = W_0 x + \frac{\alpha}{r} B A \cdot \operatorname{Dropout}(x)
$$

原分支保持不变，推理阶段关闭 Dropout。`bias` 参数默认设为 `"none"`，不额外更新原模型的偏置项（另可选 `"all"` 或 `"lora_only"`）；保持 `"none"` 有一个很实用的好处——只要卸载 LoRA 适配器，模型输出就能分毫不差地退回原始底座。

**学习率** 方面，由于 LoRA 只在新初始化的低秩子空间里移动，通常可以使用比全参数微调更高的初始学习率。全参数 SFT 常见起点在 $1\times 10^{-5}$ 到 $5\times 10^{-5}$ 之间，而 LoRA 与 QLoRA SFT 往往可以从 $5\times 10^{-5}$ 到 $2\times 10^{-4}$ 试起（例如 Hugging Face TRL 示例常用的 $1\times 10^{-4}$），再结合任务与模型大小微调。

## 显存账本与冻结层的反向传播

一个流传很广的误区是：「LoRA 只训练了不到百分之一的参数，显存也应该省下九成九。」实际情况远非如此，要算清这笔账，必须拆开大模型训练时的显存构成。

训练显存主要由四块构成（此外还有临时计算缓冲与 CUDA 框架开销）：**模型权重**（按精度折算，FP32 每参数 4 字节，FP16/BF16 为 2 字节，INT8 为 1 字节，4-bit 理论 0.5 字节另加量化元数据）、**参数梯度**（仅需为可训练参数保存）、**优化器状态**（以 AdamW 为例，FP32 一阶与二阶动量各占 4 字节，混合精度下还常维护一份 4 字节的 FP32 主权重），以及前向留存供反向使用的**中间激活值**。

以 7B 模型采用常见混合精度 AdamW（BF16 权重、BF16 梯度、FP32 主权重与 FP32 一/二阶动量，每可训练参数合计 16 字节）为例，全参数微调光是静态显存就要吃掉：

$$
7\times 10^{9} \times (2 + 2 + 4 + 4 + 4)\ \mathrm{Bytes} \approx 112\ \mathrm{GB}
$$

如果梯度同样以 FP32 存储，静态部分还会升至约 126 GB——而且这里一字节激活值都还没算进去。换成 LoRA 后，7B 底座以 BF16 冻结加载占 14 GB，不再需要对应的参数梯度、主权重和动量；若可训练 LoRA 参数为 1000 万，按每参数 16 字节估算仅需 160 MB，静态显存合共约 $14.16\ \mathrm{GB}$。

![7B 模型在全参数微调、LoRA 与 QLoRA 下的静态显存对比，以及冻结层中的前向与反向梯度传播路径。](/images/notes/lora/memory-and-backprop.svg)

*图 3：LoRA 省去了底座参数梯度与优化器状态的大头（左），但激活显存仍在，且反向传播仍须穿过冻结层（右）。*

### 为什么 LoRA 仍可能爆显存

因为静态显存之外还有**中间激活值**。前向传播产生的隐藏状态、注意力中间张量和 MLP 激活都会随单卡 Batch Size、序列长度、层数与隐藏维迅速膨胀；使用朴素注意力实现时，注意力矩阵甚至随序列长度平方增长。把上下文长度从 2048 拉到 8192，哪怕 $r$ 纹丝不动，显存也可能立刻溢出。

排查 OOM 时最忌讳盲目调参——如果瓶颈在长序列激活，把 $r$ 从 16 砍到 8 几乎无济于事。更有效的做法是先判断显存究竟花在哪一块：激活吃紧时，优先减小单卡 Batch Size 并用梯度累积维持等效批量、缩短最大序列长度、开启 Gradient Checkpointing（用重算换显存）以及启用 FlashAttention；底座权重吃紧时转向 QLoRA；适配器本身开销偏大时再下调 $r$ 或缩减 `target_modules`；多卡环境下则配合 ZeRO 或 FSDP 切分训练状态。

### 冻结权重后，为什么还要反向传播

只要网络里靠前的层也装了 LoRA，反向传播就必须穿过中间所有被冻结的层。假设第 1 层与第 4 层有 LoRA，中间第 2、3 层完全冻结：为了用最终的 Loss 更新第 1 层，误差信号必须从第 4 层一路回传，经由第 3 层、第 2 层抵达第 1 层。

这里需要区分两种梯度：**权重梯度** $\nabla_{W_0}$ 用于更新当前层自己的权重，冻结层完全不需要计算或存储它；**输入梯度** $\nabla_x$ 用于把链式法则的误差信号继续向前一层传递，只要前面还有可训练参数，冻结层就必须完成这一步计算。正因为底座的前向矩阵乘与反向输入梯度传递都没有消失，LoRA 虽能显著压低显存与通信开销，却不会让单步训练速度按参数缩减比例线性加速几十上百倍。

## QLoRA：把冻结的底座压进 4 bit

即便用了 LoRA，7B 模型的 BF16 底座仍要占去 14 GB，更大的 32B、65B 模型在单卡上依旧难以落脚。QLoRA（Quantized LoRA）顺着显存账本往前再走一步：把被冻结的基础权重压缩到 4-bit 存储在显存中，同时保留较高精度的 LoRA 旁路进行训练。凭借这一组合，QLoRA 原论文实现了在单张 48 GB GPU 上微调 65B 参数模型。

![NF4 正态分位点与均匀 4-bit 量化的刻度分布对比，以及双重量化与混合精度计算流程。](/images/notes/lora/qlora-nf4.svg)

*图 4：NF4 将 16 个 4-bit 编码按正态分位点排布，并在计算时按需反量化至 BF16。*

支撑 QLoRA 的是三项彼此衔接的技术：

- **NF4（4 位正态浮点量化）**：4 bit 总共只有 $2^4 = 16$ 个可用编码。朴素的均匀量化把数值区间等距切分，把同样多的刻度浪费在极少出现的大幅值尾部，却让权重最密集的零点附近显得粗糙。预训练神经网络的权重在经验上近似服从零均值正态分布 $\mathcal{N}(0, \sigma^2)$，NF4 据此直接按标准正态分布的理论分位点布置这 16 个非均匀刻度，使相邻区间承载近似相等的概率质量——零点附近刻度更密、尾部更疏，在满足分布假设时能显著降低量化误差。
- **Double Quantization（双重量化）**：分块量化需要为每一小块权重额外记录一个缩放常数。如果每 64 个权重配一个 FP32 缩放常数，仅常数本身就带来 $32 / 64 = 0.5\ \mathrm{bit}$ 的均摊开销。双重量化对这些缩放常数再做一次量化（压成更低比特并配以二级缩放），论文报告平均每参数可再省下约 $0.37\ \mathrm{bit}$，在百亿参数规模下能腾出可观显存。
- **Paged Optimizers（分页优化器）**：遇到偶发的超长序列时，训练显存常会出现短促峰值。分页优化器借助 NVIDIA 统一内存机制，在显存紧张时将优化器状态自动迁出到 CPU 内存、需要更新时再页回 GPU，以一定的数据搬运开销换取不因峰值而 OOM。

需要特别澄清一点：**QLoRA 并不是全程用 4-bit 在训练模型。** 三套精度各司其职——冻结底座以 NF4 驻留显存，前向与反向矩阵乘时按需反量化到 BF16 等计算精度，可训练的 LoRA 参数与优化器状态则以 BF16、FP16 或 FP32 维护更新。也正因为每次计算多出了反量化步骤，QLoRA 的核心收益在于压缩显存门槛，训练速度通常并不比同等条件下的标准 LoRA 更快。

## 代码实现与推理部署

### 手写一个最小 LoRA 线性层

抛开分布式和量化封装，标准 LoRA 线性层的核心逻辑非常克制，用 PyTorch 二十余行就能写清：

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
        nn.init.zeros_(self.B.weight)  # A 沿用默认 Kaiming Uniform 初始化
        self.scale = alpha / r

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lora_out = self.B(self.A(self.dropout(x)))
        return self.base(x) + self.scale * lora_out
```

前向里写成 `self.B(self.A(x))` 而不先拼出 `B.weight @ A.weight`，利用的是矩阵乘法结合律 $(BA)x = B(Ax)$：先将输入压到 $r$ 维再升回输出维，避免了每一步都显式物化一个完整的 $d_{\mathrm{out}} \times d_{\mathrm{in}}$ 稠密矩阵，无论计算还是显存都省得多。

### 用 PEFT 配置 LoRA 与 QLoRA

实际工程中通常直接使用 Hugging Face `peft` 与 `bitsandbytes` 完成注入、量化加载与导出。下面是一段完整的 QLoRA 加载与适配器合并流程：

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

# 训练后仅保存轻量适配器（adapter_config.json 与 adapter_model.safetensors）
model.save_pretrained("./lora_adapter")
```

若是标准 LoRA，只需去掉 `quantization_config` 与 `prepare_model_for_kbit_training`，正常以 BF16 加载底座即可；分页优化器（如 `paged_adamw_32bit`）则在训练器的 `TrainingArguments` 中单独指定。

### 独立挂载还是合并权重

训练完成后，部署有两条路径。如果采用**独立挂载**，底座与适配器分开保存，推理时仍按 $y = W_0 x + \frac{\alpha}{r} BAx$ 计算——它的好处是多个业务可以共用同一个底座、按请求动态切换或热更新适配器，单任务存储也极小，代价是增加了一点旁路计算延迟，且推理引擎需要支持多适配器调度。

如果追求零额外推理开销，则利用推理关闭 Dropout 后整个旁路严格线性的性质，按矩阵分配律提前把增量合进底座：

$$
W_{\mathrm{merged}} = W_0 + \frac{\alpha}{r} B A
$$

在 PEFT 中调用 `model.merge_and_unload()` 即可导出常规权重，推理结构与原模型毫无二致，不再有额外分支延迟。唯一需要注意的是 QLoRA 的合并：普通浮点增量不能直接加在 4-bit 编码值上，稳妥的做法是先将训练好的 LoRA 适配器合并回对应版本的高精度底座，验证效果无误后再按部署需求重新量化。

## 在微调谱系中的位置与演进

### SFT、对齐算法、RAG 与其他 PEFT 方法

初学者很容易把 SFT、LoRA、DPO、RAG 放在同一张清单里互相比较，但它们其实落在不同的正交维度上。**SFT、DPO、PPO、GRPO** 定义的是训练目标与监督信号——比如因果语言模型的 SFT 依然采用下一个 token 预测的交叉熵损失，常见做法会把用户输入与 padding 位置的标签设为 `-100`（PyTorch 交叉熵的忽略值），让梯度只作用在助手回复上。**LoRA 与 QLoRA** 定义的则是参数更新方式，本身不改变任务的损失函数，因此可以自由组合出全参数 SFT、LoRA SFT、QLoRA SFT，乃至 LoRA DPO 或 LoRA GRPO。

至于 **RAG 与 LoRA**，两者解决的问题边界同样清晰：RAG 通过外部检索向模型实时补充易变、需要溯源的事实（如变动中的公司制度、最新价格与引用来源）；LoRA 则更擅长把固定的输出格式、领域表达风格或工具调用习惯内化到模型行为里。在真实企业应用里，二者往往不是二选一，而是先用 RAG 供数、再用 LoRA 校准模型利用信息与遵循指令的方式。

在参数高效微调（PEFT）家族内部，LoRA 之所以成为事实主流，也源于它对推理友好。早期的瓶颈 **Adapter Tuning** 在网络中串联进包含非线性激活的小型子网，推理时无法消去；**Prompt Tuning** 与 **Prefix Tuning** 分别在输入端或注意力键值中拼入可训练的连续虚拟前缀，不仅不能合并，还会占用宝贵的有效上下文或注意力预算。LoRA 的线性并行旁路则同时避开了这两项代价。（顺带一提，Hugging Face 常把保存下来的 LoRA 权重统称为 `LoRA Adapter`，这里的 Adapter 是泛指适配器，不同于传统的串联 Adapter Tuning。）

### 三个常见的后续改进

围绕标准 LoRA 的几个局限，社区陆续给出了简洁而实用的演进版本：

- **rsLoRA（Rank-Stabilized LoRA）**：标准 LoRA 使用 $\alpha / r$ 缩放，在 $r$ 较大时容易把学习信号压得过弱。rsLoRA 将缩放改为 $\alpha / \sqrt{r}$（PEFT 中开启 `use_rslora=True`），让较高秩下的训练更稳定，也更能兑现大 $r$ 带来的表达空间。
- **DoRA（Weight-Decomposed LoRA）**：将权重的更新显式拆成**幅值**（Magnitude）与**方向**（Direction）两部分，用低秩矩阵学习方向变化，同时引入可训练的幅值向量（PEFT 中开启 `use_dora=True`），旨在进一步缩小与全参数微调之间的学习动态差距。
- **AdaLoRA**：标准 LoRA 给每个目标矩阵分配相同的 $r$，但深浅不同层、不同投影对下游任务的贡献并不均等。AdaLoRA 在给定总参数预算的前提下，依据更新重要性动态重分配各模块的秩，把预算向更关键的层倾斜。

## 训练实践中的几个常见陷阱

把原理和代码跑通只是起点，真正决定微调成败的，往往是数据管道、评估口径和排障习惯。

**训练 Loss 持续下降，不等于业务效果变好。** 原始业务语料在进入训练前需要完成脱敏、清洗、去重、泄漏检查与标签核对，同时保证超长样本不会把答案部分截断，且训练与推理使用严格一致的 Chat Template。即便一切无误，交叉熵 Loss 下降也只说明模型在拟合当前训练目标，可能同时伴随过拟合或目标错位。验证 LoRA 是否真有收益，需要把原始底座、Prompt 优化、RAG、LoRA 以及 RAG + LoRA 放在同一评测集上做对照，并用贴近业务的指标说话——比如 JSON 合法率与字段准确率、信息抽取的实体级 F1、工具调用执行成功率或代码单元测试通过率。

**冻结底座并不免疫灾难性遗忘。** 虽然 $W_0$ 纹丝未动，但推理时生效的是 $W_0 + \Delta W$，大幅度的低秩更新同样会让模型「串味」：微调客服语料后聊什么都像客服，微调结构化抽取后连日常寒暄也强行吐出 JSON。缓解遗忘的常用手段很朴素：在领域数据里混入一定比例的通用指令数据，控制学习率与训练轮数并结合早停，适当收紧 $r$ 或 $\alpha$，并在每次评估时同时盯住领域指标和通用能力基线。

**如果微调后输出毫无变化，按链路逐段定位比猜超参数快得多。** 可以先看 `model.print_trainable_parameters()` 确认目标模块名称确实匹配成功；接着在 `loss.backward()` 之后、清空梯度之前打印可训练参数的梯度范数（记得第一步 $\nabla_A = 0$ 属于正常现象）；再检查优化器是否真正注册了 LoRA 参数、样本 `labels` 是否误全设为 `-100`、推理阶段是否漏载或误关了适配器。最后还有一个屡试不爽的冒烟测试：抽出二三十条高质量样本单独过拟合几轮——如果连极小数据集都记不住，问题几乎一定出在数据构造、模板或梯度链路上，而不是模型容量。

## 参考资料

- Edward J. Hu et al., [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685) (ICLR 2022) & [microsoft/LoRA](https://github.com/microsoft/LoRA)
- Tim Dettmers et al., [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314) (NeurIPS 2023)
- Soufiane Hayou et al., [The Impact of Initialization on LoRA Finetuning Dynamics](https://arxiv.org/abs/2406.08447) (NeurIPS 2024)
- Damjan Kalajdzievski, [A Rank Stabilization Scaling Factor for Fine-Tuning with LoRA](https://arxiv.org/abs/2312.03732) (rsLoRA)
- Shih-Yang Liu et al., [DoRA: Weight-Decomposed Low-Rank Adaptation](https://arxiv.org/abs/2402.09353) (ICML 2024)
- Qingru Zhang et al., [AdaLoRA: Adaptive Budget Allocation for Parameter-Efficient Fine-Tuning](https://arxiv.org/abs/2303.10512) (ICLR 2023)
- Hugging Face 官方文档：[PEFT LoRA](https://huggingface.co/docs/peft/en/package_reference/lora)、[Quantization 微调指南](https://huggingface.co/docs/peft/en/developer_guides/quantization)、[TRL SFTTrainer](https://huggingface.co/docs/trl/en/sft_trainer)、[GPU 显存组成分析](https://huggingface.co/docs/transformers/en/model_memory_anatomy)
- Sebastian Raschka, [Practical Tips for Finetuning LLMs Using LoRA](https://magazine.sebastianraschka.com/p/practical-tips-for-finetuning-llms)
