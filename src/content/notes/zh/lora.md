---
title: 从低秩更新出发，理解 LoRA 与 QLoRA
description: 用 X 长文式短段落、公式拆解与 6 张矢量原理图，把 LoRA 与 QLoRA 讲透：低秩几何直觉、两步梯度接力、七大注入位、显存账本、NF4 量化与六步排障清单。
date: 2026-12-28
lang: zh
translationKey: lora
series: 大模型
---

## 为什么不用把七十亿个参数重新洗牌

在上一篇 [全参数微调到底在改什么](/zh/notes/full-fine-tuning/) 里，我们算过一笔肉疼的显存账：7B 模型做全参混合精度微调，静态状态就要吃掉 **112 GB**，每多一个业务还得再存一整份十几 GB 的权重副本。

停下来想一秒：**一个已经读过半个互联网的大模型，为了学会输出 JSON 或在 ShopSimulator 里核价下单，真的需要把脑子里七十亿根突触全部推倒重来吗？**

2021 年微软提出的 **LoRA**（Low-Rank Adaptation，低秩适配），直觉像生活常识一样简单：

- **全参数微调** → 拿红笔涂改整本厚教科书
- **LoRA** → **原书一字不动（冻结 $W_0$）**，只在旁边夹进一张薄薄的修订笺，换业务只需抽换修订笺

---

## 核心结构：给大矩阵装一条低秩旁路

看 Transformer 里的一个普通线性层（暂略偏置）。预训练前向计算是 $y = W_0 x$；若 $W_0$ 是 $4096 \times 4096$，全参更新量 $\Delta W$ 单层就高达 **1,678 万**个参数。

LoRA 冻结 $W_0$，把更新量拆成两个细长矩阵的乘积，乘上缩放系数加回主路：

$$
y = W_0 x + \frac{\alpha}{r} B A x
$$

- $W_0 \in \mathbb{R}^{d_{\mathrm{out}} \times d_{\mathrm{in}}}$：冻结的原始底座权重（零梯度、零更新）
- $A \in \mathbb{R}^{r \times d_{\mathrm{in}}}$：降维探针，把输入压进狭窄的 $r$ 维瓶颈
- $B \in \mathbb{R}^{d_{\mathrm{out}} \times r}$：升维画笔，把瓶颈特征拉回输出维度
- $\alpha / r$：缩放系数，控制这条旁路说话的「音量」

![LoRA 在训练阶段的并行低秩旁路结构与推理阶段的线性权重合并示意。](/images/notes/lora/lora-architecture.svg)

*图 1：训练时冻结 $W_0$、只更新右侧低秩旁路 $A$ 与 $B$；推理关闭 Dropout 后，旁路可直接线性合并回原权重。*

> **一句话记住数据流**：左边底座稳稳算出 $W_0 x$，右边旁路经可选 Dropout、$A$ 降维、$B$ 升维和 $\alpha / r$ 缩放，把修正量轻轻叠上去。

---

## 低秩到底是什么，为什么 1/128 的参数就能撬动大模型

### 矩阵的「秩」= 独立旋钮的数量

看下面这个 $3 \times 3$ 矩阵：

$$
\begin{bmatrix}
1 & 2 & 3 \\
2 & 4 & 6 \\
3 & 6 & 9
\end{bmatrix}
$$

表面有 9 个数，但第二行是第一行的 2 倍、第三行是 3 倍——真正互不重复的独立方向只有 **1 个**，所以它的秩是 $1$。

回到 LoRA：把 $B$ 看成 $r$ 个列向量 $\mathbf{b}_i$，把 $A$ 看成 $r$ 个行向量 $\mathbf{a}_i^\top$，乘积恰好是 $r$ 个秩-1 外积的叠加：

$$
\Delta W = B A = \sum_{i=1}^{r} \mathbf{b}_i \mathbf{a}_i^\top
$$

![低秩分解的矩阵形状对比、秩-1 外积叠加几何直觉，以及一底座多适配器共享拓扑。](/images/notes/lora/low-rank-subspace.svg)

*图 2：用两个细长条 $B$ 和 $A$ 拼出 $r$ 个独立方向的叠加（左），同时让购物、法律、抽取多个业务共享同一底座（右）。*

因为底座早已懂语义，下游微调拨动的往往只是有限的决策边界与格式偏好，天然落在一个低维子空间里（$\operatorname{rank}(BA) \le r$）。

> **两个最容易答反的概念**：(1)LoRA **从未假设原始权重 $W_0$ 是低秩的**——$W_0$ 完全可以满秩，低秩经验假设只针对**更新量 $\Delta W$**；(2)LoRA **不是先做全参再做 SVD 压缩**，而是直接把结构约束成 $BA$，靠梯度一步步学出来。

### 亲手算一遍参数账（顺手防住 GQA 陷阱）

单个 $d_{\mathrm{in}} \to d_{\mathrm{out}}$ 线性层的 LoRA 参数量非常简单：

$$
N_{\mathrm{LoRA}} = r(d_{\mathrm{in}} + d_{\mathrm{out}})
$$

以 $4096 \times 4096$ 矩阵（1,678 万参数）为例，参数量随 $r$ 严格线性变化：

- $r = 4$ → 32,768（占 **$0.195\%$**）
- $r = 8$ → 65,536（占 **$0.391\%$**）
- $r = 16$ → 131,072（占 **$0.781\%$**，恰好 **$1/128$**）
- $r = 64$ → 524,288（占 **$3.125\%$**）

放大到 32 层、隐藏维 4096 的 7B 模型，只给 $Q$ 和 $V$ 挂 $r = 16$：

- 标准多头注意力：$32 \times 2 \times 16 \times 8192 \approx$ **839 万**（约占 7B 的 $0.12\%$）
- 现代 **GQA** 架构（如 LLaMA 3、Qwen，设 $V$ 缩为 $1024 \times 4096$）：$32 \times 16 \times (8192 + 5120) \approx$ **682 万**

估算真实适配器体积前，先核对投影矩阵是不是 GQA 形状，准没错。

---

## 为什么 A 随机、B 归零不会卡死：两步梯度接力

标准线性层 LoRA 的初始化看着有点偏心：**$A$ 随机初始化**（原论文高斯，PEFT 默认 Kaiming Uniform），**$B$ 全填 $0$**。

把 $B$ 归零很直观：第 0 步时 $BA = 0 \Rightarrow y = W_0 x$，模型稳稳从预训练起点出发，不被随机噪声带偏。

那为什么不把 $A$ 和 $B$ **一起设成 $0$**？写下两路反向传播梯度，答案一目了然：

$$
\frac{\partial \mathcal{L}}{\partial B} = \frac{\alpha}{r}\,\frac{\partial \mathcal{L}}{\partial y}(Ax)^\top, \qquad \frac{\partial \mathcal{L}}{\partial A} = \frac{\alpha}{r}\,B^\top \frac{\partial \mathcal{L}}{\partial y}\,x^\top
$$

- **若 $A = 0$ 且 $B = 0$**：两边乘数全为零，两个梯度一起锁死，永远动不了
- **若 $A$ 随机、$B = 0$**：第 1 次反传时 $Ax \neq 0$，**$B$ 先拿到非零梯度破零**；优化器推着 $B$ 迈出第一步后，第 2 次反传里 $B^\top \neq 0$，**把 $A$ 瞬间唤醒**！

![LoRA 标准初始化的两步梯度接力示意图：第 0 步零噪声起步，第 1 次反传 B 先破零，第 2 次反传 A 与 B 双双起跑。](/images/notes/lora/init-gradient-relay.svg)

*图 3：标准初始化靠第 1 步 $B$ 先脱离零点、第 2 步唤醒 $A$ 完成启动；若 $A$、$B$ 同为零则双梯度锁死在原点。*

> **那反过来「$A$ 归零、$B$ 随机」呢？** 虽然同样零起点且不会锁死，但 Hayou 等人（NeurIPS 2024）证明两者动力学不对称——在常见设定下，「$A$ 随机、$B$ 归零」通常允许更稳定的学习率，平均表现更好。

---

## 挂在 Transformer 的哪几根杠杆上

在 LLaMA、Qwen 这类解码器里，每一层有七个最常挂 LoRA 的二维线性投影：

![Transformer 解码器层（LLaMA / Qwen 结构）中七个线性投影的 LoRA 注入位置示意。](/images/notes/lora/transformer-injection.svg)

*图 4：经典最小基线常从 `q_proj` 与 `v_proj` 起步；显存允许时，实战中常扩展到全部七个线性投影。*

把这七个矩阵按车间拆开，一眼就能记住：

- **自注意力车间**：`q_proj` 提查询问题、`k_proj` 挂检索标签、`v_proj` 递内容、`o_proj` 汇总多头输出
- **SwiGLU MLP 车间**：`gate_proj` 经 SiLU 当阀门、`up_proj` 升维展开、`down_proj` 压回主干

工程选型分三档：极简试水选 `q_proj + v_proj`（分别改变「往哪儿看」与「带走什么料」）；完整注意力覆盖 `q/k/v/o`；显存充裕时直接 **`target_modules="all-linear"` 全挂七层**（QLoRA 原论文与 Raschka 实测上限最稳）。

> **两个踩坑提醒**：(1)不同层之间**绝不共享** $A$、$B$（32 层注 Q/V = 64 组独立旁路）；RMSNorm 是一维向量，没有低秩结构，想调直接解冻。(2)在我自己的 Qwen3.5-2B 购物 RL 项目里，GRPO 用 `all-linear` 导出时，若用简短名 `"proj"` 匹配会误伤多模态视觉编码器的 `Conv3d` 卷积层，必须用精确完整模块路径导出。

---

## 五个超参数旋钮：怎么调才不是玄学

最稳的起步配方：`r = 16`、`lora_alpha = 32`、`lora_dropout = 0.05`、`bias = "none"`、学习率 $1\times 10^{-4}$。每个旋钮的手感如下：

- **秩 $r$（容量天花板）**：太小（如 4）容易欠拟合；一路拉大到 64/128 以上，小数据反倒容易过拟合且显存线性涨。以 16 起步，做 8 / 16 / 32 对照最靠谱。
- **缩放 $\alpha$（旁路音量）**：前向缩放系数 $s = \alpha / r$。假设底座算出 10、旁路算出 2，当 $s = 0.5, 1, 2, 4$ 时输出分别是 11, 12, 14, 18——越大旁路话语权越重。
- **区分 $\alpha$ 与学习率**：学习率只在训练期管优化器步长，**推理退场**；$\alpha / r$ 直接写进前向公式，**推理与合并一直生效**。
- **`lora_dropout`**：只作用在旁路输入 $y = W_0 x + \frac{\alpha}{r} B A \cdot \operatorname{Dropout}(x)$，推理自动关闭；小数据过拟合时设 0.05 或 0.1。
- **`bias` 与学习率**：`bias="none"` 保证卸载适配器后分毫不差退回底座；LoRA 学习率通常比全参大一个量级（SFT 常用 $5\times 10^{-5} \sim 2\times 10^{-4}$）。

---

## 显存账本与冻结层的梯度接力

新手常问：「LoRA 参数少了 $99\%$，显存是不是也省 $99\%$？」**远远不是。**

以 7B 混合精度 AdamW（每可训练参数静态占 16 B）对比静态显存：

- **7B 全参数微调** → 14（权重）+ 14（梯度）+ 28（FP32 主权重）+ 56（Adam 动量）= **112 GB**
- **7B LoRA（1,000 万可训练参数）** → 14 GB 冻结底座 + 160 MB 适配器状态 ≈ **14.16 GB**
- **7B QLoRA（4-bit 冻结底座）** → 底座压至 4-bit，静态直落 **4 GB 级**

![7B 模型在全参数微调、LoRA 与 QLoRA 下的静态显存对比，以及冻结层中的前向与反向梯度传播路径。](/images/notes/lora/memory-and-backprop.svg)

*图 5：LoRA 砍掉了底座参数梯度与优化器状态的大头（左），但激活显存仍在，且反向传播仍须穿过冻结层（右）。*

### 为什么开了 LoRA 还会 OOM，且速度不会快 100 倍

看懂图 5，两大实战疑惑立刻迎刃而解：

**(1)激活显存才是长序列的真正大头**

静态账本里**不含中间激活值**。我的 Qwen3.5-2B 购物项目跑 8K–12K 多步轨迹，LoRA 静态才 4 GB 多，单卡 96 GB 峰值仍飙到 **89 GiB**。

遇到 OOM 别急着把 $r$ 从 16 砍到 8：优先降单卡 Batch Size 配**梯度累积**、开 **Gradient Checkpointing**、用 **FlashAttention** 或缩序列长度；底座装不下再换 QLoRA。

**(2)冻结层省了权重梯度，没省输入梯度**

只要前面第 1 层挂了 LoRA，误差就必须反向穿过冻结的第 3、第 2 层递回去。冻结层省掉了更新自身的 **$\nabla_{W_0}$**，但传递误差用的 **$\nabla_x$** 一点不能少——所以训练速度绝不会线性快 100 倍。

---

## QLoRA：用正态分布把底座压进 4 bit

**QLoRA** 在 LoRA 基础上再进一步：**4-bit 冻结底座存储 + 高精度 LoRA 训练**，把 65B 微调塞进了单张 48 GB 显卡。核心三板斧：

![NF4 正态分位点与均匀 4-bit 量化的刻度分布对比，以及双重量化与混合精度计算流程。](/images/notes/lora/qlora-nf4.svg)

*图 6：NF4 把 16 个 4-bit 刻度按正态分位点排布（左），再配合双重量化与按需反量化把显存门槛压到极致（右）。*

- **NF4（4 位正态浮点）**：4 bit 只有 16 个刻度。预训练权重近似服从零均值正态分布 $\mathcal{N}(0, \sigma^2)$，NF4 按正态分位点排刻度（中间密、两端疏），大幅降低量化误差。
- **Double Quantization（双重量化）**：每 64 个权重配一个 FP32 缩放常数会多占 0.5 bit/参数；对缩放常数再量化一次，平均再省约 0.37 bit/参数。
- **Paged Optimizers（分页优化器）**：遇上超长样本显存尖峰时，借统一内存自动把优化器状态暂存到 CPU，防止 OOM 崩盘。

> **关键辨析**：QLoRA **不是全程 4-bit 训练**——底座以 NF4 存储，矩阵乘时按需反量化为 BF16，LoRA 与优化器全程高精度。它赢在显存低，但多了反量化耗时，显存够用时依然优先标准 LoRA。

---

## 代码落地：从二十行手写到 PEFT 部署

### 手写一个最小 LoRA 线性层

剥掉封装，标准 LoRA 的全部核心只有二十多行 PyTorch（注意前向按结合律先算 `A(x)` 再乘 `B`，避免物化 $d_{\mathrm{out}} \times d_{\mathrm{in}}$ 稠密大矩阵）：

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
        nn.init.zeros_(self.B.weight)       # B 归零，零噪声起步
        self.scale = alpha / r

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.scale * self.B(self.A(self.dropout(x)))
```

### 用 PEFT 跑通 QLoRA、保存与合并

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
    target_modules="all-linear",
    bias="none",
)

model = get_peft_model(base_model, lora_config)
model.print_trainable_parameters()
model.save_pretrained("./lora_adapter")
```

训练完部署二选一：

- **独立挂载**：多业务共享一个底座、按需热切换适配器，省存储，带少量旁路延迟
- **线性合并**：推理关 Dropout 后，算一次 $W_{\mathrm{merged}} = W_0 + \frac{\alpha}{r}BA$（`model.merge_and_unload()`），**零额外延迟**（实测合并误差约 $10^{-7}$）

> **两条合并红线**：(1)QLoRA 不可直接把浮点增量加回 4-bit 权重，应先合回高精度底座验完再重新量化；(2)极小学习率短步 RL（如 $10^{-6}$ 走 20 步）切勿盲目合并进 BF16，谨防舍入精度把微小更新吞没。

---

## 微调谱系定位与三大改进变体

- **SFT / DPO / GRPO vs. LoRA**：前者定训练信号与目标，后者定动哪些参数，完全正交、自由组合
- **RAG vs. LoRA**：高频变动知识与来源引用交给 RAG，固定格式与工具调用习惯交给 LoRA，实战常双剑合璧
- **对比其它 PEFT**：串联 Adapter 含非线性消不掉；Prefix/Prompt Tuning 吃上下文长度；LoRA 兼顾不占序列长度与合并零延迟
- **三大主流改进**：**rsLoRA** 改用 $\alpha/\sqrt{r}$ 稳定大秩更新；**DoRA** 拆分幅值与低秩方向逼近全参；**AdaLoRA** 按层重要性动态分配不同秩

---

## 工程手记：六步排障与十句速查

### 微调完输出纹丝不动？按信号链查这六步

1. 跑 `print_trainable_parameters()`，核对模块名是否配对成功
2. 在 `loss.backward()` 后、清梯度前查梯度范数（第 1 步 $\nabla_A = 0$ 正常，$\nabla_B$ 必须非零）
3. 核对优化器是否注册了 LoRA 参数
4. 抽查 `labels` 是否全被误掩成 `-100`，或目标答案是否被截断
5. 核对推理服务是否真挂上了 `lora_adapter/`（尤其 FSDP 导出产物）
6. 抽 20–30 条干净样本做小样本过拟合冒烟——连极小集都记不住，立刻回查模板与梯度链

> **别被训练 Loss 下降骗了**：Loss 降只说明背住了目标，可能隐藏过拟合、模板错位或灾难性遗忘（冻结底座后 $W_0 + \Delta W$ 照样会忘，需混入通用数据、控制轮数并同时监控通用与业务硬指标）。

### 合上笔记前的十句速查

- LoRA 约束的是更新量 $\Delta W$，从未假设原始权重 $W_0$ 低秩
- 秩 $r$ 控制容量上限，小数据上绝非越大越好
- $A$、$B$ 同零会锁死梯度；$A$ 随机 $B$ 归零靠两步接力稳健起步
- $\alpha / r$ 进前向留推理；学习率只管训练期步长
- 现代实战显存够用时优先 `all-linear`，且各层旁路独立不共享
- 参数少 $99\%$ 不等于显存省 $99\%$——长序列激活显存仍是主角
- 冻结层省了 $\nabla_{W_0}$，但仍须反向回传 $\nabla_x$，速度不会快 100 倍
- 合并后零额外分支延迟，QLoRA 须先合回高精度底座再量化
- 冻结底座依然可能灾难性遗忘，需通用数据回放与双指标监控
- LoRA 与 SFT、DPO、GRPO、RAG 均可自由组合

下一篇进入完整项目实战：[从零到九成盲测：多步购物 Agent 后训练全链路笔记](/zh/notes/shopping-rl/)。

## 参考资料

- 本站姊妹笔记：[全参数微调到底在改什么](/zh/notes/full-fine-tuning/)、[多步购物 Agent 后训练全链路笔记](/zh/notes/shopping-rl/)
- Edward J. Hu et al., [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685) (ICLR 2022)
- Tim Dettmers et al., [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314) (NeurIPS 2023)
- Soufiane Hayou et al., [The Impact of Initialization on LoRA Finetuning Dynamics](https://arxiv.org/abs/2406.08447) (NeurIPS 2024)
- Damjan Kalajdzievski, [rsLoRA](https://arxiv.org/abs/2312.03732) · Shih-Yang Liu et al., [DoRA](https://arxiv.org/abs/2402.09353) · Qingru Zhang et al., [AdaLoRA](https://arxiv.org/abs/2303.10512)
- Hugging Face [PEFT](https://huggingface.co/docs/peft/en/package_reference/lora) · Sebastian Raschka, [Practical Tips for Finetuning LLMs Using LoRA](https://magazine.sebastianraschka.com/p/practical-tips-for-finetuning-llms)
