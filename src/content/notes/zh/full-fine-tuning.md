---
title: 全参数微调到底在改什么：从神经网络突触到多步购物 Agent
description: 用 X 长文式短段落、神经网络图与显存公式账本，讲透全参数微调的运转机制、Action-only 掩码、单卡 96 GB 显存瓶颈，以及何时该转向 LoRA。
date: 2026-12-27
lang: zh
translationKey: full-fine-tuning
series: 大模型
---

## 会聊天的模型，为什么连买个模具都会翻车

把刚预训练好的 Qwen3.5-2B 放进我的购物沙盒 ShopSimulator，给它一条普通指令：「预算 15.5 元，买一款合规烘焙模具」。

纯聊天时它能侃侃而谈；真要它调用 `search_products` 搜货、进详情页核对价格、发现原方案 19 元超预算便换购 12 元备选款，它在 Final-200 基准上的严格成功率却是冰冷的 **$0.0\%$**（平均 Reward 为 $-0.1105$）。

问题不是它看不懂中文。预训练早就把体内约 20 亿个权重 $W_0$ 打磨得通晓语言，但它的条件反射是「续写漂亮话」，而不是「严守工具协议、先查价再下单」。

把通用语感掰成可靠技能的过程，就是**微调**（Fine-Tuning）：

$$
W = W_0 + \Delta W
$$

- $W_0$：预训练攒下的原始权重（底座的知识与语感）
- $\Delta W$：微调沿着梯度学出的权重改动量
- **全参数微调**（Full Fine-Tuning）：把整张网络从第一层到最后一层的**每一根突触**全部解锁，让所有参数一起移动

![全参数微调让神经网络所有突触连线同步更新，而 LoRA 冻结主干、仅通过狭窄的红色低秩旁路调整输出。](/images/notes/full-fine-tuning/neural-synapse-update.svg)

*图 1：全参数微调会点亮并改写每一条权重连线（左）；LoRA 则让原始连接保持静默，只靠旁路低秩通道拨正输出方向（右）。*

> **一句话对比**：全参数微调是「全员大改」，每条突触都算梯度、存动量；LoRA 是「主干道不动，旁装轻舵机」。

---

## 放慢镜头：全参数微调的一步究竟怎么跑

多步购物不是简单一问一答，而是「用户指令 → 模型搜货 → 沙盒吐出整页 JSON → 模型选规格下单」交替串联的长轨迹。

![全参数微调的单步闭环与多步购物 Agent 的 Action-only SFT 掩码示意。](/images/notes/full-fine-tuning/full-ft-loop.svg)

*图 2：只对「模型动作」位置计算交叉熵 Loss；全参数微调再把误差沿链式法则传遍全网，同步改写全部权重。*

把一条轨迹送进显卡，每个训练步依次发生四件事：

**1. 前向传播（摸底并留档）**

序列流过全部 Transformer 层，在每个位置预测下一个 token。为了让一会儿的求导有据可查，框架必须把每一层的**中间激活值**（Activations）完整留在显存里。

**2. 计算 Loss 与 Action-only 掩码（只改动作，不背网页）**

环境返回的商品 JSON 往往占掉整条序列的 $85\%$ 以上。我们把用户输入和环境 JSON 位置的 `labels` 全标成 `-100`（交叉熵忽略值）——模型**看得见整张网页，但只为自己发出的工具调用挨板子**。

**3. 反向传播（逐层追责）**

从标量 Loss 出发，链式法则从输出端一路倒推回输入端，给模型里的**每一个权重**算出梯度：

$$
\nabla_W = \frac{\partial \mathcal{L}}{\partial W}
$$

**4. AdamW 更新（给每个参数配两位管家）**

现代大模型几乎都用 AdamW 优化器。它为**每一个可训练参数**配齐三份辅助状态：一阶动量（稳住方向）、二阶动量（缩放步幅），外加一份 FP32 主权重副本（防止 BF16 把微小学习率更新直接四舍五入抹平）。

### 二十行 PyTorch 看穿全参循环

剥掉分布式框架外衣，全参数微调的核心循环极其朴素——所有参数默认 `requires_grad = True`，全部交给 AdamW：

```python
import torch

# 全参数微调：不冻结任何层，整张网络的权重全部交给 AdamW
for param in model.parameters():
    param.requires_grad_(True)

optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)

for batch in dataloader:
    optimizer.zero_grad()
    # batch["labels"] 中用户指令与环境 JSON 位置均已掩码为 -100
    outputs = model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        labels=batch["labels"],
    )
    loss = outputs.loss        # 1 & 2. 前向预测 + Action-only 交叉熵
    loss.backward()            # 3. 反向传播，算出全部参数的梯度
    optimizer.step()           # 4. AdamW 一次性改写全部权重
```

用这套循环在经过 Reward v3 验收的教师轨迹上跑上几个 epoch，Qwen3.5-2B 在历史 Final-200 上的严格成功率就能从 **$0.0\%$** 一举拉到 **$60.5\%$**。

---

## 两笔让人肉疼的显存账：为什么 2B 也能逼紧 96 GB 显卡

很多人第一次算显存都会疑惑：「2B 的 BF16 权重明明只有 4 GB，为什么上 96 GB 显卡还动不动吃满？」

### 第一笔账：静态参数与优化器（每参数 16 字节）

标准混合精度 AdamW 下，**每解锁 1 个可训练参数，显存静态就要划出 16 字节**：

$$
16\ \text{Bytes/参数} = \underbrace{2\ \mathrm{B}}_{\text{BF16 权重}} + \underbrace{2\ \mathrm{B}}_{\text{BF16 梯度}} + \underbrace{4\ \mathrm{B}}_{\text{FP32 主权重}} + \underbrace{8\ \mathrm{B}}_{\text{AdamW 一/二阶动量}}
$$

直接乘上参数规模，静态账本立刻触目惊心：

- **Qwen3.5-2B 全参** → $2\times 10^9 \times 16\ \mathrm{B} \approx$ **32 GB**
- **7B 模型全参** → $7\times 10^9 \times 16\ \mathrm{B} \approx$ **112 GB**（单张 80/96 GB 显卡装不下静态状态）
- **Qwen3.5-9B 全参**（项目计划扩容目标）→ $9\times 10^9 \times 16\ \mathrm{B} \approx$ **144 GB**，必须多卡 ZeRO / FSDP 切分

![多步购物 Agent 的 SFT 与 GRPO 两阶段演进链路，以及 2B 和 9B 在全参微调与 LoRA 下的静态显存对比。](/images/notes/full-fine-tuning/full-ft-vs-lora-shopping.svg)

*图 3：从 SFT 模仿到 GRPO 在线试错的闭环（左），以及静态状态叠加长程激活显存后的真实资源账本（右）。*

### 第二笔账：长序列激活值与多版本副本

多步购物动辄连续交互 6–10 轮，轨迹轻松冲上 8K–9.2K token，在线 GRPO 窗口更是开到 12,288。

- **单卡 96 GB 实测**：哪怕用 LoRA SFT 把 Qwen3.5-2B 静态状态压到仅约 4.2 GB，跑 448 条长轨迹时**峰值显存仍飙到 89 GiB**。若换成全参再叠 28 GB 静态状态，单卡瞬间爆仓。
- **多版本存储账**：全参每训一版就是一套完整的数 GB 权重；LoRA 则让普通购物、预算换购、客服共享同一底座，各存几十 MB 轻量适配器。

---

## 拆清四个常混名词：SFT、GRPO、全参、LoRA

这四个词其实落在**两个正交维度**里，可以自由组合：

**维度一 · 教模型学什么（训练范式）**

- **SFT（监督微调）**：看着教师满分答卷临摹，靠交叉熵学会搜货、核价与收尾
- **GRPO（在线强化学习）**：下场实战按终局奖惩算分（合规买对 $+1.0$、双核价弃购 $+0.8$、超预算强买 $-1.0$），专治 SFT 的购买惯性

**维度二 · 训练时拧哪些螺丝（更新方式）**

- **全参数更新**：全网突触同步改写，上限最高、开销最大
- **LoRA 更新**：冻结主干、只拧低秩旁路，省显存又省存储

> **真实流水线怎么串？** 我们先用 LoRA SFT 训顺 Qwen3.5-2B，把增量**合并**（Merge）回原权重得到完整 SFT merged 底座；再在其上挂一套新 LoRA 送进 veRL 跑在线 GRPO。

---

## 什么时候咬牙上全参，什么时候果断换 LoRA

全参数微调不是老古董，而是**表达上限最高、也最吃条件**的重武器：

- **适合全参**：数据量达数十万到数百万条，且任务远离预训练分布（学新语种、大规模继续预训练、新模态对齐），没有低秩瓶颈。
- **优先 LoRA**：精标数据只有几百到几千条（如我们的预算恢复对照集），或单卡显存紧张。全参在小数据上自由度过大，极易过拟合训练集并引发**灾难性遗忘**，学习率往往不得不压在 $1\times 10^{-5} \sim 5\times 10^{-5}$ 之间走钢丝。

> **一条通用数据铁律**：无论全参还是 LoRA，**超长样本宁可过滤，绝不硬截断**。我们有 8 组跨品换购轨迹长达 8,391–9,225 token——硬截掉尾部，切掉的恰好是最关键的 `buy_now` 或弃购动作。

既然动全部权重这么贵，有没有办法只拧不到 $1\%$ 的参数就把模型掰到下游任务上？接着读下一篇 [从低秩更新出发，理解 LoRA 与 QLoRA](/zh/notes/lora/)，或者直接进入完整项目实战：[从零到九成盲测：多步购物 Agent 后训练全链路笔记](/zh/notes/shopping-rl/)。

## 参考资料

- Hugging Face 文档：[Model Memory Anatomy](https://huggingface.co/docs/transformers/en/model_memory_anatomy)、[TRL SFTTrainer](https://huggingface.co/docs/trl/en/sft_trainer)
- Edward J. Hu et al., [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685) (ICLR 2022)
- ShopSimulator 环境论文：[ShopSimulator: Evaluating Long-Horizon Shopping Agents](https://arxiv.org/pdf/2601.18225)
- 本站姊妹笔记：[LoRA 与 QLoRA 实战笔记](/zh/notes/lora/)、[多步购物 Agent 后训练全链路笔记](/zh/notes/shopping-rl/)
