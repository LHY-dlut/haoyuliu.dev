---
title: 从一维到多维，理解高斯分布
description: 从钟形曲线出发，看看协方差如何改变等高线的形状。
date: 2026-03-18
lang: zh
translationKey: gaussian
series: 概率与统计
---

## 从钟形曲线开始

把每天等车的时间记下来，先看平均值，再看每次偏离平均值有多远。对正态变量 $X$，均值 $\mu$ 决定曲线中心，标准差 $\sigma$ 决定曲线的宽度。

$$
p(x)=\frac{1}{\sigma\sqrt{2\pi}}\exp\left(-\frac{(x-\mu)^2}{2\sigma^2}\right)
$$

### 用 Python 计算密度

```python
from math import exp, pi, sqrt

def density(x, mu=0, sigma=1):
    z = (x - mu) / sigma
    return exp(-z**2 / 2) / (sigma * sqrt(2 * pi))
```

## 加入第二个变量

同时记录身高和臂展。对二维正态分布，固定密度后得到的是椭圆。协方差矩阵 $\Sigma$ 的特征向量决定椭圆的轴向。

$$
\mathbf{x}\in\mathbb{R}^{d},\qquad p(\mathbf{x}\mid\boldsymbol\mu,\Sigma)=\frac{1}{(2\pi)^{d/2}|\Sigma|^{1/2}}\exp\left[-\frac{1}{2}(\mathbf{x}-\boldsymbol\mu)^\top\Sigma^{-1}(\mathbf{x}-\boldsymbol\mu)\right]
$$

### 读懂等高线

沿特征值较大的方向，数据分布更分散。若两个特征值相同，等高线就变成圆。
