---
title: Understanding the Gaussian distribution in higher dimensions
description: How covariance shapes the contours of a bell curve.
date: 2026-03-18
lang: en
translationKey: gaussian
series: Probability and statistics
---

## The bell curve

For a normal variable $X$, the mean $\mu$ locates the center of the curve. The standard deviation $\sigma$ controls its width.

$$
p(x)=\frac{1}{\sqrt{2\pi}\sigma}\exp\left(-\frac{(x-\mu)^2}{2\sigma^2}\right)
$$

### Computing a density in Python

```python
from math import exp, pi, sqrt

def density(x, mu=0, sigma=1):
    z = (x - mu) / sigma
    return exp(-z**2 / 2) / (sigma * sqrt(2 * pi))
```

## Adding a second variable

Record both height and arm span. For a bivariate normal distribution the equal-density contours are ellipses. The eigenvectors of $\Sigma$ determine their axes.

$$
\mathbf{x}\in\mathbb{R}^{d},\qquad p(\mathbf{x}\mid\boldsymbol\mu,\Sigma)=\frac{1}{(2\pi)^{d/2}|\Sigma|^{1/2}}\exp\left[-\frac{1}{2}(\mathbf{x}-\boldsymbol\mu)^\top\Sigma^{-1}(\mathbf{x}-\boldsymbol\mu)\right]
$$

### Reading contours

A larger eigenvalue means more spread along that axis. When both eigenvalues are equal, the contours are circles.
