---
title: "Machine Learning through Dumpling Delivery: Four Problems, 24 Ideas"
description: Starting from a 40-minute delivery guarantee, walk through regression, classification, clustering, dimensionality reduction, and neural networks with clear math and five diagrams.
date: 2027-01-01
lang: en
translationKey: machine-learning
series: Machine learning
study: true
---

Suppose you and two friends run a small dumpling delivery app: Sam builds the product, Amy watches the books, and Ben rides the bike. To win customers, you make a simple promise: **delivered in 40 minutes, or it is free.**

At first, Ben writes a fixed rule for the countdown timer—10 minutes to cook and pack, plus 5 minutes per kilometer on the road:

$$
\widehat{t} = 5d + 10
$$

For a 2 km trip, it predicts 20 minutes. Then a rainstorm hits, traffic stalls, the fixed slope never budges, and the shop gives away 38 free orders in a single evening. The flaw is not that the formula is short; it is that real delivery times shift with distance, rain, rush hour, and road geometry faster than hand-crafted `if-else` rules can keep up.

Machine learning offers a simpler deal: **instead of hand-coding rules, lay 600 historical orders on the table and let an algorithm learn the pattern from examples.**

Mapped across the city, those 600 orders cluster into four zones: the central kitchen and downtown core, southwest suburbs, a northeast university town, and a narrow residential strip along the river. Each order becomes one row in a table. Columns known before dispatch—distance, hour of day, rain flag, rush-hour flag, and east/north coordinates—are **features** $\mathbf{x}_i \in \mathbb{R}^p$. The real outcome we want to predict—actual minutes or whether the order arrived late—is the **label** $y_i$. A model $f_\theta$ with parameters $\theta$ outputs $\widehat{y}_i = f_\theta(\mathbf{x}_i)$.

Training adjusts $\theta$ on past orders so predictions match labels; inference applies the learned parameters to incoming orders. One golden rule holds throughout: **information only available after dispatch must never enter the features**, or the model is merely peeking at the answer.

Using this single dumpling shop, nearly all of classical machine learning fits cleanly into four problem families plus a layer of learned representations.

![Machine learning map: supervised learning covers regression and classification, unsupervised learning covers clustering and dimensionality reduction, and neural networks provide end-to-end representation learning.](/images/notes/machine-learning/en/ml-four-problems.svg)

*Fig. 1 Four problem families and 24 core ideas unified around the dumpling delivery case study.*

Following the map above, let us start by predicting delivery minutes and work through all 24 ideas in one continuous thread.

## 1 Regression: Predicting How Many Minutes (Ideas 1–10)

### 1 Linear regression: from a flat average to the first line

Take 20 recent orders totaling 600 minutes. Ignoring every feature, the simplest guess is the sample mean $\bar{y} = 600 / 20 = 30$ minutes. Yet a 0.5 km trip took 8 minutes while an 8 km trip took 51 minutes; one flat number misses both badly.

Fitting a straight line $\widehat{y} = wx + b$ lets slope $w$ capture extra minutes per kilometer and intercept $b$ capture kitchen prep time. On those 20 orders, the best-fit line is:

$$
\widehat{y} = 5.42x + 8.92
$$

At 8 km it predicts $52.28$ minutes—close to the true 51—and cuts root mean squared error (RMSE) from roughly 16.4 minutes down to 4.3 minutes. With $p$ features, multivariate linear regression takes a weighted sum:

$$
\widehat{y} = \mathbf{w}^{\mathsf T}\mathbf{x} + b = \sum_{j=1}^{p} w_j x_j + b
$$

Each weight captures how strongly the prediction responds to its feature, though correlated inputs mean coefficients do not automatically imply causation.

### 2 Gradient descent: how the computer finds the line

To optimize, "best" needs a loss function. Average signed error $\frac{1}{n}\sum_i(\widehat{y}_i - y_i)$ lets positive and negative misses cancel out, giving even the flat mean $\bar{y}$ a score of zero. Regression therefore minimizes **mean squared error** (MSE) and reports **RMSE** in the original minutes:

$$
\begin{aligned}
L(w,b) &= \mathrm{MSE} = \frac{1}{n}\sum_{i=1}^{n}(wx_i + b - y_i)^2, \\
\mathrm{RMSE} &= \sqrt{\mathrm{MSE}}
\end{aligned}
$$

On the 20 orders, the mean's MSE is roughly 270 while the fitted line's MSE drops to about 19. Plotting loss height over every $(w,b)$ pair yields a smooth bowl. Because the gradient points uphill, stepping in the negative gradient direction lowers the loss:

$$
w \leftarrow w - \eta \frac{\partial L}{\partial w}, \qquad b \leftarrow b - \eta \frac{\partial L}{\partial b}
$$

Differentiating the 1D MSE gives the exact update slopes:

$$
\begin{aligned}
\frac{\partial L}{\partial w} &= \frac{2}{n}\sum_{i=1}^{n} x_i(wx_i + b - y_i), \\
\frac{\partial L}{\partial b} &= \frac{2}{n}\sum_{i=1}^{n}(wx_i + b - y_i)
\end{aligned}
$$

The step size is governed by the **learning rate** $\eta$, and getting it right matters. On this surface, $\eta = 0.002$ crawls and stays far from the bottom after 200 steps; $\eta = 0.02$ descends smoothly to the basin in about 181 steps (reaching loss $\approx 18.65$ and $w=5.42,\,b=8.94$ by step 500); $\eta = 0.04$ zigzags across the valley walls; and $\eta = 0.05$ overshoots and diverges within about 8 steps. On large datasets, mini-batch stochastic gradient descent estimates these slopes on small batches rather than the entire table.

### 3 Feature engineering: reading what the residuals say

Inspecting the line's residuals reveals clear leftover structure: rainy and rush-hour trips sit mostly above the line, clear off-peak trips sit below, and beyond 5 km riders hit a ring road where each extra kilometer takes less time. Turning domain clues into inputs is **feature engineering**:

- **Binary flags**: adding rain $r \in \{0,1\}$ and rush hour $q \in \{0,1\}$ gives $\widehat{y}=w_1 d + w_2 r + w_3 q + b$. Here rain adds about 6.2 minutes and rush hour adds 1.4 minutes, geometrically shifting one line into four parallel lines.
- **Polynomial terms**: adding $d^2$ produces $\widehat{y}=w_1 d + w_2 d^2 + b$. With a negative quadratic weight (around $-0.52$), the curve bends downward on long ring-road runs while remaining linear in its parameters $\mathbf{w}$.
- **Cyclic clock encoding**: feeding raw hour $h \in \{0,\dots,23\}$ puts 23:00 and 00:00 at distance 23. Placing hours on a circle fixes the wrap-around:

$$
a = \sin\!\left(\frac{2\pi h}{24}\right), \qquad u = \cos\!\left(\frac{2\pi h}{24}\right)
$$

Now 23:00 maps to $(-0.26,\,0.97)$ right next to midnight $(0,\,1)$. Combining all of them yields $\widehat{y}=w_1 d + w_2 d^2 + w_3 r + w_4 q + w_5 a + w_6 u + b$.

### 4 Overfitting and underfitting: memorizing is not generalizing

If degree 2 helps, what about a degree-15 polynomial $\widehat{y}=b+\sum_{j=1}^{15} w_j x^j$? Across degrees 1, 2, and 15, training RMSE on the 20 orders falls from 4.3 to 3.6 to 1.8 minutes—yet the degree-15 curve oscillates wildly between points, predicting 5 minutes for a 4.2 km order and nearly an hour and a half for a 3 km order.

To measure true **generalization**, hold out 20 unseen orders for testing. As polynomial degree climbs, training error drops monotonically while test error traces a classic U-shape: bottoming out near degree 3 (about 4.7 minutes) before exploding to roughly 140 minutes past degree 11. Too little flexibility misses the signal (**underfitting**); too much memorizes random noise (**overfitting**).

### 5 Regularization: taxing model complexity

The degree-15 curve swings wildly because it balances enormous weights near two million. **Regularization** adds a penalty for large weights directly to the loss (typically leaving the intercept $b$ unpenalized).

**Ridge regression (L2)** penalizes the sum of squared weights:

$$
L_{\mathrm{ridge}} = \frac{1}{n}\sum_{i=1}^{n}(\widehat{y}_i - y_i)^2 + \lambda\sum_{j=1}^{p} w_j^2
$$

Squaring hits giant coefficients hard: setting $\lambda=1$ brings the degree-15 maximum weight down from nearly two million to around 15 and smooths the curve. Pushing $\lambda=1000$ crushes weights toward zero and brings back underfitting.

**Lasso (L1)** penalizes the sum of absolute weights:

$$
L_{\mathrm{lasso}} = \frac{1}{n}\sum_{i=1}^{n}(\widehat{y}_i - y_i)^2 + \lambda\sum_{j=1}^{p} |w_j|
$$

If we inject six irrelevant columns—shoe size, moon phase, lucky number, rooftop pigeons, note emojis, last phone digit—ordinary regression assigns tiny noisy weights, Ridge shrinks them without zeroing them out, and Lasso drives all six to exact zero. Moving a weight from $0.1$ to $0$ saves only $0.01$ under L2 but a full $0.1$ under L1; the sharp corner at zero favors sparse solutions. Blending both yields **Elastic Net**: $L_{\mathrm{EN}} = \mathrm{MSE} + \lambda_1 \|\mathbf{w}\|_1 + \lambda_2 \|\mathbf{w}\|_2^2$.

### 6 Cross-validation and hyperparameter search

Weights $\mathbf{w}$ and bias $b$ are **parameters** learned during fitting; polynomial degree and $\lambda$ are **hyperparameters** chosen beforehand. Testing 15 degrees against 6 penalty values (90 combinations) directly on the test set leaks test noise into selection—picking degree 15 with $\lambda=1$ at an overly optimistic 4.0 minutes.

Instead, lock the test set away and run **$K$-fold cross-validation** inside the training data. Split the training set into $K=5$ folds, fit on four, score on the fifth, and average across all five rotations for each candidate $h$:

$$
\begin{aligned}
\mathrm{CV}(h) &= \frac{1}{K}\sum_{k=1}^{K} s_k(h), \\
h^* &= \operatorname*{arg\,min}_{h\in\mathcal{H}}\mathrm{CV}(h)
\end{aligned}
$$

Cross-validation selects degree 2 with $\lambda=0.1$ (CV RMSE 4.2 minutes), and opening the held-out test set exactly once afterward reports an honest 4.9 minutes. Preprocessing such as scaling or feature selection must likewise run inside each fold via a `Pipeline` so no validation statistics leak into training.

For exploring the space of $h$, **grid search** evaluates every point (90 settings $\times$ 5 folds = 450 fits, jumping to 4,500 if one 10-value knob is added); **random search** samples randomly under a fixed budget and covers more distinct values along the few dimensions that actually matter (Bergstra & Bengio, 2012); and **Bayesian optimization** (such as Optuna) fits a surrogate model to past trials, balancing exploitation and exploration to converge in far fewer runs.

### 7 Decision tree regression: splitting space with yes/no questions

A **decision tree** abandons global equations altogether. It asks a sequence of threshold questions ("distance > 3 km?") that partition orders into leaves, predicting each leaf's mean label.

At every node, greedy splitting evaluates candidate features and thresholds to divide samples into $S_L$ and $S_R$ with minimum total squared error:

$$
\begin{aligned}
\widehat{y}(S) &= \frac{1}{|S|}\sum_{i\in S} y_i, \\
\mathrm{SSE}_{\mathrm{split}} &= \sum_{i\in S_L}(y_i - \bar{y}_L)^2 + \sum_{i\in S_R}(y_i - \bar{y}_R)^2
\end{aligned}
$$

On the 20 orders, a single split at 3 km cuts SSE from 5,394 down to 589, with leaf means of 14.5 and 45.5 minutes. Repeating recursively turns a 1D curve into a staircase. Complexity is governed by `max_depth`: depth 1 creates 2 leaves, depth 3 creates 7, and an unconstrained tree gives every sample its own leaf with zero training error—making it highly sensitive to small perturbations in the data.

### 8 Bias and variance: three components of error

Model the true delivery time as an underlying curve plus irreducible noise, $y = f(x) + \varepsilon$ with $\mathbb{E}[\varepsilon \mid x]=0$ (traffic lights, minor detours not recorded in the table). Imagine drawing five independent 20-order training sets from this mechanism and fitting the same model class to each. At 4 km (true mean 37.5 minutes), all five straight lines consistently predict around 32 minutes; at 0.5 km, five deep trees swing wildly from 8 to 23 minutes.

Under squared loss, expected prediction error decomposes cleanly into three terms:

$$
\begin{aligned}
\mathbb{E}_{D,\varepsilon}\!\left[(Y - \widehat{f}_D(x))^2\right]
&= \underbrace{\bigl(\mathbb{E}_D[\widehat{f}_D(x)] - f(x)\bigr)^2}_{\mathrm{Bias}^2} \\
&\quad + \underbrace{\mathbb{E}_D\!\left[\bigl(\widehat{f}_D(x) - \mathbb{E}_D[\widehat{f}_D(x)]\bigr)^2\right]}_{\mathrm{Variance}} \\
&\quad + \underbrace{\operatorname{Var}(\varepsilon \mid x)}_{\mathrm{Noise}}
\end{aligned}
$$

**Bias** measures systematic distance from the true signal; **variance** measures sensitivity to which training sample happened to arrive; **noise** is the irreducible floor.

![Left: U-shaped generalization curve with L1 and L2 regularization; Right: Random Forest cutting variance in parallel versus Gradient Boosting cutting bias sequentially.](/images/notes/machine-learning/en/bias-variance-and-ensembles.svg)

*Fig. 2 The bias–variance trade-off and how the two major tree ensembles attack opposite sides of the error.*

### 9 Random forest: averaging diverse trees

**Bagging** (bootstrap aggregating) draws $B$ bootstrap resamples with replacement, fits a deep tree to each, and averages their outputs: $\widehat{y}_{\mathrm{bag}}(x) = \frac{1}{B}\sum_{k=1}^{B} T_k(x)$. Averaging 200 trees shrinks a single tree's 17-minute staircase jumps down to roughly 5.5 minutes.

With five features (distance, rain, rush hour, and clock coordinates), however, row resampling alone still lets almost every tree split on distance first, leaving the trees correlated. **Random forests** (Breiman, 2001) also sample a random subset of candidate features at each split so trees look at the data differently. If each tree has variance $\sigma_T^2$ and pairwise correlation $\rho$, the ensemble average has variance:

$$
\operatorname{Var}(\bar{T}) = \sigma_T^2\!\left(\rho + \frac{1-\rho}{B}\right)
$$

Adding more trees ($B$) shrinks the second term, while decorrelating splits ($\rho$) is what pulls down the first.

### 10 Gradient boosting: fixing residuals one small tree at a time

Where random forests average independent trees in parallel to cut variance, **gradient boosting** (Friedman, 2001) builds shallow trees sequentially to cut bias—each new tree fits what the current ensemble still gets wrong.

Track a single 3.72 km order that actually took 40 minutes: Tree 1 predicts 45.50 (residual $-5.50$); Tree 2 fits the residuals and adds $-1.57$, moving the sum to 43.93; Tree 3 adds another $-1.57$ to reach 42.36. In general, tree $k$ fits the negative gradient (pseudo-residuals) of a differentiable loss $\ell$, scaled by learning rate $\eta$:

$$
\begin{aligned}
r_{ik} &= -\left.\frac{\partial \ell(y_i, F(x_i))}{\partial F(x_i)}\right|_{F=F_{k-1}}, \\
F_k(x) &= F_{k-1}(x) + \eta h_k(x)
\end{aligned}
$$

For squared loss $\ell(y,F)=\frac{1}{2}(y-F)^2$, the negative gradient is literally the residual $y-F$—hence the name. A smaller $\eta$ (such as $0.05$) takes steadier steps and needs more trees tuned with cross-validation: around 200 trees smoothly capture the ring-road bend, while 1,000 trees begin chasing noise again. Engineered implementations such as XGBoost (Chen & Guestrin, 2016) remain dominant baselines on medium-sized tabular problems.

## 2 Classification: Late or On Time? (Ideas 11–18)

Switch the target from minutes to a binary outcome: will this order exceed 40 minutes ($y=1$) or arrive on time ($y=0$)?

### 11 Logistic regression: squashing linear scores into probabilities

Fitting linear regression directly to 0/1 labels yields nonsensical outputs like $-31\%$ or $121\%$. **Logistic regression** computes a linear score $z = \mathbf{w}^{\mathsf T}\mathbf{x} + b$ and maps it smoothly into $(0,1)$ via the Sigmoid function:

$$
p = \sigma(z) = \frac{1}{1 + e^{-z}}, \qquad \log\frac{p}{1-p} = z
$$

At threshold $0.5$, the decision boundary is the line $\mathbf{w}^{\mathsf T}\mathbf{x} + b = 0$. Parameters are trained by minimizing **binary cross-entropy** (log loss):

$$
L = -\frac{1}{n}\sum_{i=1}^{n}\bigl[y_i\log p_i + (1-y_i)\log(1-p_i)\bigr]
$$

For a truly late order ($y=1$), predicting $0.99$ costs only $0.01$, while confidently predicting $0.01$ costs $4.6$. Differentiating with respect to the logit gives the remarkably clean gradient $\partial\ell/\partial z = p - y$. On raw 2D city coordinates, though, a single straight boundary cannot wrap around the downtown on-time core surrounded by late outer zones.

### 12 Support vector machines: choosing the widest street

Focus first on the nearly linearly separable river corridor (321 downtown on-time orders, 107 riverside late orders). Among infinitely many separating lines, a **support vector machine** (SVM) picks the one farthest from the nearest points on both sides—laying down the widest possible street.

Labeling classes $y_i \in \{-1,+1\}$, the signed geometric distance from $\mathbf{x}$ to hyperplane $\mathbf{w}^{\mathsf T}\mathbf{x}+b=0$ is:

$$
d_{\pm}(\mathbf{x}) = \frac{\mathbf{w}^{\mathsf T}\mathbf{x} + b}{\|\mathbf{w}\|_2}
$$

Scaling $(\mathbf{w},b)$ so the two street curbs satisfy $\mathbf{w}^{\mathsf T}\mathbf{x}+b=\pm 1$ makes total margin width $2/\|\mathbf{w}\|_2$. Maximizing the street solves the hard-margin program:

$$
\min_{\mathbf{w},b}\;\frac{1}{2}\|\mathbf{w}\|_2^2 \qquad \text{s.t.}\quad y_i(\mathbf{w}^{\mathsf T}\mathbf{x}_i + b) \ge 1
$$

On the river data, an arbitrary tight line sits 35 m from its closest order, logistic regression sits 164 m away, and hard-margin SVM achieves 278 m (street width 0.56 km)—determined exclusively by just 3 **support vectors** resting on the curbs.

Restoring one anomalous on-time order sitting 640 m inside the late zone breaks hard separability. Replacing the rigid constraint with **hinge loss** $\ell_i = \max\bigl(0,\,1 - y_i f(\mathbf{x}_i)\bigr)$ gives the **soft-margin SVM**:

$$
\begin{aligned}
L(\mathbf{w},b) &= \frac{1}{2}\|\mathbf{w}\|_2^2 \\
&\quad + C\sum_{i=1}^{n}\max\bigl(0,\,1 - y_i(\mathbf{w}^{\mathsf T}\mathbf{x}_i + b)\bigr)
\end{aligned}
$$

Safe points outside the curbs incur exact zero loss; violations pay linearly. Tuning $C$ trades margin width against violations: $C=0.01$ keeps a wide 2.4 km street tolerating many intrusions, $C=1$ settles at 0.81 km (11 support vectors), and $C=100$ squeezes the street back to 0.56 km.

### 13 The kernel trick: high-dimensional dot products without lifting

Bringing back all 600 city orders creates a central on-time core encircled by late regions. Lifting each 2D point onto a 3D bowl via $\phi(\mathbf{x})=(x_1,\,x_2,\,x_1^2+x_2^2)$ lets a flat 3D plane slice the bowl into a circular 2D boundary.

Because SVM training and inference depend only on pairwise dot products $\phi(\mathbf{a})^{\mathsf T}\phi(\mathbf{b})$, we never have to construct high-dimensional vectors explicitly. A **kernel** $K(\mathbf{a},\mathbf{b})$ computes that inner product directly from the original coordinates. Alongside linear ($a^{\mathsf T}b$), polynomial ($(\gamma a^{\mathsf T}b+r)^d$), and Sigmoid ($\tanh(\gamma a^{\mathsf T}b+r)$) kernels, the workhorse is the **RBF (Gaussian) kernel**:

$$
K(\mathbf{a},\mathbf{b}) = \exp\!\left(-\gamma\|\mathbf{a}-\mathbf{b}\|_2^2\right), \qquad \gamma > 0
$$

Intuitively, RBF places a smooth local hill over each late support vector and a valley over each on-time support vector, summing them into a curved score surface:

$$
f(\mathbf{x}) = \sum_{i\in\mathrm{SV}} \alpha_i y_i K(\mathbf{x}_i, \mathbf{x}) + b
$$

Out of 600 orders, sparsity leaves only 109 support vectors (68 hills, 41 valleys). Meanwhile, $\gamma$ controls hill width: $\gamma=0.05$ is overly smooth, $\gamma=0.5$ hugs the downtown and river shapes neatly, and $\gamma=50$ isolates tiny overfitting islands around individual points.

![Left: SVM hard and soft margins with support vectors and slack violation; Right: RBF kernel decay curves for small, balanced, and large gamma.](/images/notes/machine-learning/en/svm-margin-and-rbf.svg)

*Fig. 3 SVM margin geometry and the local-hill intuition behind the RBF kernel.*

Why does RBF correspond to an **infinite-dimensional** feature space? Expanding the 1D case ($\gamma=1/2$) via the Taylor series of $e^{xx'}$ proves it in one line:

$$
\begin{aligned}
K(x,x') &= e^{-\frac{1}{2}(x-x')^2} \\
&= e^{-x^2/2} e^{-{x'}^2/2}\sum_{k=0}^{\infty}\frac{x^k}{\sqrt{k!}}\frac{{x'}^k}{\sqrt{k!}} \\
&= \sum_{k=0}^{\infty}\phi_k(x)\phi_k(x')
\end{aligned}
$$

One exponential evaluation computes an infinite-dimensional inner product. Its main practical ceiling is the $O(n^2)$ kernel matrix, which grows costly once datasets reach tens of thousands of rows.

### 14 K-nearest neighbors and feature scaling

**K-nearest neighbors** (KNN) stores the training set and classifies each new order by majority vote among its $k$ closest neighbors under Euclidean distance $d(\mathbf{x},\mathbf{x}_i)=\sqrt{\sum_j(x_j-x_{ij})^2}$. Small $k=1$ tracks noise (high variance), $k=15$ smooths boundaries, and huge $k=200$ washes out small local pockets (high bias).

Every distance-based method—KNN, RBF SVM, K-means, PCA—is vulnerable to **scale mismatch**. Adding order total measured in cents (hundreds to thousands) alongside coordinates in kilometers lets price completely dominate Euclidean distance, pushing average neighbor distance from 0.9 km out to nearly 3 km. **Z-score standardization** using training mean $\mu_j$ and standard deviation $s_j$ puts every column on equal footing:

$$
z_j = \frac{x_j - \mu_j}{s_j}
$$

### 15 Naive Bayes: fast scoring from conditional frequencies

Turning each order into three discrete facts—farther than 6 km, across the river, raining—allows direct application of Bayes' rule. **Naive Bayes** assumes features are conditionally independent given the class, multiplying empirical frequencies into class scores:

$$
\begin{aligned}
S_c &= P(c)\prod_{j=1}^{p} P(x_j \mid c), \\
P(c \mid \mathbf{x}) &= \frac{S_c}{\sum_{c'} S_{c'}}
\end{aligned}
$$

Across 600 orders (255 late, 345 on time), an order that is far, not across the river, and rainy scores:

$$
\begin{aligned}
S_{\mathrm{late}} &= \frac{255}{600}\cdot\frac{123}{255}\cdot\frac{67}{255}\cdot\frac{59}{255} \approx 0.0125, \\
S_{\mathrm{on}} &= \frac{345}{600}\cdot\frac{7}{345}\cdot\frac{340}{345}\cdot\frac{79}{345} \approx 0.0026
\end{aligned}
$$

Normalizing gives roughly an 83% late probability. In reality "far" and "not across the river" both point to the southwest suburbs, so conditional independence is violated (all 17 matching historical orders were actually late). Even when its probability estimates are uncalibrated, Naive Bayes often ranks classes remarkably well and runs blazingly fast on high-dimensional count data like spam filtering—paired in practice with Laplace smoothing and log-probability sums to avoid zero counts and numerical underflow.

### 16 Class imbalance: the 99.14% accuracy trap

Now consider a second classification task for the shop: catching fraudulent refund claims. Out of 20,000 training claims, only 210 are fraudulent; in the next month's 5,000 test claims, only 43 are fraudulent. A trivial classifier that always predicts "legitimate" scores $4957/5000 = 99.14\%$ accuracy while catching zero fraud.

Two standard training adjustments help: **class weighting** raises the loss penalty on rare positives (here roughly $19790/210 \approx 94\times$, matching `class_weight="balanced"`) inside weighted cross-entropy:

$$
L = -\frac{1}{n}\sum_{i=1}^{n}\omega_i\bigl[y_i\log p_i + (1\!-\!y_i)\log(1\!-\!p_i)\bigr]
$$

Alternatively, **resampling** oversamples the minority class or undersamples the majority class. Crucially, apply weighting or resampling only to the training split; validation and test sets must keep the true class distribution.

### 17 Precision, recall, and F1

Treating fraud as the positive class splits predictions into true positives ($TP$), missed frauds ($FN$), false alarms ($FP$), and true negatives ($TN$). Rather than raw accuracy, monitor **precision** (how many alarms are real fraud), **recall** (how much real fraud is caught), and their harmonic mean **$F_1$**:

$$
\begin{aligned}
\mathrm{Precision} &= \frac{TP}{TP+FP}, \\
\mathrm{Recall} &= \frac{TP}{TP+FN}, \\
F_1 &= \frac{2\,\mathrm{Precision}\cdot\mathrm{Recall}}{\mathrm{Precision}+\mathrm{Recall}}
\end{aligned}
$$

On the 5,000 test claims, plain logistic regression catches 19 frauds, misses 24, and falsely flags 11 honest customers (precision 0.63, recall 0.44, $F_1 \approx 0.52$). The $94\times$ weighted model catches all 43 frauds (recall 1.00) at the price of 259 false alarms (precision 0.14, $F_1 \approx 0.25$). Because the harmonic mean punishes lopsided trade-offs—$P=1.0, R=0.1$ yields $F_1 \approx 0.18$—the right operating threshold ultimately depends on the business cost of a missed fraud versus a frustrated customer.

### 18 ROC curves and AUC: ranking quality across every threshold

Precision and recall depend on one chosen cutoff. Sweeping the threshold across its entire range and plotting true positive rate ($\mathrm{TPR}=\mathrm{Recall}$) against false positive rate ($\mathrm{FPR}=FP/(FP+TN)$) yields the **ROC curve**, whose area is **AUC**:

$$
\begin{aligned}
\mathrm{AUC} &= \int_0^1 \mathrm{TPR}(u)\,\mathrm{d}u \\
&= P(s_+ > s_-) + \frac{1}{2}P(s_+ = s_-)
\end{aligned}
$$

This probabilistic identity (Fawcett, 2006) makes AUC concrete: $\mathrm{AUC}=0.99$ means a random fraud claim outscores a random legitimate claim 99% of the time. Dropping the "account age" column cuts AUC from 0.99 to 0.92 (lifting ranking errors from 1% to 8%). Notably, plain and class-weighted logistic regression both achieve $\mathrm{AUC} \approx 0.99$—they rank claims equally well and differ only in their default threshold. A reliable workflow is to **choose strong features and models by ranking quality first, then tune the decision threshold to business costs.**

## 3 Clustering: Finding Natural Zones without Labels (Ideas 19–22)

Strip away the late/on-time labels from the 600 orders and keep only coordinates. Where do orders naturally gather—and where should Sam open a second kitchen?

### 19 K-means: centroids, initialization, and the elbow method

Given $k$ clusters, **K-means** minimizes total squared distance from every point to its assigned centroid $\boldsymbol{\mu}_{c_i}$ (inertia):

$$
J = \sum_{i=1}^{n}\|\mathbf{x}_i - \boldsymbol{\mu}_{c_i}\|_2^2
$$

It alternates two steps until convergence: assign each point to its nearest centroid $c_i \leftarrow \arg\min_j \|\mathbf{x}_i - \boldsymbol{\mu}_j\|_2^2$, then move each centroid to the mean of its assigned points $\boldsymbol{\mu}_j \leftarrow \frac{1}{|C_j|}\sum_{i\in C_j}\mathbf{x}_i$.

Two practical caveats stand out. First, K-means is **sensitive to initialization**: at $k=4$, a good start converges to inertia $\approx 2096$ (spotting the suburbs and university town cleanly), whereas a poor start gets trapped at 4096. Running multiple restarts (`n_init`) with **K-means++**—choosing subsequent centers with probability proportional to squared distance $D(\mathbf{x}_i)^2$ from existing centers—avoids poor local minima. Second, plotting inertia across $k=1\dots 8$ (10542, 5912, 3131, 2096, 1674, 1300…) bends noticeably around $k=4$ (the **elbow method**). Still, because nearest-centroid Voronoi cells favor compact round blobs, K-means tends to chop the long riverside strip in two.

### 20 Hierarchical clustering: nesting clusters into a tree

**Agglomerative hierarchical clustering** starts with 600 singleton clusters and repeatedly merges the closest pair until one **dendrogram** spans the entire dataset. Using **Ward linkage**, each merge picks the pair that adds the least within-cluster squared error:

$$
\Delta(A,B) = \frac{|A|\,|B|}{|A|+|B|}\|\boldsymbol{\mu}_A - \boldsymbol{\mu}_B\|_2^2
$$

Other linkage rules use minimum, maximum, or average inter-cluster distance. Once built, slicing the dendrogram horizontally at different heights yields any desired cluster count without re-running the algorithm—and at 4 clusters keeps the riverside strip intact.

### 21 DBSCAN: following density and isolating noise

**DBSCAN** (Ester et al., 1996) requires no preset $k$. Instead, specify a neighborhood radius $\varepsilon$ and minimum point count $m$. A point $\mathbf{x}_i$ whose radius neighborhood $N_\varepsilon(\mathbf{x}_i)=\{\mathbf{x}_j : d(\mathbf{x}_i,\mathbf{x}_j)\le\varepsilon\}$ contains at least $m$ points (including itself) is a **core point**. Clusters expand along chains of density-connected core points, while isolated orders outside any dense pocket are explicitly labeled as noise.

With $\varepsilon=0.6$ km and $m=4$, DBSCAN traces the elongated river corridor smoothly into 4 clusters plus 51 noise points. Its sensitivity lies in $\varepsilon$: shrinking to 0.3 km shatters the map into 15 fragments and 141 noise points, while expanding to 1.0 km merges distinct neighborhoods into 3 blobs. When cluster densities vary widely, a single $\varepsilon$ struggles to fit all regions at once.

### 22 Gaussian mixture models (GMM): ellipses and soft assignments

Rather than assigning hard centers, a **Gaussian mixture model** describes each cluster with a multivariate Gaussian ellipse parameterized by mean $\boldsymbol{\mu}_k$ and covariance $\boldsymbol{\Sigma}_k$ (for geometric intuition on covariance ellipses, see [Understanding the Normal Distribution](/en/notes/normal-distribution/)):

$$
p(\mathbf{x}) = \sum_{k=1}^{K} \pi_k\,\mathcal{N}(\mathbf{x}\mid \boldsymbol{\mu}_k, \boldsymbol{\Sigma}_k), \qquad \sum_{k=1}^{K}\pi_k = 1
$$

Fitting alternates **Expectation–Maximization (EM)**:

- **E-step**: compute soft responsibilities $r_{ik} = \dfrac{\pi_k\mathcal{N}(\mathbf{x}_i\mid\boldsymbol{\mu}_k,\boldsymbol{\Sigma}_k)}{\sum_j \pi_j\mathcal{N}(\mathbf{x}_i\mid\boldsymbol{\mu}_j,\boldsymbol{\Sigma}_j)}$.
- **M-step**: update weights $\pi_k = N_k/n$, means $\boldsymbol{\mu}_k = \frac{1}{N_k}\sum_i r_{ik}\mathbf{x}_i$, and covariances $\boldsymbol{\Sigma}_k = \frac{1}{N_k}\sum_i r_{ik}(\mathbf{x}_i-\boldsymbol{\mu}_k)(\mathbf{x}_i-\boldsymbol{\mu}_k)^{\mathsf T}$, with $N_k=\sum_i r_{ik}$.

Within about 11 iterations, one component naturally stretches into a $17:1$ ellipse hugging the river. Best of all, GMM outputs **soft probabilities**—a border order reads as 69% riverside, 22% downtown, and 9% across the remaining components.

![Left: ROC curves comparing full features versus dropping account age on imbalanced fraud detection; Right: four clustering geometries on the city and riverside strip.](/images/notes/machine-learning/en/imbalance-and-clustering.svg)

*Fig. 4 Left: ROC comparison under severe class imbalance; Right: how four clusterers handle elongated strips, hierarchy, noise, and overlap.*

## 4 Dimensionality Reduction: Compressing 20 Columns into One Map (Idea 23)

### 23 Principal Component Analysis (PCA)

Now inspect 400 customers across 20 behavioral columns—weekly order rate, average spend, late-night ratio, spicy ratio, vegetarian ratio, coupon usage, and more. Plotting every pair would take $\binom{20}{2}=190$ charts.

Start with two correlated columns such as late-night ratio and spicy ratio. Dropping either column throws away variation; projecting the cloud onto the tilted axis of greatest spread preserves far more signal. Following Karl Pearson (1901), **PCA** finds orthogonal unit directions on column-centered data $X \in \mathbb{R}^{n\times p}$ that sequentially maximize projected variance:

$$
\begin{aligned}
\mathbf{w}_1 &= \operatorname*{arg\,max}_{\|\mathbf{w}\|_2=1}\operatorname{Var}(X\mathbf{w})
= \operatorname*{arg\,max}_{\|\mathbf{w}\|_2=1}\mathbf{w}^{\mathsf T} S \mathbf{w}, \\
S &= \frac{1}{n-1}X^{\mathsf T}X
\end{aligned}
$$

The solutions are the eigenvectors $S\mathbf{w}_j = \lambda_j \mathbf{w}_j$ ordered by eigenvalue, typically computed via singular value decomposition $X = U\Sigma V^{\mathsf T}$ (with $\lambda_j = \sigma_j^2/(n-1)$). Projecting onto the top $m$ directions gives $Z = X W_m$, where each axis explains a share $\mathrm{EVR}_j = \lambda_j / \sum_{k=1}^p \lambda_k$ of total variance.

Projecting the 20-column customer table onto PC1 (38%) and PC2 (28%) retains 66% of total spread in a single 2D scatter plot, immediately revealing four distinct segments: coupon-loving night owls, weekday office lunches, weekend families, and large group feasts. Always standardize columns when units differ wildly—and keep in mind that **data variance** along a projection axis is a completely different object from the **model variance** discussed in Section 8.

## 5 Neural Networks: Letting the Model Build Its Own Features (Idea 24)

### 24 Multilayer perceptrons (MLP): stacking logistic units into a feature factory

Linear models rely on hand-crafted features; kernel SVMs rely on chosen kernels. A **neural network**—starting with the fully connected **multilayer perceptron** (MLP)—stacks logistic units into layers so the model learns its own representations end-to-end.

Feeding east/north coordinates $\mathbf{x}$ through two 16-unit hidden layers yields a late-delivery probability:

$$
\begin{aligned}
\mathbf{h}_1 &= \sigma(W_1\mathbf{x} + \mathbf{b}_1), \\
\mathbf{h}_2 &= \sigma(W_2\mathbf{h}_1 + \mathbf{b}_2), \\
p &= \sigma(\mathbf{w}^{\mathsf T}\mathbf{h}_2 + b)
\end{aligned}
$$

The nonlinear activation $\sigma$ (historically Sigmoid; ReLU or GELU in modern networks) is indispensable: stacking purely linear layers collapses back into one matrix multiplication. Training still minimizes binary cross-entropy, using **backpropagation** (the chain rule) to compute gradients across every layer and updating $\theta \leftarrow \theta - \eta \nabla_\theta L$. Swap the final Sigmoid for a linear output with MSE loss, and the exact same architecture solves regression.

The punchline appears when you shrink the second hidden layer to just 2 units and plot its activations: the hidden layers have warped and folded the city map until the encircled downtown orders sit tucked neatly in one corner, cleanly separable by a straight line. That automatic coordinate warp is **representation learning**.

![Left: PCA projecting a tilted point cloud onto orthogonal principal axes with explained variance shares; Right: a two-layer MLP transforming nonlinear coordinates into linearly separable hidden representations.](/images/notes/machine-learning/en/pca-and-mlp.svg)

*Fig. 5 Unsupervised linear projection (PCA) contrasted with supervised layered representation learning (MLP).*

On unstructured modalities—images, audio, and natural language—layered representation learning is unmatched. On moderate-sized structured tables, tree ensembles (random forests and gradient boosting) frequently remain faster and stronger baselines (Grinsztajn et al., 2022). Validation data settles the question every time.

## 6 Choosing a Model—and Four Habits That Outlast Every Algorithm

Rather than memorizing a rigid flowchart, match the tool to the target and data geometry:

- **Regression & tabular defaults**: start with regularized linear models (Ridge/Lasso) when trends are smooth or interpretability matters; move to random forests or gradient boosting (XGBoost / LightGBM) for nonlinear tabular interactions, pairing with shallow trees when stakeholders want explicit rules.
- **Classification & boundaries**: use logistic regression for calibrated probabilities and linear boundaries; try scaled RBF SVM or KNN on smaller curved problems; run Naive Bayes as a fast baseline on high-dimensional discrete counts; and under severe class imbalance, combine class weighting or training-only resampling with Precision/Recall/F1 and ROC–AUC.
- **Unsupervised discovery**: pick K-means (with K-means++ and elbow checks) for compact blobs, hierarchical clustering for nested trees, DBSCAN for irregular dense shapes with noise, GMM for tilted overlapping ellipses with soft probabilities, and scaled PCA for multi-column visualization.
- **Complex representations**: reach for neural networks when features cannot be hand-engineered—especially across images, speech, text, or massive datasets.

Above any single algorithm stand **four engineering habits** that carry across every project:

1. **Keep a clean held-out test set**: lock it away before tuning anything, using a split that mirrors real deployment (such as chronological splits for future orders).
2. **Validate strictly inside training data**: run model comparisons, hyperparameter search, scaling, and feature selection inside cross-validation folds to prevent leakage.
3. **Use regularization to guard generalization**: L1/L2 penalties, tree depth limits, SVM $C$ and $\gamma$, and boosting learning rates with early stopping all curb noise memorization.
4. **Align metrics and thresholds with real costs**: 99% accuracy hides failure on rare events; compare models on ranking quality (AUC) first, then pick thresholds by the actual cost of false alarms versus misses.

A month later, rain returns to the city. The delivery timer automatically adds six rainy-day minutes, dispatch prioritizes high-risk riverside and distant runs, and free-order payouts drop sharply. At its best, machine learning is not a contest of exotic names—it is a disciplined way to let past experience calibrate future judgment.

---

*Sources & further reading: Structured around the instructional case study from "Machine learning · four problems, 24 ideas", referencing foundational works including Pearson (1901) on principal axes, Ester et al. (1996) on DBSCAN, Breiman (2001) on Random Forests, Friedman (2001) on Gradient Boosting, Fawcett (2006) on ROC analysis, Bergstra & Bengio (2012) on random hyperparameter search, Chen & Guestrin (2016) on XGBoost, and Grinsztajn et al. (2022) on tree models versus deep learning for tabular data.*
