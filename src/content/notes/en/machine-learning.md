---
title: "One Rainy Night and 600 Orders: Machine Learning through Dumpling Delivery"
description: Starting from a 40-minute delivery guarantee, walk through regression, classification, clustering, dimensionality reduction, and neural networks with six diagrams and clear math.
date: 2027-01-01
lang: en
translationKey: machine-learning
series: Machine learning
study: true
---

Suppose you and two friends run a small dumpling delivery shop: Sam builds the product, Amy watches the books, and Ben rides the bike. To win customers, you make a simple promise: delivered in 40 minutes, or it is free.

![Ben pedaling his bicycle across a river bridge in slanted evening rain, a dumpling box tied with a red string on the rear rack.](/images/notes/machine-learning/rainy-night-delivery.webp)

*A rainy Friday evening, Ben crossing the bridge.*

At first, Ben writes down a rule from experience: 10 minutes to boil and pack, plus 5 minutes per kilometer on the road.

$$
\widehat{t} = 5d + 10
$$

Two kilometers, 20 minutes. The rule held up through plenty of dry evenings.

Then a Friday rainstorm hit. Water pooled at intersections, traffic crept forward inch by inch, Ben rode at half his usual speed, and the 5 in the formula never moved. That night, the shop gave away 38 free orders.

Amy stared at the ledger for a long time. The trouble was not that the formula was short. Rain, rush hour, bridges, one-way detours—each one quietly bends that slope. Ben could add `if rain`, and then `if rush_hour`, but a city changes faster than `if-else` branches can follow.

Sam suggested a different approach: **instead of hand-writing rules, lay 600 past orders on the table and let an algorithm learn the pattern from examples.** That is what machine learning does.

On a map, those 600 orders fall into four neighborhoods: the central kitchen and downtown core, southwest suburbs, a northeast university town, and a narrow residential strip running along the river. Each order becomes a row in a table. Columns known before dispatch—distance, hour of day, rain, rush hour, east and north coordinates—are **features** $\mathbf{x}_i \in \mathbb{R}^p$. The real outcome—actual delivery minutes, or whether the order arrived late—is the **label** $y_i$. A model $f_\theta$ with parameters $\theta$ outputs $\widehat{y}_i = f_\theta(\mathbf{x}_i)$.

Adjusting $\theta$ on past orders so predictions approach labels is training; applying the learned parameters to incoming orders is inference. One rule holds from start to finish: **information only known after dispatch must never enter the features**, or the model is merely peeking at the answer.

From this single shop's data emerge most of classical machine learning's core methods—four problem families, plus a layer of learned representations.

![An overhead ink map of the city: a diagonal river and bridge, Ben's dashed delivery route for regression, a 40-minute terracotta ring around the kitchen for classification, four neighborhood outlines for clustering, and a tilted customer card casting a shadow in the corner for dimensionality reduction.](/images/notes/machine-learning/en/ml-four-problems.svg)

*Fig. 1 Four tasks on one city map: a route, an isochrone ring, four neighborhoods, and a shadow.*

We begin with the simplest question: how many minutes will this order take?

## 1 Regression: Predicting How Many Minutes (Ideas 1–10)

### 1 Linear regression: from a flat average to the first line

Amy pulls 20 orders from the past week, totaling 600 minutes. Ignoring every feature, the laziest guess is the mean: $\bar{y} = 600 / 20 = 30$ minutes. Yet a 0.5 km run took 8 minutes while an 8 km run took 51. One flat number cannot serve both ends.

Fitting a straight line $\widehat{y} = wx + b$ lets slope $w$ capture extra minutes per kilometer and intercept $b$ capture kitchen prep time. On those 20 orders, the best-fit line is:

$$
\widehat{y} = 5.42x + 8.92
$$

At 8 km it predicts $52.28$ minutes, close to the actual 51. Root mean squared error (RMSE) drops from 16.4 minutes for the flat mean to 4.3 minutes. With $p$ features, multivariate linear regression takes a weighted sum:

$$
\widehat{y} = \mathbf{w}^{\mathsf T}\mathbf{x} + b = \sum_{j=1}^{p} w_j x_j + b
$$

The size and sign of each weight show how sensitive predictions are to that column, though correlated features mean coefficients cannot be read as causal effects.

### 2 Gradient descent: how the machine finds the line

"Best" has to become a number we can minimize. Average signed error $\frac{1}{n}\sum_i(\widehat{y}_i - y_i)$ lets positive and negative misses cancel, handing even the flat mean $\bar{y}$ a score of zero. Regression therefore minimizes **mean squared error** (MSE) and reports **RMSE** in minutes:

$$
\begin{aligned}
L(w,b) &= \mathrm{MSE} = \frac{1}{n}\sum_{i=1}^{n}(wx_i + b - y_i)^2, \\
\mathrm{RMSE} &= \sqrt{\mathrm{MSE}}
\end{aligned}
$$

On the 20 orders, the mean's MSE sits near 270; the fitted line brings it down to about 19. Plot loss height over every $(w,b)$ pair and you get a smooth bowl. Because the gradient points steepest uphill, stepping in the opposite direction moves downhill:

$$
w \leftarrow w - \eta \frac{\partial L}{\partial w}, \qquad b \leftarrow b - \eta \frac{\partial L}{\partial b}
$$

Differentiating the 1D MSE gives the exact slope for each step:

$$
\begin{aligned}
\frac{\partial L}{\partial w} &= \frac{2}{n}\sum_{i=1}^{n} x_i(wx_i + b - y_i), \\
\frac{\partial L}{\partial b} &= \frac{2}{n}\sum_{i=1}^{n}(wx_i + b - y_i)
\end{aligned}
$$

How far to step is controlled by the **learning rate** $\eta$. Picture walking down a hill in the dark.

Too small ($\eta = 0.002$), and 200 steps leave you halfway up the slope. Just right ($\eta = 0.02$), and roughly 181 steps bring you near the floor; by step 500 loss settles around 18.65 with $w=5.42,\,b=8.94$. A bit larger ($\eta = 0.04$), and you bounce from wall to wall on the way down. At $\eta = 0.05$, a single step clears the basin and lands higher on the opposite wall—within 8 steps the loss flies off the chart.

Same bowl, same algorithm, one changed number. On large tables, mini-batch stochastic gradient descent estimates these slopes on small batches rather than scanning every row each step.

### 3 Feature engineering: reading what the residuals say

Ben glanced at the residual plot and said: "Every rainy order is sitting above the line."

Three patterns jump right out of the residuals: rainy and rush-hour runs sit mostly above the line, clear off-peak runs sit below, and past 5 km riders reach a ring road where each extra kilometer costs less time. Turning those clues into columns is **feature engineering**:

- **Binary flags**: adding rain $r \in \{0,1\}$ and rush hour $q \in \{0,1\}$ yields $\widehat{y}=w_1 d + w_2 r + w_3 q + b$. On these orders, rain adds roughly 6.2 minutes and rush hour adds 1.4 minutes, shifting one line into four parallel lines.
- **Polynomial terms**: adding $d^2$ gives $\widehat{y}=w_1 d + w_2 d^2 + b$. With a negative quadratic weight (around $-0.52$), long ring-road trips bend downward. The curve is nonlinear in distance $d$ while staying linear in parameters $\mathbf{w}$.
- **Cyclic clock encoding**: feeding raw hour $h \in \{0,\dots,23\}$ puts 23:00 and 00:00 at distance 23. Placing hours on a clock face keeps midnight continuous:

$$
a = \sin\!\left(\frac{2\pi h}{24}\right), \qquad u = \cos\!\left(\frac{2\pi h}{24}\right)
$$

Now 23:00 sits at $(-0.26,\,0.97)$, right beside midnight $(0,\,1)$. Putting every feature together gives $\widehat{y}=w_1 d + w_2 d^2 + w_3 r + w_4 q + w_5 a + w_6 u + b$.

### 4 Overfitting and underfitting: memorizing is not generalizing

If degree 2 helps, what about a degree-15 polynomial $\widehat{y}=b+\sum_{j=1}^{15} w_j x^j$? Across degrees 1, 2, and 15 on the 20 training orders, training RMSE falls from 4.3 to 3.6 to 1.8 minutes. Yet the degree-15 curve thrashes wildly between points, predicting 5 minutes for a 4.2 km order and nearly an hour and a half for a 3 km order.

To test real **generalization**, hold out 20 orders the model never sees during training. As degree rises, training error keeps sinking while test error traces a U: lowest near degree 3 (about 4.7 minutes), then surging past 140 minutes beyond degree 11. Too rigid to catch the bend is **underfitting**; flexible enough to memorize noise is **overfitting**.

### 5 Regularization: charging for complexity

The degree-15 polynomial thrashes because it juggles coefficients whose magnitudes reach two million, canceling one another out. **Regularization** adds a simple bill for large weights directly to the loss (usually leaving intercept $b$ untaxed).

**Ridge regression (L2)** penalizes squared weights:

$$
L_{\mathrm{ridge}} = \frac{1}{n}\sum_{i=1}^{n}(\widehat{y}_i - y_i)^2 + \lambda\sum_{j=1}^{p} w_j^2
$$

Squaring hits giant coefficients hardest. Setting $\lambda=1$ brings the degree-15 largest weight magnitude down from near two million to roughly 15 and calms the curve. Pushing $\lambda=1000$ flattens the weights toward zero and brings underfitting back.

**Lasso (L1)** penalizes absolute weights:

$$
L_{\mathrm{lasso}} = \frac{1}{n}\sum_{i=1}^{n}(\widehat{y}_i - y_i)^2 + \lambda\sum_{j=1}^{p} |w_j|
$$

Imagine slipping six nonsense columns into the table: shoe size, moon phase, lucky number, rooftop pigeons, note emojis, last phone digit. Ordinary regression gives them small weights by chance; Ridge shrinks them without zeroing them; Lasso drives all six to exact zero. Pulling a weight from $0.1$ to $0$ saves only $0.01$ under L2, but a full $0.1$ under L1—the sharp corner at zero favors sparsity. Combining both gives **Elastic Net**: $L_{\mathrm{EN}} = \mathrm{MSE} + \lambda_1 \|\mathbf{w}\|_1 + \lambda_2 \|\mathbf{w}\|_2^2$.

### 6 Cross-validation and hyperparameter search

Weights $\mathbf{w}$ and bias $b$ are **parameters** learned by fitting; polynomial degree and $\lambda$ are **hyperparameters** set beforehand. Trying 15 degrees against 6 penalties makes 90 combinations. Picking the lowest score directly on the test set leaks test noise into model choice—degree 15 with $\lambda=1$ looks like 4.0 minutes on a test set peeked at 90 times, flattering generalization badly.

Lock the test set away first, and run **$K$-fold cross-validation** strictly inside the training set. Split training rows into $K=5$ folds, fit on four, score on the fifth, and average all five scores for each candidate $h$:

$$
\begin{aligned}
\mathrm{CV}(h) &= \frac{1}{K}\sum_{k=1}^{K} s_k(h), \\
h^* &= \operatorname*{arg\,min}_{h\in\mathcal{H}}\mathrm{CV}(h)
\end{aligned}
$$

Five-fold CV selects degree 2 with $\lambda=0.1$ at 4.2 minutes. Refit and unlock the held-out test set exactly once afterward to get an honest 4.9 minutes. Scaling and feature selection belong inside each training fold too—bound via a `Pipeline`—so validation statistics never leak backward.

Three ways to search the space of $h$:

**Grid search** checks every combination. Ninety settings across 5 folds mean 450 fits; adding one more 10-value knob jumps to 4,500.

**Random search** samples randomly under a fixed budget. When only a few hyperparameters truly matter, random draws try far more distinct values along those important axes (Bergstra & Bengio, 2012).

**Bayesian optimization** (such as Optuna) fits a surrogate model to past trials, balancing digging deeper into promising pockets against exploring untouched ground—often converging in a dozen runs.

### 7 Decision tree regression: splitting space with yes/no questions

Ben never multiplied a slope in his head. His mental model was a chain of plain questions: across the river? raining? farther than 3 km?

A **decision tree** writes that chain down. Rather than fitting a global equation, it routes orders through yes/no threshold splits until each falls into a leaf, predicting that leaf's historical average.

At each node, greedy splitting checks candidate features and thresholds to divide rows into $S_L$ and $S_R$ with minimum total squared error:

$$
\begin{aligned}
\widehat{y}(S) &= \frac{1}{|S|}\sum_{i\in S} y_i, \\
\mathrm{SSE}_{\mathrm{split}} &= \sum_{i\in S_L}(y_i - \bar{y}_L)^2 + \sum_{i\in S_R}(y_i - \bar{y}_R)^2
\end{aligned}
$$

On the 20 orders, unsplit squared error is roughly 5,394. A single cut at 3 km drops it to about 589, with leaf means of 14.5 and 45.5 minutes. Splitting further turns a 1D curve into a staircase. Depth (`max_depth`) dials complexity: depth 1 yields 2 leaves, depth 3 yields 7, and an unconstrained tree puts every training row in its own leaf with zero training error—until a slight shift in data redraws the entire tree.

### 8 Bias and variance: three pieces of prediction error

Write true delivery time as an underlying curve plus irreducible noise: $y = f(x) + \varepsilon$ with $\mathbb{E}[\varepsilon \mid x]=0$ (red lights, minor detours absent from the table). Picture drawing five independent 20-order training sets from the same city and fitting a fresh model to each. At 4 km (true mean 37.5 minutes), all five straight lines stubbornly predict around 32 minutes. At 0.5 km, five deep trees swing anywhere from 8 to 23 minutes.

Under squared loss, expected error splits into three exact terms:

$$
\begin{aligned}
\mathbb{E}_{D,\varepsilon}\!\left[(Y - \widehat{f}_D(x))^2\right]
&= \underbrace{\bigl(\mathbb{E}_D[\widehat{f}_D(x)] - f(x)\bigr)^2}_{\mathrm{Bias}^2} \\
&\quad + \underbrace{\mathbb{E}_D\!\left[\bigl(\widehat{f}_D(x) - \mathbb{E}_D[\widehat{f}_D(x)]\bigr)^2\right]}_{\mathrm{Variance}} \\
&\quad + \underbrace{\operatorname{Var}(\varepsilon \mid x)}_{\mathrm{Noise}}
\end{aligned}
$$

**Bias** is how far the average prediction sits from the true curve; too simple means high bias. **Variance** is how wildly predictions shake when the training sample changes; too flexible means high variance. **Noise** is the floor no model can beat.

![Left: a frameless U-shaped test error curve marking the sweet spot; Top-right: five jagged tree staircases averaged into one smooth random-forest curve; Bottom-right: gradient boosting stepping down 45.50 to 43.93 to 42.36 toward the true 40-minute target line.](/images/notes/machine-learning/en/bias-variance-and-ensembles.svg)

*Fig. 2 Left: the U-shaped complexity trade-off. Right: random forests average away variance; gradient boosting steps down bias.*

Deep single trees suffer from variance; shallow trees suffer from bias. Combining many trees yields the two strongest families on tabular data.

### 9 Random forest: averaging trees that disagree

**Bagging** (bootstrap aggregating) draws $B$ resamples with replacement, fits a deep tree to each, and averages them: $\widehat{y}_{\mathrm{bag}}(x) = \frac{1}{B}\sum_{k=1}^{B} T_k(x)$. A single tree's staircase jumps as much as 17 minutes between adjacent steps; averaging 200 trees trims those step jumps down to roughly 5.5 minutes, turning cliffs into a gentle slope.

With five features (distance, rain, rush hour, and clock coordinates), however, row resampling alone still lets almost every tree split on distance first, leaving trees correlated. **Random forests** (Breiman, 2001) also sample a random subset of candidate columns at every split so trees cut the data from different angles. If each tree has variance $\sigma_T^2$ and pairwise correlation $\rho$, the average has variance:

$$
\operatorname{Var}(\bar{T}) = \sigma_T^2\!\left(\rho + \frac{1-\rho}{B}\right)
$$

More trees ($B$) kill the second term; **randomizing columns to lower $\rho$** is what pulls down the first.

### 10 Gradient boosting: fixing residuals one small tree at a time

Random forests line trees up side by side and average them to cut variance. **Gradient boosting** (Friedman, 2001) puts shallow trees in a queue: each new tree fits whatever error the previous trees left behind, cutting bias.

Follow one 3.72 km order that took 40 minutes. Tree 1 predicts 45.50, leaving a residual of $-5.50$. Tree 2 fits the residuals and adds $-1.57$, bringing the sum to 43.93. Tree 3 adds another $-1.57$ to reach 42.36—stepping down toward 40. In general, tree $k$ fits the negative gradient (pseudo-residuals) of loss $\ell$, scaled by learning rate $\eta$:

$$
\begin{aligned}
r_{ik} &= -\left.\frac{\partial \ell(y_i, F(x_i))}{\partial F(x_i)}\right|_{F=F_{k-1}}, \\
F_k(x) &= F_{k-1}(x) + \eta h_k(x)
\end{aligned}
$$

For squared loss $\ell(y,F)=\frac{1}{2}(y-F)^2$, the negative gradient is literally the residual $y-F$—hence the name. Smaller $\eta$ moves more cautiously and calls for more trees paired with early stopping: at $\eta=0.05$, 50 trees sketch the ring-road bend, 200 settle steadily, and 1,000 start chasing noise again. Engineered versions like XGBoost (Chen & Guestrin, 2016), LightGBM, and CatBoost remain tough baselines on medium-sized tables.

## 2 Classification: Late or On Time? (Ideas 11–18)

To a hungry customer, exact minutes matter less than the 40-minute promise. Reframe the target as binary: late ($y=1$) or on time ($y=0$).

### 11 Logistic regression: squashing scores into probabilities

Fitting linear regression to 0/1 labels spits out nonsense like $-31\%$ or $121\%$. **Logistic regression** takes the linear score $z = \mathbf{w}^{\mathsf T}\mathbf{x} + b$ and passes it through a Sigmoid to stay inside $(0,1)$:

$$
p = \sigma(z) = \frac{1}{1 + e^{-z}}, \qquad \log\frac{p}{1-p} = z
$$

At cutoff $0.5$, the boundary is the line $\mathbf{w}^{\mathsf T}\mathbf{x} + b = 0$. Training minimizes **binary cross-entropy** (log loss):

$$
L = -\frac{1}{n}\sum_{i=1}^{n}\bigl[y_i\log p_i + (1-y_i)\log(1-p_i)\bigr]
$$

For a truly late order ($y=1$), predicting 99% costs about 0.01; confidently predicting 1% costs 4.6. Differentiating with respect to $z$ gives $\partial\ell/\partial z = p - y$, so gradient descent works right away. Still, on raw 2D coordinates, one straight line cannot wrap around the downtown core ringed by late outer zones.

### 12 Support vector machines: laying down the widest street

Isolate the nearly linearly separable river corridor first: 321 downtown on-time orders, 107 riverside late orders. Infinitely many lines separate them. A **support vector machine** (SVM) picks the line farthest from the closest points on both sides—building the widest street possible between two rows of houses.

With labels $y_i \in \{-1,+1\}$, signed distance from $\mathbf{x}$ to hyperplane $\mathbf{w}^{\mathsf T}\mathbf{x}+b=0$ is:

$$
d_{\pm}(\mathbf{x}) = \frac{\mathbf{w}^{\mathsf T}\mathbf{x} + b}{\|\mathbf{w}\|_2}
$$

Rescaling $(\mathbf{w},b)$ so the two curbs sit at $\mathbf{w}^{\mathsf T}\mathbf{x}+b=\pm 1$ makes total street width $2/\|\mathbf{w}\|_2$. Maximizing that width solves the hard-margin problem:

$$
\min_{\mathbf{w},b}\;\frac{1}{2}\|\mathbf{w}\|_2^2 \qquad \text{s.t.}\quad y_i(\mathbf{w}^{\mathsf T}\mathbf{x}_i + b) \ge 1
$$

On the river orders, a casual tight line passes 35 m from its nearest house, logistic regression leaves 164 m, and hard-margin SVM clears 278 m (street width 0.56 km)—pinned down entirely by the 3 **support vectors** resting against the curbs. Nudge any of the other hundreds of houses, and the street does not budge.

Put back one stray on-time order sitting 640 m inside the late block, and no hard street exists. Introducing **hinge loss** $\ell_i = \max\bigl(0,\,1 - y_i f(\mathbf{x}_i)\bigr)$ yields the **soft-margin SVM**:

$$
\begin{aligned}
L(\mathbf{w},b) &= \frac{1}{2}\|\mathbf{w}\|_2^2 \\
&\quad + C\sum_{i=1}^{n}\max\bigl(0,\,1 - y_i(\mathbf{w}^{\mathsf T}\mathbf{x}_i + b)\bigr)
\end{aligned}
$$

Houses safely outside the curbs pay exact zero; intrusions pay linearly. The knob $C$ sets how forgiving the street is.

At $C=0.01$, the street stretches 2.4 km wide and tolerates many intrusions. At $C=1$, it balances at 0.81 km with 11 support vectors. At $C=100$, violations hurt so much that the street narrows back to 0.56 km.

### 13 The kernel trick: high-dimensional dot products without lifting

Bring back all 600 city orders, and downtown sits completely encircled by late neighborhoods. No straight line in the plane works. Lift every point by its squared distance from the kitchen, $\phi(\mathbf{x})=(x_1,\,x_2,\,x_1^2+x_2^2)$, and the flat map bends into a 3D bowl. Slice the bowl with a flat plane, project back down, and the boundary is a circle.

Better still, SVM dual training and prediction depend only on inner products $\phi(\mathbf{a})^{\mathsf T}\phi(\mathbf{b})$—never on the lifted coordinates themselves. Computing that inner product directly in the original coordinates with a **kernel** $K(\mathbf{a},\mathbf{b})$ is the **kernel trick**. Four common kernels are linear ($\mathbf{a}^{\mathsf T}\mathbf{b}$), polynomial ($(\gamma \mathbf{a}^{\mathsf T}\mathbf{b}+r)^d$), Sigmoid ($\tanh(\gamma \mathbf{a}^{\mathsf T}\mathbf{b}+r)$), and the workhorse **RBF (Gaussian) kernel**:

$$
K(\mathbf{a},\mathbf{b}) = \exp\!\left(-\gamma\|\mathbf{a}-\mathbf{b}\|_2^2\right), \qquad \gamma > 0
$$

Geometrically, RBF raises a local hill over every late support vector and presses a valley under every on-time support vector, summing them into a terrain:

$$
f(\mathbf{x}) = \sum_{i\in\mathrm{SV}} \alpha_i y_i K(\mathbf{x}_i, \mathbf{x}) + b
$$

Across 600 orders, sparsity keeps only 109 support vectors (68 hills, 41 valleys). The scale $\gamma$ shapes every hill: $\gamma=0.05$ is broad and gentle, $\gamma=0.5$ hugs downtown and the river, and $\gamma=50$ spikes into tiny overfitting islands around individual orders.

![Left: a city street lined with minimalist houses, three support-vector houses touching the curbs, one stray on-time house on the late side, and the terracotta centerline. Right: parallel profile terrain over the city with late hills, a downtown valley, the terracotta f=0 contour, and three miniature gamma shapes below.](/images/notes/machine-learning/en/svm-margin-and-rbf.svg)

*Fig. 3 Left: the widest street between two rows of houses. Right: hills and valleys shaped by support vectors, cut along $f=0$.*

Why is RBF said to live in **infinite dimensions**? Expand the 1D case ($\gamma=1/2$) via the Taylor series of $e^{xx'}$:

$$
\begin{aligned}
K(x,x') &= e^{-\frac{1}{2}(x-x')^2} \\
&= e^{-x^2/2} e^{-{x'}^2/2}\sum_{k=0}^{\infty}\frac{x^k}{\sqrt{k!}}\frac{{x'}^k}{\sqrt{k!}} \\
&= \sum_{k=0}^{\infty}\phi_k(x)\phi_k(x')
\end{aligned}
$$

One exponential computes an infinite-dimensional dot product. The catch lies elsewhere: past tens of thousands of rows, the $O(n^2)$ kernel matrix strains time and memory, pushing practice back toward linear models or tree ensembles.

### 14 K-nearest neighbors and feature scaling

**K-nearest neighbors** (KNN) skips parameter fitting altogether. Store the training orders; when a new one arrives, find its $k$ closest neighbors by Euclidean distance $d(\mathbf{x},\mathbf{x}_i)=\sqrt{\sum_j(x_j-x_{ij})^2}$ and let them vote. If 11 of the 15 nearest orders ran late, predict late. At $k=1$ boundaries turn jagged (high variance); $k=15$ smooths them; $k=200$ swallows small local pockets (high bias).

Every distance-based method—KNN, RBF SVM, K-means, PCA—shares one trap: **feature scale**. Add order total measured in cents (hundreds to thousands) alongside coordinates in kilometers, and price hijacks the sum of squares, pulling average neighbor distance out from 0.9 km to nearly 3 km. **Z-score standardization** using training mean $\mu_j$ and standard deviation $s_j$ puts every column on the same ruler:

$$
z_j = \frac{x_j - \mu_j}{s_j}
$$

### 15 Naive Bayes: fast scoring from frequency products

Reduce each order to three binary facts—farther than 6 km, across the river, raining—and apply Bayes' rule. **Naive Bayes** assumes features are conditionally independent given the class, multiplying empirical frequencies into class scores:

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

Normalizing puts the late probability near 83%. In truth, "far" and "not across the river" both describe the southwest suburbs, breaking conditional independence (all 17 matching past orders were late). Probabilities can drift off calibration, yet class ranking remains surprisingly sturdy and blazingly fast on high-dimensional word counts like spam filtering—paired in practice with Laplace smoothing and log sums to avoid zero counts and underflow.

### 16 Class imbalance: the 99.14% accuracy trap

Closing the monthly ledger, Amy notices a few refund claims that do not add up: same address, same wording, every few days.

Spotting fraudulent refunds is a different beast. Out of 20,000 past claims, only 210 were fraud; in the next month's 5,000 test claims, only 43 are fraud. A model that always answers "legitimate" scores $4957/5000 = 99.14\%$ accuracy—and stops zero fraud.

Two standard adjustments help during training. **Class weighting** raises the mistake penalty on rare positives (roughly $19790/210 \approx 94\times$ here, matching `class_weight="balanced"`) inside weighted cross-entropy:

$$
L = -\frac{1}{n}\sum_{i=1}^{n}\omega_i\bigl[y_i\log p_i + (1\!-\!y_i)\log(1\!-\!p_i)\bigr]
$$

**Resampling** oversamples the minority class or undersamples the majority. Either way, touch only the training split; validation and test sets must keep the true distribution, or measured false-alarm rates mean nothing.

### 17 Precision, recall, and F1

Call fraud the positive class. The confusion matrix sorts outcomes into true positives ($TP$), missed frauds ($FN$), false alarms ($FP$), and true negatives ($TN$). Far more informative than raw accuracy are **precision** (how many alarms are genuine fraud), **recall** (how much real fraud we caught), and their harmonic mean **$F_1$**:

$$
\begin{aligned}
\mathrm{Precision} &= \frac{TP}{TP+FP}, \\
\mathrm{Recall} &= \frac{TP}{TP+FN}, \\
F_1 &= \frac{2\,\mathrm{Precision}\cdot\mathrm{Recall}}{\mathrm{Precision}+\mathrm{Recall}}
\end{aligned}
$$

On those 5,000 test claims, plain logistic regression catches 19 frauds, misses 24, and flags 11 honest customers: precision 0.63, recall 0.44, $F_1 \approx 0.52$. Weighted $94\times$, it catches all 43 frauds (recall 1.00) at the cost of 259 false alarms (precision 0.14, $F_1 \approx 0.25$). The harmonic mean punishes weak links—$P=1.0, R=0.1$ yields $F_1 \approx 0.18$.

Where to set the cutoff comes down to what Amy fears more: paying out a fake refund, or blocking a regular customer.

### 18 ROC curves and AUC: ranking across every cutoff

Precision and recall live at one cutoff. Sweep the cutoff across every value, plotting true positive rate ($\mathrm{TPR}=\mathrm{Recall}$) against false positive rate ($\mathrm{FPR}=FP/(FP+TN)$), and you trace the **ROC curve**, whose area is **AUC**:

$$
\begin{aligned}
\mathrm{AUC} &= \int_0^1 \mathrm{TPR}(u)\,\mathrm{d}u \\
&= P(s_+ > s_-) + \frac{1}{2}P(s_+ = s_-)
\end{aligned}
$$

This probabilistic view (Fawcett, 2006) makes AUC concrete: $\mathrm{AUC}=0.99$ means a random fraud claim outscores a random legitimate claim 99% of the time—not 99% accuracy. Dropping "account age" cuts AUC from 0.99 to 0.92, raising ranking errors from 1% to 8%. Plain and class-weighted logistic regression both sit near 0.99: they rank claims nearly identically and differ only in where their default cutoff sits. Practice separates the two steps: **pick strong models and features by ranking quality first, then tune the cutoff to real costs.**

![5,000 refund claims sorted from low to high model score as thin vertical ticks, with 43 frauds drawn bold. A spotlight illuminates the high-score right end; its terracotta left edge marks the threshold, separating TP and FP inside the beam from FN outside, with a miniature ROC inset at top left.](/images/notes/machine-learning/en/imbalance-spotlight.svg)

*Fig. 4a 5,000 refund claims in a row. Whatever the spotlight touches is flagged; its edge is the threshold.*

## 3 Clustering: Where Orders Gather without Labels (Ideas 19–22)

Business picks up, and Sam wants a second kitchen. Where on the map should it go?

Erase the late/on-time labels from all 600 orders and keep only coordinates. This is an unsupervised question: how many natural neighborhoods do the orders form?

### 19 K-means: centroids, initialization, and the elbow

Sam's first instinct is simple: press $k$ pins into the map and slide each pin to the center of its nearest orders.

That is **K-means**. Given $k$, it minimizes total squared distance from every order to its assigned centroid $\boldsymbol{\mu}_{c_i}$ (inertia):

$$
J = \sum_{i=1}^{n}\|\mathbf{x}_i - \boldsymbol{\mu}_{c_i}\|_2^2
$$

Two steps alternate until the pins stop moving: assign each point to its nearest centroid $c_i \leftarrow \arg\min_j \|\mathbf{x}_i - \boldsymbol{\mu}_j\|_2^2$, then move each centroid to the mean of its cluster $\boldsymbol{\mu}_j \leftarrow \frac{1}{|C_j|}\sum_{i\in C_j}\mathbf{x}_i$.

Two caveats matter.

First, **starting positions matter**. At $k=4$, a good start converges in 15 rounds to inertia $\approx 2096$, pointing straight to the suburbs and university town; a poor start stalls at 4096. Running multiple restarts (`n_init`) with **K-means++**—drawing subsequent initial pins with probability proportional to squared distance $D(\mathbf{x}_i)^2$ from existing pins—spreads the start out.

Second, **choosing $k$**. Plot inertia across $k=1\dots 8$: 10542, 5912, 3131, 2096, 1674, 1300… After $k=4$, the drop flattens out—the **elbow**.

Still, nearest-centroid cells favor compact round regions. Faced with the narrow residential strip hugging the river, K-means often slices it in half.

### 20 Hierarchical clustering: growing a tree from the map

**Agglomerative hierarchical clustering** starts with 600 singleton clusters and merges the closest pair step by step into a **dendrogram**. Under **Ward linkage**, each merge picks the pair that adds the least within-cluster squared error:

$$
\Delta(A,B) = \frac{|A|\,|B|}{|A|+|B|}\|\boldsymbol{\mu}_A - \boldsymbol{\mu}_B\|_2^2
$$

Other linkage rules use minimum, maximum, or average inter-cluster distance. Once grown, slicing the tree horizontally at any height yields that many clusters—and at 4 groups keeps the river strip intact.

### 21 DBSCAN: following density and spotting noise

The riverside strip is thin, yet dense. Can we trace neighborhoods by density instead?

**DBSCAN** (Ester et al., 1996) skips $k$ altogether. Give it a radius $\varepsilon$ and minimum count $m$. Any point $\mathbf{x}_i$ whose neighborhood $N_\varepsilon(\mathbf{x}_i)=\{\mathbf{x}_j : d(\mathbf{x}_i,\mathbf{x}_j)\le\varepsilon\}$ holds at least $m$ points (counting itself) is a **core point**. Clusters expand along chains of density-connected core points; isolated orders outside every dense pocket are labeled as noise.

With $\varepsilon=0.6$ km and $m=4$, DBSCAN follows the river corridor smoothly into 4 clusters plus 51 noise points.

Its sensitivity is $\varepsilon$. At 0.3 km the map shatters into 15 pieces and 141 noise points. At 1.0 km distinct neighborhoods fuse into 3 blobs. When cluster densities differ sharply, a single radius struggles to serve every zone.

### 22 Gaussian mixture models (GMM): ellipses and soft probabilities

Where K-means gives each cluster a center point, a **Gaussian mixture model** gives it an ellipse: mean $\boldsymbol{\mu}_k$ sets the center, covariance $\boldsymbol{\Sigma}_k$ sets tilt and aspect ratio (see [Understanding the Normal Distribution](/en/notes/normal-distribution/) for the geometry). The full map density is a weighted mixture:

$$
p(\mathbf{x}) = \sum_{k=1}^{K} \pi_k\,\mathcal{N}(\mathbf{x}\mid \boldsymbol{\mu}_k, \boldsymbol{\Sigma}_k), \qquad \sum_{k=1}^{K}\pi_k = 1
$$

Parameters are fit by alternating **Expectation–Maximization (EM)**:

- **E-step**: compute posterior responsibilities $r_{ik} = \dfrac{\pi_k\mathcal{N}(\mathbf{x}_i\mid\boldsymbol{\mu}_k,\boldsymbol{\Sigma}_k)}{\sum_j \pi_j\mathcal{N}(\mathbf{x}_i\mid\boldsymbol{\mu}_j,\boldsymbol{\Sigma}_j)}$.
- **M-step**: update weights $\pi_k = N_k/n$, means $\boldsymbol{\mu}_k = \frac{1}{N_k}\sum_i r_{ik}\mathbf{x}_i$, and covariances $\boldsymbol{\Sigma}_k = \frac{1}{N_k}\sum_i r_{ik}(\mathbf{x}_i-\boldsymbol{\mu}_k)(\mathbf{x}_i-\boldsymbol{\mu}_k)^{\mathsf T}$, where $N_k=\sum_i r_{ik}$.

Within 11 iterations, one component stretches into a $17:1$ ellipse lying right along the river. Better yet, GMM outputs **soft assignments**: a border order reads as 69% riverside, 22% downtown, and 9% across the rest.

![Four sketches on the same city map: K-means cuts the riverside strip in half with a terracotta boundary; Ward grows a dendrogram above the points; DBSCAN links epsilon circles along the river while leaving isolated orders as open noise dots; GMM wraps concentric covariance ellipses around each zone.](/images/notes/machine-learning/en/clustering-geometries.svg)

*Fig. 4b One map, four clusterers: K-means cuts the river, Ward grows a tree, DBSCAN chains dense beads, and GMM lays an ellipse along the bank.*

## 4 Dimensionality Reduction: Compressing 20 Columns into One Map (Idea 23)

### 23 Principal Component Analysis (PCA)

The shop has collected 20 behavioral columns across 400 regular customers: weekly frequency, average spend, late-night ratio, spicy ratio, vegetarian ratio, coupon usage, and more. Plotting every pair takes $\binom{20}{2}=190$ scatter plots—too many to read.

Look at two columns that move together, late-night ratio and spicy ratio. Dropping either throws away variation. Instead, find the tilted axis along which the cloud stretches widest and project every point onto it—like a lamp shining from above, casting each customer's shadow onto one line. That is Karl Pearson's (1901) geometry for **Principal Component Analysis** (PCA). On column-centered data $X \in \mathbb{R}^{n\times p}$, the first principal direction $\mathbf{w}_1$ maximizes projected variance, and each next direction maximizes variance orthogonal to the ones before it:

$$
\begin{aligned}
\mathbf{w}_1 &= \operatorname*{arg\,max}_{\|\mathbf{w}\|_2=1}\operatorname{Var}(X\mathbf{w})
= \operatorname*{arg\,max}_{\|\mathbf{w}\|_2=1}\mathbf{w}^{\mathsf T} S \mathbf{w}, \\
S &= \frac{1}{n-1}X^{\mathsf T}X
\end{aligned}
$$

The solutions are the eigenvectors $S\mathbf{w}_j = \lambda_j \mathbf{w}_j$, typically computed via singular value decomposition $X = U\Sigma V^{\mathsf T}$ (with $\lambda_j = \sigma_j^2/(n-1)$). Projecting onto the top $m$ axes gives $Z = X W_m$, where each axis explains a share $\mathrm{EVR}_j = \lambda_j / \sum_{k=1}^p \lambda_k$ of total variance.

Compressed to two dimensions, PC1 keeps 38% of variance and PC2 keeps 28%—66% in a single scatter plot. Four clear groups step out: coupon-hunting night owls, weekday office lunches, weekend families, and big group feasts. Two quick reminders: standardize columns when units differ, and remember that **data variance** along a projection axis is a different object from the **model variance** in Section 8.

## 5 Neural Networks: Letting the Model Build Its Own Features (Idea 24)

### 24 Multilayer perceptrons (MLP): stacking logistic units into a feature factory

Looking back, linear and logistic models asked us to craft features by hand; kernel SVMs asked us to choose a kernel. A **neural network** takes another route. In its simplest form—a fully connected **multilayer perceptron** (MLP)—it stacks logistic units into layers so the model learns features end-to-end.

Feed east and north coordinates $\mathbf{x}$ through two 16-unit hidden layers to output a late probability:

$$
\begin{aligned}
\mathbf{h}_1 &= \sigma(W_1\mathbf{x} + \mathbf{b}_1), \\
\mathbf{h}_2 &= \sigma(W_2\mathbf{h}_1 + \mathbf{b}_2), \\
p &= \sigma(\mathbf{w}^{\mathsf T}\mathbf{h}_2 + b)
\end{aligned}
$$

The nonlinear activation $\sigma$ (historically Sigmoid; ReLU or GELU in modern networks) cannot be skipped: stack a hundred linear layers and they still collapse into a single matrix, incapable of curving a boundary. Binary classification keeps log loss, computes every gradient layer by layer through **backpropagation**, and updates $\theta \leftarrow \theta - \eta \nabla_\theta L$. Drop the last Sigmoid and switch to MSE, and the same frame handles regression.

Now shrink the second hidden layer to two units and plot what they see. The city is gone. In its place is a crumpled sheet where every on-time downtown order has been pushed into one corner, and a single straight line is enough to fence them off. Nobody told the network about distance to the kitchen, or rings, or kernels. It simply folded the map until the problem became easy. That fold is what we mean by **representation learning**.

![Left: an overhead lamp projecting a floating cloud of customers as shadows onto PC1, with a fine graduated variance scale below. Right: three sheets of grid paper folding successively from the flat city input through Hidden 1 to Hidden 2, where one terracotta straight line separates downtown from the rest.](/images/notes/machine-learning/en/pca-and-mlp.svg)

*Fig. 5 Left: a lamp turning customers into shadows on one axis. Right: the network folds the city twice until one straight cut is enough.*

On images, audio, and natural language, layered representation learning has no substitute. On small and medium structured tables, tree ensembles (random forests, XGBoost) often remain faster and stronger (Grinsztajn et al., 2022). Let the validation split decide.

## 6 Choosing a Model—and Four Habits That Outlast Every Algorithm

Putting all 24 ideas back into practice does not require memorizing a flowchart. Follow the **task and the shape of the data**:

- **Regression and tables**: when trends are smooth or interpretability matters, start with Ridge or Lasso; on nonlinear tabular interactions, try random forests and gradient boosting (XGBoost / LightGBM), pairing with a shallow tree when stakeholders want plain rules.
- **Classification and boundaries**: use logistic regression for calibrated probabilities and linear boundaries; try scaled RBF SVM or KNN on smaller curved maps; run Naive Bayes for a fast baseline on high-dimensional discrete counts; under severe imbalance, pair weighting or training-only resampling with Precision/Recall/F1 and ROC–AUC.
- **Unsupervised structure**: pick K-means (with K-means++ and the elbow) for compact blobs, hierarchical clustering for nested scales, DBSCAN for dense irregular strips and noise, GMM for tilted overlapping ellipses with soft probabilities, and scaled PCA for multi-column visualization.
- **Learned representations**: turn to neural networks when inputs are images, speech, text, or interactions too intricate to engineer by hand.

Outlasting every algorithm name are **four habits** from the dumpling shop's journey:

1. **Lock away a clean test set**: seal it before tuning anything, using a split that mirrors deployment (such as chronological order for future deliveries).
2. **Validate strictly inside training data**: keep model comparisons, hyperparameter search, scaling, and feature selection inside each training fold so nothing leaks.
3. **Guard generalization with regularization**: L1/L2 penalties, tree depth, SVM $C$ and $\gamma$, boosting learning rates and early stopping all stop models from memorizing noise.
4. **Match metrics and thresholds to real costs**: 99% accuracy hides failure on rare events. Compare ranking quality (AUC) first, then pick the cutoff by what false alarms and misses actually cost.

A month later, rain returned to the city.

This time the countdown added six minutes on its own. Riverside and distant runs moved to the front of the queue, and Ben rode out while the rain was still falling. That night, the free-order column in Amy's ledger was much shorter.

That line `5d + 10` is still sitting in the codebase—nobody bothered to delete it. It is no longer the answer; it is just where things began.

*Sources: Structured around the dumpling-delivery case study from "Machine learning · four problems, 24 ideas", referencing Pearson (1901), Ester et al. (1996), Breiman (2001), Friedman (2001), Fawcett (2006), Bergstra & Bengio (2012), Chen & Guestrin (2016), and Grinsztajn et al. (2022).*
