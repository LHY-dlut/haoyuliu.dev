---
title: "One Rainy Night and 600 Orders: Machine Learning through Dumpling Delivery"
description: A dumpling shop promises delivery in 40 minutes or it's free. On the first wet Friday, 38 orders go out at zero charge. Follow Sam, Amy, and Ben across 24 core ideas in machine learning—from a single average to a neural network that folds the city map.
date: 2027-01-01
lang: en
translationKey: machine-learning
series: Machine learning
study: true
---

For an order across the river, the customer's phone might say, "Your dumplings will be there in 38 minutes." Behind the counter, the same order might carry a quiet flag: "Seven chances in ten this one will run late."

Same address, same spreadsheet, two different questions. One asks for a number. The other asks for a probability.

This note follows a small dumpling shop through **four problems and 24 core ideas in machine learning**. We start with a single arithmetic average and work our way through regression and classification, then peel off the answer column to see what clustering and dimensionality reduction can find on their own, and finish back by the river where a two-input neural network learns to fold the city map for itself.

---

Sam can fold a dumpling in four seconds, pleats and all, though he still loses arguments with fitted bedsheets. He runs the kitchen and looks after the delivery app. Amy keeps the books—she keeps a spreadsheet mainly to track where her other spreadsheets live. Ben, an old school friend of Sam's, delivers the orders on his motor scooter and claims to know every shortcut in town.

To win over cautious first-time diners, Sam puts a bold promise on the app's home screen: **Delivered in 40 minutes or it's free.**

Ben supplies the countdown rule from experience: allow ten minutes to boil and pack the dumplings, plus five minutes for every kilometer of the ride. If an order is $d$ kilometers away, the app predicts

$$
\widehat{t} = 5d + 10
$$

Two kilometers, twenty minutes; four kilometers, thirty minutes. On dry evenings it gets by well enough.

![Ben rides his motor scooter across a rain-slicked bridge with a latched delivery box strapped to the rear rack.](/images/notes/machine-learning/rainy-night-delivery.webp)

*A wet Friday evening on the bridge.*

Then a rainy Friday arrives. Water pools at the intersections, traffic slows to a crawl, and the `5` in Ben's formula never budges.

One by one the countdowns on customers' phones hit zero. Every time a timer runs out, Amy adds another row to the free-order column. By closing time the shop has given away **38 orders**.

The next morning, Sam and Amy spread out all **600 orders** from the past month across the counter.

![Sam and Amy sit over a laptop and a city map with a straight north-to-south river on the eastern side.](/images/notes/machine-learning/ledger-and-city-map.webp)

*The morning after the rain, a month of orders laid out on one map.*

Place the kitchen at the origin `(0, 0)`. Most orders cluster downtown to the west of the river. Farther southwest sit the suburbs. About two kilometers east of the kitchen, a river runs straight north to south; across it to the northeast lies the university, and hugging the east bank is a long, narrow strip of apartment buildings—Ben can cross the bridge quickly enough, yet circling for a spot to park eats up the clock. Beyond the last streets sit a handful of scattered outlying houses.

Pull out a single row from the ledger: an order eight kilometers away, placed at 10:45 in the morning, in the rain, outside rush hour. It took **51 minutes**, so the customer ate for free.

Now draw a vertical pencil line across that row at the exact moment the ticket prints in the kitchen. Everything to the left of the line—distance, time of day, weather, rush hour—is already known before the dumplings hit the pot. These inputs are the **features** $\mathbf{x}_i$. Everything to the right—how many minutes it actually took, or whether it crossed the 40-minute mark—comes back only after Ben returns. That outcome is the **label** $y_i$.

Keeping that pencil line clean matters more than it looks. If a field that is only recorded *after* delivery (say, actual time spent hunting for parking) slips across into the inputs, the model looks brilliant on paper and falls apart the moment a live order arrives. That leak of future information is **data leakage**.

Notice that Ben's rule $5d + 10$ is already a **model**—a mathematical recipe with two **parameters** (`5` and `10`). The only difference is that Ben guessed those two numbers by hand. In machine learning, we write a family of functions $\widehat{y}_i = f_\theta(\mathbf{x}_i)$, let the algorithm use past pairs $(\mathbf{x}_i, y_i)$ to choose the parameters $\theta$ (**training**), and then freeze those parameters to score incoming orders one by one (**inference**).

![City map with a vertical north-south river on the east and a 40-minute on-time boundary hugging the west bank, paired with how a handwritten rule contrasts with learning parameters from features and labels.](/images/notes/machine-learning/en/ml-four-problems.svg)

*Fig. 1 The same order yields two labels—51 minutes and late—and the pencil line separates what is known at order time from what arrives later.*

Depending on whether that answer column exists and what shape it takes, the 24 ideas ahead fall into four families of problems:

- **Regression**: the label is a continuous number (how many minutes will this order take?).
- **Classification**: the label is a category or probability (will it run late? is this refund claim fraudulent?).
- **Clustering**: strip away the label column altogether and ask how orders naturally group across the city.
- **Dimensionality reduction**: compress a twenty-column customer spreadsheet into two readable axes without losing its main patterns.

Regression and classification are **supervised learning** (every row comes with an answer). Clustering and dimensionality reduction are **unsupervised learning** (no answers given). At the end, **neural networks** return to supervised learning by letting hidden layers learn their own features directly from raw inputs.

![Overview map of the four problem families—regression, classification, clustering, and dimensionality reduction—with neural networks bridging back across supervised tasks.](/images/notes/machine-learning/en/knowledge-board-24-ideas.svg)

*Fig. 2 Twenty-four ideas arranged into four families. We begin in the upper left with a single average.*

---

## 1 Regression: Predicting How Long an Order Will Take (Ideas 1–10)

### 1 Linear regression: From guessing the average to the first line

Start small. Amy pulls **20 orders** from last week and adds up their delivery times: 600 minutes in total. If the app had to display the exact same estimate for every customer, the most sensible baseline is the arithmetic mean:

$$
\bar{y} = \frac{1}{n}\sum_{i=1}^{n} y_i = \frac{600}{20} = 30
$$

Thirty minutes is obviously too long for a neighbor half a kilometer away (whose dumplings arrived in 8 minutes) and far too optimistic for a customer eight kilometers out (who waited 51 minutes). Plot distance $x$ horizontally and delivery time $y$ vertically: the dots climb steadily from lower left to upper right. Let the prediction climb with them as a straight line:

$$
\widehat{y} = wx + b
$$

Here $w$ is the **slope** (how many extra minutes each kilometer adds) and $b$ is the **intercept** (the baseline prep and packing time at zero distance).

To tell which straight line fits the twenty dots best, we need a score for error. For each order $i$, the **residual** is $e_i = \widehat{y}_i - y_i$. Simply summing raw residuals fails because a 20-minute overestimate and a 20-minute underestimate cancel to zero. Squaring each residual solves two problems at once: every error becomes positive, and large misses are penalized disproportionately. Averaging those squares gives the **mean squared error (MSE)**, and taking its square root brings the number back to minutes (**RMSE**):

$$
\begin{aligned}
\mathrm{MSE} &= \frac{1}{n}\sum_{i=1}^{n}(\widehat{y}_i - y_i)^2, \\
\mathrm{RMSE} &= \sqrt{\mathrm{MSE}}
\end{aligned}
$$

There is an effortless geometric picture behind MSE (Fig. 3, left). Drop a vertical line from each dot to the prediction line, and build a square using that segment as its side. The horizontal 30-minute mean line leaves a massive square of $22^2 = 484$ on the 0.5 km order and $21^2 = 441$ on the 8 km order; averaged across all twenty orders, $\mathrm{MSE} \approx \mathbf{269.7}$ ($\mathrm{RMSE} \approx \mathbf{16.4}$ minutes).

Now tilt the line to minimize the average area of all twenty squares. Because MSE is a quadratic function of $w$ and $b$, setting its two partial derivatives to zero yields a closed-form solution directly from the sample means $\bar{x}, \bar{y}$:

$$
\begin{aligned}
w^* &= \frac{\sum_{i=1}^{n}(x_i - \bar{x})(y_i - \bar{y})}{\sum_{i=1}^{n}(x_i - \bar{x})^2}, \\
b^* &= \bar{y} - w^*\bar{x}
\end{aligned}
$$

On these twenty trips, that exact solution gives

$$
\widehat{y} = 5.42x + 8.92
$$

Every extra kilometer adds **5.42 minutes**; prep and packing take **8.92 minutes**—remarkably close to Ben's $5d + 10$, except now the numbers come from data rather than guesswork. The twenty error squares collapse dramatically: MSE plunges from **269.7** to **18.65**, cutting typical error from **16.4 minutes** down to **4.3 minutes** (Fig. 3, right).

![Left panel shows the horizontal 30-minute mean line with huge geometric error squares (MSE 269.7); right panel tilts into the least-squares line y = 5.42x + 8.92, shrinking MSE to 18.65.](/images/notes/machine-learning/en/mean-line-and-geometric-squares.svg)

*Fig. 3 Least squares minimizes the average area of the twenty residual squares. Tilting the line cuts RMSE from 16.4 minutes to 4.3.*

### 2 Loss functions and gradient descent: Walking to the bottom of the bowl

Simple linear regression has a neat closed-form formula. Most models we meet next—logistic regression, neural networks, large multi-feature objectives—do not. We need a general way to find the parameters that minimize any smooth **loss function** $L(w, b)$.

Pause first to connect two spaces that beginners often mix up (Fig. 4, top). On the left is **data space** $(x, y)$: every choice of $(w, b)$ draws one straight line across the twenty dots. Three very different lines can all share the exact same loss $L = 120$. On the right is **parameter space** $(w, b)$: each entire line shrinks to a single point, and all lines with $L = 120$ trace out one closed elliptical contour ring. Stack all those rings by height and you get a smooth, tilted **bowl** whose lowest point sits right at $(w^*, b^*) = (5.42,\, 8.92)$.

**Gradient descent** finds that bottom without needing a map of the whole bowl. Drop a marble anywhere—say at the flat mean line $(w, b) = (0,\, 30)$ where $L \approx 269.7$. Measure the slope in each parameter direction, and take a small step downhill opposite the gradient:

$$
\begin{aligned}
\frac{\partial L}{\partial w} &= \frac{2}{n}\sum_{i=1}^{n}(\widehat{y}_i - y_i)x_i, \\
\frac{\partial L}{\partial b} &= \frac{2}{n}\sum_{i=1}^{n}(\widehat{y}_i - y_i), \\
w &\leftarrow w - \eta\frac{\partial L}{\partial w}, \\
b &\leftarrow b - \eta\frac{\partial L}{\partial b}
\end{aligned}
$$

Here $\eta$ is the **learning rate** (`learning_rate`), which controls the stride length. Let us verify the very first step by hand from $(0, 30)$ with $\eta = 0.01$:

- Because $b=30$ equals the exact mean of all twenty delivery times, the residuals sum to zero, so $\frac{\partial L}{\partial b} = 0$ and $b$ stays put at **30.00** on step 1.
- Meanwhile, far orders have negative residuals ($\widehat{y}_i - y_i < 0$) multiplied by large $x_i$, while near orders have positive residuals multiplied by small $x_i$. Summing across the twenty orders gives $\frac{\partial L}{\partial w} \approx -109.7$, so $w$ jumps from $0$ to $0 - 0.01\times(-109.7) \approx \mathbf{1.10}$, dropping MSE immediately from 269.7 to about 174.

Repeat this simple update. After **500 steps** at $\eta = 0.01$, the marble settles at $(5.42,\, 8.94)$—virtually indistinguishable from the closed-form exact minimum $(5.42,\, 8.92)$, with the tiny 0.02 difference in intercept simply coming from stopping at step 500 along the bowl's narrow valley floor.

Choosing $\eta$ is a delicate balancing act (Fig. 4, bottom):

- **$\eta = 0.002$**: steps are too timid; after 500 rounds the marble is still crawling down the wall.
- **$\eta = 0.01$ and $0.02$**: steady, clean descent straight into the valley floor.
- **$\eta = 0.04$**: overshoots the narrow canyon, zig-zagging across the walls before finally settling.
- **$\eta = 0.05$**: each bounce lands higher up the opposite slope than before, and the loss **diverges** straight out of the bowl.

![Top panels link data space lines with L=120 to contour rings in parameter space (w, b) and the gradient descent path to (5.42, 8.92); bottom five panels show trajectories for learning rates from 0.002 to 0.05.](/images/notes/machine-learning/en/loss-bowl-and-learning-rates.svg)

*Fig. 4 A line in data space is a single point in parameter space. Too small a learning rate crawls; too large a rate bounces right out of the bowl.*

### 3 Multiple linear regression & feature engineering: Teaching a line to read rain and midnight

Distance alone brought RMSE down to 4.3 minutes, yet it cannot explain why the same 4-kilometer ride takes longer on a wet Friday night than on a sunny Tuesday afternoon. Return to the full monthly ledger of **200 orders** and open more columns.

With $p$ features $\mathbf{x} = (x_1,\dots,x_p)^{\mathsf T}$, **multiple linear regression** simply keeps adding weighted terms:

$$
\begin{aligned}
\widehat{y} &= w_1 x_1 + w_2 x_2 + \cdots + w_p x_p + b \\
&= \mathbf{w}^{\mathsf T}\mathbf{x} + b
\end{aligned}
$$

Start with distance, a binary `rain` indicator (`0` dry, `1` raining), and a binary `rush` indicator (`0` off-peak, `1` peak). Fitting the plane exposes a clear story immediately (Fig. 5, left): **rain adds roughly +6.2 minutes**, whereas rush hour adds only **+1.4 minutes**—Ben's dry-weather rule broke on Friday night mostly because of the rain, not the dinner crowd.

Next comes a classic trap: **time of day**. If we feed the hour directly as a plain number from `0` to `23`, the model thinks `23:00` and `0:00` are **23 hours apart**—the farthest possible points on the number line—even though in reality they are sixty minutes apart!

The fix is an elegant piece of **feature engineering**: wrap the 24-hour line around a clock face of radius 1 and replace the raw hour $h$ with its two circular coordinates:

$$
\begin{aligned}
\mathrm{across} &= \sin\!\left(\frac{2\pi h}{24}\right), \\
\mathrm{up} &= \cos\!\left(\frac{2\pi h}{24}\right)
\end{aligned}
$$

Check the coordinates (Fig. 5, right): `0:00` lands at $(0,\, 1)$, and `23:00` lands right next door at $(-0.26,\, 0.97)$, just one tick counterclockwise. A linear weighted sum $w_a\,\mathrm{across} + w_u\,\mathrm{up}$ can now smoothly place its peak at any hour of the day and wrap effortlessly past midnight.

Still, look closely at the residuals plotted against distance: short trips and very long trips sit slightly below the straight line, while mid-range trips (3–5 km) bow slightly *above* it. Why? This city has a fast ring road—once Ben leaves congested downtown streets and merges onto the ring road, his speed picks up, so delivery time grows more slowly at longer distances. A straight line in $d$ cannot bend, yet we do not need a brand-new algorithm to curve it: simply add a squared-distance column $d^2$ to the table!

$$
\begin{aligned}
\widehat{y} &= w_1 d + w_2 d^2 + w_3\,\mathrm{rain} + w_4\,\mathrm{rush} \\
&\quad + w_5\,\mathrm{across} + w_6\,\mathrm{up} + b
\end{aligned}
$$

Notice the subtle beauty here: the prediction is **curved in distance $d$**, yet it remains **linear in the parameters $\mathbf{w}$**, so the loss bowl stays convex and the exact same least-squares and gradient-descent machinery solves it without changing a single line. Adding rain, rush hour, clock coordinates, and $d^2$ brings RMSE down to roughly **3.2 minutes**.

![Left panel shows four parallel curved delivery curves separating dry off-peak, dry rush (+1.4 min), rainy off-peak (+6.2 min), and rainy rush (+7.6 min); right panel contrasts a broken 0–23 linear hour axis with a 24-hour clock circle using sin and cos.](/images/notes/machine-learning/en/feature-engineering-columns.svg)

*Fig. 5 Adding $d^2$, weather flags, and circular clock coordinates lets a linear model curve with the ring road and wrap cleanly past midnight.*

### 4 Polynomial regression & overfitting: Why a zero training error can be a disaster

If adding $d^2$ helped the line follow the ring road, why stop at degree 2? Why not add $d^3, d^4,\dots,d^{15}$?

$$
\widehat{y} = b + w_1 x + w_2 x^2 + \cdots + w_D x^D
$$

Try fitting degree `1`, `2`, and `15` to the same twenty orders (Fig. 6, top):

- **Degree 1 (underfitting)**: too stiff to bend with the ring road; misses the middle hump systematically.
- **Degree 2 (balanced)**: bends gently along the ring road and stays calm between data points.
- **Degree 15 (overfitting)**: snakes dutifully through nearly every single dot on the training sheet, pushing training error almost to zero—yet look at the empty gaps between orders! At **3.0 km** the curve rockets toward **90 minutes**, and at **4.2 km** it plunges to **5 minutes**. It memorized the traffic-light luck of those twenty trips instead of learning how the city works.

The lesson is foundational: **training error only measures how well a model remembers the past; what we care about is generalization to orders it has never seen.**

To measure generalization honestly, before fitting a single model, lock a slice of historical orders in a drawer as a **held-out test set** (say, 20 fresh orders never touched during training). Now sweep polynomial degree $D$ from 1 to 15 and plot both curves side by side (Fig. 6, bottom):

- **Training RMSE** falls monotonically all the way to $D=15$—higher degree always buys more flexibility to chase the training dots.
- **Held-out test RMSE** follows a classic U-shape: it drops from $D=1$ to a sweet spot around **$D=2$ or $3$**, then climbs steadily and explodes past $D=11$ as wild inter-point wiggles punish every new order.

![Top row compares degree 1 (underfit), degree 2 (balanced), and degree 15 (overfit spiking to 90 min at 3 km and diving to 5 min at 4.2 km); bottom chart contrasts falling training RMSE against U-shaped held-out test RMSE.](/images/notes/machine-learning/en/polynomial-degrees-and-holdout-curve.svg)

*Fig. 6 Training error rewards memorization; only held-out data reveals when flexibility turns into wild guesswork between points.*

### 5 Regularization: Charging a fee for large weights (Ridge, Lasso, Elastic Net)

With a single distance column, you can spot $D=2$ by eye. Real spreadsheets have dozens of columns you can never plot at once. How do we let a model stay flexible while stopping it from thrashing between points?

Inspect the fitted weights of that wild degree-15 polynomial and the culprit jumps off the page: high-order terms explode into astronomical alternating numbers—$w_{11}$ alone hits roughly **$-1.81$ million**. Adjacent high-degree terms cancel each other with million-scale arithmetic right on top of the training dots; step half a kilometer away, the cancellation snaps, and the curve launches into space. (Note that weight magnitude also depends on units—switching kilometers to meters divides $w_{15}$ by $1000^{15}$ without moving the curve—so always keep feature scale in mind before penalizing weights.)

**Regularization** reins in those weights by adding a penalty bill to the loss function (controlled by a penalty strength $\lambda$, commonly written `alpha`, and typically leaving the intercept $b$ unpenalized). A weight is allowed to grow only if the fit improvement genuinely pays for its fee.

**Ridge regression (L2 regularization)** bills the sum of squared weights:

$$
L_{\mathrm{ridge}} = \frac{1}{n}\sum_{i=1}^{n}(\widehat{y}_i - y_i)^2 + \lambda\sum_{j=1}^{p} w_j^2
$$

Turn the $\lambda$ dial on the degree-15 model: at $\lambda=0$ it thrashes wildly; at **$\lambda=1$**, the largest weight collapses from nearly two million down to about **15**, decaying smoothly across higher powers as the curve settles calmly back onto the ring road; crank $\lambda$ up to **1,000** and every weight flattens toward zero, sliding back into underfitting.

**Lasso (L1 regularization)** bills the sum of absolute weights instead:

$$
L_{\mathrm{lasso}} = \frac{1}{n}\sum_{i=1}^{n}(\widehat{y}_i - y_i)^2 + \lambda\sum_{j=1}^{p} |w_j|
$$

The two penalties look similar, yet behave strikingly differently. Amy runs a clean experiment on the monthly ledger: keep the 6 genuine features (distance, $d^2$, rain, rush, and the two clock coordinates), then deliberately inject **6 pure-noise columns**—Ben's shoe size, moon phase, the customer's lucky number, pigeons on the kitchen roof, emoji count in the order notes, and the last digit of the phone number. Ordinary regression hands every absurd column a tiny nonzero weight by sheer sample coincidence; Ridge shrinks all six noise bars close to zero without ever killing them; **Lasso zeroes all six noise columns out completely**, performing automatic feature selection (Fig. 7, top right).

**Why does Lasso hit exact zero while Ridge almost never does?** Look at the penalty geometry near zero (Fig. 7, bottom right). Hold all other weights fixed and write the data-fit error for one weak weight as $g(w)$. Ridge's penalty $w^2$ has a smooth, flat bottom whose derivative $2\lambda w$ vanishes at $w=0$—so whenever $g'(0)$ is even slightly nonzero, nudging $w$ off zero still lowers total loss. Lasso's penalty $|w|$ has a **sharp V-corner** at zero whose slope jumps from $-\lambda$ on the left to $+\lambda$ on the right; as long as $|g'(0)| \le \lambda$, moving in *either* direction raises the penalty faster than it lowers the fit error, locking the optimum precisely at zero.

Check it on a concrete weak feature with $g(w) = (w - 0.04)^2$ and $\lambda = 0.1$:

$$
\begin{aligned}
w_{\mathrm{ridge}} &= \frac{0.04}{1 + 0.1} \approx 0.0364, \\
w_{\mathrm{lasso}} &= \max(0.04 - 0.1/2,\; 0) = 0
\end{aligned}
$$

Without penalty, the minimum sits at $0.04$; Ridge nudges it back to $0.0364$; Lasso's total slope is $-0.18$ on the left of zero and $+0.02$ on the right, pinning the minimum cleanly at zero.

![Left panels contrast unregularized million-scale weights against Ridge shrinking them to 15 and smoothing the degree-15 curve; right panels compare ordinary, Ridge, and Lasso weights across 6 real and 6 noise columns alongside L2's rounded bottom and L1's sharp V-corner.](/images/notes/machine-learning/en/overfitting-and-regularization.svg)

*Fig. 7 L2's smooth bottom shrinks weak weights without zeroing them; L1's sharp corner at zero sweeps irrelevant noise columns cleanly away.*

In practice, reach for Ridge when most columns carry real signal, Lasso when you suspect plenty of dead weight, and **Elastic Net** when you want both penalties working together:

$$
L_{\mathrm{EN}} = \mathrm{MSE} + \lambda_1\sum_{j=1}^{p}|w_j| + \lambda_2\sum_{j=1}^{p} w_j^2
$$

### 6 Cross-validation & hyperparameter search: Never let the test set do two jobs

Before training even begins, two dials sit on the table that must be set by hand: polynomial degree `degree` (1 to 15) and penalty strength `alpha` ($0, 0.001, 0.01, 0.1, 1, 10$). That gives $15 \times 6 = 90$ combinations.

Keep two words distinct. Numbers learned automatically from training data—like weights $\mathbf{w}$ and intercept $b$—are **parameters**. Settings chosen before training begins—like `degree`, $\lambda$, or `learning_rate`—are **hyperparameters**.

The tempting shortcut is to fit all 90 models on the training set, score every single one on the 20 held-out test orders, and crown the winner: degree 15 with $\lambda=1$ at an impressive **4.0 minutes**.

Do not trust that 4.0 minutes. Picking the best of 90 candidates on the test set is itself a hidden form of fitting—you quietly rewarded whichever setting happened to get lucky on those twenty trips (**overfitting to the test set**). Worse, you have burned your only untouched yardstick. Stick to one rule: **a test set can help you choose a model, or it can grade your final model, never both.**

**K-fold cross-validation** solves this cleanly (Fig. 8, left). Lock the final test set in a drawer and split only the training data into $K$ equal folds (commonly $K=5$). On round 1, fit on folds 2–5 and score on fold 1; on round 2, score on fold 2; cycle through all five so every training order serves as an examiner exactly once, and average the five scores for each candidate setting $h$:

$$
\begin{aligned}
\mathrm{CV}(h) &= \frac{1}{K}\sum_{k=1}^{K} s_k(h), \\
h^* &= \operatorname*{arg\,min}_{h\in\mathcal{H}}\mathrm{CV}(h)
\end{aligned}
$$

One easy bug to guard against: any preprocessing step such as scaling or feature selection must be fitted strictly inside each fold's 4-fold training split, never across the whole training set beforehand, or information leaks from the validation fold.

On this dataset, 5-fold cross-validation rejects the flashy degree-15 curve and chooses **degree 2 with $\lambda = 0.1$** (mean CV RMSE **4.2 minutes**). Refit that single winner on all training data, then—and only then—unlock the test drawer **once**. It reports **4.9 minutes**. Higher than the cheated 4.0, yes, yet genuinely trustworthy.

![Left panel illustrates 5-fold cross-validation choosing D=2 and λ=0.1 (CV 4.2 min) while keeping the test set locked for one final 4.9 min check; right panel contrasts 9-trial grid search missing a narrow peak on the important axis against random search testing 9 distinct values.](/images/notes/machine-learning/en/cv-and-hyperparameter-search.svg)

*Fig. 8 Left: choose hyperparameters inside the training set, open the test drawer once. Right: with 9 trials, random search explores the important axis three times as densely as a $3\times 3$ grid.*

When several hyperparameters pile up, three search strategies help spend your compute budget wisely:

- **Grid search**: tries every combination on a preset lattice. Ninety pairs $\times$ 5 folds already means **450 fits**; add one more 10-value knob and you jump to **4,500**. Worse (Bergstra & Bengio, 2012; Fig. 8, right), if only the horizontal knob truly matters, a 9-point $3\times 3$ grid tests just **3 unique values** along the important axis and easily straddles a narrow peak.
- **Random search**: draws 9 random combinations instead. Projecting them onto the important axis yields **9 distinct values**, giving you far better odds of hitting the peak for the exact same budget.
- **Bayesian optimization**: learns from every completed trial (Fig. 9). Fixing $D=15$ and tuning $\lambda$, start with **3 initial trials**. A Gaussian-process surrogate draws a guessed validation curve plus an **uncertainty band**—pinched tight at tested points, ballooning wide across unexplored gaps. Each new trial balances *exploiting* the current lowest valley against *exploring* wide uncertain regions. Trials 4 and 5 bracket the valley; trial 6 leaps left into a wide gap and rules it out; trial 7 nails the global valley floor (while the untested right slope honestly keeps its wide band).

![Left panel shows the Gaussian-process surrogate curve and wide uncertainty band after 3 initial trials; right panel shows trials 4–7 bracketing the minimum and probing the left gap while leaving the untested right slope uncertain.](/images/notes/machine-learning/en/bayesian-optimization-trials.svg)

*Fig. 9 Bayesian optimization alternates between sharpening the current valley and probing wide gaps of uncertainty—always scored on validation folds, never on the locked test set.*

### 7 Decision tree regression: Playing "twenty questions" with orders

Every model so far has been a weighted sum of columns. To bend around the ring road we had to invent $d^2$; to handle midnight we drew a clock. **Decision trees** speak an entirely different language: instead of a weighted formula, they build a flowchart of yes-or-no questions—"Is distance above 3.0 km? No $\to$ predict 14.5 minutes; Yes $\to$ predict 45.5 minutes." Plotted back on the scatter chart, the prediction becomes a flat **staircase**.

How does the algorithm discover that `3.0 km` is the best first question? Simply and greedily. Sort the 20 training orders by distance, creating **19 candidate split gaps** between adjacent points. For every candidate cut, split the orders into left and right groups $S_L, S_R$, predict each group with its own mean $\bar{y}_L, \bar{y}_R$, and compute the total sum of squared errors:

$$
\begin{aligned}
\widehat{y}(S) &= \frac{1}{|S|}\sum_{i\in S} y_i, \\
\mathrm{SSE}_{\mathrm{split}} &= \sum_{i\in S_L}(y_i - \bar{y}_L)^2 \\
&\quad + \sum_{i\in S_R}(y_i - \bar{y}_R)^2
\end{aligned}
$$

Plotting all 19 candidate cuts directly beneath the scatter plot (Fig. 10, bottom left) makes the choice unmistakable: before any split, total SSE is **5,394**; cutting at **$d = 3.0\text{ km}$** drops SSE straight to **589**, wiping out nearly 90% of the error in one stroke.

You can check that arithmetic on a napkin. The ten near orders sum to 145 minutes (mean 14.5); the ten far orders sum to 455 minutes (mean 45.5). Splitting the single 30-minute mean into those two group means alone saves

$$
\begin{aligned}
10(14.5-30)^2 &+ 10(45.5-30)^2 \\
&= 4{,}805
\end{aligned}
$$

Subtract 4,805 from 5,394 and you land cleanly on **589**. (Hold on to that identity—in Section 20, hierarchical clustering will run the exact same accounting in reverse.)

The tree then recurses inside each branch, always picking the single cut that trims the most SSE right now without revisiting earlier splits (**greedy training**).

Predicting a new **4.5 km** order simply walks the signposts (Fig. 10, top right): past 3.0 km? Yes (right). Past 7.0 km? No (left). Past 5.7 km? No (left)—landing in a leaf containing three historical trips of 40, 38, and 40 minutes, whose mean is $(40+38+40)/3 \approx 39.3$, so the app shows about **39 minutes**.

The hyperparameter `max_depth` caps how many questions the tree may ask (often paired with `min_samples_leaf` to prevent tiny leaves). Depth 1 yields a two-leaf stump; depth 3 produces 7 leaves; leave depth unrestricted on 20 distinct distances and the tree carves out 20 private leaves with zero training error. (If two orders share the exact same distance—say 35 and 45 minutes to the same building—no distance cut can separate them, so they share a leaf predicting 40.)

![Top left shows depth-1 and depth-3 staircases with the 3.0 km first cut; bottom left aligns the 19-split SSE curve plunging from 5,394 to 589 at 3.0 km; top right traces a 4.5 km order to a ~39 min leaf; bottom right shows an unrestricted 20-leaf jagged staircase.](/images/notes/machine-learning/en/decision-tree-splits.svg)

*Fig. 10 Scanning all 19 gaps, the single cut at $d = 3.0\text{ km}$ removes nearly 90% of squared error. Unchecked, a deep tree memorizes every individual order.*

Decision trees bring strengths linear models envy: readable rules, effortless nonlinear bends and feature interactions (for instance, splitting on rain first and then tailoring distance thresholds only inside the rainy branch), and complete immunity to feature scaling. Their single glaring weakness is **instability**—change a handful of orders and the whole tree can reorganize.


### 8 Bias and variance: Two dart players

Hand Ben the exact same delivery address, and ask him to estimate its duration five separate times using five different twenty-order ledgers. Compare his five estimates by asking two separate questions: first, **how far off is the average of his five guesses from the true average?** Second, **how wildly do his five guesses swing from one ledger to the next?** The first error is **bias** (unrelated to the intercept parameter $b$); the second is **variance**.

Step into an omniscient view for a moment. Suppose the city's true underlying relationship between distance and delivery time is a smooth curved function $f(x)$—say **37.5 minutes** at 4.0 km and **11.8 minutes** at 0.5 km—plus irreducible random noise $\varepsilon$ from traffic lights and sudden downpours that no distance column can ever foresee:

$$
y = f(x) + \varepsilon, \qquad \mathbb{E}[\varepsilon \mid x] = 0
$$

Because pure luck is unpredictable, $f(x)$ is the theoretical ceiling for any model. Now hold $f(x)$ fixed, draw **5 independent 20-order samples** from the same city, fit the same model family on each sample, and overlay all five fits (Fig. 11, top row):

- **Five straight lines**: almost stacked right on top of one another—rock-solid across samples. Yet a straight line cannot bend, so at 4.0 km all five lines reliably guess around **32 minutes** against a true value of **37.5**. That rigid, systematic miss is **high bias, low variance**—feeding ten thousand more orders will never bend a line.
- **Five unrestricted deep trees**: making almost no shape assumptions, each tree chases every red light in its particular sample. Look at **0.5 km** on the far left: across five draws, predictions jump anywhere from **8 to 23 minutes**. That sensitivity to sample luck is **low bias, high variance**—yet remarkably, averaging those five erratic trees lands right near the true curve.
- **Five quadratics**: flexible enough to follow the ring road without chasing single-trip noise, clustering tightly around $f(x)$.

The dartboards below (Fig. 11, bottom) make the tradeoff unforgettable. The left thrower lands a tight cluster in the upper-left corner—consistent, yet systematically off-center (**high bias, low variance**). The right thrower averages out dead center, yet individual darts scatter across the board (**low bias, high variance**).

Under squared error, expanding the expected prediction error of $\widehat{f}_D(x)$ across random training draws $D$ and fresh noise $\varepsilon$ kills the cross-terms cleanly and splits total error into three exact pieces:

$$
\begin{aligned}
&\mathbb{E}_{D,\varepsilon}\!\left[(Y - \widehat{f}_D(x))^2\right] \\
&= \underbrace{\bigl(\mathbb{E}_D[\widehat{f}_D(x)] - f(x)\bigr)^2}_{\mathrm{Bias}^2} \\
&\quad + \underbrace{\mathbb{E}_D\!\left[\bigl(\widehat{f}_D(x) - \mathbb{E}_D[\widehat{f}_D(x)]\bigr)^2\right]}_{\mathrm{Variance}} \\
&\quad + \underbrace{\operatorname{Var}(\varepsilon \mid x)}_{\mathrm{Noise}}
\end{aligned}
$$

The third term is irreducible noise; polynomial degree, regularization $\lambda$, and tree depth all steer the balance between the first two. Even better, those two words point directly to the next two tree ensembles:

- Deep trees are low-bias but noisy (**high variance**) $\to$ average many diverse deep trees together (**Random Forests**).
- Shallow trees are steady but coarse (**high bias**) $\to$ chain them sequentially so each new tree repairs what the earlier ones missed (**Gradient Boosting**).

![Top row overlays five independent sample fits for lines (consistently guessing ~32 vs true 37.5 at 4 km), quadratics, and deep trees (spanning 8 to 23 min at 0.5 km); bottom row shows two four-ring dartboards contrasting high bias and high variance.](/images/notes/machine-learning/en/bias-variance-five-draws.svg)

*Fig. 11 Bias measures how far off the average guess sits; variance measures how wildly guesses swing across training samples.*

### 9 Random forests: Bootstrapping rows and subsampling columns

Start by taming variance. A single deep tree wobbles because it memorizes the quirks of one sample. Combining many models by averaging their guesses is called an **ensemble**—like setting a jar of dumplings on the counter and asking a roomful of guests to guess the count: individuals overshoot or undershoot wildly, yet the group average is often eerily close.

In real life, Amy has only one 20-order sheet, not 200 independent datasets. **Bagging** (*bootstrap aggregating*) creates 200 slightly different training sets by sampling **20 orders with replacement** from the original 20: draw a ticket, copy it down, drop it back in the bowl, and repeat. In each **bootstrap sample**, some orders appear two or three times while roughly a third never get picked at all (the chance any given order misses all 20 draws is $(19/20)^{20} \approx 36\%$).

Fit one deep tree $T_k$ to each of the $B = 200$ bootstrap samples and average their predictions (or average predicted class probabilities for classification):

$$
\widehat{y}_{\mathrm{bag}}(x) = \frac{1}{B}\sum_{k=1}^{B} T_k(x)
$$

Because every tree saw a slightly different subset of trips, their random spikes point in different directions and cancel out. On the 20 orders, a single deep tree jumps by up to **17 minutes** between adjacent steps; averaging 200 trees keeps the prediction piecewise-constant (Fig. 12, bottom left), yet cuts the largest jump down to roughly **5.5 minutes**.

Now scale up to the **200 monthly orders** with all five features unlocked: distance, rain, rush, `across`, and `up`. A subtle snag appears: **distance is so dominant** that when every tree is allowed to inspect all five columns at the root, nearly all 200 trees ask the exact same opening question ("Is distance over 3 km?").

That similarity limits how much averaging can help. If each tree has variance $\sigma_T^2$ at $x$ and any two trees have average pairwise correlation $\rho$, the variance of their $B$-tree average is

$$
\operatorname{Var}(\bar{T}) = \sigma_T^2\!\left(\rho + \frac{1-\rho}{B}\right)
$$

Adding more trees (`n_estimators`, pushing $B \to \infty$) drives the second term $\frac{1-\rho}{B}$ to zero, yet leaves the floor $\rho\,\sigma_T^2$ untouched. If every tree tells the same story, two thousand trees will not fix it.

A **Random Forest** (Breiman, 2001) adds one crisp twist: **at every node split, each tree may consider only a random subset of columns** (controlled by `max_features`). Whenever distance is left out of that random draw, the tree is forced to split on time of day or rain instead. Across our 200 orders, roughly half the trees still start with distance while the rest open with clock coordinates or weather (Fig. 12, right). Pairwise correlation $\rho$ drops, letting the average cancel far more error—with `max_features` tuned by cross-validation to balance individual tree strength against diversity.

![Top left illustrates bootstrap sampling with replacement across 20 numbered tickets; bottom left compares a jagged single deep tree against a smooth 200-tree average staircase; right side contrasts correlated bagging roots against Random Forest subsampling columns.](/images/notes/machine-learning/en/bagging-and-random-forest.svg)

*Fig. 12 Bootstrapping rows varies which orders each tree sees; subsampling columns varies which questions it may ask, lowering the correlation floor $\rho\sigma_T^2$.*

### 10 Gradient boosting: Teaching the next tree to fix what the last one missed

Random forests average independent deep trees in parallel to cut variance. **Gradient boosting** (Friedman, 2001) goes the opposite way: it lines up **shallow trees in sequence**, asking each new tree to predict—and repair—the mistakes left behind by the combined team so far.

Watch it work on one real order from the sheet: **3.72 km**, actual delivery time **40 minutes**, using depth-1 stumps (one split per tree) with step size $\eta = 1$ starting from $F_0 = 0$:

- **Tree 1** cuts at 3.0 km and predicts **45.50 minutes** for far orders. Error left over (residual $r_1 = y - F_1$): **$40 - 45.50 = -5.50$ minutes**.
- **Tree 2** does not fit the raw delivery times; it fits the **residuals** of all twenty orders! On the segment containing our 3.72 km order, the mean residual is **$-1.57$ minutes**. Adding Tree 2 nudges the running total to $45.50 - 1.57 = \mathbf{43.93}$ minutes, shrinking the residual to **$-3.93$**.
- **Tree 3** fits the new residuals and subtracts another **$-1.57$**, bringing the prediction to **42.36 minutes** (or 42.37 without intermediate rounding) and leaving **$-2.36$**.

By 10 stumps, training RMSE falls to ~3 minutes; by 50 stumps, ~1 minute; by 100 stumps, ~0.6 minutes, predicting **39.9 minutes** for our 3.72 km order—though by then the model is already chasing noise.

To prevent each tree from overcorrecting, real implementations start from the constant mean $F_0 = \bar{y}$ and shrink every tree's contribution by a small **learning rate** $\eta$ (for instance $\eta = 0.05$):

$$
\begin{aligned}
r_{ik} &= y_i - F_{k-1}(x_i), \\
h_k &\text{ fits } r_{ik}, \\
F_k(x) &= F_{k-1}(x) + \eta\,h_k(x)
\end{aligned}
$$

Check the progression at $\eta = 0.05$ across `1, 10, 50, 200, 1000` trees (Fig. 13, bottom): 1 tree barely moves off the mean; 50 trees trace the smooth ring-road bend; 200 trees sit steady and clean; 1,000 trees begin chasing single-trip wiggles again. Smaller $\eta$ needs more trees (`n_estimators`), so tune `learning_rate`, `n_estimators`, and `max_depth` jointly via cross-validation.

**Why is it called *gradient* boosting?** Write the per-order squared loss as $\ell(y_i, F) = \tfrac{1}{2}(y_i - F)^2$ and take its negative derivative with respect to the current prediction $F$ (Fig. 13, top right):

$$
-\frac{\partial \ell(y_i, F)}{\partial F} = y_i - F
$$

The negative gradient *is* the residual! Fitting residuals is literally gradient descent performed in **function space** rather than weight space—and swapping in any other smooth loss (such as log loss for classification) simply replaces residuals with pseudo-residuals $-\partial\ell/\partial F$.

That simple additive idea powers modern systems like XGBoost (Chen & Guestrin, 2016): in a classic 2015 Kaggle survey, 17 of 29 winning solutions used XGBoost versus 11 using deep neural networks, and a 2022 benchmark comparing tree ensembles against deep learning on tabular datasets confirmed that boosted trees remain remarkably strong on medium-sized structured tables—automatically discovering bends like our city's ring road without hand-crafted $d^2$ columns.

![Top left traces the 3.72 km, 40 min order dropping from 45.50 to 43.93 to 42.36 across three residual stumps; top right shows how the negative derivative of squared loss equals the residual; bottom row shows GBDT at η=0.05 across 1, 10, 50, 200, and 1,000 trees.](/images/notes/machine-learning/en/gradient-boosting-residuals.svg)

*Fig. 13 Gradient boosting builds trees one after another along the negative gradient of the loss, steadily trimming bias until too many trees start memorizing noise.*

---

## 2 Classification: Will This Order Run Late? (Ideas 11–18)

Return to all **600 orders** on the city map. Instead of asking *how many minutes* an order will take, the kitchen screen asks a yes-or-no question: **will this order cross 40 minutes?** Label late orders $y = 1$ and on-time orders $y = 0$.

### 11 Logistic regression: Turning a linear score into a probability

What happens if you feed `0` and `1` straight into linear regression? For orders near the kitchen it spits out **$-31\%$**; for orders far across the river it spits out **$121\%$** (Fig. 14, left). Neither is a valid probability.

**Logistic regression** solves this in two steps. First compute an unbounded linear score $z$ from the coordinates `east` and `north`, then pass $z$ through the S-shaped **Sigmoid function** $\sigma(z)$ to squeeze $(-\infty, +\infty)$ smoothly into $(0, 1)$:

$$
\begin{aligned}
z &= w_1\,\mathrm{east} + w_2\,\mathrm{north} + b, \\
p &= \sigma(z) = \frac{1}{1 + e^{-z}}
\end{aligned}
$$

When $z = 0$, $p = 0.5$; the log-odds $\ln\frac{p}{1-p}$ equal $z$ directly. Setting a decision threshold at $p = 0.5$ produces a straight **decision boundary** $w_1\,\mathrm{east} + w_2\,\mathrm{north} + b = 0$.

To train $w_1, w_2, b$, squared error is replaced by **binary cross-entropy** (also called **log loss**):

$$
\begin{aligned}
L = -\frac{1}{n}\sum_{i=1}^{n}\Bigl[&y_i\log p_i \\
&+ (1 - y_i)\log(1 - p_i)\Bigr]
\end{aligned}
$$

For a truly late order ($y_i = 1$), the loss is simply $-\log p_i$ (Fig. 14, center). Confidently predicting $p = 0.99$ costs almost nothing (**0.01**); confidently guessing wrong at $p = 0.01$ triggers a stinging penalty of **4.6**—punishing overconfident blunders harshly. Even better, its gradient with respect to the score $z$ simplifies cleanly to $\frac{\partial \ell}{\partial z} = p - y$, so ordinary gradient descent works out of the box.

Running 4,000 gradient steps on the 600 orders lowers log loss from $\ln 2 \approx 0.693$ down to **0.575**, landing near $w_1 = 0.45,\; w_2 = -0.22,\; b = -0.43$. Yet look at the resulting map (Fig. 14, right): a single straight line can only slice the city in half. It separates downtown from the east-bank river reasonably well, yet leaves the entire southwestern suburbs stranded on the wrong side of the cut.

![Left panel contrasts linear regression overshooting (-31% to 121%) against the S-shaped Sigmoid curve; center shows log loss penalizing confident errors sharply; right shows the fitted linear boundary slicing diagonally across the city and missing the southwest suburbs.](/images/notes/machine-learning/en/logistic-sigmoid-logloss.svg)

*Fig. 14 Logistic regression maps a linear score through a Sigmoid to output calibrated probabilities—yet on raw coordinates, its 0.5 boundary is still one straight line.*

### 12 Support vector machines (SVM): Carving the widest possible street

Before bending the boundary, zoom in on a cleaner piece of the city: **429 orders** combining 321 on-time downtown trips and 107 late riverside trips (temporarily setting aside one anomalous on-time order sitting deep inside the east-bank late zone). Here, a straight line *can* separate the two classes perfectly—in fact, infinitely many straight lines can. Which one should we trust when tomorrow's orders arrive?

A **Support Vector Machine (SVM)** picks the line that leaves the **widest possible empty street (margin)** between the two groups (Fig. 15, left). Think of it as leaving maximum breathing room against measurement jitter: a line hugging downtown stays only **35 meters** from the nearest order, logistic regression leaves **164 meters**, while the maximum-margin SVM pushes the nearest order out to **278 meters** on either side (total street width **0.56 km**).

Look at the geometry of a straight line written with its **normal vector** $\mathbf{w} = (w_1, w_2)$:

$$
\begin{aligned}
f(\mathbf{x}) &= \mathbf{w}^{\mathsf T}\mathbf{x} + b \\
&= w_1 x_1 + w_2 x_2 + b = 0
\end{aligned}
$$

The vector $\mathbf{w}$ points strictly perpendicular to the line (rotating $\mathbf{w}$ rotates the boundary; shifting $b$ slides it). On this river slice, the hard-margin solution is $3.60\,\mathrm{east} + 0.03\,\mathrm{north} - 7.24 = 0$—nearly a pure vertical north–south line at $\mathrm{east} \approx 2.01\text{ km}$ (Fig. 15, right). Dividing $f(\mathbf{x})$ by $\|\mathbf{w}\|_2 = \sqrt{w_1^2 + w_2^2}$ gives the exact **signed geometric distance** from any order $\mathbf{x}$ to the boundary:

$$
\operatorname{dist}_{\pm}(\mathbf{x}, H) = \frac{\mathbf{w}^{\mathsf T}\mathbf{x} + b}{\|\mathbf{w}\|_2}
$$

Plug in the downtown order $(0.94,\, 1.38)$ and you get **$-1.06\text{ km}$** (1.06 km west of the line); plug in $(3.16,\, 3.57)$ across the river and you get **$+1.18\text{ km}$**.

Encode the two classes as $y_i \in \{-1, +1\}$ and scale $\mathbf{w}, b$ so the two curbs of the street sit at $f(\mathbf{x}) = +1$ and $f(\mathbf{x}) = -1$. Every correctly placed order outside the street satisfies $y_i(\mathbf{w}^{\mathsf T}\mathbf{x}_i + b) \ge 1$, and the total street width is exactly $\frac{2}{\|\mathbf{w}\|_2}$. Maximizing width is therefore identical to minimizing $\frac{1}{2}\|\mathbf{w}\|_2^2$:

$$
\begin{aligned}
\min_{\mathbf{w}, b}\;&\frac{1}{2}\|\mathbf{w}\|_2^2 \\
\text{s.t.}\;&y_i(\mathbf{w}^{\mathsf T}\mathbf{x}_i + b) \ge 1 \quad (i = 1,\dots,n)
\end{aligned}
$$

Notice something striking: out of 428 orders, only the **3 orders touching the two curbs** actually hold the street in place. Move any order safely behind the curbs and the street does not budge a millimeter. Those few load-bearing orders are the **support vectors**.

![Left panel compares three linear separators—35 m, logistic 164 m, and SVM's 278 m half-margin (0.56 km street) propped up by 3 support vectors; right panel shows the vertical river boundary east ≈ 2.01, perpendicular normal vector w=(3.60, 0.03), and signed distances to three real orders.](/images/notes/machine-learning/en/svm-hard-margin-geometry.svg)

*Fig. 15 Hard-margin SVM maximizes the street width $2/\|\mathbf{w}\|_2$. Only the three orders resting directly on the curbs determine the line.*

Now put that 1 anomalous on-time order back into the east-bank late zone—640 meters on the wrong side of the river. Suddenly **no straight line can separate the data cleanly**, and hard-margin SVM has no solution.

**Soft-margin SVM** resolves this by allowing orders to step onto the street—or even cross it—while charging them **hinge loss** (Fig. 16, top left):

$$
\ell_i = \max\!\bigl(0,\; 1 - y_i f(\mathbf{x}_i)\bigr)
$$

Any order safely behind its own curb ($y_i f(\mathbf{x}_i) \ge 1$) pays **exact zero** (unlike log loss, which never quite reaches zero). Stepping inside the street costs between `0` and `1`; landing on the wrong side costs more than `1`. Combine the wide-street reward with the total violation bill, weighted by hyperparameter **`C`**:

$$
\begin{aligned}
L(\mathbf{w}, b) &= \frac{1}{2}\|\mathbf{w}\|_2^2 \\
&\quad + C\sum_{i=1}^{n}\max\!\bigl(0,\; 1 - y_i f(\mathbf{x}_i)\bigr)
\end{aligned}
$$

With $C = 1$, keeping the old narrow hard-margin line would cost **9.77** once the outlier returns; letting the street widen to **0.81 km** drops total objective down to **6.99**, supported by **11 support vectors** (2 on the curbs, 8 inside the street, and 1 across on the wrong side).

Sweeping `C` tunes the balance between street width and strictness (Fig. 16, bottom): **`C = 0.01`** favors a wide, forgiving **2.4 km** street; **`C = 1`** gives a balanced **0.81 km** street; **`C = 100`** punishes violations harshly, squeezing back to a tight **0.56 km** street.

![Top left compares log loss against hinge loss reaching exact zero outside the curb; top right summarizes how softening the margin drops total objective from 9.77 to 6.99 with 11 support vectors; bottom row contrasts street width across C=0.01, 1, and 100.](/images/notes/machine-learning/en/svm-soft-margin-and-c-sweep.svg)

*Fig. 16 Because hinge loss hits exact zero behind the curbs, only the handful of orders on the curbs, inside the street, or across the line act as support vectors.*

### 13 The kernel trick: Measuring similarity without building massive columns

Soft-margin linear SVM handles the river nicely, yet once all 600 city orders return, downtown's on-time zone is surrounded on all four sides—no straight cut can enclose an island.

Borrow the trick we used in Section 4: lift every 2D map point $(x_1, x_2)$ up into 3D by adding squared distance from the kitchen as a third height coordinate:

$$
\begin{aligned}
z &= x_1^2 + x_2^2, \\
\phi(\mathbf{x}) &= \bigl(x_1,\; x_2,\; x_1^2 + x_2^2\bigr)
\end{aligned}
$$

The flat city map curls into a **3D parabolic bowl** (Fig. 17, top left): downtown's on-time trips sink into the bottom, while outer rings and east-bank apartments climb the rim. Slice straight across the bowl's waist with one ordinary flat plane $w_1 x_1 + w_2 x_2 + w_3 z + b = 0$, project the intersection back down onto the map, and you obtain a closed loop hugging downtown and the west bank of the river!

Explicitly inventing new columns works for 3D, yet breaks down when complex shapes need thousands—or infinitely many—features. The rescue lies in a remarkable property of SVM's dual formulation: **the algorithm never needs the explicit lifted coordinates $\phi(\mathbf{x})$ at all; it only ever needs pairwise dot products $\phi(\mathbf{a})^{\mathsf T}\phi(\mathbf{b})$.**

Check our 3D bowl directly:

$$
\begin{aligned}
K(\mathbf{a}, \mathbf{b}) &= \phi(\mathbf{a})^{\mathsf T}\phi(\mathbf{b}) \\
&= a_1 b_1 + a_2 b_2 \\
&\quad + (a_1^2 + a_2^2)(b_1^2 + b_2^2)
\end{aligned}
$$

Using only the original 2D coordinates, the **kernel function** $K(\mathbf{a}, \mathbf{b})$ computes the high-dimensional dot product in one shot—the famous **kernel trick**.

![Top left lifts the 2D city map into a 3D parabolic bowl cut by a flat plane whose projection wraps downtown west of the river; right panels show 3D score surfaces for Linear, Polynomial, Sigmoid, and RBF kernels.](/images/notes/machine-learning/en/kernel-bowl-and-four-surfaces.svg)

*Fig. 17 A flat slice through a lifted surface projects back to a closed loop; swapping kernels reshapes the entire 3D score landscape.*

Different kernels sculpt different 3D score landscapes (Fig. 17, right):

- **Linear kernel** $K(\mathbf{a}, \mathbf{b}) = \mathbf{a}^{\mathsf T}\mathbf{b}$: flat tilted plane $\to$ straight boundary.
- **Polynomial kernel** $K(\mathbf{a}, \mathbf{b}) = (\gamma\,\mathbf{a}^{\mathsf T}\mathbf{b} + r)^d$ (e.g., $(\mathbf{a}\cdot\mathbf{b}+1)^2$): bowl or saddle $\to$ circles, ellipses, or curves.
- **Sigmoid kernel** $K(\mathbf{a}, \mathbf{b}) = \tanh(\gamma\,\mathbf{a}^{\mathsf T}\mathbf{b} + r)$: S-shaped ramp that struggles to wrap a closed loop.
- **RBF (Gaussian) kernel**: measures similarity directly from Euclidean distance $d = \|\mathbf{a} - \mathbf{b}\|_2$:

$$
K(\mathbf{a}, \mathbf{b}) = \exp\!\left(-\gamma\,\|\mathbf{a} - \mathbf{b}\|_2^2\right),\quad \gamma > 0
$$

With $\gamma = 0.5$ (Fig. 18, top left), two identical addresses have similarity **1.00**; 1 km apart drops to **0.61**; 2 km drops to **0.14**; 3 km practically vanishes (**0.01**). An RBF SVM places a positive **hill** on every late support vector and digs a negative **pit** on every on-time support vector, summing their learned heights $h_i = \alpha_i y_i$ plus an offset $b$:

$$
\begin{aligned}
f(\mathbf{x}) &= \sum_{i\in\mathrm{SV}} h_i\,K(\mathbf{x}_i, \mathbf{x}) + b \\
&= \sum_{i\in\mathrm{SV}} \alpha_i y_i\,K(\mathbf{x}_i, \mathbf{x}) + b
\end{aligned}
$$

Above sea level ($f > 0$) predicts late; below predicts on time. Across all 600 orders ($600\times 600 = 360{,}000$ kernel pairs), hinge sparsity zeros out 491 orders completely, leaving **109 support vectors** (68 hills, 41 pits, with 38 hitting the cap $C = 1$) that smoothly wrap downtown and track the north–south riverbank.

Hyperparameter **`gamma`** controls how wide each hill is (Fig. 18, bottom): **`0.05`** blurs hills into a blunt shape (high bias); **`0.5`** tracks the loop and riverbank cleanly; **`5`** grows extra pouches around stray dots; **`50`** shrinks hills into needles, shattering the map into tiny islands (high variance).

![Top left plots RBF similarity decaying from 1.00 to 0.01 at γ=0.5; top right shows 68 hills minus 41 pits sliced at f=0; bottom row tracks real RBF boundaries across γ=0.05, 0.5, 5, and 50 on the north-south river map.](/images/notes/machine-learning/en/rbf-hills-and-gamma-sweep.svg)

*Fig. 18 Small $\gamma$ makes broad, blunt hills; huge $\gamma$ shatters the map into pinprick islands. Tune $(C, \gamma)$ together with cross-validation after scaling features.*

**Why is the RBF kernel said to live in infinite dimensions?** Expand the 1D case at $\gamma = \tfrac{1}{2}$ with the exponential Taylor series:

$$
\begin{aligned}
K(x, x') &= e^{-\frac{1}{2}(x - x')^2} \\
&= e^{-x^2/2}\,e^{-x'^2/2}\,e^{x x'} \\
&= \sum_{k=0}^{\infty}\!\left(e^{-x^2/2}\frac{x^k}{\sqrt{k!}}\right) \\
&\qquad\times\left(e^{-x'^2/2}\frac{x'^k}{\sqrt{k!}}\right)
\end{aligned}
$$

Each term defines coordinate $\phi_k(x) = e^{-x^2/2}x^k/\sqrt{k!}$ across every non-negative integer $k$—an infinite-dimensional dot product evaluated in one single exponential. Following the classic SVM guide by Hsu, Chang, and Lin, start with feature scaling plus an RBF kernel tuned over $(C, \gamma)$ on datasets of a few thousand rows; switch to linear models on very high-dimensional sparse text; and once datasets climb into tens or hundreds of thousands of rows, the $O(n^2)$ kernel matrix pushes you toward linear models, tree ensembles, or neural networks.

### 14 K-nearest neighbors & feature scaling: Bringing the whole book to the exam

After gradients, margins, and kernels, **K-nearest neighbors (KNN)** feels refreshingly simple: it performs virtually **no training at all**.

If earlier models study beforehand and walk into the exam with a compact formula, KNN lugs the entire oversized textbook straight into the exam room. It stores every historical order untouched; when a new order arrives, it measures Euclidean distance to all stored orders, grabs the $k$ closest neighbors $N_k(\mathbf{x})$, and lets them vote:

$$
\begin{aligned}
d(\mathbf{x}, \mathbf{x}_i) &= \sqrt{\sum_{j=1}^{p}(x_j - x_{ij})^2}, \\
\widehat{y} &= \operatorname*{arg\,max}_{c}\sum_{i\in N_k(\mathbf{x})}\mathbf{1}(y_i = c)
\end{aligned}
$$

Because all work happens at query time, KNN is called a **lazy learner** (instance-based learning).

![A student struggles to carry a comically huge textbook toward an empty exam desk, illustrating KNN's lazy learning style of memorizing raw history instead of summarizing rules ahead of time.](/images/notes/machine-learning/open-book-exam-student.webp)

*Bringing the whole textbook to the exam: zero training time, paid back at every prediction.*

In Fig. 19 (top left), setting $k = 15$ circles the 15 closest past orders around a new ticket: **11 late, 4 on time** (73% late), so KNN predicts late.

Note that $k$ is not the only hyperparameter: the **distance metric** (Euclidean vs. Manhattan) and **vote weighting** (uniform vs. inverse distance $1/d$) can flip close calls too. Suppose a bridge-side order has 2 on-time neighbors just 0.1 km away and 3 late neighbors 0.8 km away. Uniform voting calls it late 3–2; weighting by $1/d$ gives the two close neighbors weight $10 + 10 = 20$ against $3\times 1.25 = 3.75$ for the three farther ones, flipping the decision to on time.

Sweeping $k$ replays the bias–variance curve across the city map (Fig. 19, middle): **`k = 1`** carves jagged islands around every single noisy order (high variance); **`k = 5`** and **`k = 15`** smooth out a clean coastline hugging downtown and the riverbank; **`k = 100`** and **`k = 200`** average over half the city, swallowing the suburbs whole (high bias).

Yet KNN hides one classic trap: **feature scaling**. Suppose Amy adds the order's price—stored in **cents** (1,200 to 4,800)—as a third column alongside `east` and `north` in kilometers:

$$
\begin{aligned}
d^2 &= (\Delta\mathrm{east})^2 + (\Delta\mathrm{north})^2 \\
&\quad + (\Delta\mathrm{total})^2
\end{aligned}
$$

Two addresses 5 km apart contribute $5^2 = \mathbf{25}$; two bills differing by just three dollars (300 cents) contribute $300^2 = \mathbf{90{,}000}$! Price completely swamps geography, flattening the 3D spherical neighborhood into a horizontal pancake slice across the entire city (Fig. 19, bottom left). Without scaling, the mean geographic distance to the 15 "nearest" neighbors balloons to **2.7 km**!

The remedy is **standardization**: estimate each column's training mean $\mu_j$ and standard deviation $s_j$ (dropping or skipping any constant column with $s_j = 0$, and fitting strictly inside each training fold):

$$
z_j = \frac{x_j - \mu_j}{s_j}
$$

Once all three columns share mean 0 and standard deviation 1, the neighborhood snaps back into a balanced sphere and mean geographic distance shrinks right back to **0.9 km** (Fig. 19, bottom right). Keep in mind that scaling is a choice about what distance means: when two columns are already both in kilometers and you want physical distance, dividing them by different standard deviations would distort a circle into an ellipse. Also remember that scaling matters for regularized regression, gradient descent, RBF SVM, K-means, PCA, and neural networks—whereas trees and tree ensembles are naturally invariant to monotonic scaling.

![Top panel shows k=15 voting (11 late, 4 on time); middle row sweeps k=1, 5, 15, 100, 200 across the north-south river city map; bottom panel contrasts unscaled price-in-cents slicing across the city (mean neighbor distance 2.7 km) against standardized spherical neighborhoods (0.9 km).](/images/notes/machine-learning/en/knn-k-sweep-and-scaling.svg)

*Fig. 19 KNN adapts to any coastline without assuming a global equation—yet without standardized units, one large-scale column hijacks every distance calculation.*

### 15 Naive Bayes & a gallery of six classifiers

What if we do not even have map coordinates—only three simple checkboxes per order: **far** ($>6\text{ km}$), **across the river** (east bank), and **raining**?

**Naive Bayes** turns classification into fast, elementary counting. Across the 600 orders (255 late, 345 on time), tally how often each fact appears within each class (Fig. 20, top):

- **Far ($>6\text{ km}$)**: 123/255 (~48%) of late orders, versus just 7/345 (~2%) of on-time orders—a strong clue.
- **Across the river**: 188/255 (~74%) of late orders (leaving 67/255 on the west bank), versus only 5/345 of on-time orders (340/345 on the west bank)—an even stronger clue.
- **Raining**: 59/255 (~23%) of late orders and 79/345 (~23%) of on-time orders—nearly identical, offering little separation on its own.

Now score a new order that is **far, on the west bank (not across), and raining**. Bayes' rule writes $P(c \mid \mathbf{x}) = \frac{P(c)P(\mathbf{x}\mid c)}{P(\mathbf{x})}$. Counting exact joint combinations fails as soon as tables grow to dozens of columns, so Naive Bayes makes one bold simplifying assumption: **conditioned on the class $c$, all features are independent**, letting us simply multiply individual proportions:

$$
\begin{aligned}
S_c &= P(c)\prod_{j=1}^{p} P(x_j \mid c), \\
P(c \mid \mathbf{x}) &= \frac{S_c}{\sum_{c'} S_{c'}}
\end{aligned}
$$

Plug in the three counts (Fig. 20, bottom):

$$
\begin{aligned}
S_{\mathrm{late}} &= \frac{255}{600}\times\frac{123}{255}\times\frac{67}{255}\times\frac{59}{255} \\
&\approx 0.0125, \\
S_{\mathrm{on\ time}} &= \frac{345}{600}\times\frac{7}{345}\times\frac{340}{345}\times\frac{79}{345} \\
&\approx 0.0026
\end{aligned}
$$

The late score outweighs the on-time score by nearly five to one; normalizing gives **83% late, 17% on time**.

Why is it called *naive*? Because in our city, "far" and "not across the river" are *not* independent—together they point straight at the southwestern suburbs or northern edge. Check the raw ledger: all **17** historical orders matching those three facts were late (100% empirically, not 83%). Even though broken independence distorts the raw probability number, the ranking still puts late comfortably on top, so the classification decision comes out right. In practice (such as spam filters counting words like `free` or `winner`), add **Laplace smoothing** so a zero count never wipes out an entire product, and sum **log probabilities** to prevent floating-point underflow.

![Top bar charts tally far, across-river, and rain rates across 255 late and 345 on-time orders; bottom panel multiplies proportions for a far, west-bank, rainy order to obtain 83% late while noting that all 17 matching historical orders ran late.](/images/notes/machine-learning/en/naive-bayes-counts-and-products.svg)

*Fig. 20 Naive Bayes replaces sparse joint counts with fast per-column products; probabilities can drift when features correlate, yet class rankings often hold firm.*

We have now tested **six distinct classifiers** on the exact same north–south river city. Line them up side by side—each showing its 2D decision map on the left and its 3D score surface on the right (Fig. 21):

- **Logistic regression** and **linear SVM** both draw flat tilted planes $\to$ straight cuts (differing in log loss vs. wide-street hinge loss).
- **$d^2$ polynomial SVM** bends the score surface into a parabolic bowl $\to$ a clean circle; **RBF SVM** stacks local hills and pits $\to$ a fluid boundary tracking both downtown and the riverbank.
- **KNN ($k=15$)** builds a local voting terrain without any global formula.
- **Naive Bayes** tiles the city into crisp blocks based on discrete feature bins.

Choosing a classifier is never about picking the fanciest name—it is about matching the model's allowed surface geometry to the true shape of your data.

![Six-panel gallery pairing the 2D city decision boundary and 3D score surface for Logistic Regression, Linear SVM, d^2 Kernel SVM, RBF Kernel SVM, KNN (k=15), and Naive Bayes.](/images/notes/machine-learning/en/classifier-gallery-and-surfaces.svg)

*Fig. 21 Six classifiers, six score landscapes. Every 2D boundary on the left is simply the zero-level (or 0.5-probability) coastline of the 3D surface on the right.*

### 16 Class imbalance: When 99.1% accuracy catches nothing

Once delivery estimates and late warnings were running smoothly, Amy ran into a new headache: **fraudulent refund claims**. Some customers received hot dumplings, then tapped "never delivered" in the app and asked for a full refund.

Amy pulls **20,000 past refund records** for training and locks away **5,000 claims from the following month** as a test set. Start with two plain features: the horizontal axis is **account age in days** (from a few days to several thousand, spread on a log scale), and the vertical axis is **refund requests in the past month** (0 to 6).

But this table differs from the 600 delivery orders in one crucial way: **the two classes are wildly uneven**. Only **210** of the 20,000 training records are fraud (**1.05%**); the other **19,790** are honest claims. In the 5,000-claim test set, only **43** are fraud (**0.86%**). This is **class imbalance**.

First, the classic trap. Suppose someone writes a lazy "model" that ignores both columns and approves every claim as honest (Fig. 22, left). On the 5,000 test claims its accuracy is

$$
\mathrm{Accuracy} = \frac{4{,}957}{5{,}000} = 99.14\%
$$

The dashboard looks golden, yet **none of the 43 frauds is caught**. For rare events—fraud, disease screening, equipment failure—overall accuracy is a broken ruler: simply siding with the majority buys ninety-nine points for free.

Now train a **plain logistic regression** with default threshold $t = 0.5$ (Fig. 22, center). It sees the high-risk upper-left corner—new accounts filing refunds often—and catches **19** frauds in the 5,000 test claims, while flagging **11** honest customers. Not bad, yet **24** frauds slip through. Why is it so timid? Look back at binary cross-entropy: honest claims outnumber fake ones **94 to 1**, so every step that moves the boundary right to catch one more fraud drags a crowd of honest claims into the loss. To lower the average loss, it retreats.

Two direct fixes.

The first is **class weighting**. Multiply each sample by a weight $\omega_i$: 1 for honest claims, and roughly $19{,}790/210 \approx 94$ for each fraud (the idea behind `class_weight="balanced"`):

$$
\begin{aligned}
L = -\frac{1}{n}\sum_{i=1}^{n}\omega_i\Bigl[&y_i\log p_i \\
&+ (1 - y_i)\log(1 - p_i)\Bigr]
\end{aligned}
$$

The model is told, in effect, that missing one fraud costs as much as misjudging 94 honest claims. After reweighting (Fig. 22, right), the boundary retreats far down and to the right, catching **all 43 frauds (43/43)**—and pulling **259** honest claims into the review pile.

One subtlety is easy to miss: **the 94× weighted model's output is no longer a calibrated fraud probability.** Scaling the positive-class loss by 94 is equivalent to adding a constant shift $\ln(94) \approx 4.54$ to the log-odds. When the weighted model reports **0.50** (log-odds 0), removing that shift leaves true log-odds $-\ln(94)$, which corresponds to a real fraud probability of

$$
p_{\mathrm{real}} = \frac{1}{1+94} \approx 1.05\%.
$$

So cutting at 0.5 on the weighted model really means "flag any claim whose true fraud probability exceeds about 1%." It catches every fraud by lowering the bar drastically, not because half of those 259 honest customers are secretly fraudsters.

The second fix is **oversampling** (more broadly, **resampling**): leave the loss alone and copy each of the 210 fraud records about 94 times in the training set so the classes are roughly even. Linear logistic regression then learns a boundary that almost exactly overlaps the 94× weighted one, again catching 43 and raising 259 false alarms—counting a sample 94 times and multiplying its loss by 94 are the same arithmetic. (The opposite fix, undersampling the majority class, throws away too much honest data.)

Either way, one rule is non-negotiable: **resampling belongs strictly inside the training folds; validation and test sets must keep the real ~1% prevalence.** Duplicate the test set into a 50/50 split and the reported false-alarm rate shrinks almost a hundredfold—until launch day, when the support line melts.

![Three panels over the 5,000-claim test set (log account age versus recent refunds): predicting all honest reaches 99.14% accuracy with 0 of 43 frauds caught; plain logistic regression catches 19, misses 24, and raises 11 false alarms; 94× weighting or oversampling catches all 43 at the cost of 259 false alarms.](/images/notes/machine-learning/en/imbalance-weights-and-resampling.svg)

*Fig. 22 With under 1% fraud, predicting "honest" for everyone already scores 99.14%; class weights or training-time oversampling catch every fraud, at the cost of flagging 259 honest customers.*

### 17 Precision, recall, and F1: Two kinds of mistakes, two separate ledgers

Comparing the plain model (caught 19, missed 24, 11 false alarms) with the weighted one (caught 43, missed 0, 259 false alarms), which is better? Accuracy alone cannot settle it, because classifiers make **two fundamentally different mistakes**.

Call a real fraud a **positive** and a raised alarm a positive prediction. The 5,000 test claims fall into a four-cell **confusion matrix** (Fig. 23, top):

- **True positive (TP)**: a real fraud correctly flagged.
- **False negative (FN)**: a real fraud let through (**missed fraud**).
- **False positive (FP)**: an honest customer wrongly flagged (**false alarm**).
- **True negative (TN)**: an honest customer cleared.

On the 5,000 claims: plain logistic regression raises **30 alarms** (TP = 19, FP = 11), misses **24** (FN), and clears 4,946 (TN); the 94× weighted model raises **302 alarms** (TP = 43, FP = 259), misses **0**, and clears 4,698.

Two rulers follow directly—**precision** and **recall**:

$$
\begin{aligned}
\mathrm{Precision} &= \frac{TP}{TP+FP}, \\
\mathrm{Recall} &= \frac{TP}{TP+FN}.
\end{aligned}
$$

- **Precision** asks: of the alarms raised, how many are real? The plain model hits $19/30 \approx 63\%$; the weighted model drops to $43/302 \approx 14\%$—six of every seven alarms accuse an honest customer.
- **Recall** asks: of the 43 real frauds, how many were caught? The plain model catches $19/43 \approx 44\%$; the weighted model gets $43/43 = 100\%$.

Precision and recall sit on opposite ends of a see-saw: raise the alarm bar and precision climbs while recall falls; lower it and recall reaches the ceiling while precision drops.

To summarize both in one number, the usual choice is the **F1 score**, the harmonic mean of precision and recall:

$$
\begin{aligned}
F_1 &= \frac{2\,\mathrm{Precision}\cdot\mathrm{Recall}}{\mathrm{Precision}+\mathrm{Recall}} \\
&= \frac{2TP}{2TP+FP+FN}.
\end{aligned}
$$

Why harmonic rather than ordinary average? Consider a timid model that raises four alarms a month, all correct: $P=1.0$, $R=0.1$. The arithmetic mean generously says 0.55; the harmonic mean says $F_1 = \frac{2\times 1\times 0.1}{1.1}\approx \mathbf{0.18}$. One weak leg collapses the score, so no model can hide a lopsided tradeoff. Here the plain model's F1 is about **0.52**, while the weighted model falls to **0.25** because its precision is so low.

So should the higher-F1 plain model win? **Not necessarily.** F1 treats one miss and one false alarm as roughly equally bad, but real businesses rarely do. With the same test numbers, let a missed fraud cost $c_{\mathrm{FN}}$ and a false alarm cost $c_{\mathrm{FP}}$ (manual review plus goodwill):

$$
\begin{aligned}
\mathrm{Cost}_{\mathrm{plain}} &= 24\,c_{\mathrm{FN}} + 11\,c_{\mathrm{FP}}, \\
\mathrm{Cost}_{\mathrm{weighted}} &= 0\,c_{\mathrm{FN}} + 259\,c_{\mathrm{FP}}.
\end{aligned}
$$

Setting them equal gives the break-even point:

$$
\frac{c_{\mathrm{FN}}}{c_{\mathrm{FP}}} = \frac{259 - 11}{24 - 0} = \frac{248}{24} \approx 10.3.
$$

If a fake refund costs 18 yuan and annoying a loyal customer costs 5 yuan (a ratio of 3.6, left of 10.3), the plain model is cheaper—we should favor precision. If a missed fraud costs more than **10.3×** a false alarm—as in large fraud or missed disease screening—the weighted model wins and recall should dominate. Keep two numbers separate: the **94×** from Section 16 is a **training weight** that compensates for class frequencies; the **10.3×** here is a **business cost threshold** for deployment.

![Two 4-cell confusion matrices on the same 5,000 claims: plain model with 30 flags (19 caught, 24 missed, 11 false alarms) and 94× weighted model with 302 flags (all 43 caught, 259 false alarms), plus precision, recall, F1, and a cost line chart crossing at a 10.3 cost ratio.](/images/notes/machine-learning/en/confusion-matrices-and-f1.svg)

*Fig. 23 Precision measures how trustworthy an alarm is; recall measures how many frauds are caught; F1 punishes a lopsided score—yet real decisions return to the relative cost of misses and false alarms.*

### 18 ROC curves and AUC: Separate ranking from where you draw the line

One question was left hanging in Section 17: precision, recall, and F1 all depend on the single cut $t = 0.5$. But logistic regression outputs a continuous score from 0 to 1; why must we cut at 0.5? Lower the threshold and the plain model can catch more frauds too.

To judge a model's **ability to rank frauds ahead of honest claims** independently of any threshold, we use the **ROC curve** (Receiver Operating Characteristic) and the area beneath it, **AUC** (Area Under the Curve).

Picture the construction (Fig. 24, left and center). Sort the 5,000 claims by model score from high to low, and use a horizontal threshold ruler $t$ that slides from $t=1$ at the top to $t=0$ at the bottom. Everything above the ruler is flagged, everything below is cleared. After each claim crossed, record two proportions:

$$
\begin{aligned}
\mathrm{TPR}(t) &= \frac{TP(t)}{TP(t)+FN(t)}, \\
\mathrm{FPR}(t) &= \frac{FP(t)}{FP(t)+TN(t)}.
\end{aligned}
$$

The vertical axis is the **true positive rate** (recall—how many real frauds are caught); the horizontal axis is the **false positive rate** (the share of honest claims wrongly flagged).

- At the very top ($t=1$), nothing is flagged and the curve starts at $(0,0)$.
- When the ruler passes a fraud, the curve rises one step; when it passes an honest claim, the curve moves right one step.
- At the bottom ($t=0$), everything is flagged and the curve ends at $(1,1)$.

A perfect model stacks all 43 frauds on top: the curve jumps from $(0,0)$ to $(0,1)$, then runs along the top edge to $(1,1)$, enclosing **AUC = 1**. A coin-flip model mixes the classes uniformly, follows the 45° diagonal, and encloses **AUC = 0.5**.

A five-claim example removes the mystery from AUC (Fig. 24, right). Suppose two frauds ($F$) and three honest claims ($H$) rank, high to low, as **F, H, F, H, H**. Each fraud moves the curve up $1/2$; each honest claim moves it right $1/3$. It rises half a unit, shifts right a third, rises to the top, then shifts right twice—so the staircase area is

$$
\frac{1}{2}\times\frac{1}{3} + 1\times\frac{2}{3} = \frac{5}{6} \approx 0.833.
$$

Count the other way (Fawcett, 2006): the two frauds and three honest claims form $2\times 3 = 6$ cross-class pairs. How many pairs have the fraud scored higher? The first fraud beats all three honest claims; the second beats the last two but loses to the first—**5 pairs**, and $5/6 \approx 0.833$.

That is AUC's most useful probability reading: pick a random fraud with score $s_+$ and a random honest claim with score $s_-$; AUC is the probability the model ranks the fraud higher (ties count half):

$$
\begin{aligned}
\mathrm{AUC} &= \int_0^1 \mathrm{TPR}(u)\,\mathrm{d}u \\
&= P(s_+ > s_-) + \frac{1}{2}P(s_+ = s_-).
\end{aligned}
$$

So AUC = **0.992** does not mean 99.2% accuracy; it means that in 99.2% of random fraud-vs-honest pairs, the fraud scores higher. The misranking rate is only **0.8%**.

![Left: 5,000 claims sorted vertically by score with a threshold ruler sweeping down; center: the full ROC curve and shaded AUC; right: a five-claim staircase area of 5/6 and 5 wins out of 6 cross-class pairs, illustrating AUC's ranking-probability meaning.](/images/notes/machine-learning/en/imbalance-spotlight.svg)

*Fig. 24 Sweep the threshold from high to low: step up at a fraud, right at an honest claim. The area under the curve is exactly the probability that a random fraud outranks a random honest claim.*

With a threshold-free ruler in hand, two things become clear (Fig. 25).

First, **how much each feature helps**. Keeping both account age and recent refunds gives AUC **0.992** (misranking **0.8%**); dropping account age and scoring on refund count alone drops AUC to **0.92**. That sounds like a small difference until you compare error rates: from 0.8% to 8%, a **tenfold** increase. Account age is the sharpest clue for catching batch fake accounts.

Second, **the real gap between the plain and 94× weighted models**. Plot both on the low-false-alarm ROC zoom (Fig. 25, right, with FPR expanded to 0%–6%). Surprisingly, **the two ROC curves lie almost on top of each other, both with AUC ≈ 0.992.** Their ranking ability is nearly identical; the difference is where the default $t=0.5$ stops on the curve: the plain model sits low (19/43 caught, 0.22% FPR), the weighted model high (43/43 caught, 5.22% FPR). Lower the plain model's threshold and its operating point slides up the same curve—no retraining required.

That suggests the two-step routine for imbalanced classification: **first compare ranking ability (AUC and related measures) to choose the model and features; then, on validation data, choose the operating threshold from real false-alarm/miss costs or review capacity.** One more caution: with 1% prevalence, an FPR of just 5% times thousands of honest customers yields hundreds of false alarms a day. If Amy's team can manually review only 30 claims a night, ask one practical question on validation data: of the top 30 ranked claims, how many are real fraud? (That is the view of precision-recall curves and top-$K$ hit rates.)

![Left: ROC curves comparing models with and without account age, showing AUC 0.992 versus 0.92 and misranking rising from 0.8% to 8%; right: low-FPR zoom where the plain and 94× weighted curves nearly coincide, with operating points at 19/43 caught and 0.22% FPR versus 43/43 caught and 5.22% FPR.](/images/notes/machine-learning/en/roc-auc-comparisons.svg)

*Fig. 25 The right panel zooms into the first 6% of false-positive rates: weighted and plain models share almost the same ROC curve; they mainly stop at different operating points.*

## 3 Clustering: Peel Off the Labels and Let the Map Grow Its Own Neighborhoods (Ideas 19–22)

For the first eighteen sections, a column of correct answers guided the model—whether the task was guessing minutes, flagging late orders, or catching fake refunds. That setting is **supervised learning**. Now erase the on-time and late colors from the 600 city orders and keep only the raw `(east, north)` coordinates.

Without labels, what can data still tell us? Sam and Amy are planning their next move: one downtown kitchen cannot serve the far suburbs and east bank well, so they want to see how orders naturally form regions and where a **second kitchen** might go. Grouping unlabeled samples by similarity is **clustering**, the classic task of **unsupervised learning**.

### 19 K-means clustering: Drop a few pins and let them assign and move

The simplest and most common first clustering algorithm is **K-means**. Its idea is as direct as sticking pins in a map: choose how many regions to look for (hyperparameter $k$; start with $k=4$), then place $k$ pins representing region centers (**centroids** $\boldsymbol{\mu}_1,\dots,\boldsymbol{\mu}_k$). The objective is the **total squared distance** from all 600 orders to their assigned pin (within-cluster **inertia**):

$$
J = \sum_{i=1}^{n}\bigl\|\mathbf{x}_i - \boldsymbol{\mu}_{c_i}\bigr\|_2^2.
$$

The loop alternates two steps:

1. **Assign**: each order joins its nearest pin, $c_i = \operatorname*{arg\,min}_j \|\mathbf{x}_i - \boldsymbol{\mu}_j\|_2^2$. Geometrically, perpendicular bisectors draw the city into convex polygons.
2. **Move**: each pin moves to the arithmetic mean of its assigned orders, $\boldsymbol{\mu}_j = \frac{1}{|C_j|}\sum_{i\in C_j}\mathbf{x}_i$.

After each round $J$ can only fall or stay put. On these 600 orders the pins stop moving after about **15 rounds**, converging at $J \approx \mathbf{2{,}096}$ (Fig. 26, top left).

Re-light the erased late labels and a business clue appears: the pins in the southwestern suburbs and northern university area sit almost entirely on late orders. Amy thinks about coupons; Sam sees **two candidate sites for a second kitchen** in those two circles. Real estate still needs bridge access, traffic, rent, and lunch crowds—pins only know straight-line squared distance.

K-means has two tempers to watch.

The first is **starting positions**. Fig. 26 top right shows an unlucky start: two pins land in dense downtown and none in the southwest suburbs. After iterating, downtown is split straight into east and west halves and the suburbs are absorbed elsewhere; inertia stalls at $J \approx \mathbf{4{,}096}$—nearly double. K-means only moves downhill, so once trapped in a **local optimum** it cannot climb out.

Two simple fixes: run several starts and keep the best (`n_init`), and replace pure random placement with **K-means++**—the first pin is a random order; each next pin picks an order with probability proportional to its squared distance $D(\mathbf{x})^2$ from the nearest existing centroid, spreading the starting pins out.

The second temper is that **$k$ is chosen by hand**. Trying $k=1$ through $8$:

- $k=1:\ 10{,}542$; $k=2:\ 5{,}912$; $k=3:\ 3{,}131$; $k=4:\ 2{,}096$;
- $k=5,6,7,8:\ 1{,}674,\;1{,}300,\;1{,}116,\;969$.

$J$ always falls as pins are added (at $k=600$, one pin per order, $J=0$, with no grouping at all). Plotted (Fig. 26, bottom left), the drop is steep until **$k=4$** and then flattens—the **elbow method**. The elbow is a clue, not a verdict; business interpretability still decides.

One geometric limit is built into K-means: **it only draws perpendicular bisectors, so it prefers round, compact, similarly sized blobs.** Look at the long east-bank strip in Fig. 26 top left—narrow as a ribbon, stretching north-south for kilometers. K-means only sees distance to a center and cuts it across the waist, north half in one group, south half in another. Keeping irregular shapes requires another idea.

![Top left: k=4 after 15 rounds with four districts, two candidate second-kitchen sites, and the narrow east-bank strip cut in two; top right: a bad start splitting downtown east-west and stalling at J≈4,096; bottom left: elbow curve for k=1 to 8 bending at k=4; bottom right: multiple starts and K-means++ as fixes.](/images/notes/machine-learning/en/kmeans-convergence-badstart-elbow.svg)

*Fig. 26 K-means is fast and simple, and `n_init` plus K-means++ avoid bad starts; but it only knows distance to a center, so it cuts an elongated riverbank strip across the middle.*

### 20 Hierarchical clustering: From 600 islands to one family tree

If you do not want to commit to $k$ up front, or let pins slice the riverbank, **agglomerative hierarchical clustering** works bottom-up.

Begin with all 600 orders as **600 singleton groups**. Each round, pick the pair of current groups that is "most natural to merge" and fuse them; repeat from 600 to 599, 598, ... until one tree covers the city.

What counts as natural depends on **linkage**:

- **Single linkage**: distance between the **closest** pair, $\min_{a\in A,b\in B} d(a,b)$; tends to chain along thin threads.
- **Complete linkage**: distance between the **farthest** pair, $\max_{a\in A,b\in B} d(a,b)$; prefers tight clumps.
- **Average linkage**: mean distance over all cross-group pairs.
- **Ward linkage**: the pair whose merge adds the **smallest increase in within-cluster squared error**.

Ward's merge cost looks familiar:

$$
\Delta\mathrm{SSE}(A,B) = \frac{|A|\cdot|B|}{|A|+|B|}\,\bigl\|\boldsymbol{\mu}_A-\boldsymbol{\mu}_B\bigr\|_2^2.
$$

Recall Section 7, where the first decision-tree split cut 20 orders into 10 near and 10 far and dropped squared error by 4,805. This is the same variance identity in reverse—a tree split subtracts this term; Ward clustering pays it. Quick check: merging two 50-order neighborhoods whose centers are 2 km apart costs $\frac{50\times 50}{50+50}\times 2^2 = 100$; larger or more separated groups cost much more.

Plotting all merges from 600 groups to one gives a **dendrogram** (Fig. 27, left): leaves sit along the bottom, each merge is a horizontal bar, and **bar height is the cost of that merge**. Low bars join neighboring blocks; near the top, genuinely separated districts are forced together and heights jump (from 44.9 to 75.9 to 89.2).

The beauty of the tree is that **one run yields every granularity**: lower the horizontal cut for finer districts, raise it for broader regions, without rerunning the algorithm. Cutting near height **40** yields **four districts** (Fig. 27, right)—downtown, university, southwestern suburbs, and the **entire east-bank strip intact**.

Look closer at the outskirts, though: dozens of isolated farmhouses are still forced into the nearest group because nothing can be rejected, stretching boundaries. And maintaining pairwise cluster distances becomes expensive in memory and time beyond tens of thousands of samples.

![Left: bottom-up Ward dendrogram with the top merges rising sharply and a horizontal cut at height 40 yielding four groups—downtown, riverside strip, university, and southwest suburbs; right: the matching city map showing the entire east-bank strip in one group while outlying houses are forced into nearby districts.](/images/notes/machine-learning/en/hierarchical-dendrogram-cut.svg)

*Fig. 27 A higher bar means the merged groups were farther apart; cutting where heights jump gives several granularities at once and preserves the elongated riverbank strip.*

### 21 DBSCAN density clustering: Spread through crowded streets and leave isolated houses as noise

If what we really want are **dense neighborhoods** and isolated outlying homes marked separately, why not cluster directly by **density**?

**DBSCAN** (Density-Based Spatial Clustering of Applications with Noise; Ester, Kriegel, Sander, and Xu, 1996) abandons guessing $k$ and uses two intuitive knobs: search radius `eps` ($\varepsilon$) and minimum neighbor count `min_samples` ($m$).

For any order $\mathbf{x}_i$, draw a circle of radius $\varepsilon$ centered on it; all orders inside, including itself, form its $\varepsilon$-neighborhood:

$$
N_\varepsilon(\mathbf{x}_i) = \bigl\{\mathbf{x}_j : d(\mathbf{x}_i,\mathbf{x}_j) \le \varepsilon\bigr\}.
$$

Sweeping this ruler across the city gives each order one of three roles (Fig. 28, top left):

- **Core point**: at least $m$ orders lie in its $\varepsilon$-circle ($|N_\varepsilon(\mathbf{x}_i)|\ge m$)—it sits in a busy neighborhood.
- **Border point**: fewer than $m$ in its own circle, but it lies within the $\varepsilon$-circle of a core point—it joins that neighborhood but **spreads no further**.
- **Noise point**: neither core nor next to a core—marked as isolated noise, not forced into any group.

Clustering spreads like a relay through dense blocks: start from an unvisited core point; any core point within distance $\le \varepsilon$ joins the same cluster (note: core-to-core distance $\le \varepsilon$, not merely circles touching), and the chain continues until only border points and empty space remain.

Because it only asks whether density chains step by step—regardless of whether a group is round or elongated—DBSCAN walks along the east-bank apartments from building to building, joins the entire north-south strip, and neatly marks dozens of outlying houses as noise.

But $\varepsilon$ must be chosen well. Fix `min_samples = 4` and compare three radii (Fig. 28, bottom):

- **$\varepsilon = 0.3\text{ km}$**: too short; a street's width breaks the chain. The riverbank shatters into pieces, the city yields **15 groups**, and **141 orders** become noise.
- **$\varepsilon = 0.6\text{ km}$**: about one neighborhood stride; cleanly finds **4 complete districts** plus **51 noise points**.
- **$\varepsilon = 1.0\text{ km}$**: too long; the circle crosses the river and open land, merging districts. Only **3 groups** remain.

DBSCAN's strengths and weakness are equally clear: no preset cluster count, arbitrary curved and elongated dense shapes, natural outlier separation—but one global radius struggles when the old town is packed shoulder to shoulder and new villas sit far apart.

![Top: DBSCAN core-point chain spreading, a border point stopping further expansion, and an isolated noise point; bottom: city maps for ε=0.3 with 15 groups and 141 noise, ε=0.6 with 4 groups and 51 noise, and ε=1.0 bridging the river for 3 groups.](/images/notes/machine-learning/en/dbscan-flood-and-eps-sweep.svg)

*Fig. 28 DBSCAN does not draw lines around centers; it floods along dense core chains, tracing the long riverbank while honestly leaving outlying houses outside every cluster.*

### 22 Gaussian mixture models and four clusterers on one city: Give every order a probabilistic ledger

The previous three clusterers, whether drawing circles, building a tree, or spreading by density, end with a hard list: each order belongs to A or B. But real cities do not have knife-sharp borders. At the bridgehead stands an order touching downtown on the west bank and one step from the riverside strip on the east; forcing it to either side discards information.

A **Gaussian Mixture Model (GMM)** changes the question from "where are the centers?" to "which set of probability hills covers the map?" Each group is no longer a bare coordinate but a **2D Gaussian hill** (see the site's [normal distribution note](/en/notes/normal-distribution/) for how covariance stretches and rotates an ellipse): mean vector $\boldsymbol{\mu}_k$ locates the hill, covariance matrix $\boldsymbol{\Sigma}_k$ sets its width, tilt, and elongation, and mixing weight $\pi_k$ sets its share of the city. Stacking $K$ hills gives the density over the whole map:

$$
\begin{aligned}
p(\mathbf{x}) &= \sum_{k=1}^{K}\pi_k\,\mathcal{N}(\mathbf{x}\mid\boldsymbol{\mu}_k,\boldsymbol{\Sigma}_k), \\
\pi_k &\ge 0,\quad \sum_{k=1}^{K}\pi_k=1.
\end{aligned}
$$

Covariance pays off immediately: the long east-bank strip becomes a narrow ellipse stretched north-south with a **17:1** aspect ratio. On these 600 orders, **five components** fit best: four ellipses cover downtown, riverside, university, and southwest suburbs, while the fifth spreads into a broad, faint ellipse catching scattered outlying customers (Fig. 29, top left).

The chicken-and-egg problem: during training we know neither each order's component nor each component's center and shape. **Expectation–Maximization (EM)** untangles it with an alternating loop—the probabilistic upgrade of K-means:

- **E-step (soft assignment)**: with current ellipse parameters, compute for each order $i$ and component $k$ the posterior probability (the **responsibility**):

$$
r_{ik} = \frac{\pi_k\,\mathcal{N}(\mathbf{x}_i\mid\boldsymbol{\mu}_k,\boldsymbol{\Sigma}_k)}{\sum_{j=1}^{K}\pi_j\,\mathcal{N}(\mathbf{x}_i\mid\boldsymbol{\mu}_j,\boldsymbol{\Sigma}_j)}.
$$

- **M-step (weighted update)**: instead of hard labels, use $r_{ik}$ as weights to recompute each component's effective count $N_k=\sum_i r_{ik}$, share, mean, and covariance:

$$
\begin{aligned}
\pi_k &= \frac{N_k}{n}, \\
\boldsymbol{\mu}_k &= \frac{\sum_i r_{ik}\mathbf{x}_i}{N_k}, \\
\boldsymbol{\Sigma}_k &= \frac{\sum_i r_{ik}(\mathbf{x}_i-\boldsymbol{\mu}_k)(\mathbf{x}_i-\boldsymbol{\mu}_k)^{\mathsf T}}{N_k}.
\end{aligned}
$$

E and M alternate, raising the log-likelihood each round; here it settles after about **11 rounds**.

Back to the bridge order (Fig. 29, top right): GMM writes a clear soft bill—**69%** riverside, **22%** downtown, **9%** across the other three. These are not decorative labels: in the next M-step, the order pulls the riverside ellipse with weight **0.69** and helps update downtown with **0.22**, so no border case is forced to one side.

Four clusterers side by side on the same north-south river city (Fig. 29, bottom):

- **K-means**: fast and simple, only nearest centers, good for compact blobs, cuts the narrow riverbank strip in half.
- **Hierarchical**: gives a whole nested tree in one run; cutting four groups preserves the riverside strip but forces in outlying houses.
- **DBSCAN**: spreads through dense core chains, keeps the narrow strip and marks noise, but dislikes uneven density.
- **Gaussian mixture**: fits tilted, elongated, overlapping ellipses, covers both the 17:1 strip and the faint background, and reports soft membership probabilities.

![Top left: five Gaussian ellipses including a 17:1 east-bank strip and a broad dashed background oval; top right: the bridge order's soft responsibilities of 69% riverside, 22% downtown, and 9% other; bottom: K-means, Ward, DBSCAN, and GMM compared on the same city map.](/images/notes/machine-learning/en/gmm-em-and-four-clusterers.svg)

*Fig. 29 Without labels, the clusterer you choose depends on what you believe a group looks like: a round blob, a family tree, a dense chain, or an overlapping tilted ellipse.*

## 4 Dimensionality Reduction and Neural Networks: Change the Coordinates, Then Let the Model Build Features (Ideas 23–24)

### 23 Principal component analysis (PCA): Compressing a twenty-column customer ledger into two axes

After the map's latitude and longitude, Amy turns to a thicker **customer behavior table**: 400 regular customers, each described by **20 columns**—orders per week, average spend, share of late-night orders, share ordering spicy food, vegetarian share, coupon use, distance from the kitchen, and so on.

Trying to see customer types by eye hits a wall. Two columns make one scatter plot, but picking pairs from 20 columns gives $\binom{20}{2}=190$ scatter plots—even pinned across a wall, no one can assemble 190 local slices into one picture in their head. We need a way to **compress 20 columns into 2 new axes** while keeping as much information as possible—**dimensionality reduction**, and its classic linear tool is **Principal Component Analysis (PCA)**, tracing back to Karl Pearson's 1901 geometric search for the best-fitting line and plane through a cloud of points.

Start with the simplest case: **two columns into one** (Fig. 30, top left). Plot "share of late-night orders" against "share of spicy orders"; they often rise together—night owls tend to love heat—so the cloud forms a slanted band. Dropping one column flattens the cloud onto an axis and throws away much of its spread. The smarter move is to **rotate the ruler**: place a new axis along the band's longest direction and project every point onto it. That single diagonal axis keeps **93%** of the combined variance; the short perpendicular axis keeps only 7%.

Add a third column, "distance from the kitchen," and the cloud floats in 3D (Fig. 30, top right). The longest first axis keeps **73%**; among directions strictly perpendicular to it, the second longest keeps another **24%**. Two orthogonal axes span a 2D sheet, and compressing 3D to 2D retains **97%** of the variation.

How do we algebraically rotate out that variance-maximizing axis? First subtract each column's mean to get the column-centered data matrix $X\in\mathbb{R}^{n\times p}$. Because the 20 columns mix yuan, counts, and percentages—units wildly different—first **standardize** each column so that changing yuan to cents does not tilt the principal axis toward spending. (And if supervised prediction follows, fit standardization and rotation strictly inside each training fold.)

For any unit direction $\mathbf{w}$ ($\|\mathbf{w}\|_2=1$), projected customer coordinates are $X\mathbf{w}$. The first principal component $\mathbf{w}_1$ maximizes the variance of those projections:

$$
\begin{aligned}
\mathbf{w}_1 &= \operatorname*{arg\,max}_{\|\mathbf{w}\|_2=1}\operatorname{Var}(X\mathbf{w}) \\
&= \operatorname*{arg\,max}_{\|\mathbf{w}\|_2=1}\mathbf{w}^{\mathsf T}S\mathbf{w}, \\
S &= \frac{1}{n-1}X^{\mathsf T}X,
\end{aligned}
$$

where $S$ is the sample covariance matrix of the centered data. Linear algebra answers cleanly: the maximizer is the **unit eigenvector** of the symmetric matrix $S$ for its largest eigenvalue $\lambda_1$; the second direction, orthogonal to $\mathbf{w}_1$, is the eigenvector $\mathbf{w}_2$ for $\lambda_2$, and so on. In practice, the numerically stabler **singular value decomposition** $X=U\Sigma V^{\mathsf T}$ yields the directions directly (columns of $V$ are the principal axes; $\lambda_j=\sigma_j^2/(n-1)$).

Stacking the first $m$ axes into $W_m=[\mathbf{w}_1,\dots,\mathbf{w}_m]$ and multiplying the table gives the reduced coordinates; each axis's explained variance share is

$$
Z = XW_m, \qquad
\mathrm{EVR}_j = \frac{\lambda_j}{\sum_{k=1}^{p}\lambda_k}.
$$

Keep one pair of look-alike terms distinct: PCA's "variance" is the **spread of the point cloud along an axis**, how much customers differ. It is not the **model variance** from the bias–variance decomposition in Section 8, where changing the training sample makes predictions wobble.

Back to Amy's 400×20 table (Fig. 30, bottom). In the variance shares, **PC1 takes 38%–39%**, **PC2 another 27%–28%**; together just **two axes keep about 66%** of the table's variation, while the remaining 18 axes hold 34%. Plot 400 customers on $(PC1, PC2)$ and color them by original features, and four vivid groups emerge: **night owls** (late, spicy, coupon-heavy), **office lunchers** (weekday lunch, pickup), **family dinners** (moderate portions, mild), and **party orders** (most boxes, weekend). Twenty dense numeric columns finally become one readable business portrait.

![Top left: two columns projected onto one diagonal axis keeping 93% of variance; top right: three columns reduced to two orthogonal axes keeping 73%+24%=97%; bottom left: all 20 variance shares with the top two keeping 66%; bottom right: 400 customers on PC1×PC2 forming night owls, office lunchers, family dinners, and party orders.](/images/notes/machine-learning/en/pca-projections-and-customer-clouds.svg)

*Fig. 30 PCA rotates orthogonal axes so the main variation scattered across 20 columns concentrates in the first two principal components, letting a high-dimensional crowd show itself on a 2D sheet.*

### 24 Neural networks: Let hidden layers fold the map until a straight line suffices

The last idea invites a look back at the road we traveled. In Section 4, to make a line follow a curved ring, a human added "squared distance" and clock coordinates `(across, up)`; in Section 13, to enclose downtown, a human chose an RBF kernel to stack hills and pits. If the task becomes recognizing a traffic photo, a speech clip, or a thousand-word complaint, no one can write down which hundreds of hand-built columns to create. **Can the algorithm learn the new features itself from data?**

That is the core idea of a **neural network**. Strip away the mystique and its smallest part is the **logistic regression unit** from Section 11—a weighted sum followed by a Sigmoid. Line many units into a **hidden layer**, stack layers, and you have a classic **multilayer perceptron (MLP)** (Fig. 31, top left).

On the 600-order north-south river city, the input stays two raw coordinates `(east, north)`: no squared terms, no kernel choice. Pass them through two hidden layers of 16 units each to one output unit emitting late probability ($2\to16\to16\to1$):

$$
\begin{aligned}
\mathbf{h}_1 &= \sigma(W_1\mathbf{x}+\mathbf{b}_1), \\
\mathbf{h}_2 &= \sigma(W_2\mathbf{h}_1+\mathbf{b}_2), \\
p &= \sigma(\mathbf{w}^{\mathsf T}\mathbf{h}_2+b).
\end{aligned}
$$

Count the learnable knobs: first layer $2\times16$ weights plus 16 biases (48); second $16\times16$ plus 16 (272); output $16\times1$ plus 1 (17)—**337 parameters** total. (The demo uses Sigmoid throughout to connect with logistic regression; modern deep nets more often use ReLU in hidden layers to ease vanishing gradients.)

Why must a nonlinear activation sit after every layer? Remove them and only linear maps remain: $W_2(W_1\mathbf{x}+\mathbf{b}_1)+\mathbf{b}_2=(W_2W_1)\mathbf{x}+(W_2\mathbf{b}_1+\mathbf{b}_2)$. Stack ten or a hundred layers and they still collapse to one linear map; the boundary stays straight. The nonlinearity between layers is what lets the network stretch and fold the original space.

Training these 337 parameters still uses the same tools as Sections 2 and 11: **binary cross-entropy** plus **gradient descent**. The only new name is **backpropagation**—not new mysticism, just the chain rule applied backward from the loss through output, second, and first layers to compute all 337 partial derivatives and take one step against the gradient:

$$
\theta \leftarrow \theta - \eta\,\nabla_\theta L.
$$

Feeding the 600 orders repeatedly (one full pass is an **epoch**), the loss curve falls steadily (Fig. 31, top right): by about **epoch 432**, training log loss is near **0.09**, and the network draws a smooth boundary hugging downtown and the east bank—without a single hand-built feature.

More illuminating is prying open the hidden layers. Shrink the second hidden layer from 16 units to **2** ($2\to16\to2\to1$) and retrain; now the output just before the last layer, $(h_1,h_2)$, can be plotted directly (Fig. 31, bottom). Compare the panels: downtown on-time orders, surrounded on all sides on the geographic map and impossible to cut with one straight line, have been pushed by the network into one corner of $(h_1,h_2)$, while late orders along the river, southwest, and university are folded to the other side. The final output unit really does separate the two classes by **drawing one ordinary straight line**.

That is what **representation learning** means: every hidden layer works for the final layer, molding raw data into coordinates where one cut suffices. Swap the task back to predicting minutes: drop the final Sigmoid, output a real number, and change the loss to mean squared error; the framework still does regression.

Step back and stay calm. Neural networks are powerful—for images, audio, and text, where raw inputs are messy and human feature-writing is hopeless, learned representations are often irreplaceable. But on medium-sized business tables of thousands to hundreds of thousands of rows with clear column meanings, random forests and gradient boosting remain very hard to beat, easier to tune, and faster to train. Let validation data—not belief—decide.

![Top left: 2-16-16-1 MLP architecture with 337 parameters; top right: training loss falling to 0.09 after 432 epochs with a smooth learned boundary; bottom: geographic (east, north) map versus the learned 2-unit hidden space (h1, h2), where downtown is folded into one corner so the final cut is a straight line.](/images/notes/machine-learning/en/mlp-architecture-and-space-folding.svg)

*Fig. 31 Neural networks do not invent a new cutting tool—hidden layers repeatedly fold the distorted map until the last layer needs only a straight line.*

## 5 The Next Rain: How to Choose a Model, and Habits More Durable Than Any Name

Twenty-four ideas from Ben's "five minutes per kilometer" note to hidden layers folding their own coordinates: they look diverse, yet all stand on the four foundations from the opening. In a real project you do not need to memorize a catalog; start from the question and the shape of the data (Fig. 32, top):

- **Predict a continuous number (regression)**: with a clear trend and interpretable column weights, start with **linear regression**, using **Ridge/Lasso** against overfitting and noisy columns; for tabular nonlinearity and interactions, **random forests** and **gradient boosting** are sturdy workhorses; for rules a business team must read one by one, keep a shallow **decision tree**.
- **Predict a class or probability (classification)**: always start with **logistic regression** as a fast baseline and see how far a linear boundary goes; for curved boundaries with a few thousand rows, standardize and try **RBF SVM** or **KNN**; for sparse word counts and text, **Naive Bayes** is light and fast; with rare positives (fraud, faults, screening), watch the accuracy trap and use **class weights / training-time resampling** with **precision, recall, F1, ROC-AUC, and a business-cost threshold**; for images, audio, or long text, let a **neural network** learn its own representations.
- **No labels, looking for groups (clustering)**: round compact blobs, try **K-means** (remember `n_init` and K-means++); a multigranular family tree, use **hierarchical clustering**; long curved dense regions plus isolated noise, **DBSCAN**; tilted overlapping groups with soft membership, **Gaussian mixtures**.
- **Too many columns to see (dimensionality reduction)**: standardize, then use **PCA** to reduce twenty columns to two or three principal axes and see the skeleton.

When a paper or toolbox later introduces an algorithm you have never heard of, stay calm and ask three questions:

1. **Which of the four problems does it answer?** (Guess a number, classify, group, or reduce dimensions?)
2. **What shape does it allow the answer to take?** (A line, steps, local hills, or repeatedly folded space?)
3. **What objective and method does it use to learn parameters?** (Closed-form least squares, gradient descent, greedy splits, or alternating EM?)

After those three questions, even an unfamiliar name has a place on the map.

Finally, more durable than the 24 names are the **four practical habits** that outlast any algorithm (Fig. 32, bottom):

1. **Hold out a test set**: lock away clean samples at the start and touch them only once at the end to check generalization.
2. **Cross-validate**: rotate model and hyperparameter choices inside the training set; keep scaling, resampling, and feature selection inside every training fold so validation never leaks.
3. **Regularize and control complexity**: flexible models love to memorize noise; whether it is polynomial degree, penalty $\lambda$, tree depth, street width, or neighbors $k$, always keep a rein on flexibility.
4. **Choose the right metric**: never worship one overall accuracy or the default 0.5 threshold; separate the model's ranking ability from the decision made by drawing a line based on real error costs.

![Top: model starting points organized by regression, classification, clustering, and dimensionality reduction plus three questions for any new model; bottom: four practice habits—hold out a test set, cross-validate, regularize, and pick the right metric.](/images/notes/machine-learning/en/model-choice-compass.svg)

*Fig. 32 Models will keep changing, but asking three questions and keeping four habits will carry you through most real data problems.*

A month later, rain falls on the city again.

Behind the counter, no one panics. Ben's old five-kilometer rule is a crumpled ball at the corner of the desk. Amy watches the delivery table scroll live order numbers on the laptop beside the register—the system now adds roughly **6 minutes** of rain buffer on wet nights and highlights the east-bank and outer-ring orders most likely to cross the 40-minute line for earlier dispatch. The phone countdown ticks steadily. Outside in the wet dusk, Ben swings onto his electric scooter, latches the insulated box, and rides into the rain. Free-order payouts have fallen sharply. And on the city map Sam pinned to the wall, two circles near the southwestern corner and beside the university now mark the sites of a second kitchen.

![Behind the counter on a rainy night, Amy calmly watches the delivery table on her laptop and the phone countdown; a crumpled old rule note and plain delivery box sit at the desk's corner, while outside in the rain Ben rides away on his electric scooter with the insulated box.](/images/notes/machine-learning/second-rain-calm-dispatch.webp)

*The same rain, with a way of deciding that grew out of the data.*

---

*Note: This note follows the story and four-problem structure of "Machine learning · four problems, 24 ideas" (runtime 01:39:14), with all diagrams redrawn from real fitted data and derivations worked through by hand. Classic references include Pearson (1901), Ester et al. (1996), Breiman (2001), Friedman (2001), Fawcett (2006), Bergstra and Bengio (2012), Chen and Guestrin (2016), and the SVM practice guide by Hsu, Chang, and Lin.*
