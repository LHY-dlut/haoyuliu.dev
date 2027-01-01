---
title: "One Rainy Night and 600 Orders: Machine Learning through Dumpling Delivery"
description: A dumpling shop promises delivery in 40 minutes. On the first wet Friday, 38 orders go out for free. Follow Sam, Amy, and Ben through 24 ideas in machine learning as they work out what went wrong.
date: 2027-01-01
lang: en
translationKey: machine-learning
series: Machine learning
study: true
---

For an order across the river, the app might tell the customer, “Your dumplings will be there in 38 minutes.” In the kitchen, the same order might carry a warning. “Seven chances in ten this one will be late.”

Same address, same ledger. The two questions ask us to learn different things.

We'll start with the countdown. Then we'll cover up the delivery times and see what we can still learn about neighborhoods and customers. At the end we'll come back to the river, where a network with just two inputs learns to draw a surprisingly crooked line.

There are 24 ideas and 15 models along the way. The first calculation is an average.

---

Sam can fold a dumpling in four seconds, pleats and all. He has yet to fold a fitted sheet. He runs the kitchen and looks after the app. Amy keeps the books. She has a spreadsheet for keeping track of her other spreadsheets. Ben, an old school friend of Sam's, delivers the orders and claims to know every shortcut in town.

To persuade people to try the shop, Sam puts a promise on the home screen. **Delivered in 40 minutes or it's free.**

Ben supplies the countdown rule. Allow ten minutes to boil and pack the dumplings, then another five for every kilometer of the ride. If the distance is $d$ kilometers, the predicted time in minutes is

$$
\widehat{t} = 5d + 10
$$

Two kilometers, twenty minutes. On dry evenings it works well enough.

![Ben rides across the bridge with a box of dumplings tied to the rear rack.](/images/notes/machine-learning/rainy-night-delivery.webp)

*A Friday evening on the bridge.*

Then it rains. Water backs up at the intersections. The bikes slow to a crawl. The five in Ben's formula stays exactly where it was.

One by one the timers on customers' phones run down to zero. Amy watches a new row appear in the refunds sheet each time. By closing time the shop has given away **38 orders**.

The next morning, Sam and Amy pull up all **600 orders** from the previous month.

![Three friends lean over a city map and an open ledger at the kitchen table.](/images/notes/machine-learning/ledger-and-city-map.webp)

*After the rain, a month's work spread across the table.*

Put the kitchen at the origin. Most of the orders cluster around it downtown. To the southwest lie the suburbs. About two kilometers east of the kitchen a river runs north to south, with the university across it to the northeast. A thin strip of apartments hugs the east bank. Ben can get there quickly enough. Finding somewhere to park is another matter. A few houses sit well beyond the last streets.

Pick a row. Someone eight kilometers away ordered at 10:45 in the morning. It was raining, outside rush hour. The delivery took 51 minutes, so the customer ate for free.

Draw a pencil line across that row at the moment the order arrived. On one side are the **features** $\mathbf x_i$, the $p$ things the kitchen could have known then. On the other is the **label** $y_i$, the answer that came back with Ben. We could put 51 in that column, or simply write “late.”

Ben's formula is already a model. Its two **parameters** are 5 and 10. In a learned model $\widehat y_i=f_\theta(\mathbf x_i)$, training uses past answers to choose the parameters $\theta$. Applying the fitted rule to an incoming order is **inference**. Letting the actual trip time slip across the pencil line would give the model advance knowledge it could never have at the counter. That's data leakage.

![A north–south river separates the kitchen from the apartments. A sample order is divided into inputs and outcomes.](/images/notes/machine-learning/en/ml-four-problems.svg)

*Fig. 1 The same trip gives us two possible labels, 51 minutes and late.*

With an answer in each row, we can learn to predict a number (**regression**) or a class (**classification**). Both are supervised learning. Without those answers, we can look for groups of similar rows (**clustering**) or try to express twenty columns in two coordinates (**dimensionality reduction**). These are two forms of unsupervised learning. A neural network will eventually take us back to both of the supervised questions.

![Four families of tasks, with a neural network spanning regression and classification.](/images/notes/machine-learning/en/knowledge-board-24-ideas.svg)

*Fig. 2 A map of the twenty-four ideas. We'll start in the upper left.*

The story and numerical examples come from the course *Machine learning · four problems, 24 ideas*. The diagrams redraw its examples, simplifying some points, curves, and branches for legibility. To follow along, regression starts at 08:15, classification at 44:10, clustering at 1:19:50, dimensionality reduction at 1:29:40, and neural networks at 1:33:35.

---

## 1 Regression and the delivery clock

### 1 Linear regression begins with an average

Amy takes twenty orders from last week and adds up the minutes. There are 600 of them. If the app has to show everyone the same number, a reasonable starting point is

$$
\bar{y} = \frac{1}{n}\sum_{i=1}^{n} y_i = \frac{600}{20} = 30
$$

For the shop next door, thirty minutes feels like a long wait. For someone eight kilometers away it sounds suspiciously short. Put distance $x$ along the bottom of a sheet of paper and time $y$ up the side. The dots climb from left to right. We can do better by letting the prediction climb with them.

$$
\widehat{y} = wx + b
$$

The **slope** $w$ buys us a different estimate for each extra kilometer. The **intercept** $b$ is what the model would predict at zero distance. Boiling and packing take time even if Ben can hand the box through the window. Fitting the line to these twenty trips gives

$$
\widehat{y} = 5.42x + 8.92
$$

For our eight-kilometer customer, $5.42\times8+8.92=52.28$ minutes. The actual trip took 51. We have gone from missing by 21 minutes to missing by just over one.

With several inputs, give each one its own weight and add the contributions. A row becomes a vector and the sum becomes a dot product.

$$
\widehat{y} = \mathbf{w}^{\mathsf T}\mathbf{x} + b = \sum_{j=1}^{p} w_j x_j + b
$$

That leaves a question. There are infinitely many lines we could draw through that sheet of paper. Where did 5.42 and 8.92 come from?

### 2 Loss and gradient descent

Try scoring each prediction by how many minutes it was out, keeping the sign. Let $e_i=\widehat y_i-y_i$. The trip that took eight minutes was overestimated by 22. The trip that took 51 was underestimated by 21. Between them the errors add up to one minute.

Across all twenty, they add up to **zero**. The mean always does that. A signed average can tell us which way we're leaning while concealing the size of the misses.

Draw a square on the vertical gap between each point and the line. Its side is $|e_i|$. The two errors now contribute 484 and 441 square minutes. Both count. The average area is the **mean squared error** (MSE), the loss we'll minimize. Taking its square root gives us a number in minutes again.

$$
\begin{aligned}
L(w,b) &= \mathrm{MSE} = \frac{1}{n}\sum_{i=1}^{n}(wx_i + b - y_i)^2, \\
\mathrm{RMSE} &= \sqrt{\mathrm{MSE}}
\end{aligned}
$$

![Large squares hang from the thirty-minute line. Much smaller ones follow the fitted slope.](/images/notes/machine-learning/en/mean-line-and-geometric-squares.svg)

*Fig. 3 Mean square error falls from 269.7 to about 18.65. In minutes, RMSE falls from 16.4 to 4.3.*

Now put the line itself on a second sheet of paper. Use its slope as the horizontal coordinate and its intercept as the vertical one. Every line on the original sheet becomes one point on the new sheet. Raise each point by its loss and we get a bowl. Three visibly different lines with MSE 120 sit at the same height, on a single elliptical contour.

Start with the horizontal line $(w,b)=(0,30)$. Which direction tips it closer to the orders? The gradient collects the two partial derivatives and points up the steepest slope. **Gradient descent** takes a step the other way. The learning rate $\eta$, often called `learning_rate`, sets the step size.

$$
\begin{aligned}
w &\leftarrow w - \eta\frac{\partial L}{\partial w}, \qquad
b \leftarrow b - \eta\frac{\partial L}{\partial b}, \\
\boldsymbol{\theta} &\leftarrow \boldsymbol{\theta} - \eta\nabla_{\boldsymbol{\theta}} L(\boldsymbol{\theta})
\end{aligned}
$$

For squared error we can calculate the slope exactly at our present position.

$$
\begin{aligned}
\frac{\partial L}{\partial w} &= \frac{2}{n}\sum_{i=1}^{n} x_i(wx_i + b - y_i), \\
\frac{\partial L}{\partial b} &= \frac{2}{n}\sum_{i=1}^{n}(wx_i + b - y_i)
\end{aligned}
$$

On that first step the derivative with respect to $b$ vanishes. We just saw why. The twenty signed errors sum to zero. Multiply each one by its distance, though, and the long trips we underestimated carry much more weight.

Using the approximate distances from the plot gives a slope derivative of $-92.66$. At $\eta=0.02$, the first update takes $w$ from zero to about **1.85**. The intercept stays at 30. MSE falls to **179.3**.

By step seven the line is roughly $2.19x+28.29$, with loss 154. Around step 200 it almost covers the fitted line. At step 500 the display reads $w\approx5.42$, $b\approx8.94$, loss 18.65. The last few hundredths in the intercept barely move the score.

**Why did we start with 8.92 and end up at 8.94?** For this problem we can check the bottom of the bowl directly. Both partial derivatives vanish there. Setting the intercept derivative to zero gives $b=\bar y-w\bar x$. Substitute that in the other equation. Measure every distance from the mean distance and every time from the mean time.

$$
\begin{aligned}
w^*&=\frac{\sum_i (x_i-\bar x)(y_i-\bar y)}
{\sum_i (x_i-\bar x)^2}\\
&\approx\frac{926.58}{170.9943},\\
b^*&=\bar y-w^*\bar x.
\end{aligned}
$$

The twenty distances read from the plot average 3.8895 km. The times average 30 minutes. Division gives $w\approx5.4188$. Using the unrounded slope gives $b\approx8.9237$, the intercept from Section 1. Step 500 still has a little way to go, though the lines look almost identical.

Now imagine that all twenty trips went to the same building. The denominator vanishes. From that one distance, how could we tell an extra minute of packing from an extra minute on the road?

![Three equal-loss lines beside the contour plot of their parameters and five descent paths.](/images/notes/machine-learning/en/loss-bowl-and-learning-rates.svg)

*Fig. 4 The steps meet very different fates on the same hillside. The red path leaves the bowl.*

On this data, with distances in kilometers, **0.002** is still creeping along after 200 steps and **0.01** is slow. **0.02** settles in about 181 steps. **0.04** crosses the valley repeatedly but settles in about 90. At **0.05** the bounces grow. Just eight steps leave the loss roughly a hundred times worse than it was at the start.

Changing units changes the shape of that bowl. Those five rates belong to this example. On a table with millions of rows, we might also estimate the gradient from a small batch at a time. That is mini-batch stochastic gradient descent.

### 3 Feature engineering and the two sides of midnight

Color the dots by weather. Most rainy trips sit above the line. Highlight rush hour and a similar pattern appears. Look farther out. Beyond five kilometers, Ben can take the ring road, where fewer lights mean each additional kilometer takes less time.

The line has left us a useful set of clues. Start with two flags, $r$ for rain and $q$ for rush hour, each either zero or one.

$$
\widehat{y} = w_1 d + w_2 r + w_3 q + b
$$

On these orders rain adds about **6.2 minutes** and rush hour another **1.4**. A wet trip at rush hour gets 7.6 extra minutes. The four combinations give us four parallel lines.

Next add a column for the square of the distance.

$$
\widehat{y} = w_1 d + w_2 d^2 + b
$$

The fitted coefficient of $d^2$ is about $-0.52$ in the demonstration. Farther out, that column subtracts more from the estimate and the curve bends over. This is **polynomial regression**. The prediction is still linear in the coefficients we fit, even though it curves with distance.

Time of day presents a different problem. On a scale from 0 to 23, the two ends are 23 units apart. Ben knows the customers ordering at eleven at night and at midnight are only an hour apart. Wrap the scale around a clock and record two coordinates.

$$
\begin{aligned}
a&=\mathrm{across}=\sin(2\pi h/24),\\
u&=\mathrm{up}=\cos(2\pi h/24).
\end{aligned}
$$

Midnight is $(0,1)$, eleven at night is about $(-0.26,0.97)$, and noon is $(0,-1)$. The last hour of the day is finally next to the first. Using both coordinates also distinguishes hours that share the same sine.

$$
\begin{aligned}
\widehat y&=w_1d+w_2d^2+w_3r+w_4q\\
&\quad+w_5a+w_6u+b.
\end{aligned}
$$

![Four weather and traffic curves next to a straight hour scale and a twenty-four-hour clock.](/images/notes/machine-learning/en/feature-engineering-columns.svg)

*Fig. 5 A flag moves the line up. A square bends it. A pair of clock coordinates closes the gap at midnight.*

### 4 When a better fit makes a worse prediction

If one extra power of distance helps, why stop there? Let `degree` be $D$ and give the model every power up to $D$.

$$
\widehat{y} = b + \sum_{j=1}^{D} w_j x^j
$$

On the same twenty orders, a line has training RMSE **4.3 minutes**. A quadratic gets it down to **3.6**. A degree-15 curve gets it down to **1.8**.

Two new orders arrive. For a trip of 4.2 kilometers the last curve predicts five minutes. For a shorter trip of three kilometers it allows an hour and a half. Ben would like to know which road the model has in mind.

The trouble is in the gaps between orders. The extra bends let the curve follow a red light here and a lucky run of green lights there. Those events won't recur at the very same addresses next week. This is **overfitting**. At the other extreme, a straight line misses the persistent bend at the ring road. That's **underfitting**.

![Fits of degrees one, two, and fifteen above the training and held-out error curves.](/images/notes/machine-learning/en/polynomial-degrees-and-holdout-curve.svg)

*Fig. 6 In this sweep the held-out error bottoms out at degree three, around 4.7 minutes. Beyond degree eleven it rises to about 140 minutes.*

A second set of twenty orders tells us what happens in the gaps. The training curve keeps falling as the model gets more freedom. The held-out curve turns back up. If we use those twenty orders to pick the degree, they've just become validation data. We'll need fresh orders to judge our choice.

### 5 Why Lasso can set a coefficient to zero

Open the degree-15 model. The largest coefficient is nearly **two million**. Huge positive and negative terms cancel at the training points. A little way between them the cancellation can fail spectacularly.

**Ridge regression** adds a charge for the squared size of the weights. We leave the intercept out of the charge.

$$
L_{\mathrm{ridge}} = \frac{1}{n}\sum_{i=1}^{n}(\widehat{y}_i - y_i)^2 + \lambda\sum_{j=1}^{p} w_j^2
$$

In the course example, at $\lambda=1$ the largest absolute weight falls to about 15. The curve settles down. At $\lambda=1{,}000$ it barely rises at all. The scale of $\lambda$ depends on the feature units and on how the loss is normalized.

**Lasso** charges by absolute value.

$$
L_{\mathrm{lasso}} = \frac{1}{n}\sum_{i=1}^{n}(\widehat{y}_i - y_i)^2 + \lambda\sum_{j=1}^{p} |w_j|
$$

Amy tries an experiment. She keeps the useful columns, including distance and weather, then adds six more. Ben's shoe size, the phase of the moon, the customer's lucky number, pigeons on the roof, emoji in the delivery note, and the last digit of the customer's phone number.

Ordinary regression gives each a little weight. One shoe size apparently costs Ben about five seconds. Ridge shrinks all six coefficients. In this fit Lasso leaves all six at **exactly zero**.

![Alternating polynomial coefficients shrink under Ridge. Six irrelevant features disappear under Lasso.](/images/notes/machine-learning/en/overfitting-and-regularization.svg)

*Fig. 7 At a weight of 0.1, the L1 penalty is ten times the L2 penalty for equal values of $\lambda$.*

At $w=0.1$, Ridge charges $0.01\lambda$ and Lasso charges $0.1\lambda$. At $0.01$ the ratio is already a hundred. The reason for an exact zero lies in the slope.

Hold every other weight fixed and call the data-fitting part of the loss $g(w)$. The Ridge penalty has derivative $2\lambda w$, which vanishes at the origin. Even a small nonzero $g'(0)$ gives a direction that improves the objective. The absolute value has a corner there. Its left and right slopes are $-\lambda$ and $+\lambda$. If $|g'(0)|\le\lambda$, a move either way cannot improve this convex objective. Zero is optimal for that coordinate.

Try one weak feature. Hold all the others fixed and suppose the part of the fitting error that depends on this coefficient is $g(w)=(w-0.04)^2$. Set $\lambda=0.1$.

$$
\begin{aligned}
w_{\rm ridge}&=\frac{0.04}{1+0.1},\\
w_{\rm lasso}&=\max(0.04-0.1/2,0)=0.
\end{aligned}
$$

The unpenalized minimum is at $0.04$. Ridge pulls it back to about $0.0364$. With Lasso the slopes of the full objective immediately to the left and right of zero are $-0.18$ and $0.02$. Downhill on one side, uphill on the other. The minimum sits exactly at zero.

Changing a column's units changes the weight it needs to have the same effect. That's a good reason to scale the columns before comparing penalties. **Elastic Net** lets us use both kinds together.

$$
L_{\mathrm{EN}} = \mathrm{MSE} + \lambda_1\sum_{j=1}^{p}|w_j| + \lambda_2\sum_{j=1}^{p} w_j^2
$$

### 6 How often can we open the test set?

The weights are fitted from data. The degree and penalty strength control how we do the fitting. These settings are **hyperparameters**. Try degrees 1 through 15 and six values of `alpha` for the penalty, $0$, $0.001$, $0.01$, $0.1$, $1$, and $10$. That's 90 combinations.

Give all ninety a look at the same twenty test orders and the winner is degree 15 with $\lambda=1$, reporting an error of **4.0 minutes**. We have rewarded whichever setting happened to suit those twenty trips. What do we have left to test it on?

In **five-fold cross-validation**, set the test orders aside first. Divide the training rows into five parts. Fit on four and score on the fifth. Rotate the scoring part until every training order has served once. Average the five errors $s_k(h)$ for each setting $h$ and take the smallest average.

$$
\begin{aligned}
\mathrm{CV}(h) &= \frac{1}{K}\sum_{k=1}^{K} s_k(h), \\
h^* &= \operatorname*{arg\,min}_{h\in\mathcal{H}}\mathrm{CV}(h)
\end{aligned}
$$

Fit any scaling or feature selection again inside each training fold. Even a column mean computed on the whole table would let the validation rows influence their own evaluation.

![Five rotating validation folds and a separate test set beside nine grid trials and nine random trials.](/images/notes/machine-learning/en/cv-and-hyperparameter-search.svg)

*Fig. 8 Each row of the fold diagram is a fresh fit. The test orders stay out of all five.*

This procedure picks degree two with $\lambda=0.1$, at **4.2 minutes** on average. Fit that choice again on all the training rows. Now open the drawer. **4.9 minutes** on the untouched test orders is the number Amy can put in her report.

With five folds, a full **grid search** costs $90\times5=450$ fits. Suppose we can only afford nine trials and one of the two settings matters much more. A three-by-three grid tries just three distinct positions along that axis. Nine independent draws from a continuous range almost surely try nine. That is the appeal of **random search**.

**Bayesian optimization** uses the trials already paid for. Fix the degree at 15 and try three penalties. Fit a surrogate model of validation error with a band representing uncertainty. The band narrows near observations and widens over unexplored ground.

![The surrogate after three evaluations, then after two local probes, one exploratory probe, and a seventh trial.](/images/notes/machine-learning/en/bayesian-optimization-trials.svg)

*Fig. 9 Trials four and five bracket the promising region. Trial six checks the wide gap on the left.*

The sixth trial comes back with a large error. The seventh returns to the valley and finds the low point of the reference sweep. Seven is what happened in this run. How many trials to spend exploring is itself a decision, and the scores guiding it all come from validation.

### 7 A decision tree for an order 4.5 kilometers away

Ben has a simpler proposal. Ask whether the customer lives more than three kilometers away. Then ask another question depending on the answer.

A regression tree can find the first question for itself. Sort twenty distinct distances and try the nineteen midpoints between neighbors. Within each resulting group, the best constant under squared error is its mean.

$$
\begin{aligned}
\widehat{y}(S) &= \frac{1}{|S|}\sum_{i\in S} y_i, \\
\mathrm{SSE}_{\mathrm{split}} &= \sum_{i\in S_L}(y_i - \bar{y}_L)^2 \\
&\quad{}+ \sum_{i\in S_R}(y_i - \bar{y}_R)^2
\end{aligned}
$$

At the best first cut, about **3 km**, ten close orders total 145 minutes and ten distant ones total 455. Instead of 30 for everybody, the two predictions become 14.5 and 45.5. We can check the reduction in squared error without summing twenty new residuals.

$$
\begin{aligned}
&10(14.5-30)^2+10(45.5-30)^2\\
&=4{,}805.
\end{aligned}
$$

The starting sum of squares was 5,394. Subtract 4,805 and we have **589**. That one question removed about 89% of the error. We'll run the same calculation backward when two neighborhoods merge in Section 20.

![The first split aligns with the minimum of nineteen split costs. A second panel follows a new order through three decisions.](/images/notes/machine-learning/en/decision-tree-splits.svg)

*Fig. 10 An unrestricted tree can give each of these twenty distinct distances a leaf of its own.*

Repeat the search within each child. This is a **greedy** procedure. The tree takes the best immediate reduction and leaves the earlier splits in place. The prediction becomes a staircase.

Take the new order. Is 4.5 greater than 3? Yes. Greater than 7? No. Greater than 5.7? No. The three old trips in that leaf took 40, 38, and 40 minutes. The display gets $(40+38+40)/3\approx39.3$ minutes.

A tree of depth one is a **stump**. At depth three this one has seven leaves. With no depth limit it can reproduce every one of the twenty times and reach zero training error. Change the sample and those tiny steps can move a long way. Settings such as `max_depth` and `min_samples_leaf` control how far we let that go.

### 8 Bias and variance at a dartboard

Hand Ben five different sets of twenty orders and ask about the same address each time. How far is his average answer from the truth? And how much does his answer move from one set to the next?

To separate those questions, imagine that we know the smooth underlying travel-time curve $f(x)$. Each trip adds a little luck, $\varepsilon$, from traffic lights and weather.

$$
y = f(x) + \varepsilon, \qquad \mathbb{E}[\varepsilon \mid x] = 0
$$

Draw five independent samples from this same world. At four kilometers the true mean is **37.5 minutes**. All five straight lines say about **32**. Their agreement is impressive. Their shared error is **bias**.

Now grow five unrestricted trees. At half a kilometer their answers range from **8 to 23 minutes**. Their average is near the curve, but which training set we happened to get matters enormously. This sensitivity to samples is **variance**.

![Two dartboards hang above a jar of dumplings and folded guesses.](/images/notes/machine-learning/darts-and-dumpling-jar.webp)

*One player keeps missing the center in the same direction. The other scatters darts all around it.*

At a fixed address $x$, average the squared prediction error over training samples $D$ and independent noise on a fresh trip. Add and subtract the average prediction inside the square. The centered terms have mean zero, so their cross terms vanish.

$$
\begin{aligned}
&\mathbb{E}_{D,\varepsilon}\!\left[(Y - \widehat{f}_D(x))^2\right] \\
&= \underbrace{\bigl(\mathbb{E}_D[\widehat{f}_D(x)] - f(x)\bigr)^2}_{\mathrm{Bias}^2} \\
&\quad + \underbrace{\mathbb{E}_D\!\left[\bigl(\widehat{f}_D(x) - \mathbb{E}_D[\widehat{f}_D(x)]\bigr)^2\right]}_{\mathrm{Variance}} \\
&\quad + \underbrace{\operatorname{Var}(\varepsilon \mid x)}_{\mathrm{Noise}}
\end{aligned}
$$

The last term is the part we can't predict from the information in $x$. A model given only kilometers has no way of knowing which light will turn red.

![Five lines, five quadratics, and five deep trees fitted to repeated samples from one hidden curve.](/images/notes/machine-learning/en/bias-variance-five-draws.svg)

*Fig. 11 The quadratic has room for the bend at the ring road and little reason to chase each light.*

Averaging many noisy estimates can help with variance. A rule that misses the same bend every time needs a way to learn what it has missed. Those two observations lead to two ways of combining trees.

### 9 Random forests need disagreements

Ask a roomful of people how many dumplings are in a jar. Some guesses are high and some are low. Averaging helps if the errors differ. Copying one guess two hundred times won't help at all.

Amy has only one set of twenty orders. To make another, draw one slip at random, copy its number, and put it back. Do this twenty times. Some trips appear twice and others never appear. This is a **bootstrap sample**. The chance that a given slip never comes out is $(19/20)^{20}$, about 36%.

Train a deep tree on each of $B$ such samples and average their predictions. This is bootstrap aggregation, or **bagging**.

$$
\widehat{y}_{\mathrm{bag}}(x) = \frac{1}{B}\sum_{k=1}^{B} T_k(x)
$$

One tree's largest jump in the example is about 17 minutes. Averaging 200 trees brings the largest jump down to about 5.5. To see the limit of that improvement, suppose each tree has variance $\sigma_T^2$ at our address and each pair has correlation $\rho$. Adding up the variances and covariances gives

$$
\operatorname{Var}(\bar{T}) = \sigma_T^2\!\left(\rho + \frac{1-\rho}{B}\right)
$$

As $B$ grows, the shared part $\rho\sigma_T^2$ remains. We can spend all afternoon growing trees and still be stuck with the same error.

![Repeated slips show sampling with replacement. Three similar roots give way to a mix of distance, time, and weather questions.](/images/notes/machine-learning/en/bagging-and-random-forest.svg)

*Fig. 12 Resampling rows changes which trips a tree sees. Sampling columns changes which questions it can ask.*

On a larger example with five features, all 200 bagged trees start with distance. A **random forest** also draws a random subset of candidate features at every split, controlled by `max_features`. If distance isn't on the list, the tree has to try something else. About half the roots still choose distance. The others often start with the time of day.

Less correlation helps the average. A smaller choice of features can also weaken individual trees. That balance is why we check the forest on validation orders.

### 10 Gradient boosting hands the next tree the errors

Follow one real trip of **3.72 km**. It took **40 minutes**. Start with $F_0=0$ and take each correction in full, $\eta=1$.

The first stump asks about three kilometers and predicts 45.5. The correction we want is $40-45.5=-5.5$. Here we subtract prediction from observation, reversing the sign of the error in Section 2. This **residual** tells the next tree which way to move.

The second stump learns from the twenty residuals. It splits near seven kilometers. Our order lands on the left with fourteen others. **Why does it take off only 1.57 minutes?**

The ten short trips were given their own mean in the first round, so their residuals sum to zero. The other five took 40, 38, 40, 45 and 41 minutes. That's 204 minutes altogether. We allowed 45.5 for each of them.

$$
\begin{aligned}
\sum_{i\in L}r_i&=0+204-5\times45.5\\
&=-23.5,\\
h_2(3.72)&=-23.5/15\approx-1.57.
\end{aligned}
$$

Our prediction drops to **43.93 minutes**. Subtracting the full 5.5 would get this one delivery exactly right. All fifteen trips in the leaf have to share the correction.

The third stump splits near three kilometers again. This time our trip goes with the ten on the right. It loses another 1.57 minutes. Adding the displayed figures gives $45.50-1.57-1.57=42.36$. Keep the intermediate fractions until the end and we get **42.37 minutes**. Both read 42.4 in the diagram.

After 100 stumps the estimate is 39.9. Across the training orders the typical error falls to about three minutes after ten trees, one after fifty, and 0.6 after a hundred.

Where is the gradient in **gradient boosting**? Draw a separate bowl for each order. Along its horizontal axis put the prediction $F$ for that one trip. For half the squared error, $\ell(y_i,F)=\tfrac12(y_i-F)^2$, the bottom lies at the observed time. At 45.5, the downhill direction on our trip is exactly $-5.5$.

$$
\begin{aligned}
r_{ik} &= -\left.\frac{\partial \ell(y_i, F(x_i))}{\partial F(x_i)}\right|_{F=F_{k-1}} \\&=y_i-F_{k-1}(x_i), \\
F_M(x) &= F_0(x) + \eta\sum_{k=1}^{M} h_k(x)
\end{aligned}
$$

Each new tree $h_k$ approximates the negative gradients across the training rows. With squared loss those targets are precisely the residuals. With another differentiable loss the same recipe gives a different target.

![A single trip approaches forty minutes in steps. Below it, five stages of a slower ensemble trace the ring-road bend.](/images/notes/machine-learning/en/gradient-boosting-residuals.svg)

*Fig. 13 A step of 0.05 takes one twentieth of each tree's correction.*

The hand calculation used full corrections. Now start at the mean $F_0=\bar y$ and take `learning_rate` $=0.05$. The first stump still splits near three kilometers. The longer trips need another $45.5-30=15.5$ minutes on average. Our first step now lands at $30+0.05\times15.5=30.775$ minutes. At ten there is a slope. At fifty there is a bend, even though we never supplied a squared-distance column. Around two hundred trees the trend is clear. By a thousand the little steps are starting to chase noise again. Track validation error as the trees accumulate. Choose `n_estimators` and the learning rate together.

A forest averages trees that can be grown independently. Boosting fits each new tree to what the earlier ones left behind. For this kind of table, both make useful comparisons with a straight line. In their 2016 XGBoost paper, Chen and Guestrin counted 17 uses of XGBoost among 29 winning solutions published on Kaggle's blog in 2015.

---

## 2 Classification and the forty-minute promise

If Ben can take only one of two waiting orders first, knowing which one is at risk could save Sam the price of dinner. This time Amy keeps all 600 orders, but she changes the last column. On time becomes $y=0$. Late becomes $y=1$.

### 11 Logistic regression puts a probability over each address

Start with just the east and north coordinates. Mark on-time orders with open circles and late ones with solid dots. The late deliveries form a rough ring around downtown, with an extra strip just across the river.

What if we fit an ordinary linear model to the zeros and ones? In this example its predictions stretch from **−31% to 121%**. A line can go on rising forever. A probability has to stay between zero and one.

Keep the linear score $z$ and pass it through an S-shaped function, the **sigmoid**. This gives us logistic regression.

$$
\begin{aligned}
z &= w_1\,\mathrm{east} + w_2\,\mathrm{north} + b, \\
p &= \sigma(z) = \frac{1}{1 + e^{-z}}, \qquad
\log\frac{p}{1-p} = z
\end{aligned}
$$

A score of zero gives an even chance. Large positive scores push the probability toward one, negative scores toward zero. Read the last equality backward and you can see which quantity still changes linearly with position. It is the log of the odds.

We score the probabilities using **log loss**. Each observation picks out one of two terms.

$$
\begin{aligned}
\ell_i&=-y_i\log p_i-(1-y_i)\log(1-p_i),\\
L&=\frac1n\sum_{i=1}^n\ell_i.
\end{aligned}
$$

Take an order that actually arrived late. For $y=1$ only $-\log p$ survives. Reporting a 99% chance of delay costs about 0.01. Reporting a 1% chance costs **4.61**. A confident mistake is expensive.

The derivative looks surprisingly familiar. Since $\sigma'(z)=p(1-p)$, the chain rule gives

$$
\begin{aligned}
\frac{\partial\ell}{\partial z}
&=\left(-\frac yp+\frac{1-y}{1-p}\right)p(1-p)\\
&=p-y.
\end{aligned}
$$

With all scores initially zero, each order costs $\log 2\approx0.693$. After 4,000 gradient steps the mean loss settles near **0.575**. In this fit the weights are approximately $0.45$ east and $-0.22$ north, with intercept $-0.43$.

![A linear probability fit escapes the unit interval. A sigmoid stays inside it, and a log-loss curve penalizes a confident miss.](/images/notes/machine-learning/en/logistic-sigmoid-logloss.svg)

*Fig. 14 The straight boundary catches the apartments and the university but misses the southwest suburbs.*

Imagine the probability as a height above the city. Slice the S-shaped slope horizontally at $p=0.5$. The cut follows $z=0$, a straight line. Another threshold shifts that line. No parallel shift can surround downtown and reach out along the river.

### 12 Support vector machines and the width of a street

Zoom in until we can see just downtown and the riverside flats. There are 429 trips here. Set aside one curious on-time delivery deep on the east bank. For the remaining **428** there are plenty of straight lines that separate the two classes.

Which line would leave the most room for an address we haven't seen? Imagine painting a street around each candidate. Widen it equally on both sides until the curbs reach the nearest orders. The width we can clear is the **margin**. A hard-margin support vector machine (SVM) picks the widest such street.

On this map only three orders touch the curbs. Move a distant point a little farther from the street and nothing changes. Move a point on the downtown curb 200 meters toward the river and the street shifts and narrows. Remove all 425 other orders and train again on just those three. In this example we get the same street back. Those three are the **support vectors**.

The fitted center line is

$$
3.60\,\mathrm{east} + 0.03\,\mathrm{north} - 7.24 = 0
$$

At zero north it crosses the east axis at $7.24/3.60\approx2.01$ km. Move a kilometer north and the crossing barely shifts, about eight meters west. The river runs north to south and the normal vector $\mathbf w=(3.60,0.03)$ points almost due east.

The score $\mathbf w^{\mathsf T}\mathbf x+b$ has a sign, but its magnitude depends on our choice of units for the coefficients. Divide by the length of the normal and we have the **signed distance** in kilometers.

$$
d_{\pm}(\mathbf{x}) = \frac{\mathbf{w}^{\mathsf T}\mathbf{x} + b}{\|\mathbf{w}\|_2}
$$

For a late delivery at $(2.5,1.8)$ that works out to about $+0.50$ km. Another farther into the flats is at $+1.20$ km. For a downtown order at $(0.94,1.38)$ the numerator is $3.60\times0.94+0.03\times1.38-7.24=-3.8146$. Divide by about 3.60 and the answer is **$-1.06$ km**. The sign tells us which side of the fitted line the order is on.

A line drawn close to downtown passes just 35 meters from the nearest order. For the logistic fit the nearest is 164 meters away. The SVM leaves **278 meters on each side**, about 556 meters in all.

Multiply the weights and intercept by the same positive number. The line and every geometric distance stay put. We can use that freedom to put the curbs at scores $-1$ and $+1$. Now each half of the street measures $1/\|\mathbf w\|_2$. Write the labels as $-1$ for on time and $+1$ for late. Keeping all the orders on the correct side of their curb while making the street as wide as possible gives

$$
\min_{\mathbf{w},b}\;\frac{1}{2}\|\mathbf{w}\|_2^2 \qquad \text{s.t.}\quad y_i(\mathbf{w}^{\mathsf T}\mathbf{x}_i + b) \ge 1
$$

![Three orders touch the curbs of a street along the river. Signed distances are measured perpendicular to its center.](/images/notes/machine-learning/en/svm-hard-margin-geometry.svg)

*Fig. 15 Only three support vectors determine the 0.56 km street in this clean example.*

Now put back the on-time delivery **640 meters** into the late side. Try shifting the line east far enough to put that one trip on its preferred side. Thirty late deliveries end up on the wrong side. Even the best rotation in the demonstration leaves 28 misplaced when we insist on accommodating that trip.

A **soft margin** lets an order enter the street, even cross it, at a price. Measure how far it has come from its own curb in units of a half-width. With score $f_i=\mathbf w^{\mathsf T}\mathbf x_i+b$, this gives the **hinge loss**.

$$
\ell_i = \max\bigl(0,\, 1 - y_i(\mathbf{w}^{\mathsf T}\mathbf{x}_i + b)\bigr)
$$

Exactly at the correct curb, $y_i f_i=1$ and the charge is zero. Beyond that curb it stays zero. At the center it is one. At our old street width the unusual order owes one unit to reach the center and another $640/278\approx2.30$ beyond it. That's **3.30** for one trip.

Introduce a nonnegative allowance $\xi_i$ for each order and let `C` set the price of using it.

$$
\begin{aligned}
f_i&=\mathbf w^{\mathsf T}\mathbf x_i+b,\\
&\min_{\mathbf w,b,\boldsymbol\xi}\;\tfrac12\|\mathbf w\|_2^2+C\sum_i\xi_i\\
&\text{s.t.}\quad y_i f_i\ge 1-\xi_i,\quad \xi_i\ge 0.
\end{aligned}
$$

For a fixed street, the smallest feasible allowance is exactly $\max(0,1-y_if_i)$. Substitute it back in and we get the same problem written directly in terms of hinge loss.

$$
\begin{aligned}
L(\mathbf w,b)&=\tfrac12\|\mathbf w\|_2^2\\
&\quad+C\sum_i\max(0,1-y_i f_i).
\end{aligned}
$$

Try turning the normal while keeping its length fixed. The first term stays put, but a street that slices across the two crowds costs dearly in the second. Now hold the center line fixed and divide both $\mathbf w$ and $b$ by ten. Starting with an 800-meter street, we get one eight kilometers wide. The first term falls to a hundredth of its value. The charges in the demonstration climb past 150.

At $C=1$, the demonstration starts with a 1.5 km street containing 36 orders and settles at **0.81 km**. The old 556-meter solution would cost 9.77 with the unusual trip restored. The wider street costs **6.99**. The hinge has a corner, so a gradient-based treatment uses a subgradient there. The constrained form can also be solved as a quadratic program.

Measure the new half-width as roughly 400 meters. An order 150 meters inside the curb owes around a third of a unit. The unusual trip owes about 2.5. Two orders sit on the curbs, eight stand inside the street, and one is across the line. That makes **11 support vectors** in this fit.

![Hinge and logistic losses above three margin widths at different values of C.](/images/notes/machine-learning/en/svm-soft-margin-and-c-sweep.svg)

*Fig. 16 An order safely beyond its correct curb contributes exactly zero hinge loss. Log loss approaches zero gradually.*

At $C=0.01$, violations are cheap. The street widens to about 2.4 km, taking in roughly a hundred orders. At $C=1$ we have the 0.81 km compromise. At $C=100$ the street shrinks back to about 0.56 km. We can choose `C` by cross-validation.

Zoom back out to all 600 orders. Even a beautifully placed street still runs straight through town. The suburbs are waiting on the wrong side.

### 13 The kernel trick lifts the city into a bowl

Give an address a third coordinate, its squared distance from the kitchen. Write the new point as $\phi(\mathbf x)=(x_1,x_2,x_1^2+x_2^2)$. Downtown stays low and the outskirts rise. The whole city now lies on a bowl.

A plane cuts the bowl where $w_1x_1+w_2x_2+w_3(x_1^2+x_2^2)+b=0$. If $w_3$ is nonzero, divide through and complete the squares. When the plane cuts a nondegenerate ring, its shadow on the original map is a circle with center $(-w_1/(2w_3),-w_2/(2w_3))$. Tilting the plane lets the center shift a little west, bringing the eastern rim up against the river.

In the dual formulation of an SVM, training points enter through dot products. For our lifted coordinates one such product is

$$
\begin{aligned}
K(\mathbf{a},\mathbf{b}) &= \phi(\mathbf{a})^{\mathsf T}\phi(\mathbf{b}) \\
&= a_1 b_1 + a_2 b_2 \\
&\quad{}+ (a_1^2 + a_2^2)(b_1^2 + b_2^2)
\end{aligned}
$$

The expression on the right uses just the original two coordinates. A **kernel** computes the inner product associated with a feature map directly. That becomes especially useful when the map would require far more than one extra column.

![An inclined plane cuts a lifted map. Four smaller sketches show sections through the decision scores of different kernels.](/images/notes/machine-learning/en/kernel-bowl-and-four-surfaces.svg)

*Fig. 17 A straight cut in the lifted space can cast a curved boundary on the street map.*

A linear kernel uses $\mathbf a^{\mathsf T}\mathbf b$. A quadratic polynomial kernel such as $(\mathbf a^{\mathsf T}\mathbf b+1)^2$ allows cross terms and more general conic sections than our particular bowl. A sigmoid similarity uses $\tanh(\gamma\mathbf a^{\mathsf T}\mathbf b+r)$, with care over parameters since it need not give a positive semidefinite kernel. The fourth option builds a landscape from local hills and dips.

The **radial basis function** (RBF) kernel assigns a similarity to two locations according to their squared distance.

$$
K(\mathbf{a},\mathbf{b}) = \exp\!\left(-\gamma\|\mathbf{a}-\mathbf{b}\|_2^2\right), \quad \gamma > 0
$$

With `gamma` set to $0.5$, two orders at the same spot have similarity **1**. Separate them by one kilometer and it falls to **0.61**. At two kilometers it is **0.14**, at three about **0.01**.

Think of each late support vector as raising a hill and each on-time one as digging a dip. The signed sum, shifted by an intercept, gives the score. A horizontal cut at zero gives the boundary.

$$
\begin{aligned}
f(\mathbf{x}) &= \sum_{i\in\mathrm{SV}} \alpha_i y_i K(\mathbf{x}_i, \mathbf{x}) + b, \\
&\quad 0 \le \alpha_i \le C
\end{aligned}
$$

For 600 orders there are $600^2=360{,}000$ entries in the full similarity matrix. In this fit, 491 coefficients are zero. The **109 support vectors** left over contribute 68 hills and 41 dips. Of these, 38 reach the upper bound $\alpha_i=C=1$.

![RBF similarity decays with distance, while four maps show what happens as gamma rises from 0.05 to 50.](/images/notes/machine-learning/en/rbf-hills-and-gamma-sweep.svg)

*Fig. 18 A broad hill pools evidence across neighborhoods. A very narrow one can leave an island around a single order.*

At $\gamma=0.05$ the hills spread too far to follow the bank. At $0.5$ the boundary follows the ring and the flats. At 5 it grows pockets. At 50 it breaks into islands. Tune `gamma` and `C` together. One shapes the reach of a support vector, the other limits its coefficient.

How many columns did we avoid building? Take one dimension and $\gamma=1/2$. Expand the cross term in the exponential as a power series.

$$
\begin{aligned}
K(x,x') &= e^{-\frac{1}{2}(x-x')^2} = e^{-x^2/2}e^{-{x'}^2/2}e^{xx'} \\
&= e^{-x^2/2} e^{-{x'}^2/2}\sum_{k=0}^{\infty}\frac{x^k}{\sqrt{k!}}\frac{{x'}^k}{\sqrt{k!}} \\
&= \sum_{k=0}^{\infty}\phi_k(x)\phi_k(x')
\end{aligned}
$$

Here $\phi_k(x)=e^{-x^2/2}x^k/\sqrt{k!}$. The dot product runs over infinitely many powers. Computing it takes one squared distance and one exponential.

For a modest number of rows and a handful of features, the LIBSVM guide by Hsu, Chang, and Lin suggests scaling the inputs and trying RBF. With thousands of word features a linear model is often a good starting point. With tens of thousands of rows the cost of a full kernel matrix becomes a reason to compare more scalable alternatives.

### 14 The student who brought the textbook to the exam

![A student checks the question against a thick open book, one finger holding the place.](/images/notes/machine-learning/open-book-exam-student.webp)

*A whole term's reading, conveniently postponed until the exam.*

**K-nearest neighbors** (KNN) keeps the examples. When a new order arrives it finds the $k$ nearest old ones and asks them to vote. It is a lazy learner. Much of the work happens at prediction time.

For an unweighted vote, let $N_k(\mathbf x)$ contain the indices of those neighbors. The indicator $\mathbf1$ contributes one whenever the label matches the class we're counting.

$$
\begin{aligned}
d(\mathbf{x},\mathbf{x}_i) &= \sqrt{\sum_{j=1}^{p}(x_j - x_{ij})^2}, \\
\widehat{c} &= \operatorname*{arg\,max}_{c}\sum_{i\in N_k(\mathbf{x})}\mathbf{1}(y_i = c), \\
\widehat{P}(c \mid \mathbf{x}) &= \frac{1}{k}\sum_{i\in N_k(\mathbf{x})}\mathbf{1}(y_i = c)
\end{aligned}
$$

Of the closest fifteen trips, eleven were late and four on time. The late vote is $11/15\approx73\%$. That's a local estimate. With $n$ rows and $p$ features, a straightforward scan takes $O(np)$ work for distances alone per query. An index can help for suitable low-dimensional data.

We've chosen straight-line distance and one vote per neighbor. Both are choices alongside `k`. Suppose the nearest trip, 0.1 km away, was on time. Two others a kilometer away ran late. Late wins two votes to one. Weight each vote by inverse distance in kilometers and the nearby trip gets ten votes against two. The decision flips. For the five maps below we'll go back to equal votes.

Set $k=1$ and the boundary follows every stray dot. At five a few small islands remain. Fifteen gives a smoother coast. A hundred still follows much of the ring. At two hundred a suburban address finds so many on-time downtown neighbors that they outvote the suburbs and much of the bank. We have seen both extremes before, high variance and high bias.

Then Amy adds the price of the order, recorded in cents.

$$
d = \sqrt{\Delta\mathrm{east}^2 + \Delta\mathrm{north}^2 + \Delta\mathrm{total}^2}
$$

Two trips can differ by three kilometers and 300 cents. In the sum under that root, geography might contribute 9 and price 90,000. Our neighbors end up nearly three kilometers away because they bought about the same amount of food.

A common remedy is **standardization**. Estimate each mean $\mu_j$ and standard deviation $s_j$ on the training rows. Drop or skip any constant column with $s_j=0$.

$$
z_j = \frac{x_j - \mu_j}{s_j}
$$

![Fifteen votes, five neighborhood sizes, and the effect of adding price in cents to geographic distance.](/images/notes/machine-learning/en/knn-k-sweep-and-scaling.svg)

*Fig. 19 After scaling, the mean geographic distance to the chosen neighbors falls below 0.9 km.*

Scaling is a choice about what a difference should mean. If both coordinates are already in kilometers and we want physical distance, dividing each by a different standard deviation would stretch a circle into an ellipse. We'll keep kilometers when we come to delivery districts.

### 15 Naive Bayes counts three facts

Sam asks for three yes-or-no answers. Is the trip longer than six kilometers? Does it cross the river? Is it raining?

Amy splits the ledger into **255 late** and **345 on-time** orders. Within each pile she counts how often each answer is yes.

- **Far.** Among the late orders, 123 out of 255, about 48%. Among the on-time ones, 7 out of 345, about 2%.
- **Across the river.** The counts are 188 and 5, about 74% and 1%. That leaves 67 late and 340 on-time trips on the west bank.
- **Rain.** The counts are 59 and 79, about 23% in either pile. Rain can add minutes to a trip without pushing it past forty.

An order comes in from far away, on the west bank, in the rain. **Naive Bayes** assumes that within a class $c$ the features are independent. Bayes' rule then lets us multiply the class prior by the three conditional frequencies and normalize the resulting scores.

$$
\begin{aligned}
P(c\mid\mathbf x)&=\frac{P(c)P(\mathbf x\mid c)}{P(\mathbf x)},\\
P(\mathbf x\mid c)&=\prod_j P(x_j\mid c),\\
S_c&=P(c)\prod_j P(x_j\mid c),\\
P(c\mid\mathbf x)&=\frac{S_c}{\sum_{c'}S_{c'}}.
\end{aligned}
$$

Use the counts for *staying* on the west bank in the middle of each product.

$$
\begin{aligned}
S_{\mathrm{late}} &= \frac{255}{600}\cdot\frac{123}{255}\cdot\frac{67}{255}\cdot\frac{59}{255} \approx 0.0125, \\
S_{\mathrm{on}} &= \frac{345}{600}\cdot\frac{7}{345}\cdot\frac{340}{345}\cdot\frac{79}{345} \approx 0.0026
\end{aligned}
$$

Divide the first score by their sum. The result is about **83% late**. The model has a clear preference.

![Counts of long trips, crossings, and rainy trips within each class, with the two probability products on the right.](/images/notes/machine-learning/en/naive-bayes-counts-and-products.svg)

*Fig. 20 The model says 83%. All seventeen matching trips in last month's ledger were late.*

Why the gap? A long trip on the west bank points toward the southwest suburbs. Even within a class, distance and bank can carry overlapping information. Multiplying the marginal frequencies gives “west bank” the weight it usually has downtown. The model picks the right class here, but the probability deserves some caution. Seventeen observations are also a small sample for estimating a rate.

The same counting trick works for email. Count words such as *free* and *winner* in spam and ordinary mail. Smoothing keeps one unseen word from wiping out the entire product. Adding log probabilities avoids multiplying thousands of very small numbers.

![Six classifiers above the same city, each paired with a cross section through its score.](/images/notes/machine-learning/en/classifier-gallery-and-surfaces.svg)

*Fig. 21 A slope, a plane, a bowl, a landscape, and two kinds of steps can all be cut at a threshold.*

The classifiers all saw the same orders. Logistic regression and a linear SVM draw straight cuts. The squared-distance lift draws a circle. RBF bends around the ring and river. KNN draws a coastline. The three binary facts give Naive Bayes a six-kilometer arc and a border along the bank. Looking at the shape often tells us more about a model's likely mistakes than its name does.

### 16 A model with 99.14% accuracy misses every fake claim

Amy opens a different sheet. The shop has **20,000 refund claims** for training. Only **210** were fraudulent. Two columns are available at review time, the age of the account and how many refunds it requested in the previous month.

The next month brings 5,000 claims, of which 43 are fraudulent. A rule that clears every claim gets $4{,}957/5{,}000=99.14\%$ right. It misses all 43. Ordinary logistic regression at the default threshold catches 19 and lets 24 through.

One way to handle **class imbalance** is to weight the training loss. With $N$ examples, $K$ classes, and $N_c$ rows of class $c$, the setting `class_weight="balanced"` gives each class the same total weight.

$$
\begin{aligned}
\omega_c &= \frac{N}{K N_c}, \\
L &= -\frac{1}{n}\sum_{i=1}^{n}\omega_{y_i}\Bigl[y_i\log p_i \\
&\qquad\quad + (1-y_i)\log(1-p_i)\Bigr]
\end{aligned}
$$

A fraudulent example now counts about $19{,}790/210\approx94.24$ times as much as an ordinary one with the same loss. At a threshold of 0.5, the weighted fit catches all 43 and raises 259 false alarms. That factor of 94 comes from the training counts. Amy still has to work out what a missed claim costs.

**Does a weighted score of 0.5 still mean half the claims are fraudulent?** Take claims with identical features. Let $p$ be the fraction that are fraudulent and give them all the same score $q$. Count each legitimate claim once and each fraudulent one $a$ times. Differentiate the expected log loss with respect to $q$ and set the derivative to zero.

$$
\begin{aligned}
L(q)&=-ap\log q-(1-p)\log(1-q),\\
L'(q)&=-\frac{ap}{q}+\frac{1-p}{1-q},\\
q^*&=\frac{ap}{ap+1-p}.
\end{aligned}
$$

Set $a=94$. Among 95 otherwise identical claims, suppose just one is fraudulent. The 94 legitimate claims carry one vote each. The remaining claim carries 94 votes all by itself. The two sides balance at a score of **0.5**, even though the actual rate is **$1/95$, about 1.05%**.

Here each group could choose its own score. A fitted logistic regression shares coefficients across groups, so the change needn't follow this formula exactly. Before using scores to budget for refunds, Amy should check calibration on validation data with the original class proportions. Among claims with similar scores, how often does fraud actually occur?

A second approach is **resampling**. Put 94 copies of each positive example into the training set, counting the original as one of the 94. Its loss then appears 94 times. With matching normalization and relative regularization strength, this gives the same objective as integer weighting. Here 94 is a rounded approximation, and the demonstration gets the same confusion matrix.

We could also sample fewer ordinary claims, at the price of discarding information. Either way, resample only the training part of each fold. Leave validation and test frequencies alone.

![Account age and recent refunds, with an increasingly broad region flagged for review.](/images/notes/machine-learning/en/imbalance-weights-and-resampling.svg)

*Fig. 22 The weighted boundary catches more fraud and sends many more ordinary claims to Amy.*

### 17 How much is one more catch worth?

A **true positive** (TP) is fraud caught. A **false negative** (FN) is fraud missed. A **false positive** (FP) is a legitimate claim flagged for review. A **true negative** (TN) is a legitimate claim cleared.

The plain model raises 30 alarms. Of those, 19 are right and 11 are wrong. It misses 24 and correctly clears 4,946. The weighted model raises 302 alarms. Of those, 43 are right and 259 are wrong. It misses none and correctly clears 4,698.

$$
\begin{aligned}
\mathrm{Accuracy} &= \frac{TP+TN}{TP+TN+FP+FN}, \\
\mathrm{Precision} &= \frac{TP}{TP+FP}, \\
\mathrm{Recall} &= \frac{TP}{TP+FN}, \\
F_1 &= \frac{2\,\mathrm{Precision}\cdot\mathrm{Recall}}{\mathrm{Precision}+\mathrm{Recall}} \\
&= \frac{2TP}{2TP+FP+FN}
\end{aligned}
$$

Watch the denominators. **Recall** starts with the 43 fraudulent claims and asks how many we found. It rises from $19/43\approx44\%$ to 100%. **Precision** starts with Amy's review queue and asks how many entries there are fraudulent. It falls from $19/30\approx63\%$ to $43/302\approx14\%$.

For a fixed model, lowering the threshold cannot reduce recall. What happens to precision depends on the next claims admitted. Flag everyone and we have perfect recall with precision of just $43/5{,}000=0.86\%$.

The harmonic mean $F_1$ puts pressure on the smaller of the two numbers. Even precision of 1 with recall of 0.1 gives only about 0.18. Here the ordinary model scores about **0.52** and the weighted one **0.25**.

![Two confusion matrices and the costs of the two policies. Their lines cross when one miss costs about 10.33 false alarms.](/images/notes/machine-learning/en/confusion-matrices-and-f1.svg)

*Fig. 23 Moving to the weighted default catches 24 more fraudulent claims and produces 248 more false alarms.*

Subtract the two bills. If the only costs are missed fraud and false alarms, the switch pays for itself when a miss costs more than $248/24\approx10.3$ times a false alarm. The ratio **10.3** answers a question about these two decisions. The ratio **94** answered a question about the composition of the training set.

Count one false alarm as one unit. If a miss costs five, the plain model costs $11+24\times5=131$ units against 259 for the weighted model. At twenty units per miss the first bill rises to 491. The other stays at 259.

### 18 ROC curves and the order of the queue

Lay the five thousand claims in a row, lowest score first. Put a spotlight over the right-hand end. Every claim in the light goes to Amy. The left edge of the beam is our threshold $t$.

![The beam selects high scores. In the inset a separate example with two frauds and three genuine claims traces five steps on a ROC curve.](/images/notes/machine-learning/en/imbalance-spotlight.svg)

*Fig. 24 Moving the edge lets more claims in. The ordering stays fixed.*

Lower the threshold. Each fraudulent claim that enters raises the true positive rate. Each legitimate one raises the false positive rate. Plot the second rate along the horizontal axis and the first up the vertical axis.

$$
\begin{aligned}
\mathrm{TPR}(t) &= \frac{TP(t)}{TP(t)+FN(t)}, \\
\mathrm{FPR}(t) &= \frac{FP(t)}{FP(t)+TN(t)}
\end{aligned}
$$

Try the five claims in the inset of Fig. 24. With no ties, the order from highest to lowest is **fraud, legitimate, fraud, legitimate, legitimate**. Two claims are fraudulent, so each one takes us up by $1/2$. Each of the three genuine ones takes us right by $1/3$.

The first third of the plot is half full. The other two thirds are full. The area comes to $\tfrac13\times\tfrac12+\tfrac23=\tfrac56$. Now compare each fraud with each legitimate claim. The first fraud beats all three, the second beats two. Five wins in six pairs. The same **$5/6$**.

The result is the **receiver operating characteristic** (ROC) curve. Perfect ranking climbs the left edge before moving across the top. Random ordering follows the diagonal on average. The area under the curve, **AUC**, has a useful interpretation in pairs. In the integral below, $u$ is the false positive rate and $\mathrm{ROC}(u)$ is the height of the curve.

$$
\begin{aligned}
\mathrm{AUC} &= \int_0^1 \mathrm{ROC}(u)\,\mathrm{d}u \\
&= P(s_+ > s_-) + \frac{1}{2}P(s_+ = s_-)
\end{aligned}
$$

Draw one fraudulent claim and one legitimate one at random. Award one point if the fraudulent claim scores higher, half for a tie, and zero if it scores lower. Average over all possible pairs. That is AUC. A value near 0.99 tells us about the ranking. It doesn't tell us that 99% of claims were classified correctly.

Leave account age out and retrain. AUC drops from **0.992 to 0.92**. Counting a tie as half a miss, that's about eight lost points per thousand pairs versus eighty. The ranking loss has grown **tenfold**. Many of the false claims in this example came from newly opened accounts.

![ROC curves with and without account age, and the two operating points of the ordinary and weighted models.](/images/notes/machine-learning/en/roc-auc-comparisons.svg)

*Fig. 25 The curves at left illustrate the effect of account age. On the right, the two points come directly from the confusion matrices in Fig. 23.*

At the same numerical threshold of 0.5, the plain model catches 19 with a false positive rate of $11/4957\approx0.22\%$. The weighted model catches 43 at $259/4957\approx5.22\%$.

Lower the ordinary model's threshold far enough and it too catches all 43 in this sample. Changing the threshold moves us along the existing curve. Retraining with weights may change the ordering as well. The near overlap here is an observation about these data.

If Amy can inspect thirty claims a night, it is worth asking one last, very concrete question on validation data. How many of the first thirty actually need her attention?

---

## 3 Clustering along the river

Amy would like to send out different coupons in different neighborhoods. She pulls up last month's 600 orders, hides the delivery time and the late flag, and keeps just the two coordinates.

Most of the dots gather around the kitchen. A smaller group sits in the southwest. Another lies across the river to the northeast.

The awkward addresses are the apartments on the east bank. Walk along the embankment and the two ends of the row are kilometers apart. Look across the water and the offices are almost close enough to touch. Ben still has to ride all the way to the bridge.

Until now we could always look up $y$ somewhere. There isn't a row in Amy's ledger that says “I belong to neighborhood three.” **With only the coordinates to go on, what makes two households neighbors?**

### 19 K-means puts four pins in the map

Suppose Amy can print four kinds of coupon. Put $k=4$ pins in the map, one for the center of each neighborhood. We'll call each center a **centroid**.

Hold the pins still. Assign each order to its nearest pin. Now hold the assignments still. Move each pin to the mean position of the orders that chose it.

$$
\begin{aligned}
c_i&=\arg\min_j\|\mathbf x_i-\boldsymbol\mu_j\|^2,\\
\boldsymbol\mu_j&=\frac{1}{|C_j|}\sum_{i\in C_j}\mathbf x_i.
\end{aligned}
$$

Why the mean? Back in Section 1 we had to quote a single delivery time to everyone. The mean gave us the smallest sum of squared errors. Do the same calculation twice, once for east and once for north, and we have the new location of the pin.

Add up the squared distances from all the orders to their own pins. This within-cluster sum of squares is called **inertia**.

$$
J=\sum_{i=1}^{n}\|\mathbf x_i-\boldsymbol\mu_{c_i}\|^2.
$$

Changing assignments lets an order move to a closer pin. Moving the pins gives each group the best center for its present members. Neither step can increase $J$. In the first round the pins jump into the crowds. Then they move by smaller and smaller amounts. This time they come to rest after **15 rounds**, with $J$ close to **2,096**.

Amy turns the late flags back on. Almost every order around two of the pins, in the southwestern suburbs and around the university, ran late. She had been thinking of sending extra coupons there. Sam circles the same two spots as **possible sites for a second kitchen**. Before signing a lease they'll need to check the bridges, the roads, the rent and the lunch rush. The pins have only accounted for squared distances as the crow flies.

**Can all four pins sit still in the wrong places?** Start again with two downtown, one by the university and one on the riverbank. That leaves the southwest empty. Downtown splits in half, with the entire suburb assigned to the western half. Nobody wants to move first. This time $J$ stops at **4,096**.

We've found a local minimum. One remedy is to try several starts with `n_init` and keep the run with the lowest inertia. Another is to give the second pin a better chance of landing somewhere useful.

**K-means++** picks an order at random as the first center. Let $D_i$ be the distance from order $i$ to the nearest center already chosen. Draw the next center with probability

$$
P(i)=\frac{D_i^2}{\sum_j D_j^2}.
$$

One house lies four kilometers from its nearest pin. Another lies just one kilometer away. The first is sixteen times as likely to get the next pin. The southwest has a fighting chance.

![Two placements of four centroids and a curve showing inertia for one through eight centers.](/images/notes/machine-learning/en/kmeans-convergence-badstart-elbow.svg)

*Fig. 26 Two runs settle in different places. The curve asks how much Amy gains by printing one more kind of coupon.*

For $k=1$ through $8$ the figures are **10,542, 5,912, 3,131, 2,096, 1,674, 1,300, 1,116 and 969**. Adding a fourth pin saves 1,035. A fifth saves only 422. Looking for a bend like this one near four is the **elbow method**.

Why bother looking for a bend? We could get the error all the way down to zero by putting a pin on every order. Amy would have to print 600 kinds of coupon.

Draw the perpendicular bisector between any two pins. Each side goes to the nearer pin. The resulting straight edges enclose convex regions, a poor fit for that long, narrow stretch of apartments. About a third of the strip at the north end joins the university. The southern part picks up **29 downtown orders** from across the water.

### 20 Hierarchical clustering starts with the nearest doors

Try starting at the other end. Give each of the 600 orders its own neighborhood. Merge the best pair. Of the 599 groups left, merge another pair. By the time the whole city is one neighborhood we've made 599 joins. We can draw them as a tree.

For two houses, measuring the distance is easy. What should we measure once we have three buildings on one side and half a street on the other?

**Single linkage** takes the closest pair across the two groups. **Complete linkage** takes the most distant pair. **Average linkage** measures every pair across the divide and takes the mean. Write $d_{ab}$ for the distance between two homes.

$$
\begin{aligned}
d_{\rm single}(A,B)&=\min_{a\in A,b\in B}d_{ab},\\
d_{\rm complete}(A,B)&=\max_{a\in A,b\in B}d_{ab},\\
d_{\rm average}(A,B)&=\frac{\sum_{a\in A,b\in B}d_{ab}}{|A|\,|B|}.
\end{aligned}
$$

Picture a row of streetlights ten meters apart. With single linkage we can follow the chain all the way down the street at ten meters per join. With complete linkage the distance between the ends soon becomes expensive. This is the choice behind `linkage`.

For the city map we use **Ward's method**. It brings back the sum of squares. If two neighborhoods have to share a single pin, how much extra squared distance will that cost?

$$
\Delta J=\frac{|A|\,|B|}{|A|+|B|}
\|\boldsymbol\mu_A-\boldsymbol\mu_B\|^2.
$$

Take two households two kilometers apart. The shared pin lands halfway between them. Each pays $1^2$, for an increase of two. Now put ten households on each side, keeping the same distance between centers. The increase is twenty. At each step we take the pair with the smallest increase. A join, once made, stays made.

![A horizontal cut crosses four branches of a dendrogram. The apartments form one continuous strip on the map.](/images/notes/machine-learning/en/hierarchical-dendrogram-cut.svg)

*Fig. 27 Only a few leaves are shown. Count the vertical branches crossing the cut to count the groups.*

To read a **dendrogram**, pick two leaves at the bottom and follow their branches up. The height of the first horizontal bar where they meet tells us the scale of their merger. Two leaves can sit side by side on paper simply because that was a convenient way to draw the branches.

A cut through the long branches in Fig. 27 gives four groups. The neighbors along the bank have already joined low in the tree. The join across the river lies above our cut. This time the whole row of apartments gets the same coupon.

### 21 Where DBSCAN stops

A handful of houses lie well outside the city. Both methods so far give every one of them a neighborhood. Amy would quite like to see those long trips up the hill separately.

Draw a circle of radius $\varepsilon$ around order $\mathbf x_i$. Set `eps` to 0.6 km and `min_samples` to four. Count the order at the center too.

$$
\begin{aligned}
N_\varepsilon(i)&=\{j:d(\mathbf x_i,\mathbf x_j)\le\varepsilon\},\\
i\text{ is a core point}&\iff |N_\varepsilon(i)|\ge 4.
\end{aligned}
$$

Start at a **core point** and color the orders inside its circle. Whenever another core point turns up, draw a circle around that one and keep going. The ends of the embankment can be kilometers apart and still belong to the same cluster.

One house at the end of the row has only three orders in its own circle. It lies inside the circle of a core point next door. It's a **border point**. It gets the neighborhood coupon, but it can't pass the coupon farther up the hill. A house outside the reach of every core point is left as **noise**.

That stopping rule matters. A sparse string of border points between two crowds can't carry the color across. Connecting the crowds takes a chain of core points, each within reach of the next.

![A cluster grows along the bank through neighboring core points. Three maps show radii of 0.3, 0.6 and 1.0 km.](/images/notes/machine-learning/en/dbscan-flood-and-eps-sweep.svg)

*Fig. 28 Keep the minimum count at four and change only the radius. Fifteen groups become four, then three.*

At **0.6 km** we get **four groups** and **51 orders** left out. Shrink the circle to **0.3 km** and the links break. We have **15 groups** and **141 noise points**. At **one kilometer** neighborhoods begin to run together. Only **three groups** remain.

DBSCAN lets the number of groups emerge from the data. We still have to choose what counts as dense. A single building downtown can supply four orders. Out in the suburbs that might take several blocks. One radius has a hard time doing justice to both. Those 51 orders are isolated at this particular scale. They still belong in the ledger.

### 22 A Gaussian mixture gives the bridge a split vote

An order at the bridge is close to the downtown crowd and right on the edge of the riverside apartments. Move it a few meters and its neighborhood number might change. Amy would like to know how closely it resembles a typical riverside order.

Replace each pin with a [two-dimensional Gaussian](/en/notes/normal-distribution/). Viewed from above, points of equal density trace ellipses. The mean $\boldsymbol\mu_k$ places the center. The covariance $\boldsymbol\Sigma_k$ sets the orientation and the lengths of the axes. The mixture weight $\pi_k$ tells us the share of orders attributed to this component overall.

This time we fit **$K=5$** components. Four settle over the main neighborhoods. A fifth spreads wide enough to take in scattered homes on the outskirts. We give them their place names after the fit.

$$
\begin{aligned}
p(\mathbf x)&=\sum_{k=1}^K\pi_k\,\mathcal N(\mathbf x\mid\boldsymbol\mu_k,\boldsymbol\Sigma_k),\\
\pi_k&\ge 0,\qquad \sum_k\pi_k=1.
\end{aligned}
$$

To draw an ellipse we need to know which orders belong to it. To tell which orders belong to it we need the ellipse. **Expectation maximization**, or EM, takes turns answering those questions.

In the **E-step**, hold the ellipses still. For order $i$, work out how much density each component contributes at that address. Divide by the total contribution from all five. This fraction is the component's **responsibility** for the order.

$$
\begin{aligned}
q_{ik}&=\pi_k\,\mathcal N(\mathbf x_i\mid\boldsymbol\mu_k,\boldsymbol\Sigma_k),\\
r_{ik}&=\frac{q_{ik}}{\sum_j q_{ij}}.
\end{aligned}
$$

In the **M-step**, hold those fractions still. When we computed the mean position of the riverside orders before, each address had either one vote or none. Now it can have 0.69 of a vote. Add up the votes for each component, $N_k=\sum_i r_{ik}$, then use them to update its center, shape and share.

$$
\begin{aligned}
\boldsymbol\mu_k&=\frac{1}{N_k}\sum_i r_{ik}\mathbf x_i,\\
\mathbf u_{ik}&=\mathbf x_i-\boldsymbol\mu_k,\\
\boldsymbol\Sigma_k&=\frac{1}{N_k}\sum_i r_{ik}\mathbf u_{ik}\mathbf u_{ik}^{\mathsf T},\\
\pi_k&=N_k/n.
\end{aligned}
$$

The two steps alternate, keeping the log likelihood of the observed orders from decreasing. This run settles after about **11 rounds**. The riverside ellipse stretches along the bank with an aspect ratio of about **17 to 1**. For the order at the bridge, the riverbank gets **69%** of the vote, downtown **22%**, and the other three components **9%** between them.

![Five Gaussian ellipses cover the city. Four smaller maps compare the treatment of the riverbank and isolated homes.](/images/notes/machine-learning/en/gmm-em-and-four-clusterers.svg)

*Fig. 29 Follow the narrow strip east of the river. The pins divide it, the tree and the dense neighborhoods keep it together, and the ellipse gives the bridge a split vote.*

Those percentages tell us how the model accounts for the order. To find out which coupon the household will actually use, Amy will have to send one.

---

## 4 Twenty columns on one sheet of paper

Sending coupons by address soon runs into a snag. In one apartment someone orders a single box of spicy dumplings late at night. Next door a family orders six boxes every weekend. It's a short walk between the two doors and a long way from one useful offer to the other.

![A reader eats alone at night while a family shares dumplings around a table. A small neighborhood map lies between them.](/images/notes/machine-learning/midnight-customers-and-second-kitchen.webp)

*Two households next door to each other might be far apart on another map.*

### 23 Principal component analysis and the direction of a shadow

Amy switches from orders to customers. Her new table has **400 rows, one per customer, and 20 columns**. How often do they order? How much do they spend? What fraction of their orders come late at night? How often do they ask for something spicy, order vegetarian dumplings or use a coupon?

Plot two columns at a time and we need $\binom{20}{2}=190$ scatterplots. By the last one it's hard to remember who was in that little group by the edge of the first.

Start with two columns, the share of orders placed late at night and the share that were spicy. In this sample the two tend to rise together. The dots form a slanted band. If we can keep just one number for each customer, what should it be?

Draw an axis through the center of the cloud. Drop a perpendicular from each dot to the axis and read off the position of its shadow. Turn the axis across the band and the shadows bunch up. Turn it along the band and they spread out. **Principal component analysis** (PCA) takes the direction with the most spread in the projected values as its first principal direction.

Here that one axis retains about **93% of the variance** in the two columns. The variance measures differences between customers. Back at the dartboard in Section 8 we kept one address fixed and measured how much its prediction changed across five training samples.

Add distance from the kitchen as a third column. The dots float up into space. Find the longest direction, then look for the greatest remaining spread in a direction perpendicular to the first. Those two axes span a sheet of paper. Project the dots onto it. The first axis accounts for **73%** of the variance and the second another **24%**. Together they keep **97%**. We lose only the small variations in the thickness of the cloud.

**How do we turn the axis with algebra?** Subtract each column's mean to form the centered matrix $X$. Here we also divide by the column standard deviations. With money, counts and proportions side by side, we'd hate to see the axis swing around just because we changed dollars to cents. For a later prediction task, fit these transformations and the axes inside each training fold.

Pick a unit vector $\mathbf w$. The 400 projected coordinates are $X\mathbf w$. We fix the length at one to compare directions fairly. Doubling the length alone would quadruple the variance.

$$
\begin{aligned}
S&=\frac{X^{\mathsf T}X}{n-1},\\
\operatorname{Var}(X\mathbf w)
&=\frac{\|X\mathbf w\|^2}{n-1}\\
&=\mathbf w^{\mathsf T}S\mathbf w.
\end{aligned}
$$

There's the covariance matrix $S$ that set the direction of the Gaussian ellipses. Arrange its orthonormal eigenvectors $\mathbf v_1,\ldots,\mathbf v_p$ in decreasing order of eigenvalue. We can write any unit direction as $\mathbf w=\sum_j a_j\mathbf v_j$. Then

$$
\begin{aligned}
\mathbf w^{\mathsf T}S\mathbf w
&=\sum_j a_j^2\lambda_j\\
&\le\lambda_1\sum_j a_j^2=\lambda_1.
\end{aligned}
$$

The projected variance is a weighted average of the eigenvalues. The largest it can reach is $\lambda_1$, and pointing along $\mathbf v_1$ gets us there. For the second axis we have to stay perpendicular to the first. Remove that first option and repeat the argument.

We can also take the singular value decomposition $X=U\Sigma V^{\mathsf T}$ directly. The columns of $V$ give the directions, with eigenvalues $\lambda_j=\sigma_j^2/(n-1)$. Keep the first $m$ columns in $V_m$. Here's the new table and the cumulative fraction of variance it explains.

$$
\begin{aligned}
Z&=XV_m,\\
\mathrm{EVR}_{1:m}&=\frac{\sum_{j=1}^m\lambda_j}{\sum_{j=1}^p\lambda_j}.
\end{aligned}
$$

![A line and a plane catch the shadows of two clouds. Below them are twenty variance shares and a scatterplot of 400 customers.](/images/notes/machine-learning/en/pca-projections-and-customer-clouds.svg)

*Fig. 30 These projections use three different tables. In the full twenty-column table the first two axes account for 38% and 28%.*

The $400\times20$ table now fits in $400\times2$. Four clouds come into view. Amy goes back to the original columns and colors the dots by the share of late-night orders. The group on the right lights up. She switches to coupon use. The same group lights up again. **Night owls.**

The group at the bottom orders lunch at the office. Farther up are the families who eat together on weekends. The little group at the very top orders far more dumplings at a time than anyone else. Those customers look like people having friends over.

PCA supplied the coordinates. Amy supplied the names by returning to the ledger. That **66%** has a precise denominator, the total variance in the twenty columns. If the next task is to predict coupon use, a quiet little feature in the remaining 34% might be just the one we need.

---

## 5 A neural network learns new coordinates

### 24 The last cut of a multilayer perceptron is still straight

Unfold the map of 600 deliveries one last time. Downtown orders arrive on time. The outer ring runs late. A narrow strip of late orders hugs the east bank. Wherever we moved the logistic regression line in Section 11, something got left on the wrong side.

In Section 13 we thought to add $\mathrm{east}^2+\mathrm{north}^2$ to the table. A straight cut upstairs could then draw a circle downstairs. What would we have added if we hadn't spotted the circle?

Let's change coordinates again. This time we have a different way to judge the new ones. With PCA we looked at the spread of the projected dots. Now we have the late flag. We can ask **how well the new coordinates predict a late delivery**.

Take a logistic regression apart. First comes a weighted sum with a bias, then an S-shaped function $\sigma$. Put sixteen such units side by side. Each sees the same east and north coordinates with its own weights and bias. That gives us sixteen numbers. A second row of sixteen units reads all sixteen numbers from the first. One last unit reports the probability of a late delivery.

This is a **$2\to16\to16\to1$ multilayer perceptron** (MLP). The two inner rows are hidden layers. With the sigmoid activations used in this example, an order travels from left to right in three steps.

$$
\begin{aligned}
\mathbf h_1&=\sigma(W_1\mathbf x+\mathbf b_1),\\
\mathbf h_2&=\sigma(W_2\mathbf h_1+\mathbf b_2),\\
p&=\sigma(\mathbf w^{\mathsf T}\mathbf h_2+b).
\end{aligned}
$$

Count the parameters. The first row gets two weights and a bias per unit, $16\times3=48$. The next gets sixteen weights and a bias per unit, $16\times17=272$. The last unit gets another seventeen. In all, **337 numbers** determine how the map bends.

What if we leave out the hidden activations? Expand the first two layers.

$$
\begin{aligned}
&W_2(W_1\mathbf x+\mathbf b_1)+\mathbf b_2\\
&=(W_2W_1)\mathbf x+(W_2\mathbf b_1+\mathbf b_2).
\end{aligned}
$$

A new set of weights and a new bias. Even a hundred such layers collapse to one affine transformation. Put a sigmoid at the end and the set of locations with probability one half is still a straight line. The nonlinear steps in between let the map bend. Another common activation is $\operatorname{ReLU}(z)=\max(0,z)$.

**How does a weight near the input know which way to move?** An order ran late and the network gave it only $p=0.2$. From the binary log loss in Section 11 we get a derivative of $p-y=-0.8$ at the output score $z$. Suppose the weight from one second-layer unit to the output is $0.5$. The derivative with respect to that unit's output is $-0.8\times0.5=-0.4$.

If that unit currently outputs $h=0.5$, going back through its sigmoid multiplies by $h(1-h)=0.25$. By the time we reach its weighted sum, the derivative is $-0.1$. Where a unit feeds several others, add the contributions coming back along all the paths.

This repeated use of the chain rule is **backpropagation**. Once we have the derivatives, a gradient descent step for all the parameters $\theta$ looks familiar.

$$
\theta\leftarrow\theta-\eta\nabla_\theta L.
$$

After **432 passes** through the 600 orders, the network's training log loss reaches **0.09**. Logistic regression stopped at **0.575** on the same orders. We still need fresh deliveries to tell us how much better tomorrow evening will go.

![A two-hidden-layer network and its city boundary. A second network with two final hidden units makes the learned coordinates visible.](/images/notes/machine-learning/en/mlp-architecture-and-space-folding.svg)

*Fig. 31 Some units and connections are omitted above. Follow the same orders from left to right through the smaller network below.*

Pause at the lower right of Fig. 31. To see what a hidden layer does, we shrink the second row from sixteen units to **two and retrain**. Take the two numbers those units produce as horizontal and vertical coordinates. Plot all 600 deliveries again.

Downtown used to be surrounded by late orders. Now it's tucked into a corner. The last unit can separate most on-time deliveries with one straight cut along $\mathbf w^{\mathsf T}\mathbf h_2+b=0$. Trace that cut back to east and north and it curves around downtown, pulling in beside the river.

If Sam wants minutes again tomorrow, we can keep the hidden architecture. Let the last layer report a real number directly, $\widehat t=\mathbf w^{\mathsf T}\mathbf h_2+b$. Retrain on actual minutes with mean squared error and we have a regression network.

Put the boundary back in the gallery in Fig. 21. Its closest relative by eye is the RBF SVM. The network learned two layers of coordinates from the labels. The SVM started with a rule for how similarity falls with distance and learned how much weight to give each support vector.

A photo of dumplings, a voice order or a message saying “same as last time, a little less spicy” takes some ingenuity to turn into useful columns by hand. A neural network can learn those representations layer by layer. For our tidy table of distance, weather and time of day, I'd try the gradient boosting model from Section 10 first. That gives the network a score to beat.

---

## The next time it rains

Fifteen models later, we've only changed the question a handful of times. When I come across a model I haven't seen before, I like to ask three things.

**What question does it answer?** “38 minutes” and “a 30% chance of running late” take up about the same space on a phone. They need different labels and different losses. With no labels, do we want to put customers into groups or just get a good look at them?

**What shape can it draw?** A straight line can't enclose downtown. The nearest pin has trouble following the riverbank. Sketching the boundary we expect on a scrap of paper often helps more than memorizing another name.

**How does it learn that shape?** A tree compares the error saved by each cut. A mixture alternates between assigning shares and fitting ellipses. A network sends derivatives back along its connections. Sometimes, as with PCA, a single matrix decomposition will do.

When it's our turn, leave next month's orders in a drawer. Validate on earlier months, refitting preprocessing inside each training fold, tuning the settings and keeping complexity in check. If we're predicting the future, the validation period should follow the training period. Once the model and threshold are settled, open the drawer.

One last stop at Amy's desk. How many claims can she check in an evening? How many minutes does an extra review cost? How much does a missed claim cost? Only now do we know what to make of that 99.14% score.

![Starting points for predicting numbers, predicting labels, finding groups and reducing dimensions, with three questions and four final checks.](/images/notes/machine-learning/en/model-choice-compass.svg)

*Fig. 32 Start with the question and pick a first model you can check.*

![Rain on the window again. Ben waits at the counter with his helmet while Amy checks the open refunds ledger.](/images/notes/machine-learning/second-rain-calm-dispatch.webp)

*A month later, another wet evening.*

The countdown gives itself about six extra minutes. The kitchen hands Ben the orders most likely to run late first.

Amy watches the refunds sheet all evening. The most boring spreadsheet in the shop has become her favorite.

Ben trains a model on his treasured shortcuts. About half of them really do save time.

Sam still can't fold a fitted sheet.
