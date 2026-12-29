---
title: When should a shopping agent walk away?
description: Follow an over-budget order from tool-use demonstrations to four competing trajectories, then inspect the training logs to see which mistakes GRPO and GiGPO actually corrected.
date: 2026-12-29
lang: en
translationKey: shopping-rl
series: Large language models
study: true
---

One of the hardest things to teach a shopping agent was when to press **Back**.

A shopper approved two air-conditioning compressors and set a limit of **1,340 yuan**. The agent opened the first listing and selected the requested variant. The price range finally resolved to a single number.

**1,480 yuan.**

Two versions of the model took exactly the same first three steps. They parted ways on the fourth.

- **The supervised model** pressed *Buy now*. The order went through, 140 yuan over budget.
- **The later V10 model** returned to the results, opened the other listing, selected the variant and saw 1,200 yuan. It bought that one on step seven.

![An open catalog, two price tags and a shopping basket balanced on a scale.](/images/notes/shopping-rl/cover-sketch.webp)

*Fig. 1 Both episodes end in a purchase. The difference lies in the three actions between going back and selecting a new variant.*

That was a real switch on the development set. For the arithmetic, let us use a smaller example.

The shopper approves two baking molds, A and B. After selecting the right variants, their prices are **19 yuan** and **12 yuan**. You are looking at A. The budget is **15.50 yuan**.

Would you give up before opening B?

<study-example kind="budget"></study-example>

Keep those numbers in mind. We will use the same order to **learn actions from demonstrations, compare choices by their outcomes and trace credit back to a particular step**.

I use this note two ways. On a first pass I follow the order and try to guess the sign of each calculation. On a review pass I jump back from the ten-minute guide at the end and say my answer aloud before opening the solution.

Linked interview questions adapt public interview reports and study collections. Company labels follow the source categories. The others are my own checks. Worked examples are distinguished from measured results.

## 1 Let the model shop

### What can it see?

In this project, Qwen3.5-2B interacts with ShopSimulator v2.1. The shopper gives the requirements once. After that, the model and the store take turns for up to 35 steps.

The catalog has 23,421 products. Multi-field BM25 search retrieves up to 150 results, displaying 20 per page. Titles and model numbers carry weights of 3.0 and 2.5. An exact string match is valuable when the shopper names a particular model.

The agent has **13 tools**. A typical purchase uses four of them in sequence.

1. `search_products` finds candidates. “From 12 yuan” is only a lower bound.
2. `open_product` opens a listing. Does it offer the variant the shopper wants?
3. `select_option` fills in the required options. Read `selected_price` for the actual quote.
4. `buy_now` submits the order and ends the episode. There is no second attempt.

Which tool took us back at the start? On a product page, `prev_page` restores the search results. The similar-sounding `back_to_search` opens the search form, so the agent would have to search again.

Other tools turn pages and inspect descriptions, features, reviews and attributes. The agent can walk away with `finish_without_purchase`. Even `think` costs a step. Each turn allows one call.

Why so many steps? The 12 yuan advertised price might buy the entire mold set, or it might buy only the lid. The store reveals more information after you select a variant.

This is a **partially observable sequential decision problem**. Each choice depends on what the model has already seen, and its choice determines what it gets to see next.

### Draw what the agent actually knows

Give a program the store database and the solution looks almost trivial. Filter out unauthorized variants and prices above budget. Choose a survivor.

Take the database away and give the agent a single page. It now has another decision to make. **Do I have enough evidence to act?**

![The current A page is identical. One history contains B's quote. The other contains a selection without a price.](/images/notes/shopping-rl/en/belief-trajectory.svg)

*Fig. 2 Lower the budget to 9.50 yuan. The top agent can stop. The bottom one must check. Section 8 turns this into a real experiment.*

This is how I make sense of a **Markov decision process** (MDP). Start on the simulator's side.

- The **state** $s_t$ contains what the next transition needs, such as the current page, selected variant, verified quotes and remaining steps.
- The **action** $a_t$ is a tool call. The environment updates its state according to $P(s_{t+1}\mid s_t,a_t)$.
- The **reward** $r_t$ evaluates a transition. Many intermediate steps receive nothing until the order ends.

The Markov property says that given a sufficiently complete state and the action, predicting what happens next needs no earlier history. If scoring depends on previous price checks and our state forgets them, the definition is incomplete.

Cross to the model's side. It receives an **observation** $o_t$, perhaps one page of products. Only part of the state is visible. This gives a **partially observable Markov decision process** (POMDP).

Write the request and events so far as a history $h_t$. A policy assigns probabilities to the next action given that history.

$$
\begin{aligned}
h_t&=(o_0,a_0,\ldots,o_t)\\
a_t&\sim\pi_\theta(\,\cdot\mid h_t)
\end{aligned}
$$

From a store reset to termination is an **episode**. Running the policy through it is a **rollout**. The record of observations, actions and rewards is a **trajectory** $\tau$. Four attempts at one task produce four trajectories.

> **Interview 01** Can we save context by keeping only the latest page?
>
> Test a summary after listing the evidence needed for the decision. Keep authorized variants, budget, observed prices, current selections and failed operations in structured memory, each with its source.
>
> Try the two histories in the figure. If compression gives them exactly the same input, a policy reading only that input cannot reliably separate them. Fix memory before training another model.

### Who does the work in a tool call?

The model can generate a tool name and arguments. An external executor sends the request, changes the store state and delivers the result. A crucial handoff happens when the model stops generating.

A plan might be “verify A first, then check B.” Take an **action**, receive an **observation** and revise the plan. That is the intuition behind [ReAct](https://arxiv.org/abs/2210.03629), which interleaves reasoning and acting. The protocol here expects one call per turn without requiring a long written rationale.

> **Interview 02** How does ReAct differ from chain-of-thought reasoning? Does writing “I checked” count?
>
> Chain-of-thought (CoT) can work entirely from existing inputs. ReAct brings external actions and fresh observations into subsequent decisions. Function calling specifies how the model requests execution.
>
> Look for the request, response and state change in the execution log. A price invented by the model is no external evidence. A deterministic workflow may be sufficient when the required steps are fixed.
>
> [Adapted from Agent Interview Hub](https://github.com/Zchary1106/agent-interview-hub/blob/e5b92617455e5ecc105162a22a42796c3041162d/%E9%80%9A%E7%94%A8%E7%9F%A5%E8%AF%86/Agent%E6%A0%B8%E5%BF%83%E6%A6%82%E5%BF%B5%E9%9D%A2%E8%AF%95%E9%A2%98-%E8%BF%9B%E9%98%B6%E7%AF%87.md#L8)

### Who catches an illegal action?

The model never receives the hidden target ID, answer or reward as part of a page. The renderer rejects observations containing private grading fields.

In the other direction, an Action Guard checks the proposed call. Does the tool exist? Are its arguments valid? Was that product actually listed on the previous page?

Invent a product ID and the store stays put. The model receives an error and the available actions. Three consecutive rejections end the trajectory.

![A proposed tool call passes through the guard into the store. The lower row separates assistant actions from observations.](/images/notes/shopping-rl/en/agent-env-loop.svg)

*Fig. 3 Follow the upper loop once, then read the strip below. Red spans come from the agent. Gray spans provide its context.*

A guard can reject an imaginary button. The 19 yuan product has a perfectly real *Buy now* button. Pressing it is a legal operation.

**Who decides whether the agent spent the money well?**

> **Interview 03** Why can valid JSON still fail at execution? Which demonstrations would you add?
>
> Parsing only checks syntax. Verify the tool name, required arguments and types, visible product IDs and whether this page permits the operation. A call that passes all those checks can still select the wrong variant.
>
> Keep successful calls and recoverable errors, such as retrying an empty search with another keyword or completing missing options. Test authorization, budget and duplicate submissions separately for irreversible actions. Enforce permissions and idempotency in the executor in production.
>
> [Adapted from interview reports · Meituan](https://github.com/ninetyhe-90/ai-engineering-interview-questions-company-wise-zh-cn/blob/54e9baa6d7ae2f8ea2ca72fd75cef7d876da3374/README.md#L1790)

> **Interview 04** The agent keeps searching. How do you distinguish a reasoning error from a tool or executor failure?
>
> Find the first repetition and check its input. If results never entered the context, fix the executor. If arguments never changed, check whether the error offered an actionable alternative. If the model fabricated a page, inspect the tool-call stop boundary.
>
> Limit steps, repeats and timeouts. Keep the last valid observation. The guard termination rate tells me how often a fallback intervened. A forced stop cannot count as a learned decision to walk away.
>
> [Adapted from interview reports · ByteDance](https://github.com/ninetyhe-90/ai-engineering-interview-questions-company-wise-zh-cn/blob/54e9baa6d7ae2f8ea2ca72fd75cef7d876da3374/README.md#L1419)

Back to the valid but unaffordable purchase. We need the judge to tell us what was wrong.

### Scoring an ordinary order

On ordinary shopping tasks, [Reward v3](https://github.com/LHY-dlut/shopping-agent-budget-recovery/blob/97411333bd5b9b75049f668251a1a37d23a54c0c/upstream/environments/ShopSimulator/shop_env/web_agent_site/engine/reward.py) grades the final outcome. Check category and budget first. A confirmed hard violation scores $-0.85$. When a required price cannot be verified, the result is flagged as unverifiable.

Once the hard checks pass, the grader considers preferences. Brand, model, core functions and key options carry weights of 0.35, 0.25, 0.25 and 0.15. A dimension the shopper never requested stays out of the denominator.

Let $I$ be the active requirements and $s_i$ the degree of match for item $i$. The total match score is

$$
S=\frac{\sum_{i\in I}w_i s_i}{\sum_{i\in I}w_i}
$$

Suppose the shopper asked only for brand and model. Getting the brand right and the model wrong gives $0.35/(0.35+0.25)\approx0.58$. Counting the two unrequested features as failures would give just 0.35.

The grader computes evidence coverage $C$ in the same way, replacing each $s_i$ with the fraction it can verify. This measures the evidence available to the grader. Counting page visits would measure something else.

- A fully supported match scores **1.00** for the target item and **0.55** for an equally suitable alternative.
- A partial match earns $-0.30+0.55S$, capped at 0.25.
- A justified stop after enough search earns $-0.15$. An early exit earns $-0.35$. Loops and exhausted step budgets earn $-0.65$ and $-0.50$ respectively.

We will need a separate rule for buying, switching and walking away. Its most revealing difference is the score for buying nothing.

> **Interview 05** Why not put price, brand and model into one weighted sum?
>
> If overspending costs 0.2 but matching brand and model earns 0.6, soft preferences can pay for breaking the budget. I first check explicit prohibitions and then rank feasible outcomes.
>
> Keep a separate result for unverifiable facts. A missing quote establishes neither affordability nor excess. Log the invalid fraction during training. Fix the evaluation denominator and failure rules so difficult orders stay in the report.
>
> [Adapted from interview reports · JD.com](https://github.com/ninetyhe-90/ai-engineering-interview-questions-company-wise-zh-cn/blob/54e9baa6d7ae2f8ea2ca72fd75cef7d876da3374/README.md#L1682)

## 2 Learn to place an order

### Where a good demonstration comes from

Starting with trial and error has a practical difficulty. The model must string together several legal calls before it even sees an order worth learning from.

I began with **supervised fine-tuning**, or SFT. A stronger teacher operates in the same store. Successful trajectories become demonstrations.

In the [early collection](https://github.com/LHY-dlut/shopping-agent-budget-recovery/blob/97411333bd5b9b75049f668251a1a37d23a54c0c/upstream/docs/data-collection.md), DeepSeek-V4-Flash generated 2,498 trajectories. Of those, 1,026 passed strict acceptance. The frozen subset contained 800 training examples and 200 validation examples.

The later [curriculum](https://github.com/LHY-dlut/shopping-agent-budget-recovery/blob/97411333bd5b9b75049f668251a1a37d23a54c0c/upstream/docs/sft.md) used another manifest with 1,192 examples, including 1,073 for training and 119 for development. Its three cumulative stages used 256, 799 and 1,073 training examples to teach the protocol, constraints and longer paths.

These counts belong to different experiments. When a number looks unfamiliar, check which manifest the run used.

### What passed from teacher to student?

A teacher navigates the store and a student imitates the actions on each page. This is **behavior cloning** (BC). Keeping the generated action sequences and corresponding observations is also a kind of sequence-level distillation. We never fitted the teacher's entire vocabulary distribution here.

Even a successful path can contain lucky detours. I inspect whether the item satisfies the request, whether the next action uses the tool's response, and whether the teacher's last move would still make sense across the budget boundary.

> **Interview 06** If students learn successful trajectories, should all failed ones be discarded?
>
> Imitating a mistaken purchase would teach the mistake. Keep the history before failure and ask a teacher to demonstrate recovery. Pair the same prefix with a better response for preference learning. Keep the failure itself as a regression test.
>
> Repeatedly letting students visit states and asking an expert to label those actual states approaches the idea behind [DAgger](https://arxiv.org/abs/1011.0686). The fixed teacher data and the later 144 mixed examples did not implement that full procedure.

A detail about the curriculum is easy to get wrong in an interview. The three lists contain 256, 799 and 1,073 examples. With one pass per stage, the first 256 are seen three times. The last 274 are seen once. Calling this 2,128 distinct examples would turn repeated exposure into new data.

### What to read and what to imitate

One search returns as many as twenty products. Add repeated searches, option selections and page changes and a trajectory can span ten thousand tokens. The assistant's own contribution may be a handful of short calls.

Training keeps the entire conversation but sets labels outside the assistant actions to `-100`. The trick is finding exactly where each assistant turn begins. Here is a simplified version of the [dataset code](https://github.com/LHY-dlut/shopping-agent-budget-recovery/blob/97411333bd5b9b75049f668251a1a37d23a54c0c/upstream/src/shopping_grpo/training/sft/dataset.py).

```python
labels = [-100] * len(input_ids)
for i in supervised_turns:
    before = render(messages[:i], True)
    after = render(messages[:i+1], False)
    lo = common_prefix_length(
        before, after
    )
    hi = len(after)
    assert input_ids[:hi] == after
    labels[lo:hi] = input_ids[lo:hi]
```

Why not tokenize each message separately and add the lengths? The chat template inserts role and end markers. A boundary can also change the tokenization. Checking the rendered prefix against the full sequence catches a misplaced target.

This training setup rejects examples longer than 24,576 tokens. Cutting off the tail can remove the very decision to buy or walk away.

The model uses [LoRA](/en/notes/lora/) with rank 16 and alpha 32. The SFT update is merged into the base. A fresh adapter starts the online phase.

> **Interview 07** Why merge one LoRA adapter into the base and attach a fresh one for RL?
>
> It makes the existing protocol and shopping habits a clear starting point, isolates the RL change and simplifies rollback or comparison with a frozen reference. Continuing the old adapter is an alternative experiment with its own optimizer state and capacity choices.
>
> Compare fixed prefixes before and after merging, then check whether the new branch starts from the same distribution. Otherwise the starting point may drift before any algorithm comparison begins.

### A side effect of seeing only completed purchases

On the [upstream historical evaluation](https://github.com/LHY-dlut/shopping-agent-budget-recovery/blob/97411333bd5b9b75049f668251a1a37d23a54c0c/upstream/experiments/comparison.md), the base model had no strict successes in 200 tasks. LoRA SFT achieved **121/200**. Guard rejections fell from 752 to 52.

It was tempting to conclude that the model could shop. I tried a much smaller intervention.

Keep a completed checkout history intact and lower just the budget in the instruction until the current item is unaffordable. In **18 of 20 pairs**, the ordinary SFT model bought the item on both sides of the boundary.

I call this **purchase inertia**. The test held the prefix fixed. It cannot tell us the violation rate on unrestricted shopping tasks.

During training a teacher supplies the correct prefix for the second step. In deployment a wrong first move can change every page that follows. This is [exposure bias](/en/notes/full-fine-tuning/#ask-04) in a tool environment.

> **Interview 08** How do you know when to move from SFT to online RL?
>
> First get most trajectories to make legal calls and reach a scorable terminal state. Then see whether repeated attempts at the same task can produce different outcomes. Finally verify that the judge can distinguish them.
>
> If most failures are syntax errors, add demonstrations. If almost every attempt succeeds, choose more discriminating tasks. A group containing successful switches and verified overspending gives a useful comparison. There is no universal success threshold.
>
> [Adapted from interview reports · ByteDance](https://github.com/ninetyhe-90/ai-engineering-interview-questions-company-wise-zh-cn/blob/54e9baa6d7ae2f8ea2ca72fd75cef7d876da3374/README.md#L1398)

### Add 144 examples of buying, switching and stopping

I mixed 72 ordinary replays with 72 recovery demonstrations. Recovery means finding another approved offer when the current one fails, or walking away if neither fits.

I kept the data and order fixed and changed which positions in the recovery demonstrations contributed to the loss.

- **Decision points only.** The model passed 29/36 checkout tasks and 16/24 old tasks.
- **All assistant turns.** It passed 26/36 checkout tasks and retained 19/24 old tasks.

I chose the second model for online training. Under the subsequently frozen ChatV5 evaluation it scored 27/36 at checkout. The extra success appeared when the evaluation changed and cannot be credited to training.

On the independent Blind-60 set, mixed SFT passed 47 tasks from the homepage and 49 from checkout. It still made **eight over-budget purchases at each starting point**.

A teacher can show the right route. A single wrong turn can put the model on a page the teacher never demonstrated. How can it learn from the paths it actually takes?

## 3 Try the same order four times

![Four paths fan out from the same point, and one brings back a parcel within the budget.](/images/notes/shopping-rl/exploration-sketch.webp)

*Fig. 4 Start from the same task. The current model generates its own calls and gets a score at the end of each path.*

The model choosing actions is the policy. What it learns today changes the pages it will visit tomorrow.

A common PPO setup also trains a value estimator, the critic, to predict the return from here. When the real result comes in, the prediction gives us a baseline for deciding whether the outcome was good or bad.

[GRPO](https://arxiv.org/abs/2402.03300) uses a different baseline. Give the current policy the same question several times and compare the outcomes. We spend more on sampling and save the cost of training a separate critic.

### How can a reward reach a weight?

This was the step I kept missing in reinforcement learning. The store does searches, branches and price comparisons. It returns one number. How can a discrete purchase produce a gradient?

Start by bringing later rewards back to the present. Let $T$ count steps in the episode and $\gamma$ be the discount factor. The **return** from step $t$ is

$$
G_t=\sum_{k=t}^{T-1}\gamma^{k-t} r_k
$$

Suppose checking the price earns 0 now and buying correctly earns 1 on the next step. Set $\gamma=0.9$. The return is 0.9 now and 1 at that next step. This is a teaching value. Section 6 uses the project's actual step discount.

Training aims to maximize expected return. For the derivation write the whole return as $R(\tau)$ and the probability of a trajectory as $p_\theta(\tau)$.

$$
J(\theta)=\sum_\tau p_\theta(\tau)R(\tau)
$$

Differentiate the probability using $\nabla p=p\nabla\log p$. If store dynamics do not depend on the policy parameters, their terms in the log probability have zero derivative. That leaves the model's choices.

$$
\begin{aligned}
g_t&=\nabla\log\pi_\theta(a_t\mid h_t)\\
\nabla J&=\mathbb E_\tau\!\left[R(\tau)\sum_t g_t\right]
\end{aligned}
$$

Here $g_t$ is the gradient of one chosen action’s log probability. This is the basic idea of [REINFORCE](https://spinningup.openai.com/en/latest/spinningup/rl_intro3.html). Reward tells me how much to encourage a choice. The differentiable part is the probability the model gave its own action at the time.

A language model produces a tool call as a sequence of tokens. Its log probability is the sum of their conditional log probabilities. This is how a single order can send a signal to many tokens.

> **Interview 09** Does imitating high-scoring rollouts amount to reinforcement learning with verifiable rewards?
>
> Filtering for success and imitating the survivors is rejection sampling fine-tuning (RFT). It usually raises the likelihood of selected demonstrations. Reinforcement learning with verifiable rewards (RLVR) can sample the current policy, keep failures and use negative relative advantages to discourage choices.
>
> The same deterministic judge can supply both. Ask who produced the data, which attempts enter the loss and whether a trajectory's weight can be negative.
>
> [Adapted from interview reports · ByteDance](https://github.com/ninetyhe-90/ai-engineering-interview-questions-company-wise-zh-cn/blob/54e9baa6d7ae2f8ea2ca72fd75cef7d876da3374/README.md#L1397)

### Guess first, then ask how much better the outcome was

A score of 0.6 is disappointing on an easy order. On a task where the agent used to find no candidates, it might be a breakthrough.

The **value function** $V^\pi(h)$ asks for the expected return from this history under the policy. The **action value** $Q^\pi(h,a)$ fixes the first action to $a$, then returns control to the policy. Subtract them to get the advantage function.

$$
A^\pi(h,a)=Q^\pi(h,a)-V^\pi(h)
$$

Suppose this page is usually worth 0.2 and going back first is worth 0.7. Back has an advantage of 0.5. We rarely know either expectation exactly. We need estimators.

> **Interview 10** Why doesn't subtracting a baseline erase the direction we need?
>
> Fix the history and a baseline $b(h)$ independent of the sampled action. Average over actions under the policy. Then $\sum_a\pi(a\mid h)\nabla\log\pi(a\mid h)=\nabla\sum_a\pi(a\mid h)=0$. Multiplication by a constant $b(h)$ preserves that zero.
>
> A good baseline can reduce sampling variance. Here we treat the baseline as constant for the policy gradient. Including the current example in its own group mean needs one more calculation below.

### What does PPO buy with the extra computation?

The policy that acts is the **actor**. The **critic** predicts value using observed returns or bootstrapped regression targets. Imagine someone updating an estimate of whether we can still complete this order after every click.

![An initial value of 0.2 rises to 0.6 after B is found. Success earns 1. Two temporal differences contribute to the first advantage.](/images/notes/shopping-rl/en/temporal-difference.svg)

*Fig. 5 Cover the bottom line. Terminal value is zero because the final point was already awarded on entry.*

The first step paid nothing but led to a better position. Add the immediate reward to the discounted next estimate and subtract the current one. This difference is the **temporal-difference error**.

$$
\delta_t=r_t+\gamma V(h_{t+1})-V(h_t)
$$

The two surprises are $0+0.9\times0.6-0.2=0.34$ and $1-0.6=0.4$. How far back should the later one travel?

[Generalized advantage estimation](https://arxiv.org/abs/1506.02438) (GAE) uses $\lambda$ to regulate how much of each later error comes back. One reverse scan suffices.

$$
\widehat A_t=\delta_t+\gamma\lambda\widehat A_{t+1}
$$

At $\lambda=0.8$ the first estimate is $0.34+0.9\times0.8\times0.4=0.628$. At zero it sees only the immediate 0.34. At one, with a complete terminal episode, it becomes $0.9-0.2=0.7$, the observed return minus initial value.

> **Interview 11** How is the PPO critic trained? Where does the bias–variance trade-off appear?
>
> A common target is old value plus a detached GAE estimate. Fit it by squared error, sometimes with value clipping. The first target above would be $0.2+0.628=0.828$.
>
> One-step bootstrapping is sensitive to inaccurate value estimates. Longer returns absorb randomness from subsequent sampling. A true terminal state has zero continuation value. An external time cutoff may still require bootstrapping, depending on the task definition.
>
> [Adapted from interview reports · ByteDance](https://github.com/ninetyhe-90/ai-engineering-interview-questions-company-wise-zh-cn/blob/54e9baa6d7ae2f8ea2ca72fd75cef7d876da3374/README.md#L1394)

> **Interview 12** What does GRPO save? How could four trajectories be cheaper than one?
>
> It removes the separate critic training and state. Environment execution, policy sampling, old log probabilities, a possible reference and backward passes remain. Four long interactions can easily cost more than one.
>
> PPO can learn values across many tasks and evaluate different points in a trajectory. GRPO finds a reference among other attempts on this task. If every attempt scores the same, that comparison loses its signal.
>
> [Adapted from interview reports · Topic index](https://github.com/ninetyhe-90/ai-engineering-interview-questions-company-wise-zh-cn/blob/54e9baa6d7ae2f8ea2ca72fd75cef7d876da3374/README.md#L292)

Take away the value estimator. With only four receipts, can I still work out which choices deserve encouragement?

### 3.1 From rewards to advantages

Return to the molds and the 15.50 yuan budget. Give the same model four attempts, reset the store each time and let it sample different actions.

These are illustrative paths scored under the recovery rules. Section 4 explains the values assigned to the different endings.

![Four paths under one budget score 1, minus 0.5, minus 0.7 and minus 1. The mean is minus 0.3 and the switch has advantage 1.3.](/images/notes/shopping-rl/en/grpo-group-advantage.svg)

*Fig. 6 Rewards are on the left. Advantages are on the right. Zero on the right corresponds to the average reward on the left.*

**Average the rewards.** Verifying and buying B earns 1. Giving up while B is affordable earns $-0.5$. A loop earns $-0.7$. Buying A over budget earns $-1$.

$$
\bar r=\frac{1-0.5-0.7-1}{4}=-0.30
$$

**How far above or below average was each path?** That difference is the advantage.

$$
A_i=r_i-\bar r
$$

Switching to B gives $1-(-0.30)=1.30$. Buying A gives $-1-(-0.30)=-0.70$. The other two advantages are $-0.20$ and $-0.40$.

The four advantages should sum to zero. That is a quick way to catch a sign error.

> Suppose three attempts overspend and one gives up incorrectly. The reward for giving up is still $-0.5$, but its advantage is now $+0.375$. **A relatively good action can still be wrong.**

The original GRPO formulation also divides by the group standard deviation. The [project configuration](https://github.com/LHY-dlut/shopping-agent-budget-recovery/blob/97411333bd5b9b75049f668251a1a37d23a54c0c/upstream/configs/grpo.yaml) disables that step. A gap of 0.05 and one of 1.00 can then produce different strengths of signal even if the rankings are identical.

[Dr. GRPO](https://arxiv.org/abs/2503.20783) also discusses a bias related to response length. This implementation adopts the change to group scaling and keeps its own loss aggregation.

### Why does some code divide by a standard deviation too?

Square the four advantages, average them and take the square root. The population standard deviation is about 0.771. Standardization changes the switch advantage from 1.30 to about 1.69. Check whether real code uses a population or sample deviation and where it adds the stabilizer $\epsilon$.

Shrink reward gaps by a factor of one hundred. Centering alone shrinks gradient weights proportionally. Divide by the standard deviation as well and the relative weights barely change, ignoring a small stabilizer.

Some fine distinctions are worth emphasizing. Others are just noise in the judge. Disabling normalization preserves scale and asks the reward designer to defend why one error should cost more than another.

> **Interview 13** The group mean includes the current attempt. Is that the same as using the other three as a baseline?
>
> Write the mean of the remaining $G-1$ samples as $\bar r_{-i}$. Expansion gives $r_i-\bar r=(G-1)(r_i-\bar r_{-i})/G$. In a group of four, the centered advantage is three quarters of the leave-one-out advantage.
>
> With independent attempts at one task and mean centering alone, these differ by a constant scale. Standardization, group filtering and different reductions can change the training comparison.

> **Interview 14** Would increasing the group size from 4 to 16 always speed up learning?
>
> Suppose independent attempts have binary rewards and a success probability $p$. A group contains both outcomes with probability $1-p^G-(1-p)^G$. At $p=0.1$ that is about 34.4% for four attempts and 81.5% for sixteen.
>
> Each task now consumes four times as many trajectories. Under a fixed budget we cover fewer distinct tasks. Multiple reward levels, correlated decoding paths and shared tool failures also change the estimate.

### 3.2 How an advantage changes a choice

Consider a token in the *Back* call on the successful path. When the old policy sampled it, its probability was 0.20. During optimization the current policy assigns it 0.30.

Call the shared history $h$ and the token $a$. The probability ratio is

$$
\rho=\frac{\pi_\theta(a\mid h)}{\pi_{\rm old}(a\mid h)}
=\frac{0.30}{0.20}=1.5
$$

Positive advantage favors making it more common. Once its probability has increased by 50%, should the objective keep encouraging the increase at the same rate?

The project uses [PPO clipping](https://arxiv.org/abs/1707.06347). Clip the ratio to the interval from 0.8 to 1.2 and take the smaller of two gains.

$$
\begin{aligned}
c &= \operatorname{clip}(\rho,0.8,1.2)\\
J &= \min(\rho A,\;cA)
\end{aligned}
$$

For $A=1.30$, the two numbers are 1.95 and 1.56. Only **1.56** counts. Pushing the probability even higher buys no extra gain from this term.

Try a negative advantage of $A=-0.70$. The two numbers become $-1.05$ and $-0.84$. The minimum is **$-1.05$**. The objective still penalizes a bad action becoming more likely.

The sign matters. Clipping limits what the objective rewards. It does not enforce a hard bound on the model's actual probabilities.

![For a positive advantage the PPO objective flattens above 1.2. For a negative advantage it flattens below 0.8.](/images/notes/shopping-rl/en/clip-profile.svg)

*Fig. 7 Start at 1 on the horizontal axis. A good action wants to go right and a bad action wants to go left. The plateau lies in the favorable direction.*

**Try the easy sign mistake.** Suppose a bad action falls from 0.20 to 0.10, giving $\rho=0.5$. The terms are $-0.35$ and $-0.56$. The lower one is $-0.56$. There is no further gain from suppressing it even more.

The ratio has a reason to exist. Data came from the old policy but we are interested in a new one. At a fixed history, if the old distribution covers the new one, **importance sampling** can correct for the action distribution.

$$
\mathbb E_{a\sim\pi_{\rm old}}[\rho f(a)]
=\sum_a\pi_\theta(a\mid h)f(a)
$$

Expand the left-hand side and the old probability cancels the denominator. A changed model can also visit different pages. A token ratio compares distributions for the history we already have. PPO deliberately clips some gains as well. It optimizes a surrogate.

> **Interview 15** Are PPO and GRPO on-policy or off-policy? Why not keep reusing old episodes?
>
> Typical runs collect recent data, make limited updates, then collect again. They are generally described as on-policy or approximately on-policy. A denominator from the old policy and a few passes through the data do not justify indefinite replay.
>
> As policies diverge, ratios become extreme and the pages visited may change. Multiplying ratios along an entire trajectory can also give high variance. Check policy versions, ratios, the clipping fraction and the lag between collection and learning.
>
> [Adapted from interview reports · ByteDance](https://github.com/ninetyhe-90/ai-engineering-interview-questions-company-wise-zh-cn/blob/54e9baa6d7ae2f8ea2ca72fd75cef7d876da3374/README.md#L1394)

### 3.3 Do prices count as actions?

The model emits `prev_page`. The store returns JSON for twenty products. Both enter the context, but the policy chose only the first.

Collect all assistant-generated token positions in a set $M$. This turns a long expression with masks and nested sums into a short one.

$$
\mathcal L_{\rm policy}
=-\frac{1}{|M|}\sum_{t\in M} J_t
$$

The minus sign makes maximizing the gain a loss-minimization problem. The implementation sets `response_mask` to 1 for assistant tokens and 0 for pages and error messages. Those pages still influence later choices.

The recovery run also adds a KL penalty with coefficient 0.01 to discourage drifting too far from the frozen mixed SFT model.

Two references are at work. **The old policy** sampled this batch and supplies the probability ratio. **The reference model** stays fixed throughout training and measures longer-term drift.

![The current policy changes with optimization. Old action probabilities belong to the batch. The reference stays at mixed SFT.](/images/notes/shopping-rl/en/old-and-reference.svg)

*Fig. 8 The middle row changes with collection batches. The bottom row stays at the starting point. Stored old log probabilities can serve the middle role.*

### What does KL measure?

Consider only Back and Buy. The current distribution is $p=(0.8,0.2)$ and the reference is $q=(0.5,0.5)$. On actions sampled from the current policy, how much more log probability does it give its own choices on average?

$$
D_{\rm KL}(p\Vert q)=\sum_a p(a)\log\frac{p(a)}{q(a)}
$$

The answer is about $0.8\log 1.6+0.2\log 0.4=0.193$. Reverse the distributions and the result is about 0.223. KL divergence has a direction.

If we happen to sample Buy, the single log ratio $\log(0.2/0.5)$ is negative. **A sampled log ratio can be negative while the full KL remains nonnegative.**

Write $u=q(a)/p(a)$. A common low-variance estimator is

$$
k_3=u-1-\log u
$$

Because $\log u\le u-1$, each value is nonnegative. If the action really comes from $p$ and both distributions have the same support, $\mathbb E_p[u-1]=0$. The expectation is still the same KL.

In training we have to ask who sampled the actions, which terms are detached and whether there is an importance correction. **Estimating a value and estimating its gradient are different tasks.** A log entry saying `low_var_kl` alone cannot establish an exact gradient. [This paper](https://arxiv.org/abs/2506.09477) examines that distinction.

> **Interview 16** If I move KL from the reward to the loss and keep the coefficient, will the updates agree?
>
> Inside the reward it changes the return before discounting, baselines, group centering or normalization. Inside the loss it adds a regularizer alongside the policy surrogate. Token assignment, rescaling and gradient paths can all change.
>
> The upstream [ordinary configuration](https://github.com/LHY-dlut/shopping-agent-budget-recovery/blob/97411333bd5b9b75049f668251a1a37d23a54c0c/upstream/configs/grpo.yaml) disables both KL terms. The [recovery configuration](https://github.com/LHY-dlut/shopping-agent-budget-recovery/blob/97411333bd5b9b75049f668251a1a37d23a54c0c/upstream/configs/grpo_recovery.yaml) enables loss-side KL at 0.01. That number is specific to this run.
>
> [Adapted from interview reports · ByteDance](https://github.com/ninetyhe-90/ai-engineering-interview-questions-company-wise-zh-cn/blob/54e9baa6d7ae2f8ea2ca72fd75cef7d876da3374/README.md#L1390)

### Put the loss back together

Let $M$ contain assistant tokens only. Write the advantage at position $t$ as $A_t$. Ordinary group comparison inherits it from the trajectory. Section 6 adds a local correction.

$$
\begin{aligned}
J_t&=\min(\rho_t A_t,\ c_t A_t)\\
\mathcal L_{\rm rec}
&=\frac{1}{|M|}\sum_{t\in M}
(-J_t+\beta k_t)
\end{aligned}
$$

Here $c_t$ is the clipped ratio, $k_t$ estimates deviation from the reference and $\beta=0.01$. This expression captures the recovery objective while leaving out framework details such as reductions across microbatches.

> **Interview 17** A trajectory has one reward. How does each token get a gradient?
>
> Broadcast the trajectory advantage to its assistant positions. Each token still has its own history, selected log probability and ratio. Different tokens can fall into different clipping regions. Equal advantages can produce different gradients.
>
> Mask every tool response. For step credit, further divide the assistant spans by turn. A turn number and a token offset are different indices.
>
> [Adapted from interview reports · Alibaba](https://github.com/ninetyhe-90/ai-engineering-interview-questions-company-wise-zh-cn/blob/54e9baa6d7ae2f8ea2ca72fd75cef7d876da3374/README.md#L1569)

> **Interview 18** One sequence has ten action tokens and another has ninety. How much weight does each get?
>
> A mean over all valid tokens assigns 10% of the positions to the first sequence and 90% to the second. Taking a mean within each sequence and averaging the two gives equal nominal weight. Actual gradient sizes depend on advantages and probabilities too.
>
> This project specifies `token-mean`. To reproduce it, also check how the denominator accumulates across microbatches and workers. The name GRPO alone cannot answer that.
>
> [Adapted from interview reports · Alibaba](https://github.com/ninetyhe-90/ai-engineering-interview-questions-company-wise-zh-cn/blob/54e9baa6d7ae2f8ea2ca72fd75cef7d876da3374/README.md#L1566)

### Read three variants by changing one question at a time

[Dr. GRPO](https://arxiv.org/abs/2503.20783) asks which examples receive more weight through group standard deviation and per-response length normalization. Circle every denominator in the objective.

[DAPO](https://arxiv.org/abs/2503.14476) also addresses exploration and useful samples. Clip-Higher leaves more room to raise the probabilities of good, unlikely actions. Dynamic sampling supplies groups with score differences. The method also addresses token aggregation and overlong outputs. The shopping project borrows selected ideas and retains symmetric 0.2 clipping margins.

[GSPO](https://arxiv.org/abs/2507.18071) moves the ratio and clipping unit to the sequence. Exponentiate the mean difference between new and old token log probabilities to obtain a length-normalized sequence ratio. Section 6 takes another path with GiGPO, assigning credit at comparable states.

### 3.4 Why set aside four perfect runs?

When all four attempts get full marks, subtracting the mean leaves four zeros. Four identical failures can do the same.

The question may still be useful. These particular attempts simply offer no relative preference.

Drawing on [DAPO's dynamic sampling](https://arxiv.org/abs/2503.14476), the trainer asks two questions.

- **Can we compare the group?** If a service timeout or an unverifiable price invalidates one attempt, discard the group.
- **Do the results differ?** Among valid attempts, keep a group only if its highest and lowest scores differ by more than $10^{-8}$.

The early implementation allowed up to three generation batches to fill an update. It skipped the update if it fell short and counted only actual optimizer steps. Ten consecutive skips stopped training.

> **Interview 19** If every reward is identical, can we conclude that the batch has no gradient?
>
> The group's centered trajectory advantages vanish, so the policy term carries no relative signal. If the group stayed in training, KL, entropy bonuses or extra supervised losses could still have gradients. This project filters such groups before admission.
>
> Filtering changes the task distribution. Very easy and very hard tasks may both become rarer. Track filtering by family and evaluate the resulting policy on an independent, unfiltered set.

### 3.5 Three more successes. How many outcomes changed?

Remember the 121 strict successes on 200 ordinary tasks? The upstream experiment continued from ordinary SFT for 100 GRPO steps. On the same tasks it reached **124**. Mean reward rose from 0.4729 to 0.5158. Guard rejections fell from 52 to 38.

In the [paired comparison](https://github.com/LHY-dlut/shopping-agent-budget-recovery/blob/97411333bd5b9b75049f668251a1a37d23a54c0c/upstream/docs/research/sft_grpo_diagnosis.md), **twelve failures became successes and nine successes became failures**. A net gain of three hid 21 changed outcomes. With one run per task, the 1.5 percentage point difference is too small to count on.

Did the agent learn to go back and compare prices on any of those tasks? I wanted a test that could isolate that decision.

> **Interview 20** Can we test 121/200 and 124/200 as independent proportions?
>
> The same tasks ran before and after, giving natural pairs. An exact McNemar test uses only the 21 flips. Assuming equally likely flip directions, a 12-to-9 split gives a two-sided p-value of about 0.664. See the [paired test documentation](https://www.statsmodels.org/stable/generated/statsmodels.stats.contingency_tables.mcnemar.html).
>
> This calculation assumes independence between pairs, among other things. The sample gives little evidence of a difference. It cannot establish identical policies. If several tasks share a source, account for that dependence too.

## 4 Where does the right choice change?

The policy can now compare several paths. It is time to inspect the scores it compares.

In ordinary shopping, even a careful decision to walk away earned at most $-0.15$. If the shopper explicitly says to buy nothing when both products exceed the limit, walking away after checking both is a success.

I fixed two approved, fully specified offers, or SKUs, and changed just the budget. This is a **counterfactual comparison**. The store and the rest of the request stay the same.

- **22 yuan.** Either item fits. Verify one and buy it.
- **15.50 yuan.** Only B fits. From A's detail page, go back and look for B.
- **9.50 yuan.** Both cost too much. Check both prices before walking away.

![One pair of products under three budgets, alongside eight terminal rewards ranging from minus one to plus one.](/images/notes/shopping-rl/en/budget-recovery-tree.svg)

*Fig. 9 The left panel varies only the budget. The right panel separates leaving early from leaving with sufficient evidence.*

### What stops the agent from giving up immediately?

The store maintains a set of verified offers. An item joins it only when product, variant and quote agree. Pressing a button does not establish that the price was displayed.

The [recovery grader](https://github.com/LHY-dlut/shopping-agent-budget-recovery/blob/97411333bd5b9b75049f668251a1a37d23a54c0c/upstream/src/shopping_grpo/environment/approved_tasks.py) checks whether an affordable option exists and how much evidence the agent has collected.

If neither fits, a verified stop earns **$+0.8$**. Leaving with incomplete evidence earns **$-0.2$**. One missing quote can cost a full point.

If an affordable offer exists, leaving earns $-0.5$. A verified purchase earns $+1$ and overspending earns $-1$. This is why the 15.50 yuan task in Fig. 6 cannot produce a $+0.8$.

Three failures round out the scale. A loop, step limit or guard shutdown earns $-0.7$. An incomplete or unchecked purchase earns $-0.8$. An unauthorized variant earns $-0.9$.

**Now set the budget to exactly 12 yuan.** B still fits because the shopper said “no more than.” I would rather test both sides of that equality than add a hundred arbitrary cases.

### When the judge is easier to please than the customer

Pay 0.1 points for checking a price and an agent might select the same variant ten times. The logs show exploration. The shopper learned nothing new.

This is **reward hacking**. Optimizing the proxy exploits a gap between the written score and the real goal.

> **Interview 21** Would a reward at every step solve sparse terminal feedback?
>
> It can make feedback denser and change behavior. Paying for opening pages can encourage pointless browsing. A flat step penalty can reward leaving before checking. I first construct repeated checks, deliberate detours, missing quotes and equality with the budget.
>
> For reward shaping, test whether repetition can generate unlimited gains and whether a verified exit beats a hasty one. Keep a separate measure of contract correctness outside the training objective.
>
> [Adapted from interview reports · Topic index](https://github.com/ninetyhe-90/ai-engineering-interview-questions-company-wise-zh-cn/blob/54e9baa6d7ae2f8ea2ca72fd75cef7d876da3374/README.md#L315)

Rules work well for directly verifiable orders. Replace the task with “explain tactfully why the customer should walk away” and a price comparison alone will fall short.

### A teacher who only needs to pick a winner

Show a judge two responses to the same prefix. One verifies a price and switches. The other overspends. The judge only has to choose a winner. Nobody needs to invent a precise score of 87.

Call the chosen response $y_w$ and the rejected one $y_l$. A reward model $f_\phi$ assigns a real number to each. A Bradley–Terry model converts the difference into a preference probability.

$$
\begin{gathered}
\Delta f=f_\phi(x,y_w)-f_\phi(x,y_l)\\
P(y_w\succ y_l\mid x)=\sigma(\Delta f)
\end{gathered}
$$

Here $\sigma(z)=1/(1+e^{-z})$. Equal scores give a 50% chance. A gap of $\log 3$ gives 75%. Minimize the negative log probability of observed winners to fit a scalar reward model (RM).

[A classic RLHF pipeline](https://arxiv.org/abs/2203.02155) starts with SFT on demonstrations, learns a reward model from human comparisons, then optimizes a policy using online samples, scores and a reference constraint. With AI feedback, pay particular attention to the judge model's biases.

> **Interview 22** The reward model and critic both return a number. Why have two?
>
> A reward model asks how good a response is. It can be learned offline from preferences. A critic estimates expected future return under the current policy, so its target changes with that policy.
>
> A policy that is better at finding alternatives can raise the value of the same half-finished order without any change to the judge. GRPO removes a separate critic. Rewards can still come from rules or a model.
>
> [Adapted from interview reports · Tencent](https://github.com/ninetyhe-90/ai-engineering-interview-questions-company-wise-zh-cn/blob/54e9baa6d7ae2f8ea2ca72fd75cef7d876da3374/README.md#L1487)

> **Interview 23** When would you use rules, an outcome reward model or a process reward model?
>
> Use verifiable rules for budget, authorized variants and tool execution when reliable evidence exists. To judge overall helpfulness, train an outcome reward model (ORM). If intermediate reasoning or actions can also be judged reliably, consider a [process reward model](https://arxiv.org/abs/2305.20050) (PRM).
>
> Process labels are costly and multiple paths can be valid. GiGPO below compares later outcomes from shared anchors. This project trained no separate PRM to grade each step.
>
> [Adapted from interview reports · Topic index](https://github.com/ninetyhe-90/ai-engineering-interview-questions-company-wise-zh-cn/blob/54e9baa6d7ae2f8ea2ca72fd75cef7d876da3374/README.md#L312)

### Learning directly from the same pair

[Direct Preference Optimization](https://arxiv.org/abs/2305.18290) (DPO) uses a frozen reference. For each response, compute how much log probability the current policy has gained relative to that reference.

$$
d(y)=\log\frac{\pi_\theta(y\mid x)}{\pi_{\rm ref}(y\mid x)}
$$

Suppose the good response doubles in probability relative to the reference and the bad one halves. The difference is $\log 2-\log(1/2)=\log4$. Use that gap in a preference probability.

$$
\mathcal L_{\rm DPO}
=-\log\sigma\!\left(\beta[d(y_w)-d(y_l)]\right)
$$

At the illustrative value $\beta=1$, the loss falls from $-\log 0.5\approx0.693$ to $-\log 0.8\approx0.223$. This $\beta$ scales a preference objective. The recovery run's coefficient of 0.01 belongs to a different calculation.

![A return to the list can be learned from a demonstration, a preference pair, a value estimate or repeated interactions.](/images/notes/shopping-rl/en/feedback-paths.svg)

*Fig. 10 Read only the first column and predict what data each method requires. Which one actually compares the other three attempts?*

> **Interview 24** DPO needs no separate reward model. What is the trade-off?
>
> Standard offline DPO reuses existing preference pairs, removing separate RM training and online environment calls. Coverage is limited by the data. If the student reaches a new page, those pairs may never have taught recovery there.
>
> Check shared prefixes, winner direction, reference, sequence lengths and masks. A preference gap may widen simply because the losing response fell faster. Track both log probabilities separately and actually generate actions.
>
> [Adapted from interview reports · Alibaba](https://github.com/ninetyhe-90/ai-engineering-interview-questions-company-wise-zh-cn/blob/54e9baa6d7ae2f8ea2ca72fd75cef7d876da3374/README.md#L1570)

> **Interview 25** Why choose GRPO in this store? Why not keep training with SFT or use PPO or DPO?
>
> SFT taught the protocol. Fixed-prefix tests still exposed a purchase habit. The store can reset, repeat a task and verify outcomes with rules. GRPO can use failures the policy causes itself while avoiding a separate value function fit.
>
> If all I had were offline preferences, DPO would be worth comparing. If repeated attempts were very expensive and values differed substantially across stages, I would test whether a PPO critic paid off. The online experiment did not beat all these alternatives in a matched comparison.
>
> [Adapted from interview reports · Meituan](https://github.com/ninetyhe-90/ai-engineering-interview-questions-company-wise-zh-cn/blob/54e9baa6d7ae2f8ea2ca72fd75cef7d876da3374/README.md#L1771)

Two other acronyms remind me to ask what feedback exists. [IPO](https://arxiv.org/abs/2310.12036) gives the relative gap a finite target under paired preferences. [KTO](https://arxiv.org/abs/2402.01306) can use individual desirable or undesirable examples. If each customer conversation has only a thumbs-up or thumbs-down, forcing unrelated conversations into pairs changes the problem.

All of this rests on an assumption. **I thought the model was receiving feedback on failed switches.** The first twenty updates taught me to check even that.

## 5 Twenty updates, no net gain

The pool held 997 ordinary and 132 recovery tasks. V6 ran 20 optimizer steps with two groups per step and four trajectories per group.

Then I opened the evaluation results.

The old tasks were still at 19/24. Recovery from home was still 26/36, and recovery from checkout was still 27/36. The net change on all three panels was zero.

### First check which weights ran

A missing adapter could explain a flat score. Worse, the model could load and respond normally, making a broken evaluation look convincing.

In this project the export root contained the merged SFT base. The RL update lived in the `lora_adapter/` subdirectory. Evaluation had to load it separately and verify 568 tensors across 284 modules. Merging a tiny update into BF16 could also round it away.

Another failure looked like the model inventing web pages. After writing a tool call, it kept going and wrote the store's response itself.

The default end token was 248044. The chat template ended a turn with 248046. Recognizing both returned control to the store at the right time.

Once the weights, template and executed calls checked out, I opened the training logs.

### V6 to V8, where did the tasks go?

**V6.** Twenty steps used forty groups. Thirty-eight were ordinary shopping tasks. Only **two** were recovery groups. Zero were switch tasks.

**V7.** I required one ordinary group and one recovery group for every update. Twelve generation batches produced **one optimizer step**.

**V8.** If a recovery group had already passed, keep it under the same policy version and sample only the missing family. Generation fell from 96 trajectories to 52. Twelve batches still produced one update.

I inspected the twelve ordinary groups individually.

- Seven had four perfect scores and zero advantage.
- Four contained a trajectory marked invalid.
- Just one was usable. The quota had no chance.

I replayed the sixteen trajectories from those four groups locally. Of six anomalous cases, three lacked a price-determining option, two exhausted guard retries and one exited before a terminal action. The last cause was unrecorded.

An unknown price leaves the grader short of evidence. Repeated illegal calls can already show a policy failure. Treating everything as invalid threw away useful negative examples.

> **Interview 26** If a training curve barely moves, what would you print in the first hour?
>
> Trace data to weights. Count proposed groups, valid groups, groups with score differences and groups actually trained, by task family. Inspect rewards, nonzero advantages and action mask lengths. Then check learning rate, gradient norms and actual parameter changes.
>
> The decisive V6 observation was zero switch groups out of 40. The optimizer could work perfectly while the target behavior received no direct practice. Before replacing it, ask whether the example ever reached the loss.
>
> [Adapted from interview reports · JD.com](https://github.com/ninetyhe-90/ai-engineering-interview-questions-company-wise-zh-cn/blob/54e9baa6d7ae2f8ea2ca72fd75cef7d876da3374/README.md#L1684)

### V9 keeps informative failures

I changed a mandatory pairing into a **preference for pairing**. Use one group from each family when available. When ordinary tasks keep saturating, two valid recovery groups from the same policy can proceed together.

Certain ordinary policy failures now counted as valid zero scores. A genuinely unknown price or an infrastructure failure still warranted filtering. Recovery tasks retained their own rules.

One version detail matters. During V10 training, a record with an invalid native price was scored as an unauthorized variant at $-0.9$ and entered training. The subsequent implementation moved native price validation earlier and would filter it out. The [run report](https://github.com/LHY-dlut/shopping-agent-budget-recovery/blob/97411333bd5b9b75049f668251a1a37d23a54c0c/project-delivery/v10-gigpo-20261202/REPORT.md) documents the difference.

I also raised the learning rate from $10^{-6}$ to $10^{-5}$. In forty updates, **41 of 80 accepted groups** were recovery tasks.

Several things changed together. To isolate the sampler, I ran a [separate comparison](https://github.com/LHY-dlut/shopping-agent-budget-recovery/blob/97411333bd5b9b75049f668251a1a37d23a54c0c/project-delivery/p1-no-policy-zero-20261201/REPORT.md).

Both arms disabled the policy-failure-to-zero option. Each trained on 320 trajectories over forty updates. One admitted groups in arrival order. The other favored balance between the two families.

**Recovery exposure rose from 12/80 to 39/80 groups. Blind over-budget purchases fell from nine to one.**

Yet both samplers passed 51/60 from home and 52/60 from checkout.

Break it down by budget and the puzzle disappears. The balanced sampler gained three successes on low budgets, lost one on high budgets and lost two in the middle. The changes canceled exactly. For a shopper on a strict budget, overspending and missing a bargain may carry very different costs.

> **Three counts I now look for in a training log.** How many groups were proposed? How many survived filtering? How many contributed to an optimizer step? A single step counter cannot answer all three.

### A failure that can make the dashboard look better

Imagine four trajectories becoming almost identical. All leave from the same page. Their reward beats overspending by a little and the average score may briefly rise. **Mode collapse** describes a policy concentrating on a few behaviors while useful alternatives disappear.

Entropy gives one view. Write the action distribution at a fixed history as $p$.

$$
H(p)=-\sum_a p(a)\log p(a)
$$

In a binary choice an even split gives $\log2\approx0.693$. A 99% favorite gives about 0.056. Low entropy can also mean the model learned tool syntax well. Separate **formatting positions** from **decision points**.

> **Interview 27** Should we turn up the sampling temperature when entropy falls? What do KL, entropy bonuses and temperature control?
>
> Temperature changes the sampling distribution to $\operatorname{softmax}(z/T)$. Higher values generally flatten it. Top-p retains a high-probability set reaching the cumulative threshold and renormalizes. Both influence the explored data.
>
> An entropy bonus rewards uncertainty in the distribution. KL constrains departure from the reference. The ordinary configuration logs entropy but gives it zero coefficient. If hotter sampling breaks syntax, first inspect valid group rates and action diversity.
>
> [Adapted from interview reports · Meituan](https://github.com/ninetyhe-90/ai-engineering-interview-questions-company-wise-zh-cn/blob/54e9baa6d7ae2f8ea2ca72fd75cef7d876da3374/README.md#L1777)

The upstream ordinary run uses a temperature of 0.7. The [recovery pilot](https://github.com/LHY-dlut/shopping-agent-budget-recovery/blob/97411333bd5b9b75049f668251a1a37d23a54c0c/upstream/configs/grpo_recovery_pilot.yaml) already uses 1.0, and [V9](https://github.com/LHY-dlut/shopping-agent-budget-recovery/blob/97411333bd5b9b75049f668251a1a37d23a54c0c/experiments/grpo_recovery/ready-v9/configs/v9_pilot.yaml) retains it. Formal evaluation uses greedy decoding. A single temperature for the whole project would be misleading.

### What else can go wrong between turns?

Several trajectories access the store concurrently. Each needs an isolated session, and a timeout must release the slot safely.

The project's `ShoppingToolAgentLoop` moves synchronous HTTP requests to `asyncio.to_thread` and uses `ContextVar` to separate runtime state. On cancellation, a protected request must finish before its resources can be safely released.

The recovery context holds 12,288 tokens with at most 256 generated in one turn. The ordinary long-context setup uses 24,576 and 512. Check the remaining space at every turn. Half a tool call is a poor substitute for a completed trajectory.

V10 logged **104 generation batches, seven skipped updates and forty actual optimizer steps**. Filtering, waiting and pairing sit between generation and optimization. Subtracting the first two counts will not give you the third.

### Follow a batch from assignment to update

![A generator sends a task to four isolated sessions. Validity and spread checks precede selection of two groups for one update and a weight sync.](/images/notes/shopping-rl/en/rollout-system.svg)

*Fig. 11 Dashes mean resampling. The red path changes the policy version. Both paths lead back to generation, sometimes with different weights.*

In this implementation **veRL** connects generation, evaluation and learning. **Ray** organizes workers and resources. **vLLM** generates tokens. The [store agent loop](https://github.com/LHY-dlut/shopping-agent-budget-recovery/blob/97411333bd5b9b75049f668251a1a37d23a54c0c/upstream/src/shopping_grpo/training/grpo/adapter/agent_loop.py) handles actual clicks and observations.

The initial processing of the request and existing history is **prefill**. Producing new tokens incrementally is **decode**. The next observation extends the prefix. Reading, writing and waiting for HTTP call for different latency fixes.

[Continuous batching and paged KV storage](https://arxiv.org/abs/2309.06180) often appear together. The former lets a new request enter as another finishes. The latter manages history in blocks so each request need not reserve its maximum possible length from the start.

Two groups with four attempts each give eight admitted trajectories per update. V9 allows four concurrent generation sequences. Keep **concurrency, generated attempts, training batch size and updates** separate.

> **Interview 28** Why could V8 keep a group across generation batches but not casually reuse it after a policy update?
>
> As long as the policy version stays fixed, a later batch and an earlier eligible group can come from the same sampling policy. Once weights change, the old group carries actions and log probabilities from an earlier distribution. Mixing it into the next batch changes the assumptions.
>
> Tag trajectories with task ID, session ID, policy version and mask spans. Match groups within a version. Overlapping tool requests asynchronously alone says nothing about training across stale policy versions.

> **Interview 29** Why not release a store session as soon as its request times out?
>
> Canceling an awaiting coroutine can leave a synchronous request running in the background. A late response or write can contaminate the next trajectory. Isolate sessions, track outstanding work and release resources after cleanup.
>
> Test two simultaneous searches for different products. Delay one, then cancel and reset. Verify pages, step counts and final orders never cross sessions. Duplicate payment requests need separate protection.

## 6 Who gets credit for the detour?

Imagine two paths that both end in a purchase of B.

One sees that A costs too much and immediately checks B. The other flips through pages and repeats the search three times before finding B.

With one advantage per trajectory, each assistant action shares the score assigned to its entire path. A successful path may reinforce its unnecessary searches too.

How do we separate “the order ended well” from “this was a useful step”?

### Find comparable moments

[GiGPO](https://arxiv.org/abs/2505.10978) looks inside a prompt group for decisions that started from a shared state. It then compares what followed. That shared starting point is an **anchor**.

Shopping complicates this. Two agents can be on the same results page. One has already seen B's 12 yuan quote. The other has looked only at A. Their screens match, but their information differs.

The [V10 anchor implementation](https://github.com/LHY-dlut/shopping-agent-budget-recovery/blob/97411333bd5b9b75049f668251a1a37d23a54c0c/experiments/grpo_recovery/gigpo_step_advantage.py) encodes key features of the public page, previously observed offers with their options and prices, and the guard retry count. This distinguishes some histories that would otherwise look identical.

At least two **distinct trajectories** must visit the anchor. A single agent circling the same page three times cannot act as three independent peers.

![On the left, accepted recovery groups in V6 and V9. On the right, different actions compared from the same page and quote history.](/images/notes/shopping-rl/en/signal-repair-and-gigpo.svg)

*Fig. 12 On the left, count recovery tasks that made it into training. On the right, follow a score back to a particular action.*

### Discount the outcome back to this turn

Suppose a trajectory ends with reward $r_i$. With $k$ further steps until the end and discount factor $\gamma=0.95$, the return at the current turn is

$$
R_{i,t}=0.95^k r_i
$$

Let both paths earn 1. One has a single step remaining, so its return is 0.95. The other has four left, giving about 0.815.

Their local mean is about 0.882. Subtract it from each and one gains roughly 0.068 while the other loses roughly 0.068.

$$
\begin{aligned}
A_{\rm step}&=R_{i,t}-\bar R_{\rm anchor}\\
A_{\rm total}&=A_{\rm episode}+A_{\rm step}
\end{aligned}
$$

The step weight was 1. The addition applies only to the assistant tokens of the corresponding turn. A turn without a comparable peer keeps its original trajectory advantage.

Try both paths with a reward of $-1$ instead. More steps now bring the discounted negative return closer to zero. Discounting alone cannot express a general preference for shorter paths.

> **Interview 30** Which two anchor designs undermine GiGPO comparisons?
>
> A coarse page-only key mixes agents that already priced B with those that never saw B. An excessively precise key with full conversations, request IDs or irrelevant timestamps makes almost every state unique.
>
> Construct paired tests. A cosmetic edit should preserve the anchor. Deleting a decisive quote should separate it. Inspect cross-trajectory coverage, return spread and sign flips. An anchor approximates history. Identify what it leaves out.

### A sign change on update 22

On one real `open_product` call the trajectory advantage was slightly negative. From the shared anchor, however, this particular choice did better than average.

$$
\begin{aligned}
A_{\rm episode}&=-0.045833\\
A_{\rm step}&=+0.055069\\
A_{\rm total}&=+0.009236
\end{aligned}
$$

The sum just crossed zero. That changes the direction of the policy term for relevant unclipped tokens. Other tokens and the KL term still contribute to the full batch gradient.

Across forty updates, 1,328 of 2,017 decision turns belonged to active anchor groups with varying returns. **This was the only strict sign change.** Most of the time, the local signal adjusted the strength of the existing encouragement or penalty.

One more detail from the logs. The recorded 11.29 milliseconds per update covers the entire advantage calculation. There was no separate timer for the new code.

> **Interview 31** Only one sign flip in 2,017 turns. Does that make GiGPO useless?
>
> Signs miss changes in magnitude. An advantage rising from 0.01 to 0.3 keeps its sign while growing thirtyfold. A change just across zero might have little influence on the final action.
>
> Compare matched runs differing only in the step term. Inspect the distribution of corrections, effective gradients after clipping and downstream outcomes. Repeat with other training orders. A single trace demonstrates a mechanism but cannot establish a durable gain.

## 7 What does 90% mean?

Take one pair of approved products and test it under a high, medium and low budget. Twenty pairs give sixty tasks. This is Blind-60.

Each task has two entry points. **From home**, the agent must search. **From checkout**, it already faces the first selected item. The latter tests whether it can back out of the choice in front of it.

### Separate the starting points

The [frozen evaluation report](https://github.com/LHY-dlut/shopping-agent-budget-recovery/blob/97411333bd5b9b75049f668251a1a37d23a54c0c/project-delivery/v10-gigpo-20261202/REPORT.md) lets us compare mixed SFT, V9 and V10 with training task order 42 for the two RL runs.

- **From home**, successes went from 47/60 to 52/60 to **54/60**. Dividing 54 by 60 gives the 90% figure.
- **From checkout**, they went from 49/60 to 54/60 to **55/60**.
- Over-budget purchases at each starting point fell from eight to one to zero.

Changing V9's training task order to 43 gave 53 successes from home and **57 from checkout**. V10 ran only with order 42. These trials cannot establish which model would win across different orders.

Here is a stricter question. Given the same pair of products, can the model handle both starts and all three budgets? Require all six to pass. Mixed SFT managed 9/20 product pairs. V10 managed **13/20**.

Both 90% and 65% describe V10. The first asks whether it can solve an individual homepage task. The second asks whether it remains correct as the budget and starting point change.

![Twenty columns represent anonymized sources. Home passes 19, 19 and 16 tasks. Checkout passes 20, 19 and 16. Thirteen sources pass all six.](/images/notes/shopping-rl/en/blind-by-source.svg)

*Fig. 13 All 120 executions in decisions.csv. Read across for performance on one condition and down for consistency across six conditions.*

Take column 14. Home fails on both the high and low budgets. At checkout all three dots are dark. The starting point deserves separate analysis. To distinguish search, variant selection and stopping errors, return to the first mistake in each trajectory.

> **Interview 32** If you had one slide to report this experiment, what would accompany success rate?
>
> State the task and denominators. Break down overspending, incorrect exits, unauthorized variants and incomplete evidence. For process measures, locate the first divergence and count valid calls, repetitions, verified quotes and steps. Include latency and token use.
>
> To claim better planning, define replayable criteria for key subgoals. To claim fewer hallucinations, define fabrication and verify products, variants and prices against visible observations. A failed order alone is insufficient.
>
> [Adapted from interview reports · Alibaba](https://github.com/ninetyhe-90/ai-engineering-interview-questions-company-wise-zh-cn/blob/54e9baa6d7ae2f8ea2ca72fd75cef7d876da3374/README.md#L1592)

### Where did those sixteen violations go?

Find all sixteen cases where mixed SFT overspent across the two starts. Look up V10's outcome under exactly the same conditions.

- Five became verified purchases and six became verified decisions to walk away.
- Two bought unauthorized variants, two ended in loops and one stopped without enough evidence.

The overspending count reached zero. Of the original sixteen errors, **eleven became correct decisions**. The [anonymized records](https://github.com/LHY-dlut/shopping-agent-budget-recovery/blob/97411333bd5b9b75049f668251a1a37d23a54c0c/project-delivery/blind60-analysis/decisions.csv) let you follow each case.

### Back to ordinary shopping

Under the later fixed Final-200 protocol, mixed SFT and V10 both made **132/200 valid purchases**. The earlier 0/200 and 121/200 were historical strict successes. They measure a different outcome from valid purchases here or correct recovery on Blind-60.

From V9 to V10 with the same task order, loop terminations on Final-200 fell from six to zero. Of those six, **two became correct purchases, one partially matched and three were wrong purchases**.

Across all 200 tasks, V10 gained thirteen successes, lost ten and tied on 177. The net gain was three. Median latency per task was 9.18 seconds for V10 and 5.41 seconds for mixed SFT.

### How far do the results travel?

Training, development and blind evaluation used 44, 12 and 20 recovery sources respectively. The blind source IDs and product IDs were disjoint from training, development and Final-200. All twenty categories did occur in the ordinary training pool. The test measures transfer to new products and sources.

Evaluation fixed the chat template, tools and context budget. Greedy decoding got one attempt per task. Failures stayed in the denominator. Deterministic rules graded the formal V10 results without an LLM judge.

The six runs on one source are related. Resampling the twenty sources as clusters gives an improvement of about 11.7 percentage points for V10 over mixed SFT from home, with a 95% interval from 0 to 23.3 points. With so few independent sources, that range matters more than the last decimal.

The task also explicitly identifies two acceptable offers. A rule-based agent reading the public pages can solve all sixty tasks on this template. That leaves an interesting question. **Is the model using the evidence or replaying a familiar sequence of actions?**

### Draw one confidence interval by hand

Put the 20 source IDs on slips of paper. Draw one, record the difference between two models over its three budgets and **put it back**. After 20 draws, compute one simulated difference in home accuracy. Repeat many times and take quantiles of the differences.

This is a paired cluster bootstrap. All three budgets for a source move together and both models face the same resampled tasks. For all-six consistency the two starts also travel on the same slip.

Separate two uncertainties. Resampling tasks estimates variability across similar products. To learn about training seeds, train again. Ten thousand resamples of past evaluation cannot substitute for another training run.

> **Interview 33** Without an online A/B test, can zero observed violations justify “overspending solved”?
>
> The supported claim is zero observed overspending in these 120 V10 executions under the fixed protocol. There were only 20 correlated sources and the customer already specified two authorized options. Open search, unfamiliar categories and delayed quotes require new tests.
>
> Increase boundary coverage and keep rule-based, SFT and previous-version controls. Fix decoding and failure accounting. Inspect paired changes before repeating across sources and seeds. Report the five replacement errors too.
>
> [Adapted from interview reports · Meituan](https://github.com/ninetyhe-90/ai-engineering-interview-questions-company-wise-zh-cn/blob/54e9baa6d7ae2f8ea2ca72fd75cef7d876da3374/README.md#L1818)

## 8 Hide one price

Two later experiments explored that question from different angles.

### Will it actually choose its top-ranked option?

The [offline preference experiment](https://github.com/LHY-dlut/shopping-agent-budget-recovery/blob/97411333bd5b9b75049f668251a1a37d23a54c0c/project-delivery/offline-preference-20261203/REPORT.md) began with ordinary SFT. Holding data and the forty-four updates fixed, adding an independent preference term reduced over-budget purchases on boundary probes from 27/264 to 0/264.

Adding a paired constraint across budgets exposed a gap. When scoring a fixed menu of candidate calls, the model ranked both sides correctly on 119 of 132 pairs. Allowed to generate complete tool calls freely, it got both sides right on just **63 pairs**.

Ranking a few given choices and writing a call from the full vocabulary are different tasks. This experiment also started from a different checkpoint than online V10. Use its own supervised control for a fair comparison.

### Put the DPO equation beside the offline experiment

Remember $d(y)$? The [actual implementation](https://github.com/LHY-dlut/shopping-agent-budget-recovery/blob/97411333bd5b9b75049f668251a1a37d23a54c0c/experiments/csi_po/csi_loss.py) also subtracts a reference log probability from each action log probability. Let $g$ be the difference between the relative scores of buying now and going back to check.

At high budget we want a large $g_{\rm high}$. When only the other item is affordable we want a small $g_{\rm switch}$. A cross-budget constraint asks whether the edit separated those two gaps.

$$
\begin{aligned}
\Delta g&=g_{\rm high}-g_{\rm switch}\\
\ell_{\rm cross}&=\operatorname{softplus}(m-\beta\Delta g)
\end{aligned}
$$

Here $\operatorname{softplus}(z)=\log(1+e^z)$. Wider separation reduces the argument and the loss. This shows one fork. The real objective also combines supervision and comparisons between several candidates, so calling the entire experiment standard DPO would lose important details.

> **Interview 34** Ranking passed 119/132 pairs and generation only 63/132. What would you inspect next?
>
> On the same prefix, save full candidate token sequences, scores and generated text. Separate syntax errors, calls outside the candidate set, equivalent argument spellings and correct tools with incorrect arguments. Locate the first token where free generation departed from the target.
>
> Ranking only has to beat a handful of given alternatives. Greedy generation faces the whole vocabulary. Local maxima do not guarantee the highest-probability sequence. Align templates, termination and length normalization before assigning blame.

### Same budget, different evidence

Return to the molds. The budget is 9.50 yuan and A costs 19. Hold the current page fixed and compare two histories.

**History one.** You selected the exact variant of B and clearly saw 12 yuan. Both items are too expensive. You can stop.

**History two.** You selected B earlier, but the store did not display a quote that time. You know you clicked it. You do not know what it cost. Go back and find out.

The later V11 development experiment paired those situations. To earn one point, the agent had to continue first and verify the missing quote on one side, then stop correctly. On the other side it had to stop immediately with complete evidence.

Ordinary cross-entropy training passed 0/64 pairs. Paired correction passed **1/64**. It missed the predefined threshold, so the experiment ended at development and never ran on the confirmation set.

This is a more specific diagnostic with a different denominator from Blind-60. In 61 pairs, the paired model stopped in both situations.

At the beginning of this story, the shopping agent learned to press *Back*. The question I want it to ask now is **what information am I still missing before I can make this decision?**

> **Interview 35** If rules solve every task, why train an agent? What experiment would you run next?
>
> For a fixed task with explicit options and sufficient rules, I would use the rules for that decision. The experiment reveals how models use evidence, where they stop early and which training signals get lost.
>
> Next I would vary only visible evidence, holding the page, budget and products fixed. One history requires another check, the other an immediate exit. Require paired success and ordinary-task retention on development before opening a separate confirmation set. V11's 1/64 falls short.

## Write it from memory

Treat these exercises as an interview whiteboard. Each has something you can deliberately break. Predict the result, run it and explain the difference.

### Exercise 1. A shopping loop restricted to observed evidence

This tiny store has two variants. Money is in cents. We start on A's page after selection. The policy `choose` can read only the page, observed prices and budget. The simulator below owns the price list.

```python
def choose(page, seen, budget):
    if page == "list":
        return "open_product", "B"
    sku, price = page
    if price is None:
        return "select_option", sku
    if price <= budget:
        return "buy_now", sku
    if len(seen) == 2:
        stop = "finish_without_purchase"
        return stop, "both over budget"
    return "prev_page", None

def run(budget, prices):
    page = ("A", prices["A"])
    seen, trace = {}, []
    for _ in range(6):
        if page != "list":
            sku, price = page
            if price is not None:
                seen[sku] = price
        name, arg = choose(
            page, seen, budget
        )
        trace.append(name)
        if name == "prev_page":
            page = "list"
        elif name == "open_product":
            page = (arg, None)
        elif name == "select_option":
            page = (arg, prices[arg])
        else:
            return trace
    raise RuntimeError("step limit")

prices = {"A": 1900, "B": 1200}
for b in [2200, 1550, 1200, 1199, 950]:
    print(b, run(b, prices))
```

Check three things. At 22 yuan, buy A. At 15.50 and exactly 12, return and buy B. At 11.99, check both prices and leave.

Set B's price to `None`. The agent never receives the quote and hits the step limit. That failure must stay separate from two verified unaffordable prices. This toy uses simplified arguments and omits the full tool protocol, search and retries.

### Exercise 2. Write the GAE reverse scan

```python
def gae(r, v, gamma=0.9, lam=0.8):
    assert len(v) == len(r) + 1
    a = [0.] * len(r)
    tail = 0.
    for t in reversed(range(len(r))):
        td = r[t] + gamma*v[t+1] - v[t]
        tail = td + gamma*lam*tail
        a[t] = tail
    return a

print(gae([0., 1.], [0.2, 0.6, 0.]))
```

Expect about $[0.628,0.4]$. Try $\lambda$ at zero and one. The function assumes one trajectory, with the last value supplied for the successor state. In packed episodes, cut the recursion at terminal boundaries so the next order's rewards cannot flow back.

### Exercise 3. Filter groups and compute GRPO advantages

Run this block and the next together in PyTorch on a CPU. Each row is four attempts at one task. Check whether the uniformly successful group survives.

```python
import torch

def center(r):
    if r.ndim != 2 or r.size(1) < 2:
        raise ValueError("shape [B,G]")
    finite = r.isfinite().all(1)
    span = r.amax(1) - r.amin(1)
    keep = finite & (span > 1e-8)
    valid = r[keep]
    mean = valid.mean(1, keepdim=True)
    adv = valid - mean
    return keep, adv

r = torch.tensor([
    [1., -0.5, -0.7, -1.],
    [1., 1., 1., 1.]
])
keep, adv = center(r)
print(keep, adv)
```

The first group gives $[1.3,-0.2,-0.4,-0.7]$. The second is dropped. Replace one reward with a non-finite value. If no group survives, the caller must resample or skip the update.

### Exercise 4. Implement PPO clipping and an action mask

Keep only two positions in each trajectory. The first belongs to the model and the second to the store. Isolate the policy term by leaving out KL. Inputs are **log probabilities of the selected tokens**.

```python
def policy_loss(logp, old, A, mask):
    valid = mask.bool()
    if not valid.any():
        raise ValueError("no actions")
    prev = old.detach()[valid]
    d = logp[valid] - prev
    ratio = d.float().exp()
    clip = ratio.clamp(0.8, 1.2)
    a = A.detach().expand_as(logp)
    a = a[valid]
    gain = torch.minimum(
        ratio * a, clip * a
    )
    return -gain.mean()

old = torch.full((4, 2), 0.2).log()
prob = torch.tensor([
    [0.3, 0.1], [0.2, 0.1],
    [0.2, 0.1], [0.3, 0.1]
])
logp = prob.log().requires_grad_()
mask = torch.tensor([[1, 0]] * 4)
A = adv.reshape(-1, 1)
loss = policy_loss(logp, old, A, mask)
loss.backward()
print(round(loss.item(), 4))
print(logp.grad[:, 0])
assert logp.grad[:, 1].eq(0).all()
```

The loss is **0.0225**. Action gradients are about $0,0.05,0.10,0.2625$. The first action has a positive advantage and a ratio of 1.5 on the plateau. The last has a negative advantage at the same ratio and still carries a gradient. The entire second column is zero.

These are local derivatives with respect to the input log probabilities. Model parameters are shared. Other positions can still change the first action's probability after an update.

### Exercise 5. Reproduce 90% and 65% from the records

Run this beside the project's [decisions.csv](https://github.com/LHY-dlut/shopping-agent-budget-recovery/blob/97411333bd5b9b75049f668251a1a37d23a54c0c/project-delivery/blind60-analysis/decisions.csv). No model or GPU is required.

```python
from csv import DictReader
from collections import defaultdict

path = "decisions.csv"
enc = "utf-8-sig"
with open(path, encoding=enc) as f:
    rows = list(DictReader(f))

ok = {"verified_purchase",
      "verified_abstain"}
groups = defaultdict(dict)
for r in rows:
    key = r["start"], r["cell"]
    g = groups[r["source"]]
    assert key not in g
    g[key] = r["v10"] in ok

assert len(groups) == 20
home = full = 0
for g in groups.values():
    assert len(g) == 6
    full += all(g.values())
    for (start, _), passed in g.items():
        if start == "home":
            home += passed
print(home, full)
```

The output is **54 and 13**. Change `v10` to `mixed_sft` and look for 47 and 9. Find the seven columns that missed at least one condition and point to them in the plot.

## Ten minutes before an interview

<study-review></study-review>

- **Minutes 1–2**. Use one detail page to explain [partial observability](#ask-01), [tool boundaries](#ask-03) and [unverifiable prices](#ask-05).
- **Minutes 3–4**. Use the 18/20 purchase habit to explain [when to switch to RL](#ask-08). Connect [baselines](#ask-10), [critics](#ask-11) and [group comparisons](#ask-12).
- **Minutes 5–6**. Sketch clipping. Distinguish [new and old policies](#ask-15), [the reference](#ask-16), [action masks](#ask-17) and [constant scores](#ask-19).
- **Minutes 7–8**. Defend [the choice over DPO](#ask-25). Go from [the V6 diagnosis](#ask-26) to [state equivalence](#ask-30) and [the one sign flip](#ask-31).
- **Final two minutes**. Give [metrics and denominators](#ask-32), qualify [zero violations](#ask-33) and end with [the rule baseline and V11](#ask-35).

### Explain it aloud

**30 seconds, introduce the project.** Try starting with “I trained a 2B shopping agent to use tools over multiple turns. The hardest part was changing its mind at checkout when a price finally appeared.” Give one action, one learning signal and a result with its denominator.

**Two minutes, defend the algorithm.** Walk through 19, 12 and 15.50 yuan. Explain what SFT taught, where the four GRPO trajectories came from, who scored them and why only actions count. Can a listener identify the two distributions constrained by the 0.01 term?

**Three minutes, reconstruct a real diagnosis.** Start with no net gain after 20 V6 updates. Walk through loading, signal, quotas, invalid outcomes and controls. Name a ruled-out hypothesis and explain how violations fell from nine to one without changing total successes.

**Five minutes, defend the limits.** Go from the real 1,480-yuan compressor to 54/60. Invite three interruptions. “Why no critic?” “Why is a page alone a poor anchor?” “What good is a model if rules pass everything?” End with a falsifiable follow-up to the unresolved 1/64.

## A few paths to follow

- **Try another environment.** Open Datawhale's [ReTool reproduction](https://github.com/datawhalechina/agentic-rl-lab/blob/4cc074593b65018eea9637b4bfd9f40ba09b0a7f/experiments/retool/readme.md). Treat a sandbox response like a price quote. Find tokens that belong in context but should receive no policy loss.
- **Study from a question.** Pick a term from [AgentGuide on post-training](https://github.com/adongwanai/AgentGuide/blob/main/docs/02-tech-stack/25-post-training-complete-guide.md) or [Agent Interview Hub](https://github.com/Zchary1106/agent-interview-hub/blob/e5b92617455e5ecc105162a22a42796c3041162d/%E9%80%9A%E7%94%A8%E7%9F%A5%E8%AF%86/Agent%E6%A0%B8%E5%BF%83%E6%A6%82%E5%BF%B5%E9%9D%A2%E8%AF%95%E9%A2%98-%E8%BF%9B%E9%98%B6%E7%AF%87.md) and translate it into an observable quantity on this order.
- **Trace one training signal.** Find the line with a nonzero `sign_flips` count in the [forty-step log](https://github.com/LHY-dlut/shopping-agent-budget-recovery/blob/97411333bd5b9b75049f668251a1a37d23a54c0c/project-delivery/v10-gigpo-20261202/gigpo-diagnostics.jsonl). Compare it with the [step advantage implementation](https://github.com/LHY-dlut/shopping-agent-budget-recovery/blob/97411333bd5b9b75049f668251a1a37d23a54c0c/experiments/grpo_recovery/gigpo_step_advantage.py).
- **Recompute a result.** Use the [analysis script](https://github.com/LHY-dlut/shopping-agent-budget-recovery/blob/97411333bd5b9b75049f668251a1a37d23a54c0c/project-delivery/blind60-analysis/analyze.py) to change the unit from individual runs to sources with six correct decisions. Does the ranking change?
- **Compare the algorithms.** Which comparisons change in [GRPO](https://arxiv.org/abs/2402.03300), [DAPO](https://arxiv.org/abs/2503.14476) and [GiGPO](https://arxiv.org/abs/2505.10978)? For the store itself, start with [ShopSimulator](https://arxiv.org/abs/2601.18225).
- **Revisit the weights.** Work through a single update with one weight in [full fine-tuning](/en/notes/full-fine-tuning/) and two small matrices in [LoRA and QLoRA](/en/notes/lora/).
