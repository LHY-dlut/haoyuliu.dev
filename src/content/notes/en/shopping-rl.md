---
title: When should a shopping agent walk away?
description: Starting from an over-budget order, follow Qwen3.5-2B through tool demonstrations, group comparisons, and step-level credit assignment—then read the training logs to see which mistakes GRPO and GiGPO actually fixed.
date: 2026-12-29
lang: en
translationKey: shopping-rl
series: Large language models
study: true
---

Of everything I tried to teach a shopping agent, pressing **Back** turned out to be the hardest.

In a real development-set trajectory, the shopper approved two air-conditioning compressors with a budget of **1,340 yuan**. The agent opened the first listing and selected the required variant, turning a vague price range into a definite quote: **1,480 yuan**.

Both versions of the model took the exact same first three steps, then diverged on step four:

- **The supervised model** clicked *Buy now* and placed the order, overspending by 140 yuan.
- **The later V10 model** returned to the search results, opened the second listing, selected the variant, saw 1,200 yuan, and purchased it on step seven.

![An open catalog, two price tags and a shopping basket balanced on a scale.](/images/notes/shopping-rl/cover-sketch.webp)

*Fig. 1 Looking only at the final step, both runs end in a purchase; the real difference sits in the three steps between backing out and selecting the alternative.*

To keep the arithmetic readable below, let us substitute simpler numbers: suppose the shopper approves two baking molds, A and B, priced at **19 yuan** and **12 yuan** once their variants are selected. The budget is **15.50 yuan**, and we are currently looking at A's page.

Before even opening B, walking away right away clearly makes no sense.

<study-example kind="budget"></study-example>

Keep those three numbers in mind—they will carry us through three stages on the same order: **teaching actions from demonstrations, comparing choices by outcomes, and assigning credit back to a single step**.

I read this note two ways: on a first pass I follow the order straight through and try to predict the sign of each expression; when reviewing, I jump back from the ten-minute checklist at the end and answer aloud before revealing each solution. Linked interview blocks adapt public collections (keeping their original company labels), unlinked ones are self-checks, and worked examples are kept distinct from measured project numbers.

## 1 Letting the model shop

### What the agent can see and do

In this project, Qwen3.5-2B interacts with ShopSimulator v2.1: the user states the full request once, and the model and store alternate turns for up to 35 steps.

The catalog holds 23,421 products. Multi-field BM25 retrieves up to 150 candidates and renders 20 per page, weighting titles at 3.0 and model numbers at 2.5—so exact string matches matter whenever a user names a specific model.

The agent has **13 tools**, and a standard purchase typically chains four of them:

1. `search_products` retrieves candidates, though a listing like "From 12 yuan" is only a lower bound.
2. `open_product` opens a detail page to verify whether the required variant exists.
3. `select_option` chooses all required options, which is when `selected_price` finally reveals the real quote.
4. `buy_now` submits the order and ends the episode with no undo.

Returning to the previous page uses `prev_page` (whereas `back_to_search` resets to a blank search form). Additional tools paginate results, inspect descriptions, features, reviews, and attributes, or stop early with `finish_without_purchase`. Even `think` consumes a step, and only one tool call is allowed per turn.

All of those steps are necessary because seeing "From 12 yuan" never tells you whether that price covers the full baking set or just a spare lid—the environment only reveals the true price after you pick a variant.

Formally, this is a **partially observable sequential decision problem**: every choice depends on what the agent has observed so far, and that choice determines what new information the environment reveals next.

### Mapping out what the agent actually knows

If a script could query the entire store database directly, the task would be trivial: filter out unauthorized variants and prices above budget, then pick any survivor.

Take the database away and show only one store page at a time, and an extra layer appears: **do I already have enough evidence to decide?**

![The current A page is identical. One history contains B's quote. The other contains a selection without a price.](/images/notes/shopping-rl/en/belief-trajectory.svg)

*Fig. 2 With the budget lowered to 9.50 yuan, the top history already justifies walking away, while the bottom one still needs a price check. Section 8 turns this into a formal diagnostic.*

This is the easiest way to ground a **Markov decision process (MDP)** from the simulator's perspective:

- The **state** $s_t$ captures everything needed for the next transition—current page, selected options, verified quotes so far, and remaining step budget.
- The **action** $a_t$ is the tool call, updating the environment according to $P(s_{t+1}\mid s_t,a_t)$.
- The **reward** $r_t$ scores a transition; here most intermediate steps receive zero until the order terminates.

The Markov property requires the state to be complete enough that predicting the next step needs no earlier history—if grading depends on whether a price was verified earlier and $s_t$ omits that fact, the state definition is missing information.

From the model's perspective, each step reveals only a partial **observation** $o_t$ (one rendered page), placing the task inside a **partially observable MDP (POMDP)**. Writing the request and past turns as history $h_t$, the policy defines a distribution over the next action:

$$
\begin{aligned}
h_t&=(o_0,a_0,\ldots,o_t)\\
a_t&\sim\pi_\theta(\,\cdot\mid h_t)
\end{aligned}
$$

One run from store reset to termination is an **episode**, running the policy through it is a **rollout**, and the recorded sequence of observations, actions, and rewards is a **trajectory** $\tau$. Four attempts on the same task yield four trajectories.

> **Interview 01** Can we save context by keeping only the latest page?
>
> Dropping earlier turns blindly loses critical state. Any compression experiment should start by listing the minimal evidence needed for optimal decisions—authorized variants, budget, verified prices, active selections, and prior failures—and storing them as structured memory with explicit provenance.
>
> Test that compression against the two histories in Fig. 2: if both collapse to identical inputs, no policy reading only that summary can reliably separate them. Fix the state representation before spending compute on more training.

### Who actually executes a tool call?

The model only emits a tool name and JSON arguments; an external executor dispatches the request, mutates the store state, and appends the rendered page back into the conversation. The critical handoff happens when the model emits a stop token and yields control.

Forming a plan ("check A first, then inspect B"), taking an **action**, observing the **result**, and updating the plan is the core loop of [ReAct](https://arxiv.org/abs/2210.03629), though our protocol only asks for one valid tool call per turn without mandating long free-form rationales.

> **Interview 02** How does ReAct differ from chain-of-thought reasoning? Does writing “I checked” count?
>
> Chain-of-thought (CoT) reasons purely over existing context without touching the outside world, whereas ReAct interleaves external actions with fresh observations so later decisions condition on real feedback; function calling simply defines the structured call format.
>
> To verify whether the agent actually checked a price, inspect the execution log for the request, response, and state change—a price hallucinated in assistant prose is not external evidence. When the step sequence is fixed in advance, a deterministic workflow is often better than an agent loop.
>
> [Adapted from Agent Interview Hub](https://github.com/Zchary1106/agent-interview-hub/blob/e5b92617455e5ecc105162a22a42796c3041162d/%E9%80%9A%E7%94%A8%E7%9F%A5%E8%AF%86/Agent%E6%A0%B8%E5%BF%83%E6%A6%82%E5%BF%B5%E9%9D%A2%E8%AF%95%E9%A2%98-%E8%BF%9B%E9%98%B6%E7%AF%87.md#L8)

### Who blocks illegal actions?

On the observation side, the renderer strips target product IDs, ground-truth answers, and rewards, rejecting any payload that accidentally leaks grader-only fields.

On the action side, an Action Guard validates every proposed call: does the tool exist, do arguments match its schema, and did the target product ID actually appear on the preceding page? If the model invents an ID, the store remains unchanged and returns an error alongside valid actions; three consecutive rejections terminate the episode.

![A proposed tool call passes through the guard into the store. The lower row separates assistant actions from observations.](/images/notes/shopping-rl/en/agent-env-loop.svg)

*Fig. 3 Top loop: tool validation and store execution. Bottom strip: red marks assistant-generated actions, gray marks environment observations.*

A guard can block nonexistent buttons, but the 19-yuan product has a completely real *Buy now* button, so clicking it is syntactically legal. Deciding whether that spend was justified falls to the grader.

> **Interview 03** Why can valid JSON still fail at execution? Which demonstrations would you add?
>
> JSON parsing only confirms syntax. Execution still has to verify that the tool exists, required arguments and types match, referenced product IDs came from visible results, and the current page allows the action—and even a fully valid call can still buy the wrong variant.
>
> Demonstrations should include both clean successes and recoverable errors (such as rewriting an empty search query or filling in missing options). For irreversible actions, test permissions, budgets, and duplicate submission separately, and enforce authorization and idempotency inside the executor in production.
>
> [Adapted from interview reports · Meituan](https://github.com/ninetyhe-90/ai-engineering-interview-questions-company-wise-zh-cn/blob/54e9baa6d7ae2f8ea2ca72fd75cef7d876da3374/README.md#L1790)

> **Interview 04** The agent keeps searching. How do you distinguish a reasoning error from a tool or executor failure?
>
> Jump to the first repeated search and inspect its exact input: if the previous tool output never entered context, fix the executor; if the arguments did not change, check whether the error message suggested actionable alternatives; if the model started fabricating store pages, inspect tool-call stop tokens.
>
> Always enforce step, repetition, and timeout caps while preserving the last valid observation. Guard termination rate tracks safety-net interventions—never count forced shutdowns as learned walk-aways.
>
> [Adapted from interview reports · ByteDance](https://github.com/ninetyhe-90/ai-engineering-interview-questions-company-wise-zh-cn/blob/54e9baa6d7ae2f8ea2ca72fd75cef7d876da3374/README.md#L1419)

### Scoring an ordinary order

For routine shopping tasks, [Reward v3](https://github.com/LHY-dlut/shopping-agent-budget-recovery/blob/97411333bd5b9b75049f668251a1a37d23a54c0c/upstream/environments/ShopSimulator/shop_env/web_agent_site/engine/reward.py) grades the terminal outcome. Hard constraints—category and budget—come first: a confirmed violation scores $-0.85$, while an uncheckable required price flags the episode as unverifiable.

Once hard constraints pass, soft preferences are scored with weights 0.35 (brand), 0.25 (model), 0.25 (core functions), and 0.15 (key options), omitting any attribute the shopper did not request from the denominator. Letting $I$ be the active requirements and $s_i$ the match on item $i$:

$$
S=\frac{\sum_{i\in I}w_i s_i}{\sum_{i\in I}w_i}
$$

If the user requested only brand and model, matching brand while missing model gives $0.35/(0.35+0.25)\approx0.58$, rather than penalizing the two unmentioned fields down to 0.35. Evidence coverage $C$ uses the same weighted formula with each $s_i$ replaced by the verifiable fraction (which measures grader evidence, not how many pages the agent clicked).

- Full match with complete evidence: **1.00** for the target item, **0.55** for an equally valid substitute.
- Partial match: $-0.30+0.55S$, capped at 0.25.
- Justified exit after sufficient search: $-0.15$; premature exit: $-0.35$; loop termination: $-0.65$; step exhaustion: $-0.50$.

Section 4 introduces a dedicated rule set for buying, switching, and walking away—and its sharpest departure is what walking away earns.

> **Interview 05** Why not put price, brand and model into one weighted sum?
>
> If exceeding the budget only subtracts 0.2 while matching brand and model adds 0.6, the policy can trade soft attributes to pay for breaking a hard constraint. Explicit prohibitions should act as hard gates first, with preferences ranking only compliant outcomes.
>
> Always keep an explicit "unverifiable" branch as well: a missing quote proves neither affordability nor overspending. Track the invalid fraction during training and lock evaluation denominators so hard cases never quietly disappear from reports.
>
> [Adapted from interview reports · JD.com](https://github.com/ninetyhe-90/ai-engineering-interview-questions-company-wise-zh-cn/blob/54e9baa6d7ae2f8ea2ca72fd75cef7d876da3374/README.md#L1682)

## 2 Learning to place an order

### Where clean demonstrations come from

Running trial-and-error RL from scratch hits a cold-start wall: the base model must chain multiple legal tool calls before it even produces a single scorable order.

We therefore start with **supervised fine-tuning (SFT)**, letting a stronger teacher navigate the store and keeping trajectories that pass strict verification.

In the [early collection](https://github.com/LHY-dlut/shopping-agent-budget-recovery/blob/97411333bd5b9b75049f668251a1a37d23a54c0c/upstream/docs/data-collection.md), DeepSeek-V4-Flash ran 2,498 trajectories, of which 1,026 passed strict acceptance, yielding a frozen split of 800 training and 200 validation examples. The later [curriculum run](https://github.com/LHY-dlut/shopping-agent-budget-recovery/blob/97411333bd5b9b75049f668251a1a37d23a54c0c/upstream/docs/sft.md) used a separate 1,192-example manifest (1,073 train / 119 dev) across three cumulative stages—256, 799, and 1,073 examples—progressing from tool syntax to constraints to longer trajectories. Because these manifests belong to different runs, always check which version a count refers to.

### What actually transfers from teacher to student

Having a student imitate the teacher's action on each observed page is **behavior cloning (BC)**—or, viewed as distillation, sequence-level distillation over generated tool trajectories rather than token-by-token matching of the teacher's full vocabulary logits.

Even passing trajectories can contain lucky detours, so I audit three things: whether the purchased item truly satisfies every constraint, whether each action causally follows the prior tool response, and whether the final action would still make sense if the price crossed the budget line.

> **Interview 06** If students learn successful trajectories, should all failed ones be discarded?
>
> Blindly imitating an over-budget purchase would teach the wrong action, yet failed trajectories remain valuable: you can keep the prefix right before the mistake and ask a teacher to demonstrate recovery, pair the same prefix with a better continuation for preference learning, or keep the original failure as a regression test.
>
> Repeatedly rolling out the current student and asking an expert to label the states it actually visits moves toward [DAgger](https://arxiv.org/abs/1011.0686); note that our fixed teacher set and the later 144 mixed examples did not run full iterative DAgger.

One easy slip when describing the three-stage curriculum: 256, 799, and 1,073 are cumulative subsets. At one epoch per stage, the earliest 256 examples are seen three times and the last 274 once—summing them into "2,128 unique examples" would double-count repeated exposures.

### What goes into the context versus the loss

A single search returns up to twenty listings, so a full episode easily stretches past ten thousand tokens even though the assistant's own calls are short.

We keep the entire dialogue in `input_ids` and mask every non-assistant token to `-100` in `labels`. Finding the exact start of each assistant turn matters—here is the core logic from the [dataset loader](https://github.com/LHY-dlut/shopping-agent-budget-recovery/blob/97411333bd5b9b75049f668251a1a37d23a54c0c/upstream/src/shopping_grpo/training/sft/dataset.py):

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

Tokenizing each turn in isolation and summing lengths breaks easily because chat templates inject role markers and boundary merges can shift BPE splits; matching rendered prefixes directly against the full token sequence avoids accidentally supervising the tail of a store page.

Demonstrations exceeding this run's 24,576-token cap are filtered out whole rather than truncated, because truncating the tail usually slices off the final buy-or-stop decision.

The adapter uses [LoRA](/en/notes/lora/) ($r=16, \alpha=32$). Once SFT finishes, its weights are merged back into the base model, and a fresh LoRA adapter starts the online RL phase.

> **Interview 07** Why merge one LoRA adapter into the base and attach a fresh one for RL?
>
> Merging locks the learned protocol and baseline shopping skills into a clean reference checkpoint, making the RL delta easy to isolate, roll back, or compare against the frozen SFT reference. Continuing training on the original adapter is a valid alternative, with different optimizer-state and rank-capacity trade-offs.
>
> Before starting RL, compare outputs on fixed prefixes before and after merging, and confirm that the freshly attached zero-initialized adapter starts from the exact same distribution so the baseline cannot silently drift.

### The hidden cost of training only on completed purchases

On the [upstream 200-task historical evaluation](https://github.com/LHY-dlut/shopping-agent-budget-recovery/blob/97411333bd5b9b75049f668251a1a37d23a54c0c/upstream/experiments/comparison.md), the base model scored 0 strict successes while LoRA SFT jumped to **121/200**, cutting guard rejections from 752 down to 52.

A tiny counterfactual check, however, exposed a flaw: holding a completed checkout history fixed and lowering only the user's budget until the displayed item became unaffordable, the ordinary SFT model still clicked *Buy now* on both sides in **18 of 20 pairs**.

I call this **purchase inertia** (measured on fixed-prefix probes, not unrestricted shopping violation rates). Because training always fed ground-truth teacher prefixes, one wrong step online lands the model on unfamiliar pages—[exposure bias](/en/notes/full-fine-tuning/#ask-04) showing up directly inside a tool loop.

> **Interview 08** How do you know when to move from SFT to online RL?
>
> Rather than chasing a universal success threshold, check three readiness signals: most rollouts issue legal tool calls and reach a scorable terminal state, repeated rollouts on the same task produce meaningful variance in outcomes, and the grader reliably separates good runs from bad ones.
>
> If rollouts are still failing on syntax, collect more SFT demonstrations; if every rollout already passes, pick harder tasks. A group containing both verified switches and confirmed overspends gives RL real signal to work with.
>
> [Adapted from interview reports · ByteDance](https://github.com/ninetyhe-90/ai-engineering-interview-questions-company-wise-zh-cn/blob/54e9baa6d7ae2f8ea2ca72fd75cef7d876da3374/README.md#L1398)

### Adding 144 mixed examples for switching and walking away

Next, I mixed 72 ordinary replays with 72 budget-recovery demonstrations (backing out when an item exceeds budget to check an alternative or walk away). Keeping the data and order identical, I compared two supervision masks on the recovery set:

- **Decision points only**: 29/36 on checkout recovery, 16/24 on old tasks.
- **All assistant turns**: 26/36 on checkout recovery, 19/24 preserved on old tasks.

To protect prior skills, I chose the second checkpoint for online training. Under the subsequently frozen ChatV5 protocol it scored 27/36 at checkout (the extra point reflects the protocol change, not additional training).

On the held-out Blind-60 benchmark, this mixed SFT checkpoint solved 47/60 from the homepage and 49/60 from checkout, yet still committed **eight over-budget purchases from each starting point**. Demonstrations show one ideal path; to handle its own detours, the agent needs to learn from rollouts it actually generates.

## 3 Trying the same order four times

![Four paths fan out from the same point, and one brings back a parcel within the budget.](/images/notes/shopping-rl/exploration-sketch.webp)

*Fig. 4 From the same starting prompt, the current policy generates four independent trajectories and grades each at termination.*

During online RL, the acting model is the **policy**—what it updates today changes which pages it encounters tomorrow.

Standard PPO pairs the policy with a learned value estimator (the **critic**) to predict expected return from each state and judge whether an outcome beat expectations. [GRPO](https://arxiv.org/abs/2402.03300) replaces the critic with a group baseline: run the current policy on the same prompt several times and compare peers against the group average, trading extra rollout compute to avoid training and storing a separate critic network.

### How a scalar reward produces parameter gradients

This is the step that trips up many readers: store search, page navigation, and price comparisons are non-differentiable discrete operations returning a single terminal score, so where does a gradient come from?

Start by discounting future rewards back to step $t$ across an episode of length $T$ with factor $\gamma$:

$$
G_t=\sum_{k=t}^{T-1}\gamma^{k-t} r_k
$$

If checking a price yields 0 now and buying the right item yields 1 next step, $\gamma=0.9$ gives return 0.9 now and 1 on the next step (using 0.9 for illustration; Section 6 uses the project's actual step discount).

Writing total trajectory return as $R(\tau)$ and trajectory probability as $p_\theta(\tau)$, the objective is expected return:

$$
J(\theta)=\sum_\tau p_\theta(\tau)R(\tau)
$$

Differentiating via the log-derivative identity $\nabla p=p\nabla\log p$, every environment transition term drops out because store mechanics do not depend on $\theta$, leaving only the policy's own action probabilities:

$$
\begin{aligned}
g_t&=\nabla\log\pi_\theta(a_t\mid h_t)\\
\nabla J&=\mathbb E_\tau\!\left[R(\tau)\sum_t g_t\right]
\end{aligned}
$$

That is the core of [REINFORCE](https://spinningup.openai.com/en/latest/spinningup/rl_intro3.html): the reward does not need to be differentiable because it only weights the log-probability gradient of the chosen action. Since each tool call is a sequence of tokens whose log probability is the sum of its per-token conditional log probabilities, one terminal score flows straight back to every assistant token.

> **Interview 09** Does imitating high-scoring rollouts amount to reinforcement learning with verifiable rewards?
>
> No. Filtering for high-scoring rollouts and running SFT on the survivors is rejection sampling fine-tuning (RFT), which only raises the likelihood of selected successes. Reinforcement learning with verifiable rewards (RLVR) samples online from the current policy, keeps failures, and applies negative relative advantages to actively suppress bad choices.
>
> Both can share the exact same deterministic verifier; the difference lies in who generated the data, which rollouts enter the loss, and whether trajectory weights can be negative.
>
> [Adapted from interview reports · ByteDance](https://github.com/ninetyhe-90/ai-engineering-interview-questions-company-wise-zh-cn/blob/54e9baa6d7ae2f8ea2ca72fd75cef7d876da3374/README.md#L1397)

### Measuring how much better than expected an outcome is

Earning 0.6 is a setback on a routine order, yet a major win on a task where the agent previously found zero candidates.

The **value function** $V^\pi(h)$ gives expected return from history $h$ under $\pi$, while the **action-value function** $Q^\pi(h,a)$ forces action $a$ first and follows $\pi$ thereafter. Their difference is the **advantage**:

$$
A^\pi(h,a)=Q^\pi(h,a)-V^\pi(h)
$$

If staying on the current page averages 0.2 while going back first averages 0.7, *Back* has an advantage of 0.5. Because true expectations are unknown, practical algorithms rely on advantage estimators.

> **Interview 10** Why doesn't subtracting a baseline erase the direction we need?
>
> For any fixed history $h$ and action-independent baseline $b(h)$, taking the expectation over $\pi$ gives $\sum_a\pi(a\mid h)\nabla\log\pi(a\mid h)=\nabla\sum_a\pi(a\mid h)=\nabla 1=0$, so multiplying by $b(h)$ still contributes zero bias to the expected gradient.
>
> Subtracting a good baseline substantially reduces sampling variance. That unbiasedness assumes $b(h)$ is independent of the sampled action and held constant during differentiation; when a group mean includes the sample itself, we account for that separately below.

### What PPO buys with a critic

In actor–critic training, the **actor** chooses actions while the **critic** predicts expected return at every turn, trained against observed returns or bootstrapped targets.

![An initial value of 0.2 rises to 0.6 after B is found. Success earns 1. Two temporal differences contribute to the first advantage.](/images/notes/shopping-rl/en/temporal-difference.svg)

*Fig. 5 Terminal state value is zero because the final +1 reward is already booked on the transition into termination.*

Even when step one earns zero immediate reward, reaching a better state produces a positive **temporal-difference (TD) error**:

$$
\delta_t=r_t+\gamma V(h_{t+1})-V(h_t)
$$

In Fig. 5, the two TD errors are $0+0.9\times0.6-0.2=0.34$ and $1-0.6=0.4$. [Generalized advantage estimation (GAE)](https://arxiv.org/abs/1506.02438) blends future TD errors backward with factor $\lambda$:

$$
\widehat A_t=\delta_t+\gamma\lambda\widehat A_{t+1}
$$

With $\lambda=0.8$, step one gets $0.34+0.9\times0.8\times0.4=0.628$. Setting $\lambda=0$ keeps only the single-step TD error (0.34), while $\lambda=1$ on a complete episode recovers the Monte Carlo residual $0.9-0.2=0.7$.

> **Interview 11** How is the PPO critic trained? Where does the bias–variance trade-off appear?
>
> Typically the critic minimizes squared error against a detached return target formed by adding the old value prediction to the GAE estimate (here $0.2+0.628=0.828$), sometimes with value clipping.
>
> Lower $\lambda$ relies more on single-step bootstrapping—lower variance, higher sensitivity to critic bias—whereas higher $\lambda$ trusts full episode returns, reducing bias at the cost of higher sampling variance. Also distinguish true terminal states (zero continuation value) from external step limits, which may still warrant bootstrapping depending on task design.
>
> [Adapted from interview reports · ByteDance](https://github.com/ninetyhe-90/ai-engineering-interview-questions-company-wise-zh-cn/blob/54e9baa6d7ae2f8ea2ca72fd75cef7d876da3374/README.md#L1394)

> **Interview 12** What does GRPO save? How could four trajectories be cheaper than one?
>
> GRPO eliminates the memory and optimization overhead of training a separate critic model, while environment execution, rollout generation, old log probabilities, any reference model, and backward passes all remain—so four long tool-use rollouts can easily cost more compute than one.
>
> Their baselines differ too: PPO's critic generalizes across tasks to value intermediate states along a single rollout, whereas GRPO relies strictly on peer rollouts of the same prompt and loses all relative signal whenever every peer scores identically.
>
> [Adapted from interview reports · Topic index](https://github.com/ninetyhe-90/ai-engineering-interview-questions-company-wise-zh-cn/blob/54e9baa6d7ae2f8ea2ca72fd75cef7d876da3374/README.md#L292)

Now remove the critic and see how GRPO extracts advantages from four independent receipts alone.

### 3.1 From four rewards to group advantages

Returning to the 15.50-yuan mold task, reset the store four times and let the current policy sample four trajectories (using the recovery reward scale detailed in Section 4):

![Four paths under one budget score 1, minus 0.5, minus 0.7 and minus 1. The mean is minus 0.3 and the switch has advantage 1.3.](/images/notes/shopping-rl/en/grpo-group-advantage.svg)

*Fig. 6 Terminal rewards on the left, mean-centered advantages on the right; the zero line on the right corresponds to the group mean on the left.*

First compute the group mean across switching to B ($+1$), giving up despite B being affordable ($-0.5$), looping ($-0.7$), and buying A over budget ($-1$):

$$
\bar r=\frac{1-0.5-0.7-1}{4}=-0.30
$$

Subtracting $\bar r$ gives each trajectory's relative advantage:

$$
A_i=r_i-\bar r
$$

Switching to B gets $1-(-0.30)=1.30$, overspending on A gets $-1-(-0.30)=-0.70$, and the remaining two get $-0.20$ and $-0.40$. The four values sum identically to zero—a quick check against sign errors.

> Watch for a subtle trap: if three attempts overspend ($-1$) and one walks away unnecessarily ($-0.5$), that incorrect walk-away still receives a positive advantage of $+0.375$. **Doing better than peers does not make an action right.**

Standard GRPO also divides by the group standard deviation, whereas our [project config](https://github.com/LHY-dlut/shopping-agent-budget-recovery/blob/97411333bd5b9b75049f668251a1a37d23a54c0c/upstream/configs/grpo.yaml) disables that normalization so a 0.05 gap and a 1.00 gap do not get rescaled to identical gradient strength. [Dr. GRPO](https://arxiv.org/abs/2503.20783) similarly analyzes biases from group standard deviation and length normalization; here we adopt the unnormalized group difference while keeping our own loss reduction.

### Why some implementations still divide by standard deviation

Taking the root mean square of the four advantages above gives a population standard deviation near 0.771, lifting the switch advantage from 1.30 to roughly 1.69 (check whether an implementation uses population or sample deviation and where $\epsilon$ sits).

Shrink all reward differences by $100\times$: plain centering shrinks gradient weights by $100\times$, whereas dividing by standard deviation keeps relative weights nearly unchanged (ignoring $\epsilon$). When small margins are genuine signal, standardization helps; when they are grader noise, it amplifies noise. Dropping standardization preserves absolute scale and forces the reward designer to justify why one mistake costs more than another.

> **Interview 13** The group mean includes the current attempt. Is that the same as using the other three as a baseline?
>
> Writing the mean of the other $G-1$ attempts as $\bar r_{-i}$, algebra gives $r_i-\bar r=\frac{G-1}{G}(r_i-\bar r_{-i})$. With $G=4$, centering around the full group mean equals exactly $3/4$ of the leave-one-out advantage.
>
> Under independent rollouts and plain mean centering, the two differ only by a constant scale; once standard-deviation scaling, group filtering, and custom loss reductions enter, they are no longer strictly equivalent.

> **Interview 14** Would increasing the group size from 4 to 16 always speed up learning?
>
> Not necessarily. With independent binary-reward attempts at success rate $p$, a group sees both outcomes with probability $1-p^G-(1-p)^G$: at $p=0.1$, that rises from 34.4% ($G=4$) to 81.5% ($G=16$).
>
> At the same time, every prompt consumes four times as many rollouts, cutting prompt diversity under a fixed rollout budget—and multi-level rewards, correlated decoding paths, and shared tool bugs shift the real trade-off further.

### 3.2 How advantage updates the next choice

Take one token inside the *Back* call on the winning path: suppose the old sampling policy gave it probability 0.20, while the current policy being updated assigns 0.30. Denoting history by $h$ and token by $a$, the probability ratio is:

$$
\rho=\frac{\pi_\theta(a\mid h)}{\pi_{\rm old}(a\mid h)}
=\frac{0.30}{0.20}=1.5
$$

A positive advantage encourages raising this probability, but once it has already jumped 50%, pushing harder risks destabilizing the policy.

Following [PPO clipping](https://arxiv.org/abs/1707.06347), we clamp $\rho$ to $[0.8, 1.2]$ and take the conservative minimum:

$$
\begin{aligned}
c &= \operatorname{clip}(\rho,0.8,1.2)\\
J &= \min(\rho A,\;cA)
\end{aligned}
$$

At $A=1.30$, $\rho A=1.95$ and $cA=1.56$, so the minimum keeps **1.56** and the gradient flattens out. With negative advantage $A=-0.70$ at the same $\rho=1.5$, the terms become $-1.05$ and $-0.84$, keeping **$-1.05$**—so making a bad action more likely is still penalized. Clipping caps extra reward along the favorable direction rather than hard-clamping actual probabilities.

![For a positive advantage the PPO objective flattens above 1.2. For a negative advantage it flattens below 0.8.](/images/notes/shopping-rl/en/clip-profile.svg)

*Fig. 7 Starting from $\rho=1$, positive advantages push right and negative advantages push left; the clipped plateau always appears on the favorable side.*

Check the reverse case as well: if a bad action drops from 0.20 to 0.10 ($\rho=0.5$), the terms are $-0.35$ and $-0.56$, leaving $-0.56$ on the plateau so the objective stops pushing it down further.

Mathematically, $\rho$ comes from **importance sampling**: correcting expectations sampled under $\pi_{\rm old}$ to evaluate $\pi_\theta$ at a fixed history when $\pi_{\rm old}$ covers $\pi_\theta$'s support:

$$
\mathbb E_{a\sim\pi_{\rm old}}[\rho f(a)]
=\sum_a\pi_\theta(a\mid h)f(a)
$$

Because updating the policy also changes which store pages get visited, per-token ratios only compare distributions conditioned on already-collected histories—and together with clipping, PPO optimizes a conservative surrogate objective.

> **Interview 15** Are PPO and GRPO on-policy or off-policy? Why not keep reusing old episodes?
>
> Standard runs collect fresh rollouts from a recent policy, take a handful of small updates, and discard the batch—making them on-policy or near on-policy. Importance ratios allow a few safe update passes, not indefinite replay of stale trajectories.
>
> As policies drift apart, ratios become extreme, state visitation shifts, and trajectory-level ratio products suffer exploding variance. Monitor policy versions, ratio distributions, clip fractions, and collection-to-update staleness continuously.
>
> [Adapted from interview reports · ByteDance](https://github.com/ninetyhe-90/ai-engineering-interview-questions-company-wise-zh-cn/blob/54e9baa6d7ae2f8ea2ca72fd75cef7d876da3374/README.md#L1394)

### 3.3 Do store responses count as actions?

The model outputs `prev_page` and the store replies with JSON for twenty items. Both enter context, yet only the model's tokens are policy choices. Letting $M$ denote all assistant-generated token positions:

$$
\mathcal L_{\rm policy}
=-\frac{1}{|M|}\sum_{t\in M} J_t
$$

In code, `response_mask` is 1 on assistant tokens and 0 on store observations and error strings; observations still condition later decisions without receiving policy updates themselves.

The recovery run also adds a KL penalty ($\beta=0.01$) against the frozen mixed-SFT checkpoint. Notice the two distinct references: **the old policy** sampled the current batch to form $\rho$, while **the reference model** stays frozen across the entire run to anchor long-term drift.

![The current policy changes with optimization. Old action probabilities belong to the batch. The reference stays at mixed SFT.](/images/notes/shopping-rl/en/old-and-reference.svg)

*Fig. 8 The middle row updates with every rollout batch (cached old log probabilities suffice); the bottom row stays fixed at mixed SFT.*

### What KL divergence measures

On binary choices *Back* and *Buy*, take current distribution $p=(0.8,0.2)$ and reference $q=(0.5,0.5)$. Sampling from $p$, how much higher is $p$'s log probability than $q$'s on average?

$$
D_{\rm KL}(p\Vert q)=\sum_a p(a)\log\frac{p(a)}{q(a)}
$$

That evaluates to $0.8\log 1.6+0.2\log 0.4\approx 0.193$, whereas reversing $p$ and $q$ yields $\approx 0.223$—KL divergence is directional, not a symmetric distance.

If a single sample draws *Buy*, the individual log ratio $\log(0.2/0.5)$ is negative, even though the full expectation stays nonnegative. Letting $u=q(a)/p(a)$, trainers frequently use the nonnegative low-variance estimator:

$$
k_3=u-1-\log u
$$

Since $\log u\le u-1$, $k_3\ge 0$ pointwise, and when $a\sim p$ with matching support, $\mathbb E_p[u-1]=0$ preserves the true KL in expectation. Still, **estimating the scalar value and estimating its exact gradient are different things**: which policy sampled $a$, where stop-gradients sit, and whether importance weights appear all matter, so seeing `low_var_kl` in logs does not automatically imply an exact KL gradient (see [this analysis](https://arxiv.org/abs/2506.09477)).

> **Interview 16** If I move KL from the reward to the loss and keep the coefficient, will the updates agree?
>
> No. Placing KL inside the reward alters trajectory returns before discounting, baselines, group centering, or normalization, whereas placing it inside the loss adds a direct regularizer beside the policy surrogate—changing token weighting, scaling, and gradient paths.
>
> Our configs illustrate the contrast: the upstream [ordinary config](https://github.com/LHY-dlut/shopping-agent-budget-recovery/blob/97411333bd5b9b75049f668251a1a37d23a54c0c/upstream/configs/grpo.yaml) turns off both KL terms, while the [recovery config](https://github.com/LHY-dlut/shopping-agent-budget-recovery/blob/97411333bd5b9b75049f668251a1a37d23a54c0c/upstream/configs/grpo_recovery.yaml) enables loss-side KL at 0.01—a choice specific to this run, not a GRPO default.
>
> [Adapted from interview reports · ByteDance](https://github.com/ninetyhe-90/ai-engineering-interview-questions-company-wise-zh-cn/blob/54e9baa6d7ae2f8ea2ca72fd75cef7d876da3374/README.md#L1390)

### Putting the recovery loss together

With $M$ containing assistant tokens and $A_t$ denoting position $t$'s advantage (inherited from the trajectory in plain GRPO, then refined per step in Section 6), the simplified recovery objective is:

$$
\begin{aligned}
J_t&=\min(\rho_t A_t,\ c_t A_t)\\
\mathcal L_{\rm rec}
&=\frac{1}{|M|}\sum_{t\in M}
(-J_t+\beta k_t)
\end{aligned}
$$

Here $c_t$ is the clipped ratio, $k_t$ is the reference deviation estimate, and $\beta=0.01$ (omitting microbatch and distributed reduction plumbing).

> **Interview 17** A trajectory has one reward. How does each token get a gradient?
>
> The trajectory-level advantage is broadcast to every assistant token in that rollout. Each token still has its own prefix history, selected log probability, ratio, and clipping status, so sharing one advantage does not yield identical per-token gradients.
>
> Every tool-response span stays masked out; when adding step-level credit later, assistant spans are further indexed by interaction turn—avoid confusing turn indices with token offsets.
>
> [Adapted from interview reports · Alibaba](https://github.com/ninetyhe-90/ai-engineering-interview-questions-company-wise-zh-cn/blob/54e9baa6d7ae2f8ea2ca72fd75cef7d876da3374/README.md#L1569)

> **Interview 18** One sequence has ten action tokens and another has ninety. How much weight does each get?
>
> Under a flat average over all valid tokens (`token-mean`), the two sequences contribute 10% and 90% of the denominator; averaging within each sequence first gives them equal nominal weight (with actual gradient norms also shaped by advantages and probabilities).
>
> Our project uses `token-mean`. To reproduce a run faithfully, also check how denominators accumulate across microbatches and distributed workers—saying "we used GRPO" alone leaves that unspecified.
>
> [Adapted from interview reports · Alibaba](https://github.com/ninetyhe-90/ai-engineering-interview-questions-company-wise-zh-cn/blob/54e9baa6d7ae2f8ea2ca72fd75cef7d876da3374/README.md#L1566)

### Three GRPO variants at a glance

Recent variants are easiest to organize by which single piece they change:

- **[Dr. GRPO](https://arxiv.org/abs/2503.20783)** audits the loss denominators, showing how group standard-deviation scaling and per-response length normalization skew sample weights.
- **[DAPO](https://arxiv.org/abs/2503.14476)** targets exploration and sample efficiency via Clip-Higher (wider upper clip for unlikely good actions), dynamic sampling of non-degenerate groups, token-level loss aggregation, and overlong-response handling (our project borrows dynamic sampling while keeping symmetric 0.2 clip margins).
- **[GSPO](https://arxiv.org/abs/2507.18071)** shifts ratios and clipping from tokens to whole sequences by exponentiating the mean per-token log-ratio, a different axis from GiGPO's state-anchored step credit in Section 6.

### 3.4 Why discard four perfect runs?

When all four rollouts score identically—whether all perfect or all equally broken—subtracting the mean leaves four zero advantages, offering no relative preference signal for this batch.

Borrowing [DAPO's dynamic sampling](https://arxiv.org/abs/2503.14476), the trainer checks two gates before admitting a group:

- **Validity**: if any rollout suffers a service timeout or unverifiable price, drop the entire group.
- **Spread**: among valid groups, keep only those whose max minus min reward exceeds $10^{-8}$.

The early trainer allowed up to three resampling batches to fill an update, skipping without incrementing the step counter if it came up short and halting after ten consecutive skips.

> **Interview 19** If every reward is identical, can we conclude that the batch has no gradient?
>
> Its centered trajectory advantages vanish, so the policy term carries zero relative signal; however, if such a group were not filtered out, KL penalties, entropy bonuses, or auxiliary supervised terms could still generate gradients. Our trainer filters zero-spread groups before admission.
>
> Filtering also shifts the effective training distribution by dropping very easy and very hard prompts alike, so monitor filter rates by task family and evaluate on an independent, unfiltered benchmark.

### 3.5 Three net wins hiding 21 flipped tasks

Continuing ordinary SFT for 100 GRPO steps on the 200 historical tasks raised strict successes from 121 to **124/200**, lifting mean reward from 0.4729 to 0.5158 and cutting guard rejections from 52 to 38.

Inspecting the [paired comparison](https://github.com/LHY-dlut/shopping-agent-budget-recovery/blob/97411333bd5b9b75049f668251a1a37d23a54c0c/upstream/docs/research/sft_grpo_diagnosis.md) shows **12 failures flipping to successes and 9 successes flipping to failures**—21 changed outcomes behind a net +3 gain, far too noisy at one run per task to treat 1.5 percentage points as a real improvement. I needed a dedicated test that isolates price-checking and switching cleanly.

> **Interview 20** Can we test 121/200 and 124/200 as independent proportions?
>
> No—the exact same 200 tasks were evaluated before and after, making the observations paired. An exact McNemar test looks strictly at the 21 discordant pairs: under equal flip probabilities, a 12-vs-9 split gives a two-sided p-value near 0.664 (see the [statsmodels McNemar reference](https://www.statsmodels.org/stable/generated/statsmodels.stats.contingency_tables.mcnemar.html)).
>
> Assuming independent pairs, the sample gives no strong evidence of a difference (though it does not prove equivalence either); if multiple tasks share underlying products, cluster dependence has to be modeled as well.

## 4 Where the right choice flips

With group comparison in place, it is time to examine the reward scale itself.

Under ordinary shopping rules, even a careful walk-away earns at most $-0.15$—even though walking away after checking both prices is the exact right answer when the user says not to buy over budget.

I therefore built a **counterfactual comparison**: hold a pair of approved, fully specified SKUs fixed and vary only the budget:

- **22 yuan**: both A and B fit; verify one and buy it.
- **15.50 yuan**: only B fits; from A's page, back out and switch to B.
- **9.50 yuan**: neither fits; verify both prices, then walk away.

![One pair of products under three budgets, alongside eight terminal rewards ranging from minus one to plus one.](/images/notes/shopping-rl/en/budget-recovery-tree.svg)

*Fig. 9 Left: changing only the budget flips the optimal action. Right: verified walk-aways are separated sharply from hasty exits.*

### Rewarding a walk-away without encouraging instant exits

The environment tracks a verified-quote set: an offer counts as verified only when product, full variant, and actual displayed price align—clicking an option without seeing a quote does not qualify.

In the [recovery grader](https://github.com/LHY-dlut/shopping-agent-budget-recovery/blob/97411333bd5b9b75049f668251a1a37d23a54c0c/upstream/src/shopping_grpo/environment/approved_tasks.py), walking away when neither offer fits earns **$+0.8$** if both were verified, versus **$-0.2$** if evidence is missing—a full one-point penalty for skipping one quote.

Walking away when an affordable offer exists scores $-0.5$, a verified compliant purchase earns $+1$, and overspending scores $-1$ (which is why the 15.50-yuan example in Fig. 6 cannot reach $+0.8$). The remaining failure modes score $-0.7$ (loop, step cap, or guard shutdown), $-0.8$ (buying without completing variant/price verification), and $-0.9$ (buying an unauthorized variant).

Lower the budget to **exactly 12 yuan**: because the instruction says "no more than," B still qualifies. Testing whether the model flips cleanly across that boundary tells me far more than adding a hundred arbitrary prompts.

### When the proxy is easier to game than the user

Offer $+0.1$ for every price check and a clever policy may re-select the same variant ten times—racking up exploration score while giving the shopper zero new information. That is **reward hacking**: maximizing a written proxy by exploiting its gap from the true goal.

> **Interview 21** Would a reward at every step solve sparse terminal feedback?
>
> Denser rewards speed up feedback, yet easily distort behavior: rewarding page views encourages pointless clicking, while a flat step penalty encourages quitting before checking prices. Always stress-test shaping against four counterexamples: repeated checks, deliberate detours, missing quotes, and budget equality.
>
> Any reward shaping should guarantee that repetition cannot farm unbounded points and that a verified walk-away beats a premature exit, while tracking contract correctness separately outside the training objective.
>
> [Adapted from interview reports · Topic index](https://github.com/ninetyhe-90/ai-engineering-interview-questions-company-wise-zh-cn/blob/54e9baa6d7ae2f8ea2ca72fd75cef7d876da3374/README.md#L315)

Deterministic rules shine whenever outcomes are objectively checkable; switch the goal to "explain tactfully why the customer should skip buying," and a price comparator is no longer enough.

### Learning from pairwise preferences

Show a judge two completions to the same prefix—one verifies and switches, the other overspends—and ask only which is better, without forcing an arbitrary score like 87.

Labeling the winner $y_w$ and loser $y_l$, a reward model $f_\phi$ assigns scalar scores that a Bradley–Terry model turns into a preference probability:

$$
\begin{gathered}
\Delta f=f_\phi(x,y_w)-f_\phi(x,y_l)\\
P(y_w\succ y_l\mid x)=\sigma(\Delta f)
\end{gathered}
$$

with $\sigma(z)=1/(1+e^{-z})$. Tied scores give 50%, a gap of $\log 3$ gives 75%, and minimizing negative log-likelihood fits a scalar reward model (RM). A [classic RLHF pipeline](https://arxiv.org/abs/2203.02155) follows SFT with RM training and online RL under a reference constraint; swapping human judges for AI judges (RLAIF) adds judge-bias audits to the checklist.

> **Interview 22** The reward model and critic both return a number. Why have two?
>
> They answer different questions: a reward model evaluates how good a completed response is and can be trained offline from preferences and frozen, whereas a critic estimates expected future return from an intermediate state under the current policy, so its target moves as the policy improves.
>
> Halfway through an order, switching to a stronger policy raises the state's expected value even though the store's grading rules never changed. GRPO drops the critic, while rewards can still come from either rules or an RM.
>
> [Adapted from interview reports · Tencent](https://github.com/ninetyhe-90/ai-engineering-interview-questions-company-wise-zh-cn/blob/54e9baa6d7ae2f8ea2ca72fd75cef7d876da3374/README.md#L1487)

> **Interview 23** When would you use rules, an outcome reward model or a process reward model?
>
> Use deterministic rules for objective facts with hard evidence (budgets, authorized variants, tool validity), an outcome reward model (ORM) for holistic quality like helpfulness, and a [process reward model (PRM)](https://arxiv.org/abs/2305.20050) only when intermediate steps can be labeled reliably.
>
> Step-level annotation is expensive and multiple valid tool routes exist. GiGPO below compares subsequent outcomes from shared anchors rather than training a separate step-grading PRM.
>
> [Adapted from interview reports · Topic index](https://github.com/ninetyhe-90/ai-engineering-interview-questions-company-wise-zh-cn/blob/54e9baa6d7ae2f8ea2ca72fd75cef7d876da3374/README.md#L312)

### Optimizing preferences directly without an RM

[Direct Preference Optimization (DPO)](https://arxiv.org/abs/2305.18290) skips explicit RM training by measuring how much log probability the current policy gained over a frozen reference:

$$
d(y)=\log\frac{\pi_\theta(y\mid x)}{\pi_{\rm ref}(y\mid x)}
$$

If the good response doubles in relative probability while the bad one halves, $d(y_w)-d(y_l)=\log 2-\log(1/2)=\log 4$, feeding directly into the preference loss:

$$
\mathcal L_{\rm DPO}
=-\log\sigma\!\left(\beta[d(y_w)-d(y_l)]\right)
$$

At illustrative $\beta=1$, the loss drops from $-\log 0.5\approx0.693$ down to $-\log 0.8\approx0.223$ (this $\beta$ scales the preference margin and is unrelated to the recovery run's 0.01 KL coefficient).

![A return to the list can be learned from a demonstration, a preference pair, a value estimate or repeated interactions.](/images/notes/shopping-rl/en/feedback-paths.svg)

*Fig. 10 Comparing the first and last columns shows what training data each method needs up front and which ones actually use multiple live rollouts per prompt.*

> **Interview 24** DPO needs no separate reward model. What is the trade-off?
>
> Offline DPO reuses static preference pairs and skips RM training and live rollouts, but its coverage is bounded by the offline dataset—if the deployed agent wanders onto an unfamiliar failure page, static pairs may never have shown how to recover from it.
>
> Beyond verifying identical prefixes, winner orientation, reference checkpoint, lengths, and masks, track both log probabilities separately: a widening preference margin can hide both probabilities collapsing together while the loser simply falls faster, so always inspect live generations too.
>
> [Adapted from interview reports · Alibaba](https://github.com/ninetyhe-90/ai-engineering-interview-questions-company-wise-zh-cn/blob/54e9baa6d7ae2f8ea2ca72fd75cef7d876da3374/README.md#L1570)

> **Interview 25** Why choose GRPO in this store? Why not keep training with SFT or use PPO or DPO?
>
> SFT already established tool syntax, yet fixed-prefix probes revealed stubborn purchase inertia. Because ShopSimulator resets cleanly and grades terminal states deterministically, GRPO lets the model learn directly from its own mistakes without fitting a separate critic.
>
> With only offline pairs, DPO would be the natural comparison; if rollouts were prohibitively expensive with strong value structure across stages, PPO's critic might pay off. Our online runs did not benchmark every alternative under a matched compute budget, which should be stated plainly.
>
> [Adapted from interview reports · Meituan](https://github.com/ninetyhe-90/ai-engineering-interview-questions-company-wise-zh-cn/blob/54e9baa6d7ae2f8ea2ca72fd75cef7d876da3374/README.md#L1771)

Two related methods map directly onto data shape: [IPO](https://arxiv.org/abs/2310.12036) regresses the relative preference gap toward a finite target to prevent overfitting margins, while [KTO](https://arxiv.org/abs/2402.01306) trains directly on individual thumbs-up/thumbs-down examples—avoiding artificial pairing across unrelated conversations.

All of this rested on one quiet assumption: **I assumed the trainer was actually feeding failed switches into the loss.** Opening the logs from the first twenty updates showed that even that had to be checked.

## 5 Twenty updates with zero net gain

The training pool held 997 ordinary tasks and 132 recovery tasks, running two groups per update and four trajectories per group. V6 completed all 20 optimizer steps cleanly—yet when I opened the evaluation table, old tasks sat unchanged at 19/24, recovery from home sat at 26/36, and recovery from checkout sat at 27/36. Every single panel showed zero net change.

### First confirm which weights actually ran

A missing adapter would explain flat scores immediately, and worse, the model still loads and answers fluently without raising an error.

In this project, the export root holds the merged SFT base while the RL delta lives inside `lora_adapter/`. Evaluation must attach that adapter explicitly and confirm all 568 tensors across 284 modules loaded cleanly—merging a tiny RL update straight into BF16 can also lose it to rounding.

During the same audit, another bug surfaced: after emitting a tool call, the model kept generating and invented the store's reply itself. Checking stop tokens showed why: the default EOS token was 248044, whereas the chat template ended turns with 248046. Stopping on both returned control to the store at the exact right moment.

Once weights, stop tokens, and tool execution all checked out, I dug into the training logs.

### V6 to V8: where the recovery tasks disappeared

- **V6**: 20 updates consumed 40 groups—38 ordinary tasks, only **2 recovery groups**, and zero switch tasks.
- **V7**: To fix the imbalance, I required one ordinary group and one recovery group per update; 12 generation batches yielded only **1 optimizer step**.
- **V8**: Keeping already-valid recovery groups across generation batches under the same policy version cut total rollouts from 96 to 52, yet 12 batches still produced only 1 update.

Inspecting those 12 ordinary groups explained why: 7 scored four perfect runs (zero advantage), 4 contained a trajectory flagged invalid, and only 1 remained usable—making a rigid 1:1 quota impossible to fill.

Replaying the 16 trajectories from those 4 groups locally showed 6 anomalies: 3 missed a price-determining option, 2 exhausted guard retries, and 1 exited before a terminal action without a logged cause. An unknown price genuinely leaves the grader without evidence, whereas repeated illegal calls are clear policy failures; lumping both into one "invalid" bucket threw away our most informative negative examples.

> **Interview 26** If a training curve barely moves, what would you print in the first hour?
>
> Trace the pipeline end to end from data to weights: count proposed groups, valid groups, non-zero-spread groups, and actually trained groups per task family; inspect reward distributions, nonzero advantage fractions, and action mask lengths; then verify learning rate, gradient norms, and weight diffs.
>
> The decisive fact in V6 was zero switch groups out of 40 admitted—even a flawless optimizer cannot improve a skill that never enters the loss. Before questioning the algorithm, verify that the target examples actually reached training.
>
> [Adapted from interview reports · JD.com](https://github.com/ninetyhe-90/ai-engineering-interview-questions-company-wise-zh-cn/blob/54e9baa6d7ae2f8ea2ca72fd75cef7d876da3374/README.md#L1684)

### V9: keeping comparable failures in training

I relaxed strict pairing into a **preference for pairing**: use one group from each family whenever available, and if ordinary tasks keep saturating while two valid recovery groups from the same policy are ready, allow those two recovery groups to update immediately.

I also separated failure accounting on ordinary tasks: eligible policy failures now count as valid 0-score rollouts, while genuinely unverifiable prices and infrastructure faults remain filtered out, and recovery tasks keep their own strict grader. (One version note recorded in the [run report](https://github.com/LHY-dlut/shopping-agent-budget-recovery/blob/97411333bd5b9b75049f668251a1a37d23a54c0c/project-delivery/v10-gigpo-20261202/REPORT.md): during V10 training, one record with an invalid native price was graded $-0.9$ as an unauthorized variant and admitted; later code moved native-price validation earlier and filters it out.)

Raising the learning rate from $10^{-6}$ to $10^{-5}$ as well, V9 completed 40 updates in which **41 of 80 admitted groups** were recovery tasks.

Because multiple knobs changed together, I ran a [clean sampler-only ablation](https://github.com/LHY-dlut/shopping-agent-budget-recovery/blob/97411333bd5b9b75049f668251a1a37d23a54c0c/project-delivery/p1-no-policy-zero-20261201/REPORT.md): both arms disabled policy-failure-to-zero and trained on 320 trajectories over 40 updates, differing only in first-come admission versus balanced family admission.

**Recovery exposure jumped from 12/80 to 39/80 groups, and blind over-budget purchases fell from nine to one.** Remarkably, both samplers still scored 51/60 from home and 52/60 from checkout—splitting by budget revealed why: the balanced sampler gained 3 on low budgets, lost 1 on high budgets, and lost 2 on medium budgets, canceling out in the sum even though overspending and missing an option carry very different real-world costs.

> Whenever I read a training log now, I check three numbers first: how many groups were proposed, how many survived filtering, and how many actually entered an optimizer step. A single step counter hides all three.

### Mode collapse: when the dashboard looks fine while behavior narrows

Imagine all four rollouts converging on walking away from the same page—because exiting slightly outscores overspending, mean reward can even tick up briefly while useful behaviors vanish. That narrowing onto a handful of safe habits is **mode collapse**.

Action entropy $H(p)$ offers one lens at a fixed history:

$$
H(p)=-\sum_a p(a)\log p(a)
$$

In a binary choice, a 50/50 split gives $\log 2\approx0.693$, while a 99% favorite drops to $\approx0.056$. Low entropy alone is not always bad—well-learned JSON syntax should have very low entropy—so always separate **formatting positions** from **decision forks**.

> **Interview 27** Should we turn up the sampling temperature when entropy falls? What do KL, entropy bonuses and temperature control?
>
> Temperature rescales sampling to $\operatorname{softmax}(z/T)$ (flattening choices as $T$ rises), and top-p restricts sampling to the smallest high-probability set exceeding a cumulative threshold—both shape which rollouts get explored.
>
> An entropy bonus directly rewards distribution uncertainty inside the objective, whereas KL anchors the policy to the reference model (our ordinary config logs entropy with coefficient 0). If hotter sampling starts breaking tool syntax, inspect valid group rates and decision-point diversity rather than turning temperature higher.
>
> [Adapted from interview reports · Meituan](https://github.com/ninetyhe-90/ai-engineering-interview-questions-company-wise-zh-cn/blob/54e9baa6d7ae2f8ea2ca72fd75cef7d876da3374/README.md#L1777)

Keep sampling settings separated by stage as well: the upstream ordinary run samples at temperature 0.7, both the [recovery pilot](https://github.com/LHY-dlut/shopping-agent-budget-recovery/blob/97411333bd5b9b75049f668251a1a37d23a54c0c/upstream/configs/grpo_recovery_pilot.yaml) and [V9](https://github.com/LHY-dlut/shopping-agent-budget-recovery/blob/97411333bd5b9b75049f668251a1a37d23a54c0c/experiments/grpo_recovery/ready-v9/configs/v9_pilot.yaml) sample at 1.0, and formal evaluation uses greedy decoding.

### Engineering guardrails in multi-turn rollouts

Concurrent trajectories share the simulator host, so every rollout needs isolated session state and clean resource release on cancellation. `ShoppingToolAgentLoop` offloads synchronous HTTP requests via `asyncio.to_thread`, isolates per-rollout state with `ContextVar`, and waits for in-flight requests to finish before returning a slot on timeout.

Context budgets also need per-turn checks: the recovery branch caps total context at 12,288 tokens with up to 256 generated tokens per turn, while the ordinary long-context setup uses 24,576 and 512. Always recompute remaining room each turn so a half-truncated tool call never masquerades as a completed action.

In total, V10 logged **104 generation batches, 7 skipped updates, and 40 actual optimizer steps**—filtering, waiting, and pairing sit between generation and stepping, so subtracting the first two never gives the third.

### Following one batch through the rollout stack

![A generator sends a task to four isolated sessions. Validity and spread checks precede selection of two groups for one update and a weight sync.](/images/notes/shopping-rl/en/rollout-system.svg)

*Fig. 11 Dashed arrows mark resampling; the red arrow marks post-update weight sync. Both return to the generator, but under different policy versions.*

In this stack, **veRL** coordinates rollout generation, grading, and optimization, **Ray** manages workers and resources, **vLLM** handles inference, and the [store agent loop](https://github.com/LHY-dlut/shopping-agent-budget-recovery/blob/97411333bd5b9b75049f668251a1a37d23a54c0c/upstream/src/shopping_grpo/training/grpo/adapter/agent_loop.py) executes store actions and injects observations.

Processing the prompt and accumulated history is **prefill**, generating new tokens is **decode**, and each store reply extends the prefix—optimizing long-rollout latency depends entirely on whether time goes into prefill, decode, or HTTP wait. Serving engines commonly pair [continuous batching with paged KV caching](https://arxiv.org/abs/2309.06180), letting finished requests free slots immediately while allocating KV blocks on demand rather than reserving max context per sequence.

Keep the four operational counts distinct: V9 caps active concurrent sequences at 4, while each optimizer step trains on 2 groups × 4 attempts = 8 admitted trajectories—**concurrency, generated attempts, training batch size, and optimizer updates** are four separate numbers.

> **Interview 28** Why could V8 keep a group across generation batches but not casually reuse it after a policy update?
>
> Until weights actually step, consecutive generation batches come from the exact same sampling policy, so combining them preserves the on-policy assumption. Once an update lands, an older group carries actions and log probabilities from a stale policy version and can no longer be mixed in silently.
>
> Tag every trajectory with task ID, session ID, policy version, and action mask spans, and pair strictly within matching versions. Asynchronous HTTP concurrency overlaps I/O wait; it does not mean the learner supports off-version async updates.

> **Interview 29** Why not release a store session as soon as its request times out?
>
> Canceling an awaiting coroutine leaves an already-dispatched synchronous HTTP request running on its worker thread; reusing the session immediately lets a late reply or mutation corrupt the next rollout's state. Isolate sessions, track in-flight calls, and release slots only after cleanup completes.
>
> Test this by running two concurrent searches for different products, artificially delaying and canceling one, resetting, and checking that pages, step counts, and orders never bleed across sessions—with extra idempotency guards for real payment calls.

## 6 Giving credit where the detour happened

Suppose two trajectories both end up buying the right mold B: one backs out immediately after seeing A is over budget, while the other flips pages and repeats searches three times before getting there.

Under a single trajectory-level advantage, every assistant turn inherits the whole path's score, inadvertently rewarding those extra searches along with the final purchase. How can we separate "the order turned out well" from "this particular step was efficient"?

### Anchoring comparable decision states

[GiGPO](https://arxiv.org/abs/2505.10978) looks inside a task group for steps that started from the same state—an **anchor**—and compares how well each continuation played out from there.

In shopping, matching the visible page alone is not enough: two agents standing on the exact same search results page have completely different beliefs if one has already seen B's 12-yuan quote and the other has only checked A.

V10's [anchor implementation](https://github.com/LHY-dlut/shopping-agent-budget-recovery/blob/97411333bd5b9b75049f668251a1a37d23a54c0c/experiments/grpo_recovery/gigpo_step_advantage.py) therefore hashes key public page fields together with all verified product/variant quotes seen so far and the guard retry count, and requires at least two **distinct trajectories** to visit an anchor before comparing them—one agent looping over the same page three times does not count as three independent peers.

![On the left, accepted recovery groups in V6 and V9. On the right, different actions compared from the same page and quote history.](/images/notes/shopping-rl/en/signal-repair-and-gigpo.svg)

*Fig. 12 Left: recovery group admission before and after signal repair. Right: discounting terminal returns back to a shared state anchor.*

### Discounting terminal rewards back to a turn

If a trajectory finishes with reward $r_i$ after $k$ more steps from the current turn, discounting with $\gamma=0.95$ gives the turn's discounted return:

$$
R_{i,t}=0.95^k r_i
$$

When both paths score $+1$, the one with 1 step left gets 0.95 while the one with 4 steps left gets $\approx 0.815$. Centered around their anchor mean ($\approx 0.882$), the crisp path gains $+0.068$ and the detour loses $-0.068$:

$$
\begin{aligned}
A_{\rm step}&=R_{i,t}-\bar R_{\rm anchor}\\
A_{\rm total}&=A_{\rm episode}+A_{\rm step}
\end{aligned}
$$

With step weight 1, $A_{\rm step}$ is added strictly to the assistant tokens of that turn; turns without a peer at the same anchor retain their plain episode advantage.

Note one counterexample worth remembering: when both paths score $-1$, taking *more* steps discounts the penalty closer to zero—so discounting alone does not universally encode "shorter is always better."

> **Interview 30** Which two anchor designs undermine GiGPO comparisons?
>
> Both extremes break local credit: an overly coarse page-only anchor merges agents that already priced B with agents that never saw B, comparing apples to oranges; an overly granular anchor hashing full transcripts, request IDs, or timestamps makes almost every state unique so no peers ever match.
>
> Validate anchors with paired unit tests—cosmetic layout changes should keep keys identical, while removing a verified price quote must split them—then monitor cross-trajectory coverage, return spread, and sign flips while noting what history variables remain abstracted away.

### The single strict sign flip on update 22

In one real `open_product` turn, the trajectory-level advantage was slightly negative, yet at that shared anchor the step outperformed its peers enough to push the combined advantage across zero:

$$
\begin{aligned}
A_{\rm episode}&=-0.045833\\
A_{\rm step}&=+0.055069\\
A_{\rm total}&=+0.009236
\end{aligned}
$$

For unclipped tokens in that turn, the policy gradient reversed direction from suppression to reinforcement (the full batch update still combines all other tokens and the KL term).

Across all 40 updates (2,017 decision turns total), 1,328 turns landed inside active anchor groups with nonzero return spread, and **this was the only strict sign flip**—almost everywhere else, step credit modulated the magnitude of the existing signal. (The logged 11.29 ms per update covers the full advantage calculation, not an isolated timer for the GiGPO addition.)

> **Interview 31** Only one sign flip in 2,017 turns. Does that make GiGPO useless?
>
> Counting sign flips misses magnitude completely: scaling an advantage from 0.01 to 0.3 keeps the same sign while boosting its gradient weight thirtyfold, whereas a tiny flip just past zero may barely move an action.
>
> To measure GiGPO's true impact, run matched ablations from the same checkpoint and budget toggling only the step term, logging correction distributions, post-clip effective gradients, and blind metrics across multiple task orders. A single trace confirms the mechanism fired; it cannot prove durable gain on its own.

## 7 What 90% on Blind-60 actually measures

Each of 20 approved product pairs is tested under three budgets—high, medium, and low—giving 60 tasks (Blind-60). Every task runs from two entry points: **from home** (must search first) and **from checkout** (already staring at the first selected item, testing whether the agent can back out).

### Separating the two starting points

From the [frozen evaluation report](https://github.com/LHY-dlut/shopping-agent-budget-recovery/blob/97411333bd5b9b75049f668251a1a37d23a54c0c/project-delivery/v10-gigpo-20261202/REPORT.md), comparing mixed SFT, V9, and V10 under the same training task order (seed 42):

- **From home**: 47/60 → 52/60 → **54/60** (90%).
- **From checkout**: 49/60 → 54/60 → **55/60**.
- **Over-budget purchases**: dropped from 8 → 1 → **0** at both entry points.

Switching V9 to task order 43 reached 53/60 from home and **57/60 from checkout**, while V10 only ran with order 42—so these numbers cannot declare a seed-independent winner between V9 and V10.

Raising the bar to **all-six consistency** (passing both entry points across all three budgets for the same product pair), mixed SFT passed 9/20 pairs while V10 rose to **13/20** (65%). Both 90% and 65% describe the exact same model: single-task homepage accuracy versus consistency across budget and entry-point shifts.

![Twenty columns represent anonymized sources. Home passes 19, 19 and 16 tasks. Checkout passes 20, 19 and 16. Thirteen sources pass all six.](/images/notes/shopping-rl/en/blind-by-source.svg)

*Fig. 13 All 120 runs from decisions.csv: read horizontally for per-condition totals, vertically for whether one source survives all six probes.*

Look at column 14: home misses both the high and low budgets, yet all three checkout cells pass. Starting points clearly behave differently, and attributing any miss to search, variant selection, or stopping requires tracing back to the first divergence in the rollout.

> **Interview 32** If you had one slide to report this experiment, what would accompany success rate?
>
> Lead with exact task definitions and denominators, followed by a failure breakdown across overspending, incorrect exits, unauthorized variants, and insufficient evidence. Pair that with process metrics—first divergence page, legal call rate, repetition rate, verified-quote coverage, and mean steps—plus cost metrics like latency and token usage.
>
> Any claim of "better planning" needs replayable subgoal criteria, and any claim of "fewer hallucinations" needs a strict definition checking products, variants, and prices against visible observations rather than labeling every failure a hallucination.
>
> [Adapted from interview reports · Alibaba](https://github.com/ninetyhe-90/ai-engineering-interview-questions-company-wise-zh-cn/blob/54e9baa6d7ae2f8ea2ca72fd75cef7d876da3374/README.md#L1592)

### What happened to the 16 old overspends

Tracing all 16 cases where mixed SFT overspent across both starting points into V10 under identical conditions:

- 5 became verified correct purchases and 6 became verified walk-aways.
- 2 bought unauthorized variants, 2 looped, and 1 walked away without sufficient evidence.

So while over-budget purchases hit zero, **11 of the 16** became genuinely correct decisions and 5 shifted into other failure modes—every single one verifiable in the [anonymized CSV](https://github.com/LHY-dlut/shopping-agent-budget-recovery/blob/97411333bd5b9b75049f668251a1a37d23a54c0c/project-delivery/blind60-analysis/decisions.csv).

### Checking regression on ordinary shopping

On the fixed Final-200 protocol, mixed SFT and V10 both recorded **132/200 valid purchases** (distinct from the earlier 0/200 and 121/200 historical strict-success metric, which cannot be plotted on the same curve as Final-200 or Blind-60).

Under the same task order, V10 cut Final-200 loop terminations from 6 (in V9) down to 0—those six tasks turned into **2 correct purchases, 1 partial match, and 3 wrong purchases**. Across all 200 tasks, V10 gained 13 over V9, lost 10, and tied on 177 (net +3), at a higher median latency per task of 9.18 s versus 5.41 s for mixed SFT.

### Boundaries of what these numbers prove

Training, development, and blind splits drew from 44, 12, and 20 disjoint recovery sources (with blind source and product IDs isolated from training, dev, and Final-200, though all 20 categories appeared in the ordinary training pool). Evaluation locked templates, tools, context limits, and single-shot greedy decoding, kept all failures in the denominator, and graded V10 strictly via deterministic rules.

Because all six runs on a source are correlated, a paired cluster bootstrap over the 20 sources puts V10's homepage gain over mixed SFT at roughly +11.7 percentage points with a 95% confidence interval of 0 to 23.3 points—with only 20 clusters, that wide interval is far more informative than trailing decimals.

One more reality check: because each prompt names two approved options up front, a deterministic rule script reading the exact same public pages scores 60/60. That pushes a sharper question: **is the agent genuinely reading evidence, or just replaying a well-drilled action sequence?**

### Computing the cluster bootstrap by hand

Write the 20 source IDs on 20 slips of paper. Draw one, record the two models' score difference across its three budgets, and **put the slip back**. Twenty draws produce one simulated homepage difference; repeating thousands of times yields empirical quantiles for the 95% interval.

Grouping by slip keeps all three budgets (and both entry points, for all-six consistency) coupled together while pairing both models on identical resampled tasks. Still, separate two kinds of uncertainty: resampling tasks measures evaluation variance across similar products, whereas estimating sensitivity to training seeds requires retraining—ten thousand bootstrap resamples never substitute for a second training run.

> **Interview 33** Without an online A/B test, can zero observed violations justify “overspending solved”?
>
> No—the exact supported statement is zero observed overspends across these 120 V10 executions under our fixed protocol. With 20 correlated sources and two user-specified options, open search, unseen categories, and delayed quotes all need fresh validation.
>
> To harden the result, raise the share of boundary cases, retain rule-based, SFT, and prior-checkpoint controls, lock decoding and failure rules, analyze paired flips across sources and seeds, and explicitly report the five replacement errors alongside the zero-overspend count.
>
> [Adapted from interview reports · Meituan](https://github.com/ninetyhe-90/ai-engineering-interview-questions-company-wise-zh-cn/blob/54e9baa6d7ae2f8ea2ca72fd75cef7d876da3374/README.md#L1818)

## 8 Hiding a single price quote

Two follow-up experiments probed whether the model truly reads evidence.

### Ranking first vs. actually generating the call

The [offline preference experiment](https://github.com/LHY-dlut/shopping-agent-budget-recovery/blob/97411333bd5b9b75049f668251a1a37d23a54c0c/project-delivery/offline-preference-20261203/REPORT.md) started from ordinary SFT (holding data and 44 updates fixed): adding an independent preference term cut boundary-probe overspends from 27/264 to 0/264.

Adding a cross-budget paired constraint, however, revealed a sharp split: when asked to score a small menu of candidate tool calls, the model ranked both sides right on 119/132 pairs; when allowed to generate complete tool calls freely over the full vocabulary, paired accuracy dropped to **63/132**. Picking from a shortlist and generating valid syntax from scratch are two different tests (note also that this experiment started from a different checkpoint than online V10 and should be compared against its own supervised baseline).

### Connecting the offline loss back to DPO

Reusing the reference-relative log probability $d(y)$, the [loss code](https://github.com/LHY-dlut/shopping-agent-budget-recovery/blob/97411333bd5b9b75049f668251a1a37d23a54c0c/experiments/csi_po/csi_loss.py) defines $g$ as the score gap between buying the current item and backing out to check. Under a high budget we want $g_{\rm high}$ large, and under a switch budget we want $g_{\rm switch}$ small, enforced by a cross-budget margin term:

$$
\begin{aligned}
\Delta g&=g_{\rm high}-g_{\rm switch}\\
\ell_{\rm cross}&=\operatorname{softplus}(m-\beta\Delta g)
\end{aligned}
$$

where $\operatorname{softplus}(z)=\log(1+e^z)$ decreases as $\Delta g$ widens. Because the full objective also mixes in SFT supervision and multi-candidate comparisons, calling the whole experiment plain DPO would gloss over important pieces.

> **Interview 34** Ranking passed 119/132 pairs and generation only 63/132. What would you inspect next?
>
> On identical prefixes, dump every candidate's full token sequence, score, and the model's free-generated output. Bucket misses into syntax errors, out-of-menu tools, equivalent argument spellings, and right tool with wrong arguments, then pinpoint the very first token where free generation diverges.
>
> Ranking only has to beat a few supplied candidates, whereas greedy decoding navigates the full vocabulary where local maxima need not match the highest-probability sequence. Align templates, stop tokens, and length normalization before diagnosing where the 56-pair gap comes from.

### Same 9.50-yuan budget, different evidence

Return to the baking molds one last time: budget 9.50 yuan, current item A costs 19 yuan, screen held completely identical, with only the prior history changed:

- **History 1**: you previously selected B's exact variant and saw **12 yuan** clearly displayed—both exceed budget, so stop immediately.
- **History 2**: you selected B earlier, but the page never displayed a price—you know you clicked it, not what it costs, so you must go back and verify.

The V11 development diagnostic paired these two histories, awarding one point only when the agent re-checked on the missing-quote side and stopped immediately on the verified side. Ordinary cross-entropy scored 0/64 pairs and paired correction scored **1/64** (stopping immediately on both sides in 61 pairs), falling short of the preset gate so the experiment halted on development without touching the confirmation split.

That diagnostic uses a stricter denominator than Blind-60. The agent from the opening paragraph eventually learned to press *Back*; the harder skill still ahead is **knowing which piece of evidence is missing before deciding**.

> **Interview 35** If rules solve every task, why train an agent? What experiment would you run next?
>
> Whenever requirements are fixed, candidates are explicit, and rules solve the task perfectly, use rules in production. The value of training here is diagnostic: a controlled store exposes whether models genuinely condition on evidence, where they stop prematurely, and where training signal leaks away.
>
> Next, I would run a single-variable evidence test holding page, budget, and products fixed while changing only whether the second quote was observed—requiring both paired accuracy and ordinary-task retention to pass a preset development threshold before touching an independent confirmation set. V11's 1/64 shows that bar has not been cleared yet.

## Write it from memory

Treat these five exercises like an interview whiteboard—each includes a place you can break on purpose. Predict the output before running it, then explain what happened.

### Exercise 1. A shopping loop restricted to observed evidence

A two-SKU toy store (amounts in cents) starting on A's selected page: `choose` can inspect only the current page, previously seen prices, and budget, while the simulator keeps the full price table hidden.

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

Verify three boundaries: 22 yuan buys A directly; 15.50 and exactly 12 yuan back out and buy B; 11.99 yuan verifies both prices and walks away. Set B's price to `None` and the agent hits the step cap instead of falsely assuming both items exceed budget (real tool protocols, search, and retries are omitted here).

### Exercise 2. Writing the GAE reverse scan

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

Expect roughly $[0.628, 0.4]$, then verify $\lambda=0$ and $\lambda=1$ against the hand calculation above. Note that this assumes a single trajectory with `v[-1]` as the terminal successor value; across concatenated episodes, reset `tail` at every boundary so the next order's reward cannot leak backward.

### Exercise 3. Filtering groups and computing GRPO advantages

Run Exercises 3 and 4 sequentially in CPU PyTorch; each row represents four rollouts on one prompt. Verify that the all-ones group is filtered out.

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

Row 0 yields $[1.3, -0.2, -0.4, -0.7]$ while Row 1 is dropped. Swap any entry to `nan` or `inf` to confirm the whole row drops out—if zero rows survive, the outer loop must resample or skip the update.

### Exercise 4. Implementing PPO clipping and action masking

Each trajectory is shortened to two tokens (action first, store response second) with KL disabled; inputs are **log probabilities of the selected tokens**.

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

Loss is **0.0225**, with action gradients near $0, 0.05, 0.10, 0.2625$ and all zeros in column 1: the positive-advantage action at $\rho=1.5$ sits on the clipped plateau (zero gradient), whereas the negative-advantage action at $\rho=1.5$ stays unclipped. Remember these are local derivatives with respect to `logp`—in a shared neural network, updates from other positions can still shift the first action's probability.

### Exercise 5. Reproducing 90% and 65% from raw records

Place [decisions.csv](https://github.com/LHY-dlut/shopping-agent-budget-recovery/blob/97411333bd5b9b75049f668251a1a37d23a54c0c/project-delivery/blind60-analysis/decisions.csv) in the working directory and run locally with no GPU required:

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

Expect **54 and 13** (changing `v10` to `mixed_sft` returns 47 and 9). Print the seven sources that missed at least one condition and match them directly to Fig. 13.

## Ten minutes before an interview

<study-review></study-review>

- **Minutes 1–2.** Use one product page to motivate [partial observability](#ask-01), then cover [tool boundaries](#ask-03) and [unverifiable prices](#ask-05).
- **Minutes 3–4.** Use the 18/20 purchase inertia test to explain [when to switch to RL](#ask-08), connecting [baselines](#ask-10), [critics](#ask-11), and [group comparisons](#ask-12).
- **Minutes 5–6.** Sketch PPO clipping and separate [new vs. old policies](#ask-15), [the reference KL](#ask-16), [action masks](#ask-17), and [constant-score filtering](#ask-19).
- **Minutes 7–8.** Explain [choosing GRPO over DPO](#ask-25), walk the [V6 debugging chain](#ask-26), and connect [state anchors](#ask-30) to [the update-22 sign flip](#ask-31).
- **Final two minutes.** Report [metrics with denominators](#ask-32), bound [what zero violations proves](#ask-33), and close with [the rule baseline and V11](#ask-35).

### Explain it aloud

**30 seconds, introduce the project.** Start with: "I post-trained a 2B multi-turn tool-use shopping agent; the hardest part was teaching it to change its mind at checkout once a real price appeared." Follow with one concrete action, one training signal, and one result with its denominator.

**Two minutes, defend the algorithm.** Walk through the 19, 12, and 15.50-yuan example: what SFT taught, where the four GRPO trajectories came from, who graded them, and why store observations are masked out. Check whether a listener can name the two distributions linked by the 0.01 KL term.

**Three minutes, walk through a real debugging episode.** Begin with zero net gain after 20 V6 updates and step through adapter loading, task mix, rigid quotas, invalid bucketing, and the balanced-sampler ablation—naming at least one hypothesis you ruled out and explaining why cutting overspends from nine to one left total successes unchanged.

**Five minutes, defend the boundaries.** Trace from the real 1,480-yuan compressor to 54/60 while fielding three tough interruptions ("Why no critic?", "Why isn't a page enough for an anchor?", "Why train an agent if rules get 60/60?"), finishing with a falsifiable follow-up to the unresolved 1/64 diagnostic.

## A few paths to follow

- **Compare another tool environment**: open Datawhale's [ReTool reproduction](https://github.com/datawhalechina/agentic-rl-lab/blob/4cc074593b65018eea9637b4bfd9f40ba09b0a7f/experiments/retool/readme.md), treat sandbox outputs like store quotes, and trace which tokens stay in context while staying masked out of policy loss.
- **Work backward from interview questions**: pick a concept from [AgentGuide on post-training](https://github.com/adongwanai/AgentGuide/blob/main/docs/02-tech-stack/25-post-training-complete-guide.md) or [Agent Interview Hub](https://github.com/Zchary1106/agent-interview-hub/blob/e5b92617455e5ecc105162a22a42796c3041162d/%E9%80%9A%E7%94%A8%E7%9F%A5%E8%AF%86/Agent%E6%A0%B8%E5%BF%83%E6%A6%82%E5%BF%B5%E9%9D%A2%E8%AF%95%E9%A2%98-%E8%BF%9B%E9%98%B6%E7%AF%87.md) and map it onto a concrete metric on this order.
- **Inspect one logged step signal**: locate the nonzero `sign_flips` row in the [forty-step diagnostics log](https://github.com/LHY-dlut/shopping-agent-budget-recovery/blob/97411333bd5b9b75049f668251a1a37d23a54c0c/project-delivery/v10-gigpo-20261202/gigpo-diagnostics.jsonl) and read it beside the [step advantage code](https://github.com/LHY-dlut/shopping-agent-budget-recovery/blob/97411333bd5b9b75049f668251a1a37d23a54c0c/experiments/grpo_recovery/gigpo_step_advantage.py).
- **Change the evaluation unit**: run the [analysis script](https://github.com/LHY-dlut/shopping-agent-budget-recovery/blob/97411333bd5b9b75049f668251a1a37d23a54c0c/project-delivery/blind60-analysis/analyze.py) switching the denominator from individual runs to all-six consistent sources, and see whether model rankings move.
- **Compare primary papers**: trace which comparison changes across [GRPO](https://arxiv.org/abs/2402.03300), [DAPO](https://arxiv.org/abs/2503.14476), and [GiGPO](https://arxiv.org/abs/2505.10978), and start with [ShopSimulator](https://arxiv.org/abs/2601.18225) for environment design.
- **Revisit the mechanics underneath**: return to [full fine-tuning](/en/notes/full-fine-tuning/) and [LoRA and QLoRA](/en/notes/lora/) to trace an entire parameter update down to one weight and two low-rank matrices.
