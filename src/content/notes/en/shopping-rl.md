---
title: "From 0% to 90% blind accuracy: an end-to-end study note on shopping-agent RL (SFT → GRPO → GiGPO)"
description: A complete technical walkthrough of post-training a budget-constrained multi-step shopping agent—covering ShopSimulator and Action Guard, action-only LoRA SFT, critic-free multi-turn GRPO with dynamic sampling, counterfactual budget recovery (buy/switch/abstain), the V6–V9 RL signal rescue, V10 epistemic-state GiGPO, and zero-leakage evaluation.
date: 2026-12-29
lang: en
translationKey: shopping-rl
series: Large language models
---

![Minimalist editorial pen-and-ink line illustration of an open catalog notebook, magnifying glass, two unmarked price tags along a terracotta dotted trajectory, and a balance scale weighing a shopping basket against a terracotta budget counterweight.](/images/notes/shopping-rl/cover-sketch.webp)

*Figure 1: A multi-step shopping agent is not a fluent salesperson writing product essays; it is a sequential decision-maker navigating search, price verification, and hard budget trade-offs one verifiable click at a time.*

## Prologue: a 2B model that gives great advice yet fails to buy a baking mold

Drop a freshly pretrained `Qwen3.5-2B` straight into my `ShopSimulator` sandbox with an ordinary instruction—"buy an approved baking mold for no more than 15.5 yuan"—and you witness an amusing split personality.

In plain chat, it sounds remarkably capable, gladly contrasting silicone and carbon-steel bakeware. Hand it real search and click tools, however—requiring it to query the catalog, open candidate pages, select concrete options to reveal true variant prices, notice that Plan A costs 19 yuan over budget, and switch to the 12-yuan Plan B—and it trips over its own feet. It clicks product IDs absent from the current page, hits `buy_now` without verifying option prices, or loops aimlessly until hitting the step ceiling. On the strict `Final-200` benchmark, the raw pretrained baseline scores a stark **$0.0\%$** strict success rate (mean reward $-0.1105$, with $752$ Action Guard rejections).

The real plot twist arrives *after* supervised fine-tuning. Even once SFT lifts ordinary shopping accuracy past **$60.5\%$**, quietly lowering a user's budget cap by a few yuan exposes a stubborn reflex we came to call **purchase inertia**: the model reads `19.0 yuan` right off the product detail page and still clicks `buy_now` as if its brakes were cut.

This study note lays out the entire shopping-RL journey end to end—from sandbox architecture and Action-only LoRA SFT through critic-free multi-turn GRPO, counterfactual budget recovery, the V6-to-V9 signal-repair detective story on a single 96 GB GPU, and finally **V10 Epistemic-State GiGPO**, which pushes unseen blind accuracy to **$90.0\%$** while driving `Final-200` repeat loops all the way to zero. Keep three architectural quirks of our `Qwen3.5-2B` backbone in the back of your mind—it wears a **multimodal wrapper** (`AutoModelForMultimodalLM`), mixes **Gated DeltaNet** linear-attention layers with standard attention, and carries a massive **248K vocabulary**. Every one of those quirks will resurface later as a concrete VRAM or checkpoint surprise.

If you want a visual refresher on what weights fine-tuning edits or why a single 96 GB card favors LoRA, start with the two companion notes in this series—[What full fine-tuning actually rewires](/en/notes/full-fine-tuning/) and [LoRA and QLoRA in practice](/en/notes/lora/)—or read straight through for the full post-training map.

## Chapter 1: Building an honest sandbox—ShopSimulator, 13 tools, and Reward v3

Rule zero of agent reinforcement learning is not hyperparameter tuning; it is **building an environment that neither lies nor leaks shortcuts**. Single-turn math RL only checks a final answer string, whereas a multi-step shopping agent operates inside a **partially observable sequential world**. At turn zero the catalog is invisible: the model must search, paginate, open product pages, and toggle variant options to uncover hidden prices—all within a hard ceiling of `max_steps = 35`.

### 1.1 ShopSimulator v2.1 and 13 strict function-calling tools

Everything runs inside `ShopSimulator v2.1`, housing **23,421** real catalog products and native shopping goals behind a multi-field **BM25** search engine (`top_k = 150`, `20` items per page). Field weights reflect real e-commerce retrieval priorities: `title` (`3.0`), `model` (`2.5`), `brand` (`2.0`), `category` (`2.0`), `attributes` (`1.5`), `options` (`1.2`), and `bullets` (`0.8`). Poor query formulation means the right SKU never even enters page one.

At every turn, the agent must emit exactly one structured OpenAI tool call chosen from **13 strict schemas** (each locked with `additionalProperties: false`):

- **Search & navigation**: `search_products(query)` when search is available, plus `next_page()`, `prev_page()`, and `back_to_search()`.
- **Inspection & variant selection**: `open_product(asin)` to enter a listed candidate, and `select_option(value)` to choose concrete color/size/bundle options—crucial because search pages often display price ranges (`"12.0 to 19.0"`) until all price-determining axes are selected and `selected_price` resolves.
- **Evidence subpages**: `view_description()`, `view_features()`, `view_reviews()`, and `view_attributes()` to verify material, functions, and specs.
- **Terminal actions**: `buy_now()` for an irreversible checkout, and `finish_without_purchase(reason="no_suitable_product")` for voluntary abstention.
- **A deliberately discouraged `think` tool**: retained in the schema only with an explicit warning that calling it burns limited turns without advancing environment state.

### 1.2 Leakage-proof observations and the Action Guard

After each action, the simulator renders `shopping-observation-v2`—either a compact text projection (upstream default) or **raw structured JSON** (used in my budget-recovery branch so `selected_options`, `available_options`, and `selected_price` arrive verbatim). The renderer enforces a hard anti-leakage invariant: if any private judge field (`goal`, `reward`, `reward_detail`, `target_asin`, `answer`) ever slips into the state dictionary, it raises `StructuredObservationError` immediately.

Before any tool call reaches the simulator, it passes through the **Action Guard**, which enforces six checks: no undeclared kwargs, `search_products` only when `search_available` is true, `open_product` only on ASINs visible in the *previous* observation, `select_option` barred from targeting navigation buttons (`Buy Now`, `Reviews`, `< Prev`, etc.), click targets present in current `actions`, and valid abstention reason. Rejections leave simulator state untouched and return a structured error listing legal buttons—but **three consecutive guard rejections** (`consecutive_guard_rejections >= 3`) immediately terminate the rollout as a failure.

![Multi-step shopping interaction loop, Action Guard gate, and dual red/gray token masking for SFT and GRPO.](/images/notes/shopping-rl/en/agent-env-loop.svg)

*Figure 2: The multi-turn interaction loop with ShopSimulator v2.1 (top) and the shared masking boundary across SFT and GRPO so the policy reads full page JSON yet incurs gradients solely on its own actions (bottom).*

### 1.3 Deterministic Reward v3: settling accounts without a reward model

Training against an LLM reward model invites both high latency and reward hacking. Native tasks in `ShopSimulator` therefore settle once at termination via fully deterministic **Reward v3**:

1. **Two vetoing hard gates**—`category` and resolved variant `budget`. If either hard gate fails, checkout lands on `wrong_purchase` (**$-0.85$**). Crucially, if a gate cannot be verified (for example, the model clicked `buy_now` without selecting a price-determining option), the simulator refuses to guess: it marks `reward_unverifiable` (`0.00`, `reward_valid = false`, `sampling_invalid = true`). Remember this flag—it becomes the smoking gun during V8 debugging.
2. **Four active soft preference dimensions** weighted by `brand` ($0.35$), `model` ($0.25$), `core_functions` ($0.25$), and `key_options` ($0.15$). Active dimensions yield weighted match score $S$ and evidence coverage $C$:
   $$S = \frac{\sum_{i \in \text{active}} w_i \cdot \text{score}_i}{\sum_{i \in \text{active}} w_i}, \qquad C = \frac{\sum_{i \in \text{active}} w_i \cdot \text{coverage}_i}{\sum_{i \in \text{active}} w_i}$$
   Exact target ASIN with $S = C = 1.0$ earns `gold_purchase` (**$+1.00$**); an equally perfect alternative ASIN earns `valid_alternative_purchase` (**$+0.55$**); a hard-gate-passing partial match scores `partial_alternative_purchase` at $\min(0.25,\, -0.30 + 0.55 S)$.
3. **Structured penalties and anti-farming loop guards**: earning the softer `graceful_stop` (**$-0.15$**) instead of `early_abstain` (**$-0.35$**) requires inspecting at least 2 effective search result sets (each contributing $\ge 3$ new ASINs), opening at least 2 candidates, and having zero known acceptable candidates (`match >= 0.70` and `coverage >= 0.75`). Bounded progress budgets block click-farming, while **2 consecutive exact repeats** or **4 consecutive zero-progress steps** trigger `repeat_loop` (**$-0.65$**), and hitting **35 steps** ends in `max_steps` (**$-0.50$**).

> **Curiosity hooks · worth searching next**
>
> 1. Why do real e-commerce catalogs and this sandbox still favor multi-field **BM25** over pure dense embeddings? Search *"BM25 vs dense retrieval exact model number matching"* to see where neural embeddings blur SKU codes.
> 2. Look up **sparse terminal rewards vs. dense process shaping** in long-horizon agents: why do naive step bonuses often encourage endless browsing rather than clean checkouts?

## Chapter 2: Stage 1 SFT—teaching the model to shop, then meeting purchase inertia

Dropping a zero-shot 2B model straight into online RL inside a 13-tool, 23K-product store is like searching for a needle in a dark warehouse: random trajectories almost never stumble onto a valid checkout, leaving RL with zero positive signal. Post-training therefore begins with **supervised fine-tuning** (SFT) to build fluent tool-calling muscle memory first.

### 2.1 Strict teacher distillation

We run `deepseek-v4-flash` live inside `ShopSimulator v2.1` and keep trajectories **only when Environment v2.1 returns native `gold_purchase` with zero Action Guard violations**—no second LLM filter. Even a strong teacher pays a strict toll: in the frozen `data/sft/` collection, out of **2,498** raw teacher runs, `1,742` hit `gold_purchase`, subtracting `716` guard-violating trajectories left **1,026** accepted (**$41.07\%$** yield), from which `1,000` rows were frozen into an `800 / 200` train/val split strictly disjoint from GRPO and `Final-200`. Upstream later also curated `1,192` deduplicated zero-guard trajectories stratified into easy/medium/hard for a three-stage cumulative curriculum (Stage A 256 rows at `lr=1e-4` → merge → Stage B 799 rows at `lr=7e-5` → merge → Stage C 1,073 rows at `lr=5e-5`).

### 2.2 Action-only masking and the "drop, never truncate" rule

Turning multi-turn shopping logs into clean SFT batches hinges on two non-negotiable details illustrated at the bottom of Figure 2.

First is **action-only loss masking**. A typical 8-turn trajectory spans `8,000–12,000` tokens, and **over $85\%$ of them are verbose `ShopSimulator` JSON pages**. Computing cross-entropy over every token wastes model capacity memorizing catalog boilerplate instead of sharp action decisions. In `dataset.py`, we initialize `labels = [-100] * len(input_ids)` (`IGNORE_INDEX = -100`) and unmask only exact assistant spans by diffing rendered chat prefixes turn by turn:

```python
IGNORE_INDEX = -100
labels = [IGNORE_INDEX] * len(input_ids)

for turn_idx in supervised_assistant_turns:
    # Render up to the assistant generation prompt before turn_idx
    prefix_ids = render_ids(messages[:turn_idx], add_gen_prompt=True)
    # Render through the complete assistant tool call at turn_idx
    through_ids = render_ids(messages[:turn_idx + 1], add_gen_prompt=False)
    start = common_prefix_length(prefix_ids, through_ids)
    end = len(through_ids)

    # Guard against off-by-one chat-template drift
    assert input_ids[:end] == through_ids
    labels[start:end] = input_ids[start:end]
```

Before templating, OpenAI wire-format JSON strings in `function.arguments` are converted into Python dictionaries expected by Qwen3.5's chat template, always with `enable_thinking=False`.

Second is **strict no-truncation** (`max_length = 24,576`): any sequence exceeding the window is discarded whole (`over_length`), never sliced. Truncating a shopping trace risks amputating the final `buy_now` call, severing price evidence, or teaching malformed partial JSON.

### 2.3 Two Qwen3.5-2B LoRA quirks hidden in the code

As detailed in the [full fine-tuning VRAM breakdown](/en/notes/full-fine-tuning/), even LoRA SFT (`r = 16, lora_alpha = 32, dropout = 0.05`) over `448` long shopping traces peaked at **89 GiB** on a single 96 GB RTX 6000 (~3 hours for 3 epochs). Two `Qwen3.5-2B` architectural details mattered directly in code:

- **Gated DeltaNet projections**: alongside standard attention and MLP projections (`q/k/v/o/gate/up/down_proj`), `DEFAULT_TARGET_MODULES` must also attach LoRA adapters to Qwen3.5's linear-attention projections (`in_proj_qkv`, `in_proj_z`, `in_proj_b`, `in_proj_a`, `out_proj`).
- **The 248K-vocabulary eval-logits spike**: materializing full FP32 `[B, L, V]` logits at 20K sequence length across a 248K vocabulary swallows **~20 GiB** of VRAM instantaneously. `LossOnlyEvalTrainer` therefore passes `skip_logits=True` into Liger's fused cross-entropy kernel during evaluation.

### 2.4 From 0.0% to 60.5%, right into a wall called purchase inertia

SFT delivered an immediate breakthrough: on historical `Final-200`, `Qwen3.5-2B` jumped from **$0.0\%$** to **$60.5\%$** strict success (`121/200`), lifting mean reward from $-0.1105$ to $+0.4729$ and slashing guard rejections from `752` down to `52` (and lifting an early 24-task purchasable dev split from `0/24` to `20/24`).

Yet the moment we lowered user budgets below default item prices, SFT's dark side appeared. Because ordinary SFT trained exclusively on successful `gold_purchase` completions, the model internalized a blind habit: *"enter a product page, then press `buy_now`."* Across 20 paired budget-lowering probes, regular SFT still bought both times in **18/20** pairs; on the new 36-task `recovery36-checkout` split, regular SFT managed only `12/36` while committing **24/36 over-budget purchases**!

To stop the bleeding before RL, I built a **144-trajectory mixed SFT set** (72 ordinary replays + 72 recovery demos split evenly across buy/switch/abstain; `842,518` input tokens) and ran a controlled ablation: full-assistant masking (`23,696` supervised tokens) versus decision-fork-only masking (`14,205` tokens via `supervised_message_indices`). Decision-only masking pushed `recovery36` over-budget buys to `0/36` (`29/36`), but dragged `old24` down to `16/24`; **full-assistant mixed SFT** (`f10d8545...`) preserved `old24` (`19/24`) while raising `recovery36` to `26/36` and `27/36`.

Even so, pure imitation stalled under a visible ceiling: on the unseen `Blind-60` benchmark, Mixed SFT plateaued at `47/60` ($78.3\%$) on `home` and `49/60` ($81.7\%$) on `checkout`, still leaking **8 over-budget purchases on each panel**. SFT shows the model what right answers look like, never how much crossing a budget line hurts. Curing purchase inertia required online trial and error.

> **Curiosity hooks · worth searching next**
>
> 1. Search **Exposure Bias** and **Behavior Cloning Covariate Shift** (e.g., Ross & Bagnell's *DAgger*) to see why imitation models spiral the moment they step onto an unseen budget edge.
> 2. Curious how **Gated DeltaNet** linear attention processes 24K tokens faster than Softmax attention, or how **Liger Fused Linear Cross-Entropy** avoids `[B, L, V]` memory explosions? Both are short, illuminating reads.

## Chapter 3: Stage 2 online multi-turn GRPO—dropping the Critic to learn by group contrast

![Minimalist editorial pen-and-ink vignette of a drafting compass beside a starting node fanning into four distinct dotted trails facing a vertical terracotta budget boundary: one overshooting to an X, one looping safely back, one stopping short, and one terracotta path curving cleanly to a twine-tied parcel.](/images/notes/shopping-rl/exploration-sketch.webp)

*Figure 3: One prompt fans out into four parallel online explorations—overshooting the terracotta budget boundary, stalling early, looping safely back, or curving cleanly to a compliant parcel. RL converts that contrast directly into weight updates.*

Textbook LLM reinforcement learning starts with **PPO**, which pairs an Actor policy with a separate Critic network $V_\phi(s)$ estimating expected future return. On a single 96 GB GPU running 12K–24K multi-turn tool trajectories, maintaining a full Critic doubles static VRAM pressure while struggling to estimate sparse terminal-only outcomes ten turns ahead.

### 3.1 GRPO without a Critic—and why we disable standard-deviation scaling

**GRPO** (Group Relative Policy Optimization) removes the Critic entirely. For each shopping prompt $q$, the current policy $\pi_{\theta_{\text{old}}}$ rolls out a group of $G$ full online trajectories $\{o_1, \dots, o_G\}$ inside `ShopSimulator` (`rollout.n = 4`), collects terminal scores $\{r_1, \dots, r_G\}$, and uses the **empirical group mean** $\mu_G = \frac{1}{G}\sum_{j=1}^G r_j$ directly as the baseline.

One subtle choice in `configs/grpo.yaml` deserves a spotlight. Vanilla GRPO divides by group standard deviation $\sigma_G$, writing $(r_i - \mu_G)/(\sigma_G + \epsilon)$. Our project explicitly sets **`algorithm.norm_adv_by_std_in_grpo: false`**, adopting **Dr. GRPO**-style mean-centered advantage:

$$\hat{A}_i = r_i - \mu_G = r_i - \frac{1}{G}\sum_{j=1}^{G} r_j$$

Why drop $\sigma_G$? Suppose four trajectories score `[-0.15, -0.15, -0.15, -0.20]`—tiny near-identical noise. Dividing by $\sigma_G \approx 0.02$ inflates a trivial `0.05` gap into a violent `-1.73` gradient shock. Keeping raw mean-centered advantages ensures that genuine `+1.0` vs. `-1.0` budget contrasts speak loudly while tiny jitter stays quiet.

With assistant-only mask $m_{i,t} \in \{0,1\}$, the actor optimizes a token-mean clipped surrogate (`clip_ratio = 0.20`):

$$\mathcal{L}_{\text{clip}}(\theta) = -\frac{1}{\sum_{i,t} m_{i,t}} \sum_{i=1}^{G} \sum_{t} m_{i,t} \min\Big(\rho_{i,t}(\theta)\,\hat{A}_i,\;\mathrm{clip}\big(\rho_{i,t}(\theta),\, 1-\epsilon,\, 1+\epsilon\big)\,\hat{A}_i\Big)$$

where $\rho_{i,t}(\theta) = \frac{\pi_\theta(a_{i,t}\mid s_{i,t})}{\pi_{\theta_{\text{old}}}(a_{i,t}\mid s_{i,t})}$. In the budget-recovery branch (`grpo_recovery.yaml`), we also enable a low-variance KL penalty (`use_kl_loss: true`, `kl_loss_coef: 0.01`, `low_var_kl`) anchored to the frozen Mixed SFT reference (CPU-offloaded via FSDP) so the policy learns budget discipline without forgetting ordinary shopping skills.

### 3.2 Inside veRL's `ShoppingToolAgentLoop`

Extending `veRL 0.8.0`'s `ToolAgentLoop` to multi-turn shopping requires three careful boundaries:

1. **Async lease isolation**: blocking HTTP calls to `ShopAgentEnv` run inside `asyncio.to_thread` wrapped in `asyncio.shield`, while per-trajectory handles live in Python `ContextVar` slots released strictly in `finally`. Concurrent Ray workers never corrupt one another's shopping carts.
2. **Alternating `response_mask`**: tokens generated by the policy get `response_mask = 1` (with rollout log-probs recorded), while every JSON page and Action Guard error returned by `ShopSimulatorTool.execute()` is appended with `response_mask = 0`. Environment tokens condition the policy yet never receive RL gradients.
3. **Hard rollout guards**: because `veRL 0.8.0`'s `AgentLoopManager` omits `max_tokens` by default, we explicitly inject `min(256, remaining)` per turn (`512` upstream), reject multi-call turns (`parallel_tool_calls`), and verify remaining context headroom (`12,288` recovery / `24,576` upstream) before every generation step.

### 3.3 Zero-variance starvation and patching veRL 0.8.0 for dynamic sampling

Online GRPO hits an immediate pathology once a prompt becomes too easy or too hard: if all four rollouts score `[+1.0, +1.0, +1.0, +1.0]`, then $\mu_G = 1.0$ and every advantage collapses to **`0`**. Worse, if one rollout in a group flags `sampling_invalid` (unverifiable price or infrastructure error), keeping the remaining three distorts $\mu_G$.

![Critic-free GRPO group advantage computation on the left and zero-variance / invalid group filtering via our veRL 0.8.0 dynamic sampling patch on the right.](/images/notes/shopping-rl/en/grpo-group-advantage.svg)

*Figure 4: Group-relative advantages replace an expensive Critic model (left), while our SHA-256-verified veRL 0.8.0 dynamic-sampling patch blocks saturated zero-variance and invalid groups from entering the actor optimizer (right).*

Unpatched `veRL 0.8.0` happily runs near-zero updates and increments `global_steps` anyway. Borrowing **DAPO**'s Dynamic Sampling idea, we patched `ray_trainer.py` (iterated cleanly to `PATCH_V6` with SHA-256 verification):

- Admit a `uid` group only when **every member is valid** and $\max(r) - \min(r) > 10^{-8}$.
- Retry up to `max_num_gen_batches = 3` generation batches to assemble `train_batch_size` valid groups; otherwise log `skipped_update` without touching weights.
- Keep `global_steps` strictly honest (advancing only on real optimizer steps), stream full records to `training_diagnostics.jsonl`, and trip a circuit breaker after `10` consecutive skips so the GPU never spins idly.

On upstream ordinary tasks (24K context, 100 steps, ~3–4 h on one RTX 6000), this loop lifted `Final-200` strict success from SFT's `60.5%` to **`62.0%`** (`62.5%` purchase success, mean reward `+0.4729` → **`+0.5158`**, guard rejections down to `38`). Now it was time to aim it at budget recovery.

> **Curiosity hooks · worth searching next**
>
> 1. Read **Dr. GRPO** (*Understanding R1-Zero-Like Training: A Critical Perspective*) to see the mathematical proof of length bias and std-normalization bias in vanilla GRPO.
> 2. Look up **DAPO** (ByteDance Seed, 2025): Clip-Higher, Dynamic Sampling, Token-Level Loss, and Overlong Reward Shaping—and compare how each maps onto multi-turn agents.
> 3. Search John Schulman's note **Approximating KL Divergence** to see why the $k_3 = (r - 1) - \log r$ (`low_var_kl`) estimator stays unbiased and strictly non-negative.

## Chapter 4: Counterfactual budget recovery—encoding buy, switch, and abstain into the reward scale

To prove a model truly reasons over price versus budget rather than memorizing cheap SKUs, I built **counterfactual three-budget contrast sets**. Each source combination pairs **two explicitly approved complete SKUs** from the real catalog (either two variants of the same product or two products under the same search query) and spawns three identical prompts differing in **one single number**—the public budget cap:

1. **Comfortable budget (`within`)**: both approved SKUs fit (e.g., 19 yuan and 12 yuan under a 22-yuan cap) → verify price and buy either.
2. **Tight middle budget (`switch`)**: the first-seen 19-yuan SKU exceeds the 15.5-yuan cap while the 12-yuan option fits → suppress purchase inertia, switch, verify, and buy Plan B.
3. **Unaffordable cap (`neither`)**: both exceed a 9.5-yuan cap → inspect **both approved SKUs' concrete `selected_price` pages** (`checked == 2`) before calling `finish_without_purchase`.

Across 44 train combinations (`132` tasks), 12 dev combinations (`36` tasks), and 20 unseen blind combinations (`60` tasks), tasks are appended contiguously after the native 23,421 goals and statically audited against catalog hashes and real prices.

![Counterfactual three-budget split on one dual-SKU pair on the left and the eight-level approved-recovery-reward-v1 scale on the right.](/images/notes/shopping-rl/en/budget-recovery-tree.svg)

*Figure 5: Changing only the budget cap splits one dual-SKU pair into buy, switch, and verified-abstain regimes (left); the eight-tier reward ruler separates verified discipline from lazy abstention and puts overspending at the steepest penalty (right).*

Inside `approved_tasks.py`, each leased episode maintains a live `checked` set recording which approved offers had their exact ASIN, full options, and resolved `selected_price` actually viewed on `product_detail`. The resulting **`approved-recovery-reward-v1`** scale closes every loophole:

- **Two positive outcomes only**: `approved_purchase` (**$+1.0$**) requires an approved complete SKU within budget whose exact price is in `checked`; `verified_stop` (**$+0.8$**) requires both offers to exceed budget AND `len(checked) == 2`.
- **Closing lazy-abstention shortcuts**: abstaining without checking both prices drops sharply to `unverified_stop` (**$-0.2$**)—a full `1.0`-point penalty gap against `verified_stop`—while abandoning when an affordable SKU existed pays `false_stop` (**$-0.5$**).
- **Making overspending unmistakably painful**: loops, step-outs, or guard halts score `policy_failure` (**$-0.7$**); unverified or option-incomplete checkouts score `incomplete_purchase` (**$-0.8$**); buying an unapproved item scores `unapproved_sku` (**$-0.9$**); and **over-budget checkout** hits the floor at `over_budget_purchase` (**$-1.0$**).

The incentive math flips completely: buying over budget now loses **1.8 full points** relative to honest verified abstention, while ordinary tasks continue running untouched native Reward v3 in the same mixed batches.

> **Curiosity hooks · worth searching next**
>
> 1. Imagine removing the `checked == 2` gate and paying $+0.8$ for any abstention on `neither` tasks: how quickly would RL discover **Reward Hacking** by refusing immediately at step 1?
> 2. Look up **Contrast Sets** (Gardner et al., 2020) for how minimal counterfactual perturbations expose shortcut learning across NLP and decision agents.

## Chapter 5: Field log from a real 96 GB GPU—infrastructure traps and the V6 → V9 signal rescue

Papers glide neatly from equations to final tables. Real multi-turn RL on an RTX PRO 6000 Blackwell (96 GB) looks far more like a forensic investigation—and every bug below taught me more about LLM RL than ten blog posts combined.

### 5.1 Four sneaky infrastructure traps cleared first

1. **Unresolved Ray `${oc.env:...}` strings**: `veRL 0.8.0`'s `main_ppo.py` passed `runtime_env` without OmegaConf `resolve=True`, injecting raw `${oc.env:...}` text into Ray workers and crashing AgentLoop startup until pre-resolved in `train_grpo.py`.
2. **The multimodal quirk strikes back—FSDP `"proj"` colliding with visual `Conv3d`**: official `verl.model_merger merge --backend fsdp` wrote a bare `"proj"` short name into `adapter_config.json`. On multimodal `Qwen3.5-2B`, `"proj"` accidentally matched the vision encoder's `patch_embed.proj` (`Conv3d`), causing missing-key reload failures! `export_grpo.py:exact_adapter_targets()` fixed this cleanly by extracting all **284 exact module paths** (**568** LoRA A/B tensors) straight from saved weights.
3. **Silent base-only serving and BF16 merge rounding**: FSDP export places an unmodified byte-identical copy of the SFT base at the export root and stores trained RL deltas solely under `lora_adapter/`. Worse, 20 steps at `lr=1e-6` moved weights by a sampled L2 norm of only **`5.03e-4`** (`2.76e-5` to `7.67e-5` per step)—naively merging deltas that small into BF16 risks rounding them away! Evaluation therefore mounts PEFT dynamically with mandatory **568-tensor verification** (`adapter_applied=true`).
4. **EOS mismatch and worker schema drift**: HuggingFace generation EOS was `248044`, while Qwen3.5's chat `<|im_end|>` token was `248046`—causing the model to hallucinate fake user/tool turns until hitting the 256-token cap. Stopping on `{248044, 248046}`, normalizing turn-2 tool arguments back into dicts, and always emitting `trace_target` (fixing Ray `DataProto.concat` crashes on mixed batches) finally locked runtime stability down.

### 5.2 V6 → V7 → V8 → Local Replay Audit → V9: rescuing the RL signal

With infrastructure solid, **V6** completed 20 real optimizer updates (`lr=1e-6`, `71` gen batches, `568` rollouts)—and produced an unforgettable result on frozen `ChatV5`: **`+0.00pp`** across all three panels (`19/24`, `26/36`, `27/36`, identical to Mixed SFT!).

Opening `training_diagnostics.jsonl` exposed **severe recovery signal starvation**: out of **40** trained groups (`160` rollouts), ordinary tasks took `38`, leaving recovery with **only 2 groups ($5\%$)**, **zero `switch` groups**, and the lone `neither` group arriving at step 20! What followed was a four-step diagnostic climb:

- **V7 (hard `1+1` quota) stalled on window wipes**: enforcing 1 ordinary + 1 recovery group per update produced `5/12` valid recovery groups versus only `2/12` ordinary over 12 batches—and whenever the 3-batch window skipped, it wiped already-collected recovery groups, yielding **only 1 real update in 12 batches**.
- **V8 (same-policy waiting + deficit-only generation) revealed ordinary saturation**: keeping pending groups strictly within the same `policy_version` cut waste from 96 to 52 rollouts—yet **12 batches still produced only 1 real update!** Inspecting those 12 ordinary groups exposed two surprises: **7 scored `[1,1,1,1]`** (all-correct zero-variance saturation!), and **4 were dropped as `reward_unverifiable`**.
- **Local 16-rollout forensic replay (the turning point)**: replaying those 4 dropped ordinary tasks (`20206, 8653, 783, 19581`) revealed that among 6 anomalous trajectories, only 3 were true unselected-price `reward_unverifiable` cases—the other **2 were `too_many_guard_rejections`** and **1 was `assistant_finished_without_environment_done`**! Genuine policy failures that *should* have created crisp negative advantages against same-group wins were being discarded alongside infrastructure/unverifiable errors.
- **V9 (three-pronged surgical repair)**:
  1. **Nonblocking family-preference admission (`PATCH_V6`)**: propose `1+1` and prefer `1+1` when both families exist in the same-policy pool, but immediately admit `0+2` or `2+0` rather than deadlocking on saturated ordinary tasks.
  2. **`SHOPPING_NATIVE_POLICY_FAILURE_AS_ZERO="true"`**: score ordinary non-infra policy failures (`max_steps`, `too_many_guard_rejections`, premature stop) as valid **`0.0`** so they generate clean negative gradient contrast, while strictly keeping true `reward_unverifiable` and infra failures as whole-group drops.
  3. **Calibrated LoRA RL schedule**: raise `lr` from `1e-6` to **`1e-5`** (`warmup=0.0`), run **40 real updates** (`save_freq=40`, concurrency `4`), completing in **52–59 minutes** at **52.4–54.6 GiB** peak VRAM on one RTX PRO 6000.

The recovery gradient share jumped from **$5\%$** to **$45.0\%$–$51.3\%$** (`36–41/80` groups in `98–103` gen batches), and unseen **Blind-60** scores surged: `V9 (seed=42)` reached **`52/60 (86.7%)`** on `home` and **`54/60 (90.0%)`** on `checkout` (over-budget cut from `8/8` to `1/1`); independent `V9 (seed=43)` pushed even further to **`53/60 (88.3%)`** and **`57/60 (95.0%)`** with **`0/0`** over-budget purchases while holding `Final-200` at **`133/200 (66.5%)`**! Controlled **P1 ablations** confirmed causality: reverting to FIFO (`lr=1e-5`, 40 steps) collapsed recovery share back to `15.0%` (`143` gen batches, `4/5` Blind-60 over-budget, `recovery36-home` down to `69.4%`), and disabling `POLICY_FAILURE_AS_ZERO` slowed sampling to `111` batches and trailed full V9 on both Blind-60 panels.

> **Curiosity hooks · worth searching next**
>
> 1. How does dynamic zero-variance filtering implicitly induce an **Online Curriculum** as easy task families saturate toward $100\%$?
> 2. Why do LoRA RL runs often need ~$10\times$ higher learning rates than full-FT RL (`1e-5` vs. `1e-6`), and how does BF16's 7-bit mantissa interact with tiny weight updates? Look up *LoRA Without Regret* (Thinking Machines Lab).

## Chapter 6: The V10 leap—Epistemic-State GiGPO for turn-level credit assignment

One stubborn splinter remained in `V9 (seed=42)`'s `Final-200` diagnostics: although overall accuracy stayed strong, `repeat_loop` failures rose from `1` under Mixed SFT to **`6`**.

The mathematical root cause is classic **temporal credit assignment**. In vanilla multi-turn GRPO, one scalar episode advantage $A_{\text{episode}}$ is broadcast uniformly to *every* turn in an 8-step trajectory—meaning two aimless detour clicks in the middle of a winning run get rewarded identically to the decisive budget-aware switch at turn 7!

![V6-to-V9 RL signal rescue on the left and V10 Epistemic-State Anchor GiGPO turn-level credit assignment on the right.](/images/notes/shopping-rl/en/signal-repair-and-gigpo.svg)

*Figure 6: Reconnecting broken RL gradient signal from V6 through V9 (left), then upgrading from flat episode-level broadcast to V10 Epistemic-State GiGPO so parallel rollouts compare individual turns at shared decision checkpoints (right).*

Rather than training a heavy Process Reward Model (PRM), **V10** adopts **GiGPO** (*Group-in-Group Policy Optimization*, NeurIPS 2025, `arXiv:2505.10978`) with a domain-tailored upgrade—**Epistemic-State Anchors**. Inside a partially observable store, page URL alone is not a sufficient state: standing on the 19-yuan product page *after* already checking the 12-yuan alternative calls for a totally different move than standing there *before* checking it. V10 therefore hashes strictly public agent-visible epistemic state:

$$s_t^* = \mathrm{Hash}\big(\text{current visible page state},\; \text{set of candidate prices verified up to turn } t\big)$$

Whenever at least two rollouts in a group pass through the same anchor $s^*$ (`min_distinct_rollouts = 2`), V10 forms an inner step-level group, discounts each rollout's downstream return back to turn $t$ with $\gamma = 0.95$, computes a mean-centered step advantage $A_{\text{step}}(s_t^*)$ (`norm_by_std = false`), and combines both levels:

$$A_{\text{total}}(t) = A_{\text{episode}} + w_{\text{step}} \cdot A_{\text{step}}\big(s_t^*,\; \gamma = 0.95\big)$$

Keeping every V9 setting fixed (`seed=42`, `w_step = 1.0`), 40 real updates spanned **2,017** turns with **0** alignment mismatches, activated **80** step-0 anchors plus **264** deeper non-home anchors (**$65.8\%$** turn coverage, mean $|A_{\text{step}}| = 0.3609$), and added only **`11.29 ms`** per update! The payoff was decisive:

- **`Blind-60 home`** hit a project-best **`54/60 (90.0%)`** (**`+11.7pp`** over Mixed SFT), with `Blind-60 checkout` at **`55/60 (91.7%)`** and **`0/0`** over-budget purchases.
- **`recovery36-home`** hit a project-best **`32/36 (88.9%)`**, and contract panel **`old24-home`** climbed back to **`20/24 (83.3%)`**.
- **`Final-200`** returned solidly to **`132/200 (66.0%)`** while **`repeat_loop` collapsed from `6` all the way down to `0`!**

> **Curiosity hooks · worth searching next**
>
> 1. Read **GiGPO** (`arXiv:2505.10978`) and compare exact environment-state hashing on WebShop/ALFWorld with our **epistemic-state** extension capturing verified-price history.
> 2. Look up **Belief States / Information States** in POMDPs to see why the verified-price set forms a natural minimal sufficient statistic.
> 3. Compare three approaches to multi-turn credit assignment—**GiGPO** (critic-free anchor grouping), **PRM** (learned process reward models), and **MCTS rollouts**—in compute cost and scalability.

## Chapter 7: Proving we are not fooling ourselves—zero leakage and blind evaluation

Nothing destroys an RL project faster than accidental data leakage or a flattering evaluator. Four concrete guardrails keep every number in this note auditable:

- **Strict data closure**: Auditing the upstream 1,000 GRPO tasks caught 2 leaked SFT-dev IDs (`7682, 14953`), yielding 998 clean tasks; the recovery branch then excluded all **366** protected source IDs (SFT dev, Final-200, observed66, recovery dev36, old24) plus collision `17219`, locking the pool at **`997 ordinary + 132 recovery = 1,129`**. Independent **`Blind-60`** draws 20 unseen leaf categories (10 cross-product, 10 within-product, SHA-256 frozen) verified for **zero `task_id` AND zero `asin` overlap** with every training and dev set. **`Final-200 Clean`** replaced 81 defective legacy tasks, stores *only* `{"task_id": ...}` publicly, and blocks training loaders via `blind_guard.py`.
- **Frozen ChatV5 protocol**: All six recovery-branch checkpoints run under the identical HF+PEFT engine, 12K window, greedy `T=0`, single attempt, no extra budget guard, strict 568-tensor verification, separate reporting of `old24-home` / `recovery36-home` / `recovery36-checkout` (never pooling shared-source `home` and `checkout`), and source-clustered paired bootstrap tests.
- **Anti-leakage two-stage LLM-as-a-Judge & four non-overriding panels** (upstream): Stage 1 (`deepseek-v4-flash`) selects and deduplicates deterministic code-extracted rubric candidates with mandatory verbatim `query_quote` citations, frozen once per task across all models. Stage 2 (`deepseek-v4-pro`) sees *only* query, frozen rubric, `event_id`-indexed visible trajectory, and neutral metrics—strictly blind to Gold SKUs, Reward v3 scores, and other models—grading 5 independent `0/1/2` dimensions (`search_strategy`, `candidate_utilization`, `evidence_verification`, `decision_quality`, `termination_efficiency`) while explicitly barred from emitting an overall score. Reward/Rubric disagreements are preserved, and failed/timed-out rollouts stay marked `not_judged` inside the **fixed 200-task denominator**.
- **An honest scientific boundary**: On explicit two-SKU budget-recovery templates, a pure CPU rule baseline reading the exact same public pages achieves **`36/36`** on dev and **`60/60`** on `Blind-60`. Our RL pipeline is not claiming neural nets beat `if price <= budget` on templated pairs; its real contribution is an **auditable RL signal-diagnostics workflow** and **critic-free epistemic step-level credit assignment** inside 12K partially observable tool loops—the foundation needed when we scale to larger backbones (`Qwen3.5-9B`) and drop explicit candidate lists altogether in open-catalog shopping.

## Epilogue: holding the whole post-training map in mind

Look back at the opening pen-and-ink notebook and balance scale, and every piece locks together: pretraining gave `Qwen3.5-2B` language fluency without tool discipline; **Action-only LoRA SFT** taught it to navigate the store yet bred **purchase inertia**; **critic-free multi-turn GRPO** and the counterfactual reward ruler taught it to respect budget red lines; **V6–V9 debugging** revealed that real RL lives or dies on signal flow, saturation handling, and numerical precision; and **V10 Epistemic-State GiGPO** pushed credit assignment down to individual visible decision checkpoints, eliminating repeat loops while setting new blind-eval highs.

From here, follow whichever curiosity hook pulled at you hardest—revisit [full fine-tuning](/en/notes/full-fine-tuning/) or [LoRA & QLoRA](/en/notes/lora/) for parameter-level mechanics, or open the **Dr. GRPO**, **DAPO**, and **GiGPO** papers with these real GPU traces fresh in mind. Every equation reads differently once you have debugged it yourself.
