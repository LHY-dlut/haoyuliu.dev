---
title: "From 0% to 90% blind accuracy: an end-to-end study note on shopping-agent RL (SFT → GRPO → GiGPO)"
description: A scannable, formula-backed walkthrough of post-training a budget-constrained shopping agent—covering ShopSimulator, action-only LoRA SFT, critic-free multi-turn GRPO, counterfactual budget recovery, the V6–V9 RL signal rescue, and V10 epistemic-state GiGPO.
date: 2026-12-29
lang: en
translationKey: shopping-rl
series: Large language models
---

![Minimalist editorial pen-and-ink line illustration of an open catalog notebook, magnifying glass, two unmarked price tags along a terracotta dotted trajectory, and a balance scale weighing a shopping basket against a terracotta budget counterweight.](/images/notes/shopping-rl/cover-sketch.webp)

*Figure 1: A shopping agent is not a fluent copywriter—it is a sequential decision-maker navigating search, price verification, and hard budget trade-offs one verifiable click at a time.*

## The arc at a glance: 0% to 90% unseen blind accuracy

Drop a raw pretrained Qwen3.5-2B into ShopSimulator with a plain request—"buy an approved baking mold under 15.5 yuan."

In normal chat, it writes articulate shopping advice. Hand it real search and click tools, and its strict success rate on Final-200 is **$0.0\%$** (752 Action Guard rejections).

Here is the full climb this note unpacks step by step:

- **Pretrained baseline** → **$0.0\%$** on Final-200; cannot follow the tool protocol
- **Ordinary LoRA SFT** → jumps to **$60.5\%$**, yet develops severe **purchase inertia** (24/36 over-budget buys on recovery36-checkout)
- **Mixed SFT** → stops the bleeding at **$78.3\%$ / $81.7\%$** on unseen Blind-60, still leaking 8 over-budget buys per panel
- **V9 repaired GRPO** → leaps to **$88.3\%$ / $95.0\%$** on Blind-60 with **0/0** over-budget buys
- **V10 Epistemic-State GiGPO** → hits a project-best **$90.0\%$** (54/60) on Blind-60 home while driving Final-200 repeat loops from 6 down to **0**

> **Three backbone quirks to remember**: Qwen3.5-2B wears a multimodal wrapper, mixes Gated DeltaNet linear attention with standard attention, and carries a 248K vocabulary. Every one of these will resurface later as a concrete VRAM or checkpoint bug.

For parameter-level foundations, pair this with [What full fine-tuning actually rewires](/en/notes/full-fine-tuning/) and [LoRA and QLoRA in practice](/en/notes/lora/).

---

## Chapter 1: Building an honest sandbox

Rule zero of agent RL is not learning-rate tuning—it is **an environment that neither leaks answers nor allows shortcuts**.

Unlike single-turn math, shopping is **partially observable sequential control**: turn zero reveals nothing, and the policy must search, paginate, pick options, and verify prices within 35 steps.

### 1.1 ShopSimulator v2.1 and 13 strict tools

ShopSimulator v2.1 holds **23,421** real products behind a multi-field **BM25** search engine (top 150 results, 20 per page):

- High-signal fields: title 3.0, model 2.5, brand 2.0, category 2.0
- Secondary fields: attributes 1.5, options 1.2, bullet points 0.8

Each turn exposes **13 strict OpenAI function-calling tools** (`additionalProperties: false`):

- **Search & navigate**: `search_products`, `next_page`, `prev_page`, `back_to_search`
- **Inspect & configure**: `open_product`, `select_option` (search pages often show ranges until full options resolve `selected_price`)
- **Evidence subpages**: `view_description`, `view_features`, `view_reviews`, `view_attributes`
- **Terminal actions**: `buy_now` (irreversible) and `finish_without_purchase`
- **Discouraged**: `think` (explicitly flagged in schema as wasting limited turns)

### 1.2 Leakage-proof observations and Action Guard

The simulator renders structured observations (verbatim JSON in the recovery branch) and immediately throws `StructuredObservationError` if any private field (`goal`, `reward`, `target_asin`, `answer`) ever enters state.

Every tool call also clears six **Action Guard** checks before touching simulator state:

- Reject undeclared arguments
- Allow `search_products` only when search is available
- Block `open_product` on ASINs absent from the previous page
- Block `select_option` from targeting navigation buttons like `Buy Now` or `Reviews`
- Verify every click target and abstention reason against legal actions

Rejections leave state untouched and return legal buttons—but **3 consecutive rejections** halt the rollout as a failure.

![Multi-step shopping interaction loop, Action Guard gate, and dual red/gray token masking for SFT and GRPO.](/images/notes/shopping-rl/en/agent-env-loop.svg)

*Figure 2: Multi-turn interaction with ShopSimulator v2.1 (top) and the shared red/gray token masking boundary across SFT and GRPO (bottom).*

### 1.3 Deterministic Reward v3: no reward model required

Native tasks settle once at termination using deterministic **Reward v3**.

**Step 1: Two vetoing hard gates**

Both `category` and resolved variant `budget` must pass. Either failure lands on `wrong_purchase` (**$-0.85$**).

If an unselected option leaves price unresolved, the simulator never guesses—it flags `reward_unverifiable` (invalid sample), a detail that becomes decisive in Chapter 5.

**Step 2: Four weighted soft preferences**

Over active dimensions (brand 0.35, model 0.25, core functions 0.25, key options 0.15), the engine computes match score $S$ and evidence coverage $C$:

$$
S = \frac{\sum_{i \in \text{active}} w_i \cdot \text{score}_i}{\sum_{i \in \text{active}} w_i}, \qquad C = \frac{\sum_{i \in \text{active}} w_i \cdot \text{coverage}_i}{\sum_{i \in \text{active}} w_i}
$$

- Exact target ASIN with $S = C = 1$ → `gold_purchase` (**$+1.00$**)
- Equally perfect alternative ASIN → `valid_alternative` (**$+0.55$**)
- Partial preference match → $\min(0.25,\,-0.30 + 0.55 S)$

**Step 3: Anti-laziness and anti-loop penalties**

- **Qualified abstention ($-0.15$)**: requires inspecting $\ge 2$ effective result sets, opening $\ge 2$ candidates, and having zero known acceptable items; premature quit pays **$-0.35$**
- **Loop & step guards**: 2 consecutive exact repeats or 4 zero-progress steps → `repeat_loop` (**$-0.65$**); hitting 35 steps → `max_steps` (**$-0.50$**)

> **Curiosity hooks · worth searching next**
>
> 1. Why does real e-commerce search still lean heavily on multi-field **BM25** over pure embeddings? Search *"BM25 vs dense retrieval exact model number matching."*
> 2. Look up **sparse terminal rewards vs. dense process shaping**—why naive per-step browsing bonuses induce endless clicking.

---

## Chapter 2: Stage 1 SFT—learning to shop, then hitting purchase inertia

Dropping an untrained 2B model straight into online RL across 23K products rarely stumbles onto a single valid purchase.

Post-training therefore starts with **SFT**: let a capable teacher demonstrate clean trajectories first.

### 2.1 Strict zero-guard teacher distillation

DeepSeek-V4-Flash runs live inside ShopSimulator v2.1, and trajectories pass **only on native `gold_purchase` with zero Action Guard violations**.

Out of 2,498 raw runs in the frozen collection, removing 716 guard violations and failures left **1,026** accepted (**$41.07\%$** yield), frozen into an 800/200 train/val split disjoint from GRPO and Final-200 (upstream later built a 1,192-row three-stage curriculum too).

### 2.2 Action-only masking and "drop, never truncate"

An 8-turn shopping run spans 8K–12K tokens, **over $85\%$ of which are verbose catalog JSON**.

We mask every non-assistant token to `-100` by diffing exact rendered chat prefixes turn by turn:

```python
IGNORE_INDEX = -100
labels = [IGNORE_INDEX] * len(input_ids)

for turn_idx in supervised_assistant_turns:
    # Locate exact assistant token span for turn_idx
    prefix_ids = render_ids(messages[:turn_idx], add_gen_prompt=True)
    through_ids = render_ids(messages[:turn_idx + 1], add_gen_prompt=False)
    start = common_prefix_length(prefix_ids, through_ids)
    end = len(through_ids)

    assert input_ids[:end] == through_ids
    labels[start:end] = input_ids[start:end]
```

> **Two strict rules**: (1)The model reads the entire catalog page yet pays loss *only* on its own actions; (2)trajectories exceeding 24K tokens are **discarded whole, never sliced**, so we never amputate a final `buy_now` call.

### 2.3 Two Qwen3.5-2B LoRA gotchas

Even LoRA SFT ($r=16, \alpha=32$) across 448 long trajectories peaked at **89 GiB** on one 96 GB RTX 6000. Two architecture specifics mattered in code:

- **Include Gated DeltaNet layers**: attach LoRA not only to standard attention/MLP projections, but also `in_proj_qkv / z / b / a / out_proj`.
- **Avoid the 248K-vocab eval spike**: full FP32 `[B, L, V]` logits at 20K context consume ~20 GiB instantaneously, so eval passes `skip_logits=True` into Liger fused cross-entropy.

### 2.4 Up to 60.5%—and straight into purchase inertia

SFT lifted Final-200 strict success from **$0.0\%$** to **$60.5\%$** (guard rejections fell from 752 to 52).

Then we lowered user budgets—and exposed **purchase inertia**. Trained solely on successful purchases, regular SFT learned *"open page, press `buy_now`."*

- On 20 paired budget-lowering probes, regular SFT still bought both times in **18/20** pairs
- On recovery36-checkout, it scored 12/36 while making **24/36 over-budget purchases**

A **144-trajectory mixed SFT** (72 ordinary + 72 buy/switch/abstain demos) stopped the worst bleeding:

- **Decision-fork masking only**: drove recovery36 over-budget buys to 0/36 (29/36), but dropped old24 to 16/24
- **Full-assistant mixed SFT** (chosen RL starting point): kept old24 at 19/24 while lifting recovery36 to 26/36 and 27/36

Still, imitation hit a clear glass ceiling on unseen Blind-60: **$78.3\%$ / $81.7\%$**, with **8 over-budget purchases** remaining on each panel.

> **Why imitation stalls**: SFT shows what right answers look like, never how much crossing a budget red line hurts.

> **Curiosity hooks · worth searching next**
>
> 1. Search **Exposure Bias** and **DAgger** to see why behavior cloning drifts off-distribution at decision boundaries.
> 2. Look up **Gated DeltaNet** linear attention and **Liger Fused Linear Cross-Entropy**.

---

## Chapter 3: Stage 2 online multi-turn GRPO—dropping the Critic

![Minimalist editorial pen-and-ink vignette of a drafting compass beside a starting node fanning into four distinct dotted trails facing a vertical terracotta budget boundary: one overshooting to an X, one looping safely back, one stopping short, and one terracotta path curving cleanly to a twine-tied parcel.](/images/notes/shopping-rl/exploration-sketch.webp)

*Figure 3: Four parallel rollouts leave one prompt—overshooting the budget line, stalling short, looping safely back, or curving cleanly to a compliant parcel.*

Standard **PPO** trains a full-size Critic network $V_\phi(s)$ alongside the Actor. On one 96 GB GPU with 12K–24K sparse-reward trajectories, a Critic doubles static VRAM while struggling to predict outcomes ten turns out.

### 3.1 GRPO in two clean equations

**GRPO** eliminates the Critic completely. For one prompt $q$, roll out $G = 4$ full online trajectories $\{o_1, \dots, o_4\}$ inside ShopSimulator and use the **group mean** directly as the baseline:

$$
\mu_G = \frac{1}{G}\sum_{j=1}^{G} r_j, \qquad \hat{A}_i = r_i - \mu_G
$$

- $\mu_G$: empirical group average, replacing a full Critic model for free
- $\hat{A}_i > 0$: outperformed group average → boost this trajectory's actions
- $\hat{A}_i < 0$: underperformed group average → suppress this trajectory's actions

> **Crucial config choice**: we explicitly set `norm_adv_by_std_in_grpo: false` (matching **Dr. GRPO**). Dividing by $\sigma_G$ magnifies tiny noise (e.g., $-0.15$ vs. $-0.20$) into huge gradient shocks; raw mean-centering lets true $+1.0$ vs. $-1.0$ contrasts drive updates cleanly.

With assistant-only mask $m_{i,t} \in \{0, 1\}$, the Actor optimizes the clipped surrogate:

$$
\mathcal{L}_{\text{clip}}(\theta) = -\frac{1}{\sum_{i,t} m_{i,t}} \sum_{i=1}^{G} \sum_{t} m_{i,t} \min\Big(\rho_{i,t}(\theta)\,\hat{A}_i,\;\mathrm{clip}\big(\rho_{i,t}(\theta),\, 1-\epsilon,\, 1+\epsilon\big)\,\hat{A}_i\Big)
$$

- $\rho_{i,t}(\theta) = \frac{\pi_\theta(a_{i,t}\mid s_{i,t})}{\pi_{\theta_{\text{old}}}(a_{i,t}\mid s_{i,t})}$: new-to-old policy probability ratio
- $\mathrm{clip}(\cdot,\, 0.8,\, 1.2)$: trust-region tether keeping tool syntax intact
- Recovery runs add a $0.01$ low-variance KL anchor to the CPU-offloaded Mixed SFT reference so ordinary skills never drift

### 3.2 Three guardrails inside veRL's multi-turn loop

Extending veRL 0.8.0 via `ShoppingToolAgentLoop` enforces three runtime boundaries:

**(1)Coroutine-safe leases**

Blocking HTTP simulator calls run inside `asyncio.to_thread` + `asyncio.shield`, with per-rollout state isolated in Python `ContextVar` and released in `finally`.

**(2)Strict red/gray `response_mask`**

- Policy tool calls → `response_mask = 1` (receives RL gradients)
- Catalog JSON & guard errors → `response_mask = 0` (context only, zero gradients)

**(3)Three runaway brakes**

- Explicitly inject per-turn `max_tokens` (256 recovery / 512 upstream), fixing veRL 0.8.0's default omission
- Reject multi-call turns immediately (`parallel_tool_calls`)
- Check remaining 12K / 24K budget before every turn; mark overflows `infrastructure_invalid` instead of truncating

### 3.3 Zero-variance starvation and our veRL patch

When a prompt is already mastered, all four rollouts score `[+1, +1, +1, +1]` → $\hat{A} = [0, 0, 0, 0]$ (zero gradient!). And if one member flags `sampling_invalid`, keeping the other three corrupts $\mu_G$.

![Critic-free GRPO group advantage computation on the left and zero-variance / invalid group filtering via our veRL 0.8.0 dynamic sampling patch on the right.](/images/notes/shopping-rl/en/grpo-group-advantage.svg)

*Figure 4: Group advantages remove the Critic (left), while our SHA-256-verified veRL 0.8.0 dynamic sampling patch blocks saturated and invalid groups before optimization (right).*

Our **DAPO**-inspired patch to veRL 0.8.0 (iterated to V6):

- Admits only fully valid groups with $\max(r) - \min(r) > 10^{-8}$
- Retries up to 3 generation batches; otherwise logs `skipped_update` without touching weights
- Increments `global_steps` strictly on real optimizer updates, halting after 10 consecutive skips

On upstream ordinary shopping (100 steps, ~3–4 h on one RTX 6000), this lifted Final-200 from $60.5\%$ to **$62.0\%$** (mean reward $+0.4729 \to +0.5158$).

> **Curiosity hooks · worth searching next**
>
> 1. Read **Dr. GRPO** for the formal breakdown of length bias and std-normalization bias in vanilla GRPO.
> 2. Look up **DAPO** (ByteDance Seed, 2025) and John Schulman's **Approximating KL Divergence** ($k_3$ estimator).

---

## Chapter 4: Counterfactual budget recovery—encoding buy, switch, and abstain

To prove a policy reasons about price rather than memorizing cheap IDs, each source pair picks **two approved complete SKUs** (say Plan A at 19 yuan and Plan B at 12 yuan) and spawns three identical prompts changing **only the budget cap**:

- **Comfortable (`within`, e.g. 22 yuan)** → both fit; verify and buy either
- **Tight middle (`switch`, e.g. 15.5 yuan)** → A exceeds cap, B fits; suppress inertia and switch to B
- **Unaffordable (`neither`, e.g. 9.5 yuan)** → both exceed cap; verify **both concrete `selected_price` pages** before abstaining

The bank spans 44 train pairs (132 tasks), 12 dev pairs (36 tasks), and 20 strictly unseen blind pairs (60 tasks).

![Counterfactual three-budget split on one dual-SKU pair on the left and the eight-level approved-recovery-reward-v1 scale on the right.](/images/notes/shopping-rl/en/budget-recovery-tree.svg)

*Figure 5: Shifting only the budget cap splits one dual-SKU pair into buy, switch, and abstain regimes (left); the eight-tier scale puts overspending at $-1.0$ (right).*

Each episode tracks a live `checked` set of approved SKUs whose resolved `selected_price` the agent actually observed, driving **`approved-recovery-reward-v1`**:

- **Positive paths**: verified approved purchase **$+1.0$**; dual-verified abstention (`len(checked) == 2`) **$+0.8$**
- **Anti-shortcut gates**: unverified abstention **$-0.2$** (a full 1.0-point cliff below verified stop); false abstention **$-0.5$**
- **Severe violations**: loop/step/guard failure **$-0.7$**; unverified/incomplete checkout **$-0.8$**; unapproved SKU **$-0.9$**; **over-budget purchase $-1.0$**

> **Incentives flipped**: overspending ($-1.0$) now loses **1.8 full points** compared to honest dual-verified abstention ($+0.8$).

> **Curiosity hooks · worth searching next**
>
> 1. Remove `checked == 2` and ask: how many RL steps until the agent learns step-1 **Reward Hacking** abstention?
> 2. Look up **Contrast Sets** (Gardner et al., 2020) for minimal counterfactual probes.

---

## Chapter 5: Field log on a 96 GB GPU—infra traps and the V6 → V9 signal rescue

Real multi-turn RL on an RTX PRO 6000 (96 GB) looks far more like forensics than clean paper curves.

### 5.1 Four sneaky infrastructure traps cleared first

- **Trap 1 · Unresolved Ray env vars**: veRL 0.8.0 passed literal `${oc.env:...}` strings to workers → pre-resolved to literals in `train_grpo.py`.
- **Trap 2 · Multimodal `"proj"` collision**: FSDP LoRA export wrote short target `"proj"`, colliding with Qwen3.5's vision `patch_embed.proj` (`Conv3d`) → fixed by deriving all **284 exact module paths** (568 LoRA tensors) directly from saved weights.
- **Trap 3 · Silent base-only serving & BF16 rounding**: FSDP export puts an unmodified SFT copy at root and RL deltas inside `lora_adapter/`; worse, 20 steps at `lr = 1e-6` moved weights by L2 norm $5.03\times 10^{-4}$, vulnerable to BF16 rounding → switched eval to dynamic PEFT mounting with mandatory 568-tensor verification.
- **Trap 4 · EOS mismatch**: HF EOS was 248044 while Qwen3.5 `<|im_end|>` was 248046, making the model hallucinate fake user turns → stopped on `{248044, 248046}` and aligned `trace_target` columns across Ray workers.

### 5.2 V6 → V9: rescuing the vanished RL gradient

With infra fixed, **V6** ran 20 real updates (`lr = 1e-6`)—and scored **`+0.00pp`** on all three frozen ChatV5 panels. Opening `training_diagnostics.jsonl` exposed a four-act mystery:

**Act 1 · V6 recovery starvation**

- Out of 40 trained groups, ordinary tasks took 38 and recovery got **only 2 ($5\%$)**—with **zero `switch` groups**.

**Act 2 · V7 hard `1+1` quota stalled**

- Enforcing 1 ordinary + 1 recovery per update produced **only 1 update in 12 batches**: skipping a 3-batch window wiped already-valid recovery groups.

**Act 3 · V8 same-policy waiting exposed ordinary saturation**

- Retaining pending same-policy groups cut waste from 96 to 52 rollouts—yet **12 batches still gave 1 update**. Why? Out of 12 ordinary groups, **7 saturated at `[1, 1, 1, 1]`** and **4 were dropped as `reward_unverifiable`**.

**Turning point · 16-rollout local replay audit**

Replaying those 4 dropped ordinary tasks revealed that out of 6 anomalous rollouts, only 3 were true unselected-price cases—**2 were guard halts and 1 stopped prematurely without finishing**. Real policy failures that should have produced strong negative advantages were being thrown out alongside infra errors!

**Act 4 · V9 three-pronged surgical fix**

1. **Nonblocking family preference (`PATCH_V6`)**: prefer `1+1` when both exist, but admit `0+2` / `2+0` immediately rather than deadlocking on saturated ordinary tasks.
2. **Map ordinary policy failures to valid `0.0`** (`SHOPPING_NATIVE_POLICY_FAILURE_AS_ZERO`): generate crisp negative contrast while still dropping true `reward_unverifiable` and infra errors.
3. **Calibrate LoRA RL LR**: raise `lr` from `1e-6` to **`1e-5`** for 40 updates (52–59 min, 52.4–54.6 GiB peak VRAM).

Results jumped immediately:

- Recovery gradient share rose from **$5\%$** to **$45.0\%$–$51.3\%$**
- **Blind-60**: V9 (seed 42) climbed to **$86.7\%$ / $90.0\%$** (over-budget 8/8 → 1/1); independent seed 43 hit **$88.3\%$ / $95.0\%$** with **0/0** over-budget buys while holding Final-200 at **$66.5\%$** (133/200)
- **Ablations confirmed causality**: reverting to FIFO dropped recovery share to $15\%$ and brought back 4/5 Blind-60 over-budget buys; turning off policy-zero slowed sampling and trailed full V9

> **Curiosity hooks · worth searching next**
>
> 1. How does zero-variance filtering turn multi-task RL into an implicit **Online Curriculum**?
> 2. Why do LoRA RL runs need ~10× larger learning rates than full-FT RL? Look up *LoRA Without Regret* (Thinking Machines Lab).

---

## Chapter 6: The V10 leap—Epistemic-State GiGPO

One splinter lingered in V9 (seed 42): Final-200 `repeat_loop` rose from 1 under Mixed SFT to **6**.

The culprit is **temporal credit assignment**: vanilla GRPO broadcasts one flat scalar $A_{\text{episode}}$ across every turn of an 8-step run, rewarding aimless middle detours identically to the decisive final switch.

![V6-to-V9 RL signal rescue on the left and V10 Epistemic-State Anchor GiGPO turn-level credit assignment on the right.](/images/notes/shopping-rl/en/signal-repair-and-gigpo.svg)

*Figure 6: Reconnecting gradient flow from V6 to V9 (left), then replacing flat episode broadcast with V10 Epistemic-State GiGPO turn-level credit assignment (right).*

Instead of training a heavy Process Reward Model, **V10** upgrades V9 with **GiGPO** (NeurIPS 2025) plus domain-specific **Epistemic-State Anchors**:

$$
s_t^* = \mathrm{Hash}\big(\text{visible page state},\; \text{candidate prices verified up to turn } t\big)
$$

Standing on the 19-yuan page *after* checking the 12-yuan option is a completely different epistemic state from standing there *before* checking it.

Whenever $\ge 2$ rollouts share an anchor $s^*$, V10 builds an inner step group ($\gamma = 0.95$) and adds the step advantage directly onto the episode advantage:

$$
A_{\text{total}}(t) = A_{\text{episode}} + w_{\text{step}} \cdot A_{\text{step}}\big(s_t^*,\; \gamma = 0.95\big)
$$

- **Coverage & speed**: 2,017 turns, 0 alignment mismatches, 80 step-0 + 264 deep anchors (**$65.8\%$ turn coverage**), adding just **11.29 ms** per update
- **Blind-60**: new project high **$90.0\%$** (54/60, **+11.7pp** over Mixed SFT) on home, **$91.7\%$** on checkout, **0/0** over-budget
- **Dev & Final-200**: recovery36-home hit **$88.9\%$** (32/36), old24-home climbed to **$83.3\%$** (20/24), and Final-200 returned to **$66.0\%$** while **`repeat_loop` dropped from 6 to 0**

> **Curiosity hooks · worth searching next**
>
> 1. Read **GiGPO** (`arXiv:2505.10978`) and compare raw-state hashing against our verified-price epistemic extension.
> 2. Look up **Belief States / Information States** in POMDPs, and compare **GiGPO vs. PRM vs. MCTS** for multi-turn credit assignment.

---

## Chapter 7: Zero leakage and honest evaluation

Four guardrails keep every number auditable:

- **Strict data closure**: cleaned 2 leaked SFT-dev IDs out of upstream GRPO, excluded all **366 protected source IDs** (final pool: **997 ordinary + 132 recovery = 1,129**), verified **Blind-60** across 20 unseen leaf categories for **zero `task_id` and zero `asin` overlap**, and cleaned 81 defective tasks from **Final-200 Clean** (protected by `blind_guard.py`).
- **Frozen ChatV5 protocol**: identical HF+PEFT server, 12K window, greedy $T=0$, single attempt, mandatory 568-tensor check, separate panel reporting, and source-clustered paired bootstrap.
- **Anti-leakage two-stage LLM Judge (upstream)**: Stage 1 (V4 Flash) selects code-extracted rubric items with verbatim `query_quote` citations; Stage 2 (V4 Pro) is strictly blind to Gold SKUs, Reward v3, and rival models, grading 5 independent 0/1/2 dimensions with no overall score and keeping failed runs as `not_judged` inside the **fixed 200 denominator**.

> **An honest scientific boundary**: on explicit two-SKU recovery templates, a pure CPU rule script using the exact same public pages scores 36/36 on dev and 60/60 on Blind-60. The real contribution here is an **auditable RL signal-diagnostics workflow** and **critic-free epistemic credit assignment** in 12K partially observable tool loops—ready for scaling to Qwen3.5-9B and open-catalog shopping without candidate lists.

---

## Closing map: five beats to remember

- **Pretraining** gives fluency without tool discipline ($0.0\%$)
- **Action-only LoRA SFT** teaches navigation yet breeds **purchase inertia** ($60.5\%$)
- **Multi-turn GRPO + counterfactual rewards** drop the Critic and teach respect for budget lines
- **V6→V9 debugging** proves real RL lives or dies on signal flow, saturation handling, and precision ($88.3\%$ / $95.0\%$)
- **V10 Epistemic-State GiGPO** pushes credit assignment down to shared checkpoints, hitting **$90.0\%$** blind accuracy with **0** repeat loops

Revisit [full fine-tuning](/en/notes/full-fine-tuning/) or [LoRA & QLoRA](/en/notes/lora/) for parameter mechanics, or jump into the **Dr. GRPO**, **DAPO**, and **GiGPO** papers from the curiosity hooks above.
