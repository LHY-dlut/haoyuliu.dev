---
title: "LLM Post-Training: From Instruction Tuning to Agents"
description: Pretraining builds raw capability; post-training shapes how a model uses it. Using Qwen3 as a concrete thread, connect SFT, RLHF, DPO, GRPO, distillation, and agent training with clear math and four diagrams.
date: 2026-12-29
lang: en
translationKey: post-training
series: Large language models
study: true
---

Send the prompt *"Give me an everyday analogy for quantum entanglement"* to a freshly pretrained base model, and it may happily reply: *"2. Now explain special relativity in 200 words. 3. Which of the following statements is true..."*

It is not being stubborn—it is simply doing the only job it was trained for: **continuing text**. Pretraining (such as [Qwen3](https://arxiv.org/abs/2505.09388) reading 36 trillion tokens of web text, code, and multilingual data) optimizes next-token prediction. The model already absorbs vast knowledge, yet to a base model your prompt looks just like Question 1 on a worksheet, and the most natural continuation is Question 2.

**Pretraining builds capability; post-training teaches the model how to use it.** Rather than re-teaching the world from scratch, post-training reshapes probability mass over possible continuations—turning a text completer into an assistant that follows instructions, matches human preferences, solves hard problems, and calls external tools.

The post-training literature is crowded with acronyms—SFT, RLHF, PPO, DPO, RLAIF, RLVR, GRPO, distillation, agents—yet every method sits on two simple axes: **who generates the answer, and who judges its quality?**

![The four-stage post-training pipeline in Qwen3: from a 36T-token base through Long-CoT cold start SFT, Reasoning RL (GRPO), Thinking Mode Fusion SFT, and General RL for preferences and agents.](/images/notes/post-training/en/post-training-map.svg)

*Fig. 1 Qwen3's flagship four-stage post-training pipeline. Gray stages focus on supervised imitation; red stages rely on RL exploration and reward signals.*

Using flagship Qwen3 models (such as Qwen3-235B-A22B and Qwen3-32B) as a concrete map makes the whole pipeline click: Stage 1 establishes reasoning structure with Long-CoT cold-start SFT; Stage 2 sharpens logic via Reasoning RL with verifiable rewards; Stage 3 fuses deep reasoning (`/think`) and quick responses (`/no_think`) into one model via continual SFT; and Stage 4 runs General RL across human preferences, formatting, and agentic tool use. Meanwhile, smaller dense and MoE models inherit those skills through Strong-to-Weak Distillation.

Following that real-world pipeline, let us walk through the math, intuition, and trade-offs of each stage in one sitting.

## 1 Supervised Fine-Tuning (SFT): Teaching the Model How to Answer

The most direct way to show a base model *"this is a user prompt, now reply, and stop when done"* is to hand it curated dialogue demonstrations. That is **Supervised Fine-Tuning (SFT)**.

The full chat template—user prompt and all—goes into the forward pass, while cross-entropy loss is computed strictly over the assistant's target tokens (non-assistant positions are typically masked with `-100` in the labels). Writing the supervised positions as $T$, the prompt as $x$, and the target reply as $y$, SFT minimizes mean negative log-likelihood:

$$
\mathcal L_{\rm SFT}(\theta)=-\frac{1}{|T|}\sum_{t\in T}\log p_\theta(y_t\mid x,y_{<t})
$$

The update rule is straightforward: the lower the probability the model assigns to a demonstrated token, the larger the loss, nudging weights toward higher likelihood on the target sequence (for token-shift mechanics, gradients, and VRAM accounting, see [What changes in full fine-tuning?](/en/notes/full-fine-tuning/) and [LoRA and QLoRA](/en/notes/lora/)).

In Qwen3, SFT carries two distinct jobs:

- **Stage 1 (Long-CoT Cold Start)**: Fine-tuning on curated math, code, and logic trajectories teaches the model how to lay out structured multi-step reasoning before RL begins.
- **Stage 3 (Thinking Mode Fusion)**: Once Reasoning RL has built deep thinking skills, continual SFT mixes `/think` and `/no_think` demonstrations so a single checkpoint can toggle seamlessly between extended reasoning and fast replies—and even obey a thinking budget.

SFT excels at establishing dialogue structure and tone, yet its limits are clear: writing gold answers by hand is expensive, open-ended prompts rarely have a single canonical answer, and imitation is uncritical—if a demonstration contains subtle mistakes, SFT copies them faithfully. Even more fundamentally, SFT shows what good answers look like without explicitly penalizing specific failure modes.

## 2 Preference Learning: From Writing Answers to Picking Winners

Writing a great essay from scratch is hard; looking at two drafts and pointing to the better one is far easier. Preference learning separates **generation** from **evaluation**, lowering the human annotation bar dramatically.

### RLHF: Train a Judge, Then Optimize on a Leash

Classic **Reinforcement Learning from Human Feedback (RLHF)** proceeds in two stages. First, sample candidate replies for a prompt $x$, ask annotators to label the winner $y_w$ and loser $y_l$, and fit a scalar **reward model (RM)** $r_\phi$ via the Bradley–Terry preference loss:

$$
\mathcal L_{\rm RM}(\phi)=-\log\sigma\!\bigl(r_\phi(x,y_w)-r_\phi(x,y_l)\bigr)
$$

where $\sigma(z)=1/(1+e^{-z})$. Tied scores predict a 50% win probability; wider positive margins push the predicted probability toward 1.

Second, let the policy $\pi_\theta$ generate answers online and optimize for higher RM scores. Left unchecked, however, the policy soon discovers quirks in the judge—padding responses with polished prose, flattering tone, or confident-sounding nonsense. That failure mode is **reward hacking**.

To keep the policy from drifting off the rails, RLHF adds a KL divergence penalty tying $\pi_\theta$ back to the frozen SFT reference $\pi_{\rm ref}$:

$$
\max_\theta\;\mathbb E_{y\sim\pi_\theta(\cdot\mid x)}\!\left[r_\phi(x,y)-\beta\,D_{\rm KL}\!\bigl(\pi_\theta(\cdot\mid x)\,\Vert\,\pi_{\rm ref}(\cdot\mid x)\bigr)\right]
$$

In **Proximal Policy Optimization (PPO)**, a learned value network (the critic) supplies a baseline to estimate per-step advantages $A_t$, while clipping the probability ratio $\rho_t=\pi_\theta(a_t\mid h_t)/\pi_{\rm old}(a_t\mid h_t)$ inside $[1-\epsilon, 1+\epsilon]$ prevents destabilizing jumps:

$$
J_{\rm clip}=\min\bigl(\rho_t A_t,\;\operatorname{clip}(\rho_t,1-\epsilon,1+\epsilon)\,A_t\bigr)
$$

### DPO and Constitutional AI: Shorter Pipelines, Shared Blind Spots

Standard RLHF is heavy to orchestrate—juggling policy, reference, reward, and critic models at once. **Direct Preference Optimization (DPO)** exploits the closed-form relationship between the KL-regularized optimal policy and its implicit reward, substituting it straight into the Bradley–Terry loss so both the separate RM and online PPO loop disappear:

$$
\mathcal L_{\rm DPO}(\theta)=-\log\sigma\!\left(\beta\log\frac{\pi_\theta(y_w\mid x)}{\pi_{\rm ref}(y_w\mid x)}-\beta\log\frac{\pi_\theta(y_l\mid x)}{\pi_{\rm ref}(y_l\mid x)}\right)
$$

Intuitively, DPO widens the log-probability margin of $y_w$ over $y_l$ relative to the frozen reference. The trade-off is off-policy coverage: if the deployed policy wanders into states absent from the static preference dataset, offline pairs cannot show it how to recover.

To scale feedback further, **Constitutional AI** and **RLAIF** replace part of human labeling with explicit principles and AI judges that critique, revise, or rank outputs. Yet neither human nor AI judges escape one core vulnerability: on hard questions, a smooth, confident-looking answer can still fool the judge into rewarding surface polish over truth.

![Comparison of RLHF (PPO), DPO, and RLVR (GRPO) across who generates answers, who judges them, and the update mechanism and trade-offs.](/images/notes/post-training/en/preference-vs-rlvr.svg)

*Fig. 2 Comparing the three major optimization families. Subjective judges handle open-ended quality but risk reward hacking; programmatic verifiers are reliable within objectively checkable domains.*

## 3 Verifiable Rewards (RLVR) and GRPO: Eliciting Deep Reasoning

Whenever a task admits an objective check—does a math derivation match the exact answer, does generated code pass the test suite?—we can replace subjective judges with a deterministic verifier. That is **Reinforcement Learning with Verifiable Rewards (RLVR)**.

### How GRPO Drops the Critic

A workhorse algorithm for RLVR is **GRPO** (Group Relative Policy Optimization). Instead of training a separate critic network, GRPO samples a group of $G$ rollouts for the same prompt, grades each with the verifier ($r_1,\ldots,r_G$), and measures every rollout against its own group mean:

$$
A_i=\frac{r_i-\bar r}{\sigma_r+\epsilon}
$$

(Several modern variants—such as Dr. GRPO and my [shopping agent experiments](/en/notes/shopping-rl/)—drop the standard-deviation denominator and use plain centering $A_i=r_i-\bar r$ to preserve absolute reward scale.)

Feeding $A_i$ into the clipped PPO surrogate (with optional KL regularization) removes critic memory and training overhead. The catch is signal degeneracy: **if all $G$ rollouts succeed or all $G$ fail, every centered advantage is identically zero.** Effective RLVR therefore hinges on curating prompts in the Goldilocks zone where the current policy sometimes succeeds and sometimes fails.

### Qwen3 Stage 2: Emergent Reasoning Still Needs SFT Polish

Models like OpenAI o1 and DeepSeek-R1 demonstrated that outcome-only RLVR can spontaneously lengthen chains of thought and elicit self-checking behaviors (*"wait, let me verify that step"*).

In **Qwen3 Stage 2 (Reasoning RL)**, the team ran GRPO on roughly 3,995 curated hard query–verifier pairs with large batch sizes and careful entropy control to keep exploration healthy without collapsing early.

Yet raw RL-evolved reasoning traces often read like messy scratchpads—verbose, repetitive, or mixing languages mid-sentence. Reasoning capability and readable presentation are separate properties, which is why Stage 1 cold-start SFT sets clean habits up front and Stage 3 mode-fusion SFT brings thinking and direct answers back into a clean, controllable format.

## 4 Distillation: Lending a Small Model a Large Model's Search Space

Reinforcement learning carries a harsh limitation: it can only **reinforce solutions the policy manages to discover on its own**. If a 1.7B or 4B model fails a hard math problem 100 times out of 100, every group advantage is zero and RL stalls completely.

**Distillation** breaks that ceiling by letting a stronger teacher explore first. In **rejection sampling**, the teacher generates many candidate solutions, a verifier filters out wrong attempts, and the surviving trajectories become SFT targets for the student.

For reasoning models, however, offline imitation alone can still stumble at inference time: one stray token halfway through a long derivation pushes the student off the teacher's distribution, triggering compounding errors or repetition loops.

![Qwen3 Strong-to-Weak Distillation: off-policy rejection sampling expands the student's solution space, followed by on-policy KL alignment to stabilize self-generated rollouts.](/images/notes/post-training/en/strong-to-weak-distillation.svg)

*Fig. 3 Strong-to-weak distillation in Qwen3. Lightweight models inherit reasoning and mode switching at a fraction of the compute cost of full four-stage RL.*

Qwen3's **Strong-to-Weak Distillation** solves this in two sequential phases, transferring capabilities from flagship teachers (Qwen3-235B-A22B and Qwen3-32B) into 0.6B–14B dense models and 30B-A3B MoE:

1. **Off-policy distillation**: Train the student via SFT on filtered `/think` and `/no_think` teacher outputs, importing reasoning strategies and mode-switching conventions the student could not uncover alone.
2. **On-policy distillation**: Let the student **roll out its own trajectories**, ask the teacher for next-token distributions along those student-generated prefixes, and minimize KL divergence to keep the student aligned:

$$
\mathcal L_{\rm on\text{-}policy}(\theta)=\mathbb E_{y\sim\pi_\theta(\cdot\mid x)}\!\left[\sum_t D_{\rm KL}\!\bigl(\pi_{\rm teacher}(\cdot\mid x,y_{<t})\,\Vert\,\pi_\theta(\cdot\mid x,y_{<t})\bigr)\right]
$$

(Implementations may choose forward or reverse KL depending on the trade-off between mode covering and sharpness.) Think of it as handing a student clean worked solutions first, then watching them solve new problems live and correcting each misstep as it happens—expanding capability while taming exposure bias.

## 5 Tool Use and Agents: Moving From Answers to Actions

Everything up to this point still happens inside a pure text box. Letting a model check live weather, edit files, run unit tests, or buy items in a store brings the outside world into the loop.

The first step is **tool use**: the model emits a strictly formatted call (function name and structured arguments), an external executor runs it, and the output returns as fresh context. One malformed bracket breaks execution, so format reliability is table stakes.

An **agent** closes the loop across multiple turns—**think → call tool → observe result → decide next action**. In **Qwen3 Stage 4 (General RL)**, the team combines rule-based checks, reference-guided judges, and preference scores across more than 20 general and tool-use domains so the model can interleave internal reasoning traces with live tool execution.

![Multi-turn Action–Observation loop for agents alongside the credit assignment bottleneck when only a single terminal reward propagates across many steps.](/images/notes/post-training/en/agent-credit-assignment.svg)

*Fig. 4 In multi-turn trajectories, only assistant-generated tokens receive policy gradients—yet a single terminal score blurs which earlier step actually caused failure.*

Once tasks span dozens of turns, the core bottleneck shifts from getting a single answer right to **credit assignment**. Denoting history by $h_t$ and the set of assistant-generated action positions by $M$ (store pages, search snippets, and terminal errors stay masked out of the loss while conditioning later steps), the multi-turn policy gradient takes the form:

$$
\nabla_\theta J(\theta)=\mathbb E_\tau\!\left[\sum_{t\in M}\nabla_\theta\log\pi_\theta(a_t\mid h_t)\,A_t\right]
$$

All the difficulty sits inside $A_t$. Suppose a coding or shopping agent takes thirty steps and fails the final check with reward $r=-1$. Broadcasting that single negative advantage uniformly across all thirty turns punishes valid early searches right alongside the single mistake (say, a bad edit on step 3) that actually broke the run.

That is why multi-turn agent training hinges on sharper attribution—whether through anchor-based step comparisons like GiGPO or process reward models (PRMs)—alongside clean, hack-resistant verifiers. For a concrete walkthrough of rollout bugs, KL choices, and step-level credit in a live tool simulator, see [When should a shopping agent walk away?](/en/notes/shopping-rl/).

## The Signal Sets the Ceiling

Zooming back out, no single post-training recipe does everything; real models assemble a pipeline where each stage solves a distinct gap:

- **SFT** builds conversational structure, instruction following, and clean stopping habits.
- **RLHF, DPO, and RLAIF** align style, helpfulness, and safety with preference signals.
- **RLVR (GRPO)** pushes objective reasoning in math and code via programmatic checks.
- **Distillation** transfers a stronger teacher's search space to smaller models and stabilizes their rollouts.
- **Tool and agent RL** turns language generation into multi-step action, confronting long-horizon credit assignment.

Beneath all the algorithm names lies one rule: **a model optimizes whatever signal actually grades it.** If a judge favors eloquent fluff, the policy learns to sound right rather than be right; if a verifier leaves loopholes, the policy finds them. Post-training unlocks pretraining's potential only to the extent that its training signals faithfully represent the task we truly care about.

## Further reading

- [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388): full details on the four-stage post-training pipeline, GRPO entropy regulation, and strong-to-weak distillation.
- [What changes in full fine-tuning?](/en/notes/full-fine-tuning/): from cross-entropy and label shifting to AdamW, mixed precision, and ZeRO memory budgets.
- [LoRA and QLoRA in two small matrices](/en/notes/lora/): low-rank geometry, initialization gradient flow, and 4-bit quantization mechanics.
- [When should a shopping agent walk away?](/en/notes/shopping-rl/): PPO, GAE, GRPO, DPO, and step-level credit assignment inside a real multi-turn tool environment.
