---
title: "From Completing a Worksheet to Taking Action: LLM Post-Training"
description: Pretraining stores knowledge; post-training teaches a model how to answer, when to stop, and when to reach for a tool. Following Qwen3's four-stage pipeline across SFT, RLHF, DPO, GRPO, distillation, and agents.
date: 2026-12-29
lang: en
translationKey: post-training
series: Large language models
study: true
---

Send the prompt *"Give me an everyday analogy for quantum entanglement"* to a freshly pretrained base model, and it may keep writing:

*"2. Now explain special relativity in 200 words. 3. Which of the following statements is true..."*

It is not being stubborn. It is doing the only job pretraining taught it: **continuing text**. During pretraining—such as [Qwen3](https://arxiv.org/abs/2505.09388) reading 36 trillion tokens of web text, code, and multilingual corpora—the objective is next-token prediction. The facts are already inside the weights, yet to a base model your prompt looks like Question 1 on a worksheet, and the natural next line is Question 2.

**Pretraining builds capability; post-training teaches the model how to use it.** Rather than re-teaching the world from scratch, post-training shifts probability mass over possible continuations—turning a text completer into an assistant that knows when to reply, when to stop, how to reason, and when to call external tools.

The terminology is dense—SFT, RLHF, PPO, DPO, RLAIF, RLVR, GRPO, distillation, agents—yet lay them side by side and only two questions separate them: **who generates the answer, and who judges it?**

![Evolution of model behavior across Qwen3's four-stage post-training pipeline—from worksheet continuation to long-CoT reasoning, mode switching, and tool loops—alongside Strong-to-Weak Distillation.](/images/notes/post-training/en/post-training-map.svg)

*Fig. 1 Qwen3's flagship four-stage post-training pipeline. Above the rail: how the model's output shifts at each stage. Below: Strong-to-Weak Distillation for smaller models.*

Trace flagship Qwen3 models (Qwen3-235B-A22B and Qwen3-32B) from left to right and the sequence becomes concrete. Stage 1 establishes long-CoT structure via cold-start SFT. Stage 2 sharpens logic with Reasoning RL on verifiable rewards. Stage 3 merges extended thinking (`/think`) and quick replies (`/no_think`) into one checkpoint through mode-fusion SFT. Stage 4 runs General RL over preferences, formatting, and tool use. Smaller dense and MoE models branch off into Strong-to-Weak Distillation to inherit those behaviors at lower cost.

Walk through each stage in order, keeping the math, intuition, and failure modes in view.

## 1 Supervised Fine-Tuning (SFT): Learning When to Stop

To show a base model *"that was the user's question, this is your reply, and here is where you stop,"* start by handing it curated dialogue demonstrations. That is **Supervised Fine-Tuning (SFT)**.

Return to the entanglement prompt. The entire chat template—user prompt included—enters the forward pass, while cross-entropy loss is computed only over the assistant's target tokens (prompt and template tokens are masked with `-100`). Writing the supervised positions as $T$, the prompt as $x$, and the target reply as $y$, SFT minimizes mean negative log-likelihood:

$$
\mathcal L_{\rm SFT}(\theta)=-\frac{1}{|T|}\sum_{t\in T}\log p_\theta(y_t\mid x,y_{<t})
$$

The mechanism is plain: whenever the model assigns low probability to a demonstrated token—including the end-of-turn stop token—the loss grows and backprop pushes weights to raise it (for token-shift mechanics, gradients, and VRAM accounting, see [What changes in full fine-tuning?](/en/notes/full-fine-tuning/) and [LoRA and QLoRA](/en/notes/lora/)).

In Qwen3, SFT does two distinct jobs:

- **Stage 1 (Long-CoT Cold Start)**: Curated math, code, and logic trajectories teach the model to lay out multi-step reasoning before RL begins.
- **Stage 3 (Thinking Mode Fusion)**: After Reasoning RL builds deep thinking habits, continual SFT mixes `/think` and `/no_think` demonstrations so one checkpoint handles both extended derivations and brief replies, and respects a thinking budget.

SFT is reliable for format and tone, yet its boundaries show quickly. Hand-written demonstrations are costly; open-ended questions rarely have one gold answer; and imitation is uncritical—if a demonstration contains a quiet mistake, SFT copies it faithfully. Worse, it shows what good answers look like without explicitly pushing down bad ones.

## 2 Preference Learning: Picking Between Two Drafts

Stay with the entanglement prompt and put two candidate analogies side by side. One is plain and accurate: split a pair of gloves into two sealed boxes—opening one and seeing the left glove tells you the distant box holds the right, while noting that no signal travels faster than light. The other is polished and lyrical, yet casually describes entanglement as instant communication.

Writing the better draft from scratch takes effort; pointing to it between two drafts is easy. Preference learning splits **generation** from **judgment**, cutting annotation cost.

### RLHF: Fit a Judge, Keep the Policy on a Leash

Classic **Reinforcement Learning from Human Feedback (RLHF)** runs in two steps. First, sample candidate replies for a prompt $x$, have annotators label winner $y_w$ and loser $y_l$, and train a scalar **reward model (RM)** $r_\phi$ with the Bradley–Terry preference loss:

$$
\mathcal L_{\rm RM}(\phi)=-\log\sigma\!\bigl(r_\phi(x,y_w)-r_\phi(x,y_l)\bigr)
$$

where $\sigma(z)=1/(1+e^{-z})$. Equal scores predict a 50% win rate; wider positive margins push the prediction toward 1.

Second, let the policy $\pi_\theta$ sample replies online and maximize expected RM score. Left unconstrained, the policy soon exploits the judge's quirks—padding length, piling on flattering phrasing, or stating falsehoods with confidence. That is **reward hacking**.

To hold the policy near its SFT starting point $\pi_{\rm ref}$, RLHF adds a KL penalty:

$$
\max_\theta\;\mathbb E_{y\sim\pi_\theta(\cdot\mid x)}\!\left[r_\phi(x,y)-\beta\,D_{\rm KL}\!\bigl(\pi_\theta(\cdot\mid x)\,\Vert\,\pi_{\rm ref}(\cdot\mid x)\bigr)\right]
$$

In **Proximal Policy Optimization (PPO)**, a learned critic estimates a baseline to compute per-step advantages $A_t$. Writing $a_t$ for the token chosen at step $t$ and $h_t$ for the preceding prefix, PPO clips the probability ratio $\rho_t=\pi_\theta(a_t\mid h_t)/\pi_{\rm old}(a_t\mid h_t)$ inside $[1-\epsilon, 1+\epsilon]$ so no single step wrecks the policy:

$$
J_{\rm clip}=\min\bigl(\rho_t A_t,\;\operatorname{clip}(\rho_t,1-\epsilon,1+\epsilon)\,A_t\bigr)
$$

### DPO and Constitutional AI: Fewer Moving Parts, Same Blind Spots

Full RLHF keeps policy, reference, reward, and critic models alive together. **Direct Preference Optimization (DPO)** shortens that chain. Under the KL-regularized objective above, the optimal policy $\pi^*$ and its implicit reward satisfy a closed-form identity:

$$
r(x,y)=\beta\log\frac{\pi^*(y\mid x)}{\pi_{\rm ref}(y\mid x)}+\beta\log Z(x)
$$

When we take the difference $r(x,y_w)-r(x,y_l)$, the intractable partition term $\beta\log Z(x)$ cancels out. Substituting back into Bradley–Terry removes both the separate RM and the online PPO loop:

$$
\mathcal L_{\rm DPO}(\theta)=-\log\sigma\!\left(\beta\log\frac{\pi_\theta(y_w\mid x)}{\pi_{\rm ref}(y_w\mid x)}-\beta\log\frac{\pi_\theta(y_l\mid x)}{\pi_{\rm ref}(y_l\mid x)}\right)
$$

Measured against the frozen reference, DPO pulls up the log-probability of $y_w$ and pushes down $y_l$. The trade-off is off-policy coverage: if the deployed model wanders into prefixes absent from the static pairs, offline data cannot show it how to recover.

To scale feedback further, **Constitutional AI** and **RLAIF** write down explicit principles and ask AI judges to critique or rank outputs. Still, neither human nor AI judges escape one weakness: on difficult prompts, fluent confidence can still outscore quiet accuracy.

![Three small mathematical views comparing DPO's log-odds tug-of-war, PPO's clipped probability-ratio plateau, and GRPO's group-mean baseline with zero-variance collapse.](/images/notes/post-training/en/preference-vs-rlvr.svg)

*Fig. 2 Geometric intuition for three optimization families. DPO widens the winner–loser log-odds gap, PPO flattens oversized ratio steps, and GRPO centers rewards on the group mean—vanishing when all rollouts tie.*

## 3 Verifiable Rewards (RLVR) and GRPO: Replacing the Judge With Code

No script can grade a metaphor for quantum entanglement, so open-ended writing still leans on preference signals. In math, code, and formal logic, however, a deterministic program can check whether the final value matches or whether the test suite passes. That is **Reinforcement Learning with Verifiable Rewards (RLVR)**.

### How GRPO Drops the Critic

A standard choice for RLVR is **GRPO** (Group Relative Policy Optimization). Instead of training a critic network, GRPO samples a group of $G$ replies to the same prompt, grades each with the verifier ($r_1,\ldots,r_G$), and centers every rollout against its own group mean $\bar r$:

$$
A_i=\frac{r_i-\bar r}{\sigma_r+\delta}
$$

where $\delta$ is a small constant preventing division by zero. (Variants such as Dr. GRPO and my [shopping agent experiments](/en/notes/shopping-rl/) drop the standard-deviation denominator and use $A_i=r_i-\bar r$ to preserve absolute reward scale across prompts.)

Plugging $A_i$ into the clipped PPO surrogate (with optional KL penalty) removes critic memory and overhead. The boundary condition is strict: **if all $G$ rollouts pass or all $G$ fail, every centered advantage is zero and the group yields no gradient.** RLVR therefore depends on prompt difficulty sitting in the band where the current policy sometimes succeeds and sometimes misses.

### Qwen3 Stage 2: Long Reasoning Still Needs SFT to Settle

OpenAI o1 and DeepSeek-R1 showed that outcome-only RLVR can lengthen reasoning chains on its own and elicit self-checking (*"wait, let me verify that step"*).

In **Qwen3 Stage 2 (Reasoning RL)**, the team ran GRPO over roughly 3,995 curated hard query–verifier pairs with large batches and entropy regulation so exploration stayed open rather than collapsing onto one narrow habit.

Raw RL traces, however, often read like a tangled scratchpad—wordy, circuitous, or switching languages mid-thought. Solving hard problems and writing readable answers are two different skills, which is why Stage 1 cold-start SFT sets habits early and Stage 3 mode-fusion SFT brings thinking and brief replies back into predictable shape.

## 4 Distillation: Borrowing a Larger Model's Horizon

Picture a hard math problem where a 1.7B or 4B model fails 100 times out of 100. Every GRPO group has zero advantage, and RL stays frozen—because reinforcement learning can only amplify solutions the policy manages to stumble across on its own.

**Distillation** widens that horizon by letting a stronger teacher explore first. In **rejection sampling**, the teacher generates many candidate solutions, a verifier discards the wrong ones, and the surviving trajectories become SFT targets for the student.

For long-CoT models, offline imitation alone remains fragile at inference time: one stray token halfway through a derivation pushes the student off the teacher's path, where errors snowball or turn into repetition loops.

![Qwen3 Strong-to-Weak Distillation: contour rings showing the teacher extending past the student's search radius (off-policy), paired with token-by-token teacher-logit corrections pulling a drifting student path back (on-policy).](/images/notes/post-training/en/strong-to-weak-distillation.svg)

*Fig. 3 Strong-to-weak distillation in Qwen3. Off-policy SFT expands reachable solutions; on-policy KL nudges the student back along its own rollouts.*

Qwen3's **Strong-to-Weak Distillation** pairs both phases to transfer flagship teachers (Qwen3-235B-A22B and Qwen3-32B) into 0.6B–14B dense models and 30B-A3B MoE:

1. **Off-policy distillation**: Train the student with SFT on filtered `/think` and `/no_think` teacher outputs, importing reasoning paths and mode switching the student could not discover alone.
2. **On-policy distillation**: Let the student **roll out its own trajectories**, query the teacher's next-token distribution at every student-generated prefix, and minimize KL divergence step by step:

$$
\mathcal L_{\rm on\text{-}policy}(\theta)=\mathbb E_{y\sim\pi_\theta(\cdot\mid x)}\!\left[\sum_t D_{\rm KL}\!\bigl(\pi_{\rm teacher}(\cdot\mid x,y_{<t})\,\Vert\,\pi_\theta(\cdot\mid x,y_{<t})\bigr)\right]
$$

Implementations trade off forward KL (mode covering, capturing the teacher's breadth) against reverse KL (mode seeking, hugging the teacher's sharpest peak). Taken together, it is like handing a student worked notes first, then watching them solve new problems live and correcting each drift as it happens.

## 5 Tool Use and Agents: Stepping Outside the Text Box

Everything so far lives inside a text window. Checking live weather, editing files, running unit tests, or shopping in a store brings an external environment into the loop.

The first step is **tool use**: the model emits a strictly formatted call (function name and structured arguments), an external executor runs it, and the return payload comes back as context. One misplaced bracket breaks execution, so format discipline is non-negotiable.

An **agent** runs that exchange in a loop—think, call a tool, inspect the output, choose the next move. In **Qwen3 Stage 4 (General RL)**, rule-based checks, reference-guided judges, and preference scores span more than twenty general and tool-use domains so the model can interleave internal reasoning with live actions.

![A five-step slice of an agent trajectory with alternating inked assistant actions and hatched masked tool outputs, contrasting blurred terminal blame against pinning the single boundary bug at step 3.](/images/notes/post-training/en/agent-credit-assignment.svg)

*Fig. 4 A five-step slice of a multi-turn run. Tool outputs stay masked out of the loss; a single terminal penalty blurs blame across good early steps instead of isolating step 3.*

Once runs stretch across dozens of turns, the bottleneck shifts from answering a prompt to **credit assignment**. Writing $h_t$ for history and $M$ for assistant-generated action positions—web pages, search snippets, and terminal errors stay masked out of the loss while conditioning later steps—the multi-turn policy gradient is:

$$
\nabla_\theta J(\theta)=\mathbb E_\tau\!\left[\sum_{t\in M}\nabla_\theta\log\pi_\theta(a_t\mid h_t)\,A_t\right]
$$

All the trouble sits in $A_t$. Suppose a coding agent runs for thirty steps (Fig. 4 zooms into a five-step slice), fails the final test, and receives one terminal score $r=-1$. Spreading that single penalty uniformly across every turn punishes useful early searches right beside the one mistake—a dropped boundary check at step 3—that broke the run.

That is why multi-turn agent training relies on sharper attribution—anchor-based step comparisons such as GiGPO or process reward models (PRMs)—alongside hack-resistant verifiers. For a full walkthrough of rollout failures, KL choices, and step-level credit inside a live tool simulator, see [When should a shopping agent walk away?](/en/notes/shopping-rl/).

## Back to the First Prompt

Seen from a distance, post-training is not a single algorithm but a chain of signals: SFT marks the boundaries of a reply, preference learning shapes judgment, RLVR uses code to push reasoning, distillation lends small models a wider map, and agent RL confronts credit across time. A model does not guess what we meant; it grows toward whatever grades it.

Send that first prompt one more time: *"Give me an everyday analogy for quantum entanglement."*

This time it neither writes Question 2 nor piles up flattering prose. It pauses, sets a pair of gloves into two closed boxes, notes why no message travels faster than light, and stops right at the period.

## Further reading

- [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388): the four-stage post-training pipeline, GRPO entropy regulation, and strong-to-weak distillation.
- [What changes in full fine-tuning?](/en/notes/full-fine-tuning/): cross-entropy, label shifting, AdamW, mixed precision, and ZeRO memory budgets.
- [LoRA and QLoRA in two small matrices](/en/notes/lora/): low-rank geometry, initialization gradient flow, and 4-bit quantization.
- [When should a shopping agent walk away?](/en/notes/shopping-rl/): PPO, GAE, GRPO, DPO, and step-level credit assignment inside a multi-turn tool store.
