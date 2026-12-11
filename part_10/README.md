# Part 10 — DeepSeek-R1 Reasoning (RLVR + GRPO) & Evolution Strategies at Scale (ES)

## Overview
In **Part 8 & 9**, RLHF was driven by a learned neural **Reward Model** (trained with Bradley–Terry loss on pairwise human preferences). While effective for conversational tone and safety, neural reward models fail catastrophically on reasoning tasks (math, logic, code) due to **reward hacking** and lack of objective ground truth.

**Part 10** implements two frontier post-training paradigms for reasoning:
1. **DeepSeek-R1 RLVR + GRPO:** Reinforcement Learning with Rule-Based Verifiers and Group Relative Policy Optimization.
2. **Evolution Strategies at Scale (ES-at-Scale):** A breakthrough zeroth-order optimization paradigm (Qiu et al., ICML 2026 / PMLR 2026 - Cognizant AI Lab, MIT, UCLA, UT Austin) that fine-tunes billion-parameter LLMs **without backpropagation, without value networks, and with zero activation memory graphs**.

---

## 1. DeepSeek-R1-Zero: RLVR + GRPO

### Key Concepts

#### 1. Rule-Based Verifiable Rewards (RLVR)
Instead of training a critic or neural reward model, we use **deterministic, rule-based verification**:
1. **Format Reward ($r_{\text{format}}$):** Enforces that the model encloses its internal thinking process inside `<think>...</think>` tags and its final answer inside `<answer>...</answer>` tags.
2. **Accuracy Reward ($r_{\text{acc}}$):** Compares the parsed content inside `<answer>` directly against verifiable ground truth (exact match, numerical equivalence, or symbolic evaluation).

$$\text{Reward}(y) = r_{\text{format}}(y) + r_{\text{acc}}(y)$$

#### 2. Group Relative Policy Optimization (GRPO)
For every reasoning question $q$, the policy $\pi_\theta$ samples a group of $G$ independent completions:
$$\{o_1, o_2, \dots, o_G\} \sim \pi_{\theta_{\text{old}}}(q)$$

Each completion is scored by our rule-based verifier $r_i$. The advantage $A_i$ is computed by standardizing the group scores without requiring a separate critic/value network:
$$A_i = \frac{r_i - \text{mean}(\{r_1, \dots, r_G\})}{\text{std}(\{r_1, \dots, r_G\}) + \epsilon}$$

The policy is optimized using the clipped surrogate loss with an explicit token-level KL penalty against a frozen reference policy $\pi_{\text{ref}}$:
$$\mathcal{L}_{\text{GRPO}}(\theta) = -\frac{1}{B}\sum_{i=1}^B \left( \min\left(\rho_i A_i, \text{clip}(\rho_i, 1-\epsilon, 1+\epsilon)A_i\right) \right) + \beta D_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}})$$
where $\rho_i = \frac{\pi_\theta(o_i|q)}{\pi_{\theta_{\text{old}}}(o_i|q)}$.

---

## 2. Evolution Strategies at Scale (ES-at-Scale)

> **Paper Reference:** *"Evolution Strategies at Scale: LLM Fine-Tuning Beyond Reinforcement Learning"* (Xin Qiu, Yulu Gan, Conor F. Hayes, Qiyao Liang, Yinggan Xu, Roberto Dailey, Elliot Meyerson, Babak Hodjat, Risto Miikkulainen - Cognizant AI Lab, MIT, UCLA, UT Austin; ICML 2026).

### Why RL Struggles on LLMs vs. Evolution Strategies

| Dimension | Reinforcement Learning (PPO / GRPO) | Evolution Strategies at Scale (ES) |
| :--- | :--- | :--- |
| **Backpropagation** | Mandatory (computes backward pass through all tokens) | **Zero Backpropagation** (`torch.no_grad()` throughout) |
| **Activation Memory** | $O(B \times L \times D)$ activation memory graphs | **$O(1)$ Activation Memory** (no autograd graph allocated) |
| **Model Footprint** | Storing policy, reference model, and activations | **1 Model in Memory** via the Random Seed Trick |
| **Credit Assignment** | Token-level: guesses which token earned the reward | **Trajectory-level:** holistic evaluation of entire completion |
| **Reward Hacking** | High (exploits token heuristics, e.g., outputting gibberish) | **Virtually immune** (optimizes smooth parameter space) |
| **Variance / Stability** | High run-to-run variance across seeds | **15.5x lower variance** than GRPO/PPO |
| **Sample Efficiency** | Requires dense token-level updates | **Matches RL performance using <20% training samples** |

### Mathematical Formulation of ES-at-Scale

Let $\theta \in \mathbb{R}^D$ be the base model parameters, and $J(\theta) = \mathbb{E}[R(\pi_\theta)]$ be the expected outcome reward from the verifier.

1. **Gaussian Objective Smoothing:**
   Instead of optimizing $J(\theta)$ directly, ES optimizes the smoothed objective:
   $$J_\sigma(\theta) = \mathbb{E}_{\epsilon \sim \mathcal{N}(0, I)} [J(\theta + \sigma \epsilon)]$$

2. **Antithetic (Mirrored) Perturbations:**
   For each seed $i \in \{1, \dots, P\}$, sample Gaussian perturbation $\epsilon_i \sim \mathcal{N}(0, I)$.
   Evaluate two mirrored models:
   - Positive candidate: $\theta_i^+ = \theta + \sigma \epsilon_i \longrightarrow R_i^+$
   - Negative candidate: $\theta_i^- = \theta - \sigma \epsilon_i \longrightarrow R_i^-$

   Subtracting pairs cancels even-order Taylor expansion terms, drastically slashing gradient variance:
   $$\hat{g}_{\text{ES}} = \frac{1}{2 P \sigma} \sum_{i=1}^P (R_i^+ - R_i^-) \epsilon_i$$

3. **The Memory "Seed Trick" ($O(1)$ RAM):**
   Instead of storing $2P$ distinct billion-parameter models in VRAM, ES stores **only 1 base model**:
   - Perturb base model in-place: $\theta \leftarrow \theta + \sigma \epsilon(s_i)$
   - Run forward pass and compute $R_i^+$
   - Perturb in-place: $\theta \leftarrow \theta - 2\sigma \epsilon(s_i)$
   - Run forward pass and compute $R_i^-$
   - Restore base weights: $\theta \leftarrow \theta + \sigma \epsilon(s_i)$
   - Re-synthesize $\epsilon(s_i)$ from seed $s_i$ to accumulate $\hat{g}_{\text{ES}}$.

4. **Base Parameter Optimizer Update:**
   Apply Adam or SGD directly to the zeroth-order pseudo-gradient $\hat{g}_{\text{ES}}$:
   $$\theta \leftarrow \theta + \eta \cdot \text{Adam}(\hat{g}_{\text{ES}})$$

---

## File Structure
- `formatters_r1.py`: Reasoning prompt formatting and `<think>`/`<answer>` XML parsers.
- `verifiers.py`: Rule-based verification engine (accuracy + format rewards).
- `dataset_reasoning.py`: Verifiable math and logic reasoning dataset generator.
- `grpo_r1.py`: GRPO loss and trajectory advantage calculation.
- `train_r1.py`: End-to-end RLVR GRPO training loop with live metric tracking.
- `demo_r1.py`: Interactive inference script showcasing `<think>` generation and verification.
- `es_r1.py`: Evolution Strategies at Scale (ES-at-Scale) zero-backprop trainer and optimizer.
- `demo_es.py`: Interactive demonstration of zero-backpropagation ES post-training.
- `orchestrator.py`: Automated test runner and smoke demo execution for both GRPO and ES.
- `tests/`: Comprehensive unit tests:
  - `test_formatters_r1.py`: XML prompt and tag extraction tests.
  - `test_verifiers.py`: Deterministic format and accuracy reward tests.
  - `test_grpo_r1_loss.py`: GRPO group advantage and loss tests.
  - `test_es.py`: Evolution Strategies seed trick reversibility, gradient ascent, and zero-autograd tests.

---

## Verification & Execution

```bash
# Run complete test suite (15 unit tests)
cd part_10 && pytest -v tests

# Run GRPO DeepSeek-R1 demo
cd part_10 && python3 orchestrator.py --demo --steps 6

# Run Evolution Strategies (ES-at-Scale) zero-backprop demo
cd part_10 && python3 orchestrator.py --es
```


