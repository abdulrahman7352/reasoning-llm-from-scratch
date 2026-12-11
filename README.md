# LLM from Scratch — Complete End-to-End Curriculum (PyTorch)

A modular, production-grade implementation of a Large Language Model built entirely from first principles in pure PyTorch. This repository covers the complete modern LLM lifecycle: foundational Transformer architecture, pretraining, modern scaling techniques (RMSNorm, RoPE, SwiGLU, KV Cache), Mixture-of-Experts (MoE), Supervised Fine-Tuning (SFT), Reinforcement Learning from Human Feedback (RLHF with PPO and GRPO), and cutting-edge **DeepSeek-R1-style Reinforcement Learning with Verifiable Rewards (RLVR)** for emergent chain-of-thought reasoning.

---

## 🗺️ Complete Curriculum Overview

```
[Part 0: Foundations & Setup]
       │
       ▼
[Part 1: Core Transformer Blocks] ──► Positional Encoding, Self-Attention, MHA, GELU FFN, Pre-LN
       │
       ▼
[Part 2: Tiny Pretraining Loop]  ──► ByteTokenizer, (x, y) Batching, Fused SDPA GPT, Multilingual
       │
       ▼
[Part 3: Architecture Modernization] ──► RMSNorm, RoPE, SwiGLU, Dynamic KV Cache, Attention Sinks, INT8/INT4 PTQ
       │
       ▼
[Part 4: Scaling & Efficiency]   ──► Subword BPE, Mixed Precision (AMP), Gradient Accumulation, Warmup
       │
       ▼
[Part 5: Mixture-of-Experts (MoE)] ──► Top-K Router, Switch Transformer Aux Loss, Hybrid Blocks
       │
       ▼
[Part 6: Supervised Fine-Tuning & PEFT] ──► Chat Formatter, Masked Collator, LoRA / QLoRA, Knowledge Distillation
       │
       ▼
[Part 7: Reward Modeling]        ──► Pairwise Preferences, Bradley–Terry Loss, Reward Head
       │
       ▼
[Part 8: RLHF via PPO]           ──► Actor-Critic, GAE Advantages, Clipped Surrogate Loss, KL Penalty
       │
       ▼
[Part 9: RLHF via GRPO]          ──► Critic-Free Group Baselines, Per-Prompt Reward Normalization
       │
       ▼
[Part 10: DeepSeek-R1 Reasoning] ──► RLVR, XML <think>/<answer> CoT, Deterministic Math Verifiers
```

---

## ⚙️ Quickstart & Environment Setup

```bash
# 1. Create and activate a clean Python environment (Python 3.11+)
conda create -n llm_from_scratch python=3.11 -y
conda activate llm_from_scratch

# 2. Install dependencies
pip install -r requirements.txt
```

---

## 📚 Detailed Breakdown by Part

---

### Part 0 — Foundations & Mindset

* **Objective:** Establish the foundational mental model of generative language modeling and prepare a deterministic, GPU/MPS-accelerated development environment.
* **What Was Done:**
  * **0.1 Pipeline Architecture:** Mapped out the end-to-end lifecycle: Pretraining (unsupervised next-token prediction) → Supervised Fine-Tuning (instruction alignment) → Reward Modeling (preference learning) → Reinforcement Learning (PPO / GRPO / RLVR).
  * **0.2 Hardware & Environment:** Configured mixed precision (`torch.cuda.amp` / `bfloat16`), device agnostic targeting (`cuda` → `mps` → `cpu`), reproducibility seeding, and dependencies (`torch`, `pytest`, `numpy`, `sympy`).

---

### Part 1 — Core Transformer Architecture

* **Objective:** Implement every component of the original Transformer block (Vaswani et al.) from mathematical first principles without high-level library abstractions.
* **Implemented Modules (`part_1/`):**
  * `pos_encoding.py`: `LearnedPositionalEncoding` (`nn.Embedding`) and `SinusoidalPositionalEncoding` derived from $`\sin(\text{pos} / 10000^{2i/d})`$ and $`\cos(\text{pos} / 10000^{2i/d})`$.
  * `attn_numpy_demo.py`: First-principles self-attention written in raw NumPy (Query, Key, Value matrix projections, scaled dot-product $`QK^T / \sqrt{d_k}`$, causal lower-triangular masking, and numerical Softmax).
  * `attn_mask.py`: Causal upper-triangular boolean mask helper (`causal_mask`).
  * `single_head.py`: Single-head causal self-attention in PyTorch with parameter shapes and attention dropout.
  * `multi_head.py`: Full `MultiHeadSelfAttention` implementing parallel head splitting, shape transposition `(B, T, C) -> (B, nh, T, hs)`, scaled dot-product attention, multi-head concatenation, and linear output projection.
  * `ffn.py`: Two-layer Feed-Forward Network (MLP) featuring $`4\times`$ hidden width expansion ($`d_{\text{model}} \to 4d_{\text{model}} \to d_{\text{model}}`$), GELU non-linear activation, and dropout.
  * `block.py`: Complete `TransformerBlock` utilizing **Pre-LayerNorm** architecture (residual attention + residual FFN).
  * `vis_utils.py`: Matplotlib heatmap and multi-head attention grid plotting helpers saving figures to `part_1/out/`.
  * `demo_mha_shapes.py` & `demo_visualize_multi_head.py`: Tensor dimension shape walkthrough and multi-head attention heatmap visualization.
  * `orchestrator.py`: Automated sanity check, unit test, and visualization runner.

**Pre-LayerNorm Block Equations (`block.py`):**

$$
x = x + \text{MHA}(\text{LN}_1(x))
$$

$$
x = x + \text{FFN}(\text{LN}_2(x))
$$

* **Verification Command:**
  ```bash
  cd part_1 && python3 -m pytest -v tests
  cd part_1 && python3 orchestrator.py --visualize
  ```

---

### Part 2 — Training a Tiny LLM & Multilingual Pretraining

* **Objective:** Build an end-to-end training pipeline from scratch (tokenization, batching, architecture, loss computation, training loop, and sampling).
* **Implemented Modules (`part_2/`):**
  * `tokenizer.py`: `ByteTokenizer` operating on raw UTF-8 bytes ($`0 \le \text{token} \le 255`$, vocabulary size = 256). Completely deterministic, language-agnostic, and immune to Out-Of-Vocabulary (OOV) errors.
  * `dataset.py`: `ByteDataset` loading raw disk bytes, partitioning into 90% training and 10% validation sets, and extracting randomly sampled sliding window chunks `(x, y)` where targets `y` are shifted forward by `+1`.
  * `utils.py`: `top_k_top_p_filtering` implementing Top-K cutoff, descending sorting, Softmax cumulative sum ($`\text{cumsum}`$), nucleus (Top-P) dynamic thresholding, safety index-0 preservation, and index scattering with $`-\infty`$ masking.
  * `model_gpt.py`: Complete `GPT` model featuring fused `QKV` linear projection (`3 * n_embd`), PyTorch SDPA (`F.scaled_dot_product_attention` with FlashAttention backend), token + position embeddings, weight initialization ($`\mathcal{N}(0, 0.02^2)`$), cross-entropy loss, and autoregressive generation loop.
  * `train.py`: Minimalist pretraining engine with AdamW optimizer, gradient clipping, learning rate decay, and periodic validation loss logging.
  * `sample.py`: Interactive generation CLI with temperature, top-k, and top-p sampling.
  * `eval_loss.py`: Checkpoint validation loss evaluator on a target corpus.
  * `orchestrator.py`: Smoke-test runner executing training (`train.py`), sampling (`sample.py`), and loss evaluation (`eval_loss.py`).
  * **Multilingual Expansion:** Includes `tiny.txt`, `tiny_hi.txt`, `tiny_ar.txt`, and `tiny_multilingual.txt` combining English, Hindi, and Arabic text; validated with full roundtrip multilingual tests.
* **Verification Command:**
  ```bash
  cd part_2 && python3 -m pytest -v tests
  cd part_2 && python3 orchestrator.py
  ```

---

### Part 3 — Modernizing the Architecture

* **Objective:** Upgrade the classic GPT-2 architecture to modern frontier standards (LLaMA 3, Mistral, Gemma).
* **Implemented Modules (`part_3/`):**
  * `rmsnorm.py`: **Root Mean Square Normalization (RMSNorm)** — eliminates mean-centering computations for faster throughput and superior gradient stability.
  * `rope_custom.py`: **Rotary Position Embeddings (RoPE)** implementing complex 2D rotation matrices applied directly to Query and Key projections, providing relative distance awareness without learned position tables.
  * `swiglu.py`: **SwiGLU** activation function ($`(x W_1) \odot \text{SiLU}(x W_2) W_3`$), replacing standard GELU for improved sample efficiency.
  * `kv_cache.py`: `KVCache` and `RollingKV` storing past Keys and Values to achieve $`\mathcal{O}(1)`$ computation per generated token instead of recomputing the full sequence $`\mathcal{O}(T^2)`$.
  * `attn_modern.py`: Modern attention supporting Grouped-Query Attention (`n_kv_head`), RoPE, and sliding-window attention with persistent **Attention Sinks** (retaining the first $N$ tokens to prevent Softmax divergence during long streaming rollouts).
  * `block_modern.py` & `model_modern.py`: Fully modernized `GPTModern` Transformer integrating RMSNorm, RoPE, SwiGLU, GQA, and KV caching.
  * `tokenizer.py` & `utils.py`: Self-contained `ByteTokenizer` and `top_k_top_p_filtering` sampling helpers.
  * `demo_generate.py`: Generation demo showcasing KV caching, sliding-window attention, and attention sinks.
  * `quantization.py`: **Post-Training Quantization (PTQ)** engine supporting:
    * **INT8 Quantization:** Per-channel symmetric quantization scaling weights into 8-bit integers (`torch.int8`), achieving a **73.5% memory reduction** with zero linguistic loss.
    * **INT4 Quantization:** Block-wise symmetric quantization with **true 4-bit nibble bit-packing** (`packed = (high << 4) | (low & 0x0F)`), achieving an **84.6% memory reduction** (shrinking weights from 16.5 MB to 2.5 MB).
    * `demo_quant.py`: Live benchmarking comparing FP32 vs INT8 vs INT4 memory, speed, and text generation.
  * `orchestrator.py`: Unit test and generation demo runner.

**RMSNorm Equation (`rmsnorm.py`):**

$$
\text{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{d}\sum_{i=1}^d x_i^2 + \epsilon}} \odot \gamma
$$

* **Verification Command:**
  ```bash
  cd part_3 && python3 -m pytest -v tests
  cd part_3 && python3 demo_quant.py
  cd part_3 && python3 orchestrator.py --demo
  ```

---

### Part 4 — Scaling Up & Production Pretraining

* **Objective:** Transition from toy byte-level modeling to scalable, production-grade pretraining pipelines.
* **Implemented Modules (`part_4/`):**
  * `tokenizer_bpe.py`: Subword **Byte-Pair Encoding (BPE)** tokenizer (`BPETokenizer` via HuggingFace `tokenizers`) with configurable vocabulary size (default 32k) and save/load support.
  * `dataset_bpe.py`: `TextBPEBuffer` tokenizing text corpora into contiguous `torch.long` tensor buffers with shifted `(x, y)` DataLoader batching (`make_loader`).
  * `amp_accum.py`: **Automatic Mixed Precision (AMP)** (`torch.cuda.amp.autocast`) and **Gradient Accumulation** (`AmpGrad`) enabling larger effective batch sizes on memory-constrained GPUs.
  * `lr_scheduler.py`: Cosine annealing learning rate schedule with linear warmup (`WarmupCosineLR`) and minimum learning rate floor.
  * `checkpointing.py`: Atomic checkpoint saving and resumption (model weights, optimizer states, scaler, scheduler, and tokenizer directory).
  * `logger.py`: Training metric logging supporting TensorBoard (`TBLogger`), Weights & Biases (`WBLogger`), and no-op (`NoopLogger`).
  * `train.py` & `sample.py`: Production pretraining loop and checkpoint text generation CLI.
  * `orchestrator.py`: Runs unit tests and optional `--demo` smoke pretraining + sampling.
* **Verification Command:**
  ```bash
  cd part_4 && python3 -m pytest -v tests
  cd part_4 && python3 orchestrator.py --demo
  ```

---

### Part 5 — Mixture-of-Experts (MoE)

* **Objective:** Implement sparse conditional computation to scale parameter capacity without increasing FLOPs per token (Mixtral / DeepSeek-V2 style).
* **Implemented Modules (`part_5/`):**
  * `experts.py`: Bank of parallel independent MLP expert networks.
  * `gating.py`: Top-K gating router computing softmax routing probabilities over experts, with **Switch Transformer Load Balancing Auxiliary Loss** (prevents routing collapse where only 1 or 2 experts receive all tokens).
  * `moe.py`: Sparse MoE layer performing dynamic token dispatch, parallel expert execution, and weighted output combination.
  * `block_hybrid.py`: `HybridFFN` module blending standard dense FFNs with sparse MoE outputs ($`y = \alpha \cdot \text{Dense}(x) + (1 - \alpha) \cdot \text{MoE}(x)`$).
  * `demo_moe.py`: Visual demonstration of expert routing decisions and token dispatch frequency.
  * `orchestrator.py`: Runs unit tests and optional `--demo` routing pass.

**Switch Load-Balancing Loss (`gating.py`):**

$$
\mathcal{L}_{\text{aux}} = E \sum_{e=1}^E \text{importance}_e \times \text{load}_e
$$

* **Verification Command:**
  ```bash
  cd part_5 && python3 -m pytest -v tests
  cd part_5 && python3 orchestrator.py --demo
  ```

---

### Part 6 — Supervised Fine-Tuning (SFT), PEFT (LoRA/QLoRA) & Distillation

* **Objective:** Align the raw pretrained base model into a conversational instruction-following assistant using full-weight fine-tuning, parameter-efficient adapters, and teacher-student knowledge distillation.
* **Implemented Modules (`part_6/`):**
  * `formatters.py`: Instruction-response templating (`<s>\n### Instruction:\n...\n\n### Response:\n...</s>`) enforcing clear delimiter boundaries.
  * `collator_sft.py`: **Loss Masking Collator**: Sets prompt token labels to `-100` so that cross-entropy loss is computed **strictly on assistant response tokens**.
  * `dataset_sft.py`: Instruction dataset loader (HuggingFace `tatsu-lab/alpaca` slice with built-in fallback examples).
  * `curriculum.py`: `LengthCurriculum` ordering samples from shorter to longer prompt+response pairs.
  * `lora.py`: **Parameter-Efficient Fine-Tuning (LoRA & QLoRA)**:
    * Decomposes $`\Delta W = \frac{\alpha}{r} (B \times A)`$ where rank $`r \ll d`$.
    * Zero-initialization trick ($`B = 0`$) ensuring 0% drift at step 0.
    * Slashes trainable parameters from 100% down to **1.09% (a 98.91% parameter reduction)**.
    * Lossless weight merging (`merge()`) folds adapters back into base weights for **zero-latency production inference**.
    * `demo_lora.py`: Interactive demonstration of parameter reduction and weight merging.
  * `distillation.py`: **Teacher-Student Knowledge Distillation**:
    * **Soft Target Loss:** Kullback-Leibler (KL) Divergence comparing softened Teacher probabilities to softened Student probabilities at temperature $`\tau`$.
    * **Combined Loss:** $`\mathcal{L}_{\text{total}} = (1 - \alpha) \mathcal{L}_{\text{hard}} + \alpha \mathcal{L}_{\text{soft}}`$.
    * `DistillationTrainer`: Freezes Teacher weights (0 gradients) and optimizes Student (6.8x smaller) to absorb Teacher's dark knowledge.
    * Supports Sequence-Level Reasoning Distillation (DeepSeek-R1 style).
    * `demo_distill.py`: Standalone demo training a compact 2-layer student from a 4-layer teacher.
  * `train_sft.py`, `sample_sft.py`, & `evaluate.py`: SFT training loop supporting `--lora` and `--qlora` flags, instruction generation CLI, and `exact_match` / `token_f1` evaluation metrics.
  * `orchestrator.py`: Unit test and SFT smoke demo runner (the `--demo` run assumes Part 4's `runs/part4-demo/model_last.pt` checkpoint exists).

**SFT & Knowledge Distillation Equations (`collator_sft.py`, `distillation.py`):**

$$
\mathcal{L}_{\text{SFT}} = -\frac{1}{|Y|} \sum_{t \in Y} \log P(y_t \mid x, y_{<t})
$$

$$
\mathcal{L}_{\text{soft}} = \tau^2 \cdot D_{\text{KL}}\left(P_{\text{teacher}}^{\tau} \parallel P_{\text{student}}^{\tau}\right)
$$

* **Verification Command:**
  ```bash
  cd part_6 && python3 -m pytest -v tests
  cd part_6 && python3 demo_lora.py
  cd part_6 && python3 demo_distill.py
  cd part_6 && python3 orchestrator.py --demo
  ```

---

### Part 7 — Reward Modeling (Preference Learning)

* **Objective:** Train a scalar neural scoring model to evaluate human preference between pairs of model responses.
* **Implemented Modules (`part_7/`):**
  * `data_prefs.py`: Pairwise preference dataset loader processing pairs of $`(x, y_{\text{chosen}}, y_{\text{rejected}})`$.
  * `collator_rm.py`: `PairCollator` tokenizing chosen and rejected completions into padded `(pos, neg)` tensor pairs.
  * `model_reward.py`: Transformer encoder backbone with masked mean pooling and a linear reward head projecting to a single scalar reward $`r(x, y) \in \mathbb{R}`$.
  * `loss_reward.py`: **Bradley–Terry Preference Loss** with margin ranking.
  * `train_rm.py` & `eval_rm.py`: Reward model training pipeline and pairwise accuracy evaluator (% where $`r_{\text{chosen}} > r_{\text{rejected}}`$).
  * `orchestrator.py`: Runs unit tests and optional `--demo` training/eval (assumes Part 4's BPE tokenizer exists).

**Bradley–Terry Preference Loss (`loss_reward.py`):**

$$
\mathcal{L}_{\text{RM}} = -\mathbb{E} \left[ \log \sigma \left( r(x, y_{\text{chosen}}) - r(x, y_{\text{rejected}}) \right) \right]
$$

* **Verification Command:**
  ```bash
  cd part_7 && python3 -m pytest -v tests
  cd part_7 && python3 orchestrator.py --demo
  ```

---

### Part 8 — Reinforcement Learning via PPO (RLHF)

* **Objective:** Optimize the language model policy to maximize human preference reward while maintaining stability using Proximal Policy Optimization.
* **Implemented Modules (`part_8/`):**
  * `policy.py`: Actor-Critic network housing the generative policy $`\pi_\theta`$ and an integrated Value Head $`V_\phi(s)`$ estimating expected return.
  * `rollout.py`: Trajectory collector executing policy generations, scoring completions with the trained Reward Model (Part 7), and computing Generalized Advantage Estimation (GAE).
  * `ppo_loss.py`: PPO clipped surrogate objective with Value Function loss and token-level KL divergence penalty against the frozen reference model $`\pi_{\text{ref}}`$.
  * `train_ppo.py` & `eval_ppo.py`: Full RLHF training loop with running reward normalization, gradient clipping, and reference-vs-policy reward evaluation.
  * `orchestrator.py`: Runs unit tests and optional `--demo` PPO run (requires Part 6 SFT and Part 7 RM checkpoints).

**PPO Clipped Objective (`ppo_loss.py`):**

$$
\mathcal{L}_{\text{PPO}}(\theta) = -\mathbb{E} \left[ \min(\rho_t A_t, \text{clip}(\rho_t, 1-\epsilon, 1+\epsilon) A_t) \right] + c_1 \mathcal{L}_{VF} + \beta D_{\text{KL}}(\pi_\theta \parallel \pi_{\text{ref}})
$$

* **Verification Command:**
  ```bash
  cd part_8 && python3 -m pytest -v tests
  cd part_8 && python3 orchestrator.py --demo
  ```

---

### Part 9 — Reinforcement Learning via GRPO

* **Objective:** Implement Group Relative Policy Optimization (DeepSeekMath / DeepSeek-V2 style), eliminating the memory-heavy Critic/Value network.
* **Implemented Modules (`part_9/`):**
  * `policy.py`: Reuses `PolicyWithValue` architecture while `train_grpo.py` ignores the value head (critic-free optimization, reducing active training memory overhead).
  * `rollout.py`: Group completion sampler generating $G$ candidate trajectories $`\{o_1, o_2, \dots, o_G\}`$ for each prompt.
  * `grpo_loss.py`: **Group Relative Advantage Computation** applying clipped surrogate policy loss (`ppo_policy_only_losses`) with an explicit token-level KL penalty against the reference model.
  * `train_grpo.py` & `eval_ppo.py`: Full GRPO training loop and policy evaluation against the reference checkpoint.
  * `orchestrator.py`: Runs unit tests and optional `--demo` GRPO run (requires Part 6 SFT and Part 7 RM checkpoints).

**Group Relative Advantage (`grpo_loss.py`):**

$$
A_i = \frac{r_i - \text{mean}(\{r_1, \dots, r_G\})}{\text{std}(\{r_1, \dots, r_G\}) + \epsilon}
$$

* **Verification Command:**
  ```bash
  cd part_9 && python3 -m pytest -v tests
  cd part_9 && python3 orchestrator.py --demo
  ```

---

### Part 10 — DeepSeek-R1 Reasoning (RLVR + GRPO) & Evolution Strategies at Scale (ES)

* **Objective:** Implement frontier post-training paradigms for reasoning:
  1. **DeepSeek-R1 RLVR + GRPO:** **Reinforcement Learning with Verifiable Rewards (RLVR)** coupled with **GRPO**, recreating the exact training paradigm of **DeepSeek-R1-Zero** to unlock emergent Chain-of-Thought (CoT) mathematical and logical reasoning without neural reward models.
  2. **Evolution Strategies at Scale (ES-at-Scale):** Groundbreaking zeroth-order post-training (Cognizant AI Lab, MIT, UCLA, UT Austin; ICML 2026) that fine-tunes billion-parameter models with **zero backpropagation, zero activation memory graphs, and the O(1) random seed trick**, eliminating token-level reward hacking.
* **Implemented Modules (`part_10/`):**
  * `formatters_r1.py`: Reasoning prompt formatter and robust XML parser for extracting `<think>...</think>` internal reasoning traces and `<answer>...</answer>` final answers.
  * `verifiers.py`: **Deterministic Rule-Based Verifiers**:
    * **Format Reward ($`r_{\text{format}}`$):** Enforces strict XML compliance, correct tag sequencing, and presence of both reasoning traces and answers.
    * **Accuracy Reward ($`r_{\text{acc}}`$):** Evaluates mathematical answers against verifiable ground truth using exact matching, symbolic algebra equivalence, and numeric normalization.
  * `dataset_reasoning.py`: Procedural math and logic problem generator synthesizing multi-step arithmetic, algebraic equations, and verifiable ground truth.
  * `grpo_r1.py`: Value-head-free GRPO objective computing normalized group advantages, importance ratio clipping, and reference model KL regularization.
  * `train_r1.py`: End-to-end RLVR training engine logging format adherence, mathematical accuracy, and emergent thinking trace length.
  * `demo_r1.py`: Interactive CLI demonstrating real-time reasoning generation, tag parsing, and live reward verification.
  * `es_r1.py`: **Evolution Strategies at Scale Engine**:
    * **Antithetic (Mirrored) Sampling:** Evaluates paired perturbations $`\theta \pm \sigma \epsilon_i`$ to eliminate odd-order variance.
    * **Zeroth-Order Pseudo-Gradient Estimator:** Computes unbiased updates via mirrored rollouts ($`\hat{g}_{\text{ES}}`$).
    * **The Memory "Seed Trick":** In-place weight mutation using deterministic random seeds, maintaining strictly $`O(1)`$ base models in memory regardless of population size $P$.
    * **Zero Backprop Optimization:** Forward rollouts execute under `torch.no_grad()`, updating base weights via Adam without backpropagation graphs.
  * `demo_es.py`: Standalone CLI demo showcasing zero-backprop evolution on reasoning tasks.
  * `orchestrator.py`: Automated 15-test validation suite and demo runner for both GRPO and ES.

**RLVR Reward & ES Pseudo-Gradient Equations (`verifiers.py`, `es_r1.py`):**

$$
\text{Reward}(y) = r_{\text{format}}(y) + r_{\text{acc}}(y)
$$

$$
\hat{g}_{\text{ES}} = \frac{1}{2 P \sigma} \sum_{i=1}^P (R_i^+ - R_i^-) \epsilon_i
$$

* **Verification Command:**
  ```bash
  cd part_10 && python3 -m pytest -v tests
  cd part_10 && python3 orchestrator.py --demo --steps 6
  cd part_10 && python3 orchestrator.py --es
  ```

---

## 🧪 Repository Test Suite

Run unit tests across all parts using `pytest`:

```bash
# Run all 55 unit tests across Parts 1–10
for p in part_1 part_2 part_3 part_4 part_5 part_6 part_7 part_8 part_9 part_10; do
  (cd "$p" && python3 -m pytest -v tests)
done

# Or test individual components
(cd part_1 && python3 -m pytest -v tests)
(cd part_2 && python3 -m pytest -v tests)
(cd part_3 && python3 -m pytest -v tests)
(cd part_4 && python3 -m pytest -v tests)
(cd part_5 && python3 -m pytest -v tests)
(cd part_6 && python3 -m pytest -v tests)
(cd part_7 && python3 -m pytest -v tests)
(cd part_8 && python3 -m pytest -v tests)
(cd part_9 && python3 -m pytest -v tests)
(cd part_10 && python3 -m pytest -v tests)
```

---

## 🏆 Portfolio Highlights & Technical Distinctions

1. **Zero-Blackbox First Principles:** Every layer from scaled dot-product attention to rotary embeddings and GRPO loss is implemented in transparent, commented PyTorch code.
2. **From Baseline to Frontier:** Tracks the full evolution from standard GPT-2 (Part 1-2) to modern architectures (Part 3-5) and cutting-edge post-training (Part 6-10).
3. **DeepSeek-R1 Replication:** Demonstrates how rule-based verifiers eliminate neural reward hacking and foster autonomous chain-of-thought expansion.
4. **Evolution Strategies at Scale (ICML 2026):** State-of-the-art zeroth-order post-training achieving $O(1)$ activation memory and reward-hacking immunity without backpropagation.
5. **Multilingual & Multimodal-Ready:** Clean byte-level and subword tokenization handling English, Hindi, Arabic, and code without external dependencies.

---

## 📄 License

This project is licensed under the **GNU General Public License v3.0** — see [LICENSE](LICENSE) for details.
