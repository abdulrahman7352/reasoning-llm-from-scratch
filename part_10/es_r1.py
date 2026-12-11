"""Evolution Strategies at Scale (ES-at-Scale) for LLM Post-Training.

Paper Reference:
"Evolution Strategies at Scale: LLM Fine-Tuning Beyond Reinforcement Learning"
Xin Qiu, Yulu Gan, Conor F. Hayes, Qiyao Liang, Yinggan Xu, Roberto Dailey,
Elliot Meyerson, Babak Hodjat, Risto Miikkulainen (Cognizant AI Lab, MIT, UCLA, UT Austin - ICML 2026).

Key Advantages over RL (PPO/GRPO):
  1. Zero Backpropagation & O(1) Activation Memory: All forward rollouts run under `torch.no_grad()`.
  2. Holistic Trajectory Optimization: Eliminates token-level credit assignment errors and reward hacking.
  3. The Memory "Seed Trick": Regenerates Gaussian perturbations on-the-fly using deterministic seeds,
     requiring only ONE base model copy in memory regardless of population size.
  4. Antithetic (Mirrored) Sampling: Samples mirrored perturbations (+sigma * eps, -sigma * eps)
     to cancel odd-order variance terms and provide an unbiased Monte Carlo gradient estimator.
"""
from __future__ import annotations
import math
import random
import time
from dataclasses import dataclass, field
from typing import List, Dict, Any, Callable, Optional, Tuple

import torch
import torch.nn as nn


@dataclass
class EvolutionStrategiesConfig:
    """Hyperparameters for Evolution Strategies post-training."""
    population_size: int = 8          # Number of antithetic perturbation pairs (P seeds => 2P evaluations)
    sigma: float = 0.02               # Perturbation standard deviation / mutation scale
    learning_rate: float = 1e-3       # Step size for base parameter update
    weight_decay: float = 0.0         # Optional L2 regularization
    optimizer_type: str = "adam"      # "adam" or "sgd"
    beta1: float = 0.9                # Adam 1st moment decay
    beta2: float = 0.999              # Adam 2nd moment decay
    eps_adam: float = 1e-8            # Adam epsilon
    standardize_rewards: bool = True  # Standardize rewards across population for scale invariance
    max_new_tokens: int = 96          # Max tokens per rollout generation
    temperature: float = 0.8          # Sampling temperature
    top_k: int = 30                   # Top-k sampling


@dataclass
class ESStepMetrics:
    """Metrics recorded during a single ES optimization step."""
    step: int
    mean_reward: float
    max_reward: float
    min_reward: float
    format_compliance_rate: float
    accuracy_rate: float
    grad_norm: float
    step_duration_sec: float
    sample_generations: List[Dict[str, Any]] = field(default_factory=list)


class EvolutionStrategiesTrainer:
    """
    Zeroth-order Evolution Strategies optimizer for LLMs.
    Optimizes base model parameters theta directly using Monte Carlo antithetic perturbations
    and the deterministic Random Seed Trick for minimal memory consumption.
    """
    def __init__(
        self,
        model: nn.Module,
        config: EvolutionStrategiesConfig,
        tokenizer: Any,
        reward_fn: Callable[[str, str], Dict[str, Any]],
        device: torch.device | None = None
    ):
        self.model = model
        self.config = config
        self.tokenizer = tokenizer
        self.reward_fn = reward_fn
        self.device = device or next(model.parameters()).device

        # Gather trainable parameters
        self.trainable_params: List[nn.Parameter] = [
            p for p in self.model.parameters() if p.requires_grad or p.dtype in (torch.float32, torch.float16, torch.bfloat16)
        ]
        self.total_param_count = sum(p.numel() for p in self.trainable_params)

        # PyTorch optimizer for base parameters using the estimated pseudo-gradient
        if self.config.optimizer_type.lower() == "adam":
            self.optimizer = torch.optim.Adam(
                self.trainable_params,
                lr=self.config.learning_rate,
                betas=(self.config.beta1, self.config.beta2),
                eps=self.config.eps_adam,
                weight_decay=self.config.weight_decay
            )
        else:
            self.optimizer = torch.optim.SGD(
                self.trainable_params,
                lr=self.config.learning_rate,
                weight_decay=self.config.weight_decay
            )

        self.current_step = 0

    @staticmethod
    def _generate_noise_tensor(shape: torch.Size, seed: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """Deterministically generates Gaussian perturbation noise using a designated seed."""
        # CPU generator ensures identical deterministic floats across CPU/GPU devices
        gen = torch.Generator(device="cpu").manual_seed(seed)
        noise_cpu = torch.randn(shape, generator=gen, dtype=dtype)
        return noise_cpu.to(device)

    def perturb_parameters(self, seed: int, alpha: float):
        """
        In-place perturbation: param += alpha * noise(seed).
        The seed trick guarantees exact reversibility without storing weights.
        """
        for i, p in enumerate(self.trainable_params):
            param_seed = (seed + i * 10007) & 0x7FFFFFFF
            noise = self._generate_noise_tensor(p.shape, param_seed, p.device, p.dtype)
            p.data.add_(noise, alpha=alpha)

    def evaluate_candidate(
        self,
        prompt_text: str,
        ground_truth: str
    ) -> Tuple[float, Dict[str, Any], str]:
        """
        Generates completion under torch.no_grad() and evaluates reward with the rule-based verifier.
        Zero backprop, zero computational graph.
        """
        input_ids = self.tokenizer.encode(prompt_text).unsqueeze(0).to(self.device)
        boundary = input_ids.shape[1]

        with torch.no_grad():
            out_ids = self.model.generate(
                input_ids,
                max_new_tokens=self.config.max_new_tokens,
                temperature=self.config.temperature,
                top_k=self.config.top_k
            )[0].tolist()

        response_ids = out_ids[boundary:]
        response_text = self.tokenizer.decode(response_ids)

        eval_res = self.reward_fn(response_text, ground_truth)
        reward = float(eval_res["reward"])
        return reward, eval_res, response_text

    def step(self, prompts: List[Tuple[str, str]]) -> ESStepMetrics:
        """
        Performs one full Evolution Strategies optimization step:
          1. Samples P random perturbation seeds.
          2. For each seed, evaluates positive model (theta + sigma * eps) on prompt batch.
          3. Reverts and evaluates negative mirrored model (theta - sigma * eps) on prompt batch.
          4. Restores base model theta.
          5. Computes antithetic advantage: (R_pos - R_neg) with optional population standardization.
          6. Re-synthesizes noise on-the-fly via the Seed Trick to compute pseudo-gradient:
             g_hat = (1 / (2 * P * sigma)) * sum_i (A_i * eps_i)
          7. Updates base parameters using Adam/SGD without backpropagation.
        """
        start_time = time.time()
        self.current_step += 1
        P = self.config.population_size
        sigma = self.config.sigma

        # Sample P unique seeds
        seeds = [random.randint(1, 1_000_000_000) for _ in range(P)]

        pos_rewards: List[float] = []
        neg_rewards: List[float] = []
        all_eval_details: List[Dict[str, Any]] = []
        sample_gens: List[Dict[str, Any]] = []

        # -------------------------------------------------------------
        # 1. Evaluate Population (Antithetic Sampling)
        # -------------------------------------------------------------
        self.model.eval()

        for idx, seed in enumerate(seeds):
            # Evaluate theta + sigma * eps
            self.perturb_parameters(seed=seed, alpha=+sigma)
            pos_batch_rewards: List[float] = []
            for prompt_text, ground_truth in prompts:
                r, eval_res, resp_text = self.evaluate_candidate(prompt_text, ground_truth)
                pos_batch_rewards.append(r)
                all_eval_details.append(eval_res)
                if len(sample_gens) < 2:
                    sample_gens.append({
                        "seed": seed,
                        "variant": "pos (+sigma)",
                        "response": resp_text,
                        "reward": r,
                        "is_correct": eval_res.get("is_correct", False)
                    })

            # Transition from +sigma * eps to -sigma * eps: subtract 2 * sigma * eps
            self.perturb_parameters(seed=seed, alpha=-2.0 * sigma)
            neg_batch_rewards: List[float] = []
            for prompt_text, ground_truth in prompts:
                r, eval_res, resp_text = self.evaluate_candidate(prompt_text, ground_truth)
                neg_batch_rewards.append(r)
                all_eval_details.append(eval_res)
                if len(sample_gens) < 4:
                    sample_gens.append({
                        "seed": seed,
                        "variant": "neg (-sigma)",
                        "response": resp_text,
                        "reward": r,
                        "is_correct": eval_res.get("is_correct", False)
                    })

            # Restore base weights: add back +sigma * eps
            self.perturb_parameters(seed=seed, alpha=+sigma)

            # Record average reward for this perturbation seed across the prompt batch
            pos_rewards.append(float(sum(pos_batch_rewards) / len(pos_batch_rewards)))
            neg_rewards.append(float(sum(neg_batch_rewards) / len(neg_batch_rewards)))

        # -------------------------------------------------------------
        # 2. Compute Antithetic Differences & Advantages
        # -------------------------------------------------------------
        pos_t = torch.tensor(pos_rewards, dtype=torch.float32)
        neg_t = torch.tensor(neg_rewards, dtype=torch.float32)

        # Antithetic difference for each seed: delta_R_i = R_i^+ - R_i^-
        delta_r = pos_t - neg_t

        if self.config.standardize_rewards:
            # Standardize across all 2P rewards to ensure scale invariance
            combined = torch.cat([pos_t, neg_t])
            mean_c = combined.mean()
            std_c = combined.std() + 1e-7
            norm_pos = (pos_t - mean_c) / std_c
            norm_neg = (neg_t - mean_c) / std_c
            advantages = (norm_pos - norm_neg).tolist()
        else:
            advantages = delta_r.tolist()

        # -------------------------------------------------------------
        # 3. Accumulate Pseudo-Gradient via the Seed Trick
        # -------------------------------------------------------------
        # g_hat = (1 / (2 * P * sigma)) * sum_i (A_i * eps_i)
        # In PyTorch, optimizer.step() performs theta = theta - lr * grad
        # To perform gradient ascent (maximizing reward), set p.grad = -g_hat
        factor = 1.0 / (2.0 * P * sigma)

        self.optimizer.zero_grad()

        for i, p in enumerate(self.trainable_params):
            accum_grad = torch.zeros_like(p.data)
            for s_idx, seed in enumerate(seeds):
                adv = advantages[s_idx]
                if abs(adv) < 1e-9:
                    continue
                param_seed = (seed + i * 10007) & 0x7FFFFFFF
                noise = self._generate_noise_tensor(p.shape, param_seed, p.device, p.dtype)
                accum_grad.add_(noise, alpha=adv * factor)

            # Assign negative pseudo-gradient for optimizer descent -> reward ascent
            p.grad = -accum_grad

        # Calculate gradient norm for logging
        grad_norm = 0.0
        for p in self.trainable_params:
            if p.grad is not None:
                grad_norm += float(p.grad.norm(2).item() ** 2)
        grad_norm = math.sqrt(grad_norm)

        # -------------------------------------------------------------
        # 4. Base Parameter Update (Adam / SGD step)
        # -------------------------------------------------------------
        self.optimizer.step()

        # -------------------------------------------------------------
        # 5. Compile Metrics
        # -------------------------------------------------------------
        all_rewards = pos_rewards + neg_rewards
        mean_reward = float(sum(all_rewards) / len(all_rewards))
        max_reward = float(max(all_rewards))
        min_reward = float(min(all_rewards))

        correct_count = sum(1 for e in all_eval_details if e.get("is_correct", False))
        format_count = sum(1 for e in all_eval_details if e.get("is_strict_format", False) or e.get("format_reward", 0.0) > 0.0)
        total_evals = len(all_eval_details)

        accuracy_rate = float(correct_count / total_evals) if total_evals > 0 else 0.0
        format_rate = float(format_count / total_evals) if total_evals > 0 else 0.0
        step_duration = time.time() - start_time

        return ESStepMetrics(
            step=self.current_step,
            mean_reward=mean_reward,
            max_reward=max_reward,
            min_reward=min_reward,
            format_compliance_rate=format_rate,
            accuracy_rate=accuracy_rate,
            grad_norm=grad_norm,
            step_duration_sec=step_duration,
            sample_generations=sample_gens
        )
