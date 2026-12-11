"""Unit tests for Evolution Strategies at Scale (ES-at-Scale) in Part 10.
Verifies zero-backpropagation optimization, the seed trick reversibility,
antithetic advantage computation, and end-to-end reasoning policy steps.
"""
import pytest
import torch
import torch.nn as nn
import sys
from pathlib import Path

TEST_DIR = Path(__file__).resolve().parent
PART10_DIR = TEST_DIR.parent
REPO_ROOT = PART10_DIR.parent

sys.path.append(str(REPO_ROOT / "part_3"))
sys.path.append(str(REPO_ROOT / "part_4"))
sys.path.append(str(PART10_DIR))

from model_modern import GPTModern
from tokenizer import ByteTokenizer
from verifiers import compute_r1_reward
from formatters_r1 import format_reasoning_prompt
from es_r1 import (
    EvolutionStrategiesConfig,
    EvolutionStrategiesTrainer,
    ESStepMetrics
)


def test_perturb_restore_exactness():
    """Verify in-place perturbation (+sigma, -2*sigma, +sigma) strictly restores exact base weights."""
    model = nn.Sequential(
        nn.Linear(16, 32),
        nn.ReLU(),
        nn.Linear(32, 16)
    )
    
    cfg = EvolutionStrategiesConfig(population_size=4, sigma=0.05)
    tok = ByteTokenizer()
    trainer = EvolutionStrategiesTrainer(
        model=model,
        config=cfg,
        tokenizer=tok,
        reward_fn=compute_r1_reward
    )

    original_weights = [p.clone() for p in trainer.trainable_params]

    seed = 12345
    sigma = 0.05

    # 1. Perturb positive: theta + sigma * eps
    trainer.perturb_parameters(seed=seed, alpha=+sigma)
    for p, orig in zip(trainer.trainable_params, original_weights):
        assert not torch.allclose(p, orig), "Weights should change upon perturbation"

    # 2. Perturb negative: subtract 2 * sigma * eps
    trainer.perturb_parameters(seed=seed, alpha=-2.0 * sigma)
    for p, orig in zip(trainer.trainable_params, original_weights):
        assert not torch.allclose(p, orig), "Weights should remain perturbed"

    # 3. Restore: add back +sigma * eps
    trainer.perturb_parameters(seed=seed, alpha=+sigma)
    for p, orig in zip(trainer.trainable_params, original_weights):
        assert torch.allclose(p, orig, atol=1e-6), "Weights must exactly restore to original base values"


def test_deterministic_seed_trick():
    """Verify that identical random seeds deterministically reconstruct the exact same noise tensor."""
    shape = torch.Size([64, 128])
    seed = 42

    noise_1 = EvolutionStrategiesTrainer._generate_noise_tensor(shape, seed, torch.device("cpu"), torch.float32)
    noise_2 = EvolutionStrategiesTrainer._generate_noise_tensor(shape, seed, torch.device("cpu"), torch.float32)
    noise_different = EvolutionStrategiesTrainer._generate_noise_tensor(shape, seed + 1, torch.device("cpu"), torch.float32)

    assert torch.equal(noise_1, noise_2), "Identical seed must produce identical noise tensor"
    assert not torch.equal(noise_1, noise_different), "Different seed must produce distinct noise tensor"


def test_synthetic_objective_gradient_ascent():
    """
    Verify that Evolution Strategies performs valid gradient ascent on a quadratic reward landscape
    without any backpropagation (analytical gradients are never computed).
    Landscape: R(theta) = - ||theta - theta*||^2, where target theta* = [2.0, -3.0].
    """
    class ToyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.theta = nn.Parameter(torch.tensor([0.0, 0.0], dtype=torch.float32))

        def forward(self, x=None):
            return self.theta

    toy_model = ToyModel()
    target = torch.tensor([2.0, -3.0])

    def toy_reward_fn(resp: str, gt: str):
        # Quadratic reward: closer to target gives higher reward
        dist_sq = ((toy_model.theta.data - target) ** 2).sum().item()
        return {"reward": -dist_sq, "is_correct": dist_sq < 0.1}

    cfg = EvolutionStrategiesConfig(
        population_size=16,
        sigma=0.05,
        learning_rate=0.08,
        optimizer_type="sgd",
        standardize_rewards=False
    )
    tok = ByteTokenizer()
    trainer = EvolutionStrategiesTrainer(
        model=toy_model,
        config=cfg,
        tokenizer=tok,
        reward_fn=toy_reward_fn
    )

    init_dist = ((toy_model.theta.data - target) ** 2).sum().item()

    # Perform 15 ES steps
    for _ in range(15):
        # Override evaluate_candidate for toy model
        seeds = [torch.randint(1, 1000000, (1,)).item() for _ in range(cfg.population_size)]
        
        pos_r = []
        neg_r = []
        for s in seeds:
            trainer.perturb_parameters(s, alpha=+cfg.sigma)
            pos_r.append(toy_reward_fn("", "")["reward"])
            trainer.perturb_parameters(s, alpha=-2.0 * cfg.sigma)
            neg_r.append(toy_reward_fn("", "")["reward"])
            trainer.perturb_parameters(s, alpha=+cfg.sigma)

        # Accumulate pseudo-gradient
        advs = [p - n for p, n in zip(pos_r, neg_r)]
        factor = 1.0 / (2.0 * cfg.population_size * cfg.sigma)
        
        trainer.optimizer.zero_grad()
        accum = torch.zeros_like(toy_model.theta.data)
        for s, adv in zip(seeds, advs):
            noise = trainer._generate_noise_tensor(toy_model.theta.shape, s, toy_model.theta.device, toy_model.theta.dtype)
            accum.add_(noise, alpha=adv * factor)
        toy_model.theta.grad = -accum
        trainer.optimizer.step()

    final_dist = ((toy_model.theta.data - target) ** 2).sum().item()
    assert final_dist < init_dist, f"ES should move theta towards target (init: {init_dist:.3f}, final: {final_dist:.3f})"


def test_zero_backpropagation_and_no_autograd():
    """Verify that forward rollouts and verifications never attach autograd graph nodes."""
    tok = ByteTokenizer()
    model = GPTModern(
        vocab_size=tok.vocab_size,
        block_size=64,
        n_layer=1,
        n_head=2,
        n_embd=32,
        use_rmsnorm=True,
        use_swiglu=True,
        rope=True
    )
    
    cfg = EvolutionStrategiesConfig(population_size=2, sigma=0.01, max_new_tokens=10)
    trainer = EvolutionStrategiesTrainer(
        model=model,
        config=cfg,
        tokenizer=tok,
        reward_fn=compute_r1_reward
    )

    prompt = format_reasoning_prompt("What is 1 + 1?")
    reward, eval_res, resp = trainer.evaluate_candidate(prompt, "2")

    # Verify no gradients were generated on candidate rollout
    for p in model.parameters():
        assert p.grad is None, "Candidate forward rollout must not compute or attach gradients"
    assert isinstance(reward, float)


def test_end_to_end_es_step_with_r1_verifiers():
    """Verify a complete step of ES on GPTModern with RLVR reasoning verifiers."""
    tok = ByteTokenizer()
    model = GPTModern(
        vocab_size=tok.vocab_size,
        block_size=64,
        n_layer=2,
        n_head=2,
        n_embd=64,
        use_rmsnorm=True,
        use_swiglu=True,
        rope=True
    )

    cfg = EvolutionStrategiesConfig(
        population_size=4,
        sigma=0.02,
        learning_rate=1e-3,
        max_new_tokens=16,
        standardize_rewards=True
    )

    trainer = EvolutionStrategiesTrainer(
        model=model,
        config=cfg,
        tokenizer=tok,
        reward_fn=compute_r1_reward
    )

    prompts = [
        (format_reasoning_prompt("What is 2 + 3?"), "5"),
        (format_reasoning_prompt("Compute 4 * 2."), "8"),
    ]

    initial_param = trainer.trainable_params[0].clone()
    metrics = trainer.step(prompts)

    assert isinstance(metrics, ESStepMetrics)
    assert metrics.step == 1
    assert metrics.grad_norm >= 0.0
    assert len(metrics.sample_generations) > 0
    # Parameters should have been updated by the optimizer step
    assert not torch.equal(trainer.trainable_params[0], initial_param), "Base model parameters should update after ES step"
