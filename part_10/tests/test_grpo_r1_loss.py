import pytest
import torch
import sys
from pathlib import Path

TEST_DIR = Path(__file__).resolve().parent
PART10_DIR = TEST_DIR.parent
sys.path.append(str(PART10_DIR))

from grpo_r1 import compute_group_relative_advantages, grpo_r1_loss


def test_group_relative_advantages_standardization():
    # 2 prompts, group size = 4
    # Group 1 rewards: [1.0, 2.0, 3.0, 4.0] -> mean = 2.5
    # Group 2 rewards: [0.0, 0.0, 0.0, 0.0] -> mean = 0.0, std = 0.0
    rewards = torch.tensor([1.0, 2.0, 3.0, 4.0, 0.0, 0.0, 0.0, 0.0])
    group_size = 4
    adv = compute_group_relative_advantages(rewards, group_size=group_size)

    # First group should have zero mean and unit variance
    g1_adv = adv[:4]
    assert torch.isclose(g1_adv.mean(), torch.tensor(0.0), atol=1e-5)
    assert torch.isclose(g1_adv.std(), torch.tensor(1.0), atol=1e-4)

    # Second group with identical rewards should have zero advantages
    g2_adv = adv[4:]
    assert torch.allclose(g2_adv, torch.tensor(0.0), atol=1e-5)


def test_grpo_loss_clipping():
    # Action tokens: 4 tokens
    new_logp = torch.tensor([-0.5, -0.8, -1.2, -0.3], requires_grad=True)
    old_logp = torch.tensor([-0.7, -0.6, -1.0, -0.4])
    adv = torch.tensor([1.5, -1.0, 0.5, -0.2])

    loss_out = grpo_r1_loss(new_logp, old_logp, adv, clip_ratio=0.2, kl_coef=0.01)

    assert loss_out.total_loss.requires_grad
    loss_out.total_loss.backward()
    assert new_logp.grad is not None
    assert torch.isfinite(loss_out.total_loss)

