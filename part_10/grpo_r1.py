"""Group Relative Policy Optimization (GRPO) implementation for DeepSeek-R1.
Calculates group-relative advantages and the clipped policy surrogate loss.
No value/critic network is used.
"""
from __future__ import annotations
import torch
from dataclasses import dataclass
from typing import Optional


@dataclass
class GRPOR1LossOutput:
    policy_loss: torch.Tensor
    kl_penalty: torch.Tensor
    approx_kl: torch.Tensor
    total_loss: torch.Tensor


def compute_group_relative_advantages(rewards: torch.Tensor, group_size: int, eps: float = 1e-6) -> torch.Tensor:
    """
    Standardizes rewards within each prompt's group of G rollouts.
    rewards: (B,) where B = num_prompts * group_size
    returns: (B,) standardized advantages
    """
    B = rewards.shape[0]
    advantages = torch.zeros_like(rewards)
    
    num_groups = B // group_size
    for g in range(num_groups):
        start = g * group_size
        end = start + group_size
        grp_r = rewards[start:end]
        
        mean_r = grp_r.mean()
        std_r = grp_r.std()
        
        if std_r > eps:
            advantages[start:end] = (grp_r - mean_r) / (std_r + eps)
        else:
            # Fallback to difference from mean when all rollouts have identical score
            advantages[start:end] = grp_r - mean_r
            
    return advantages


def grpo_r1_loss(
    new_logp: torch.Tensor,
    old_logp: torch.Tensor,
    advantages: torch.Tensor,
    clip_ratio: float = 0.2,
    kl_coef: float = 0.01,
    kl_ref: Optional[torch.Tensor] = None
) -> GRPOR1LossOutput:
    """
    Calculates PPO-style clipped surrogate policy loss on response tokens,
    with an explicit KL divergence regularization penalty against the reference model.
    new_logp, old_logp, advantages: (N_act,) flat tensors over action tokens
    """
    device = new_logp.device
    if new_logp.numel() == 0:
        zero = torch.tensor(0.0, device=device)
        return GRPOR1LossOutput(zero, zero, zero, zero)
        
    # Importance sampling ratio: rho = pi_theta(a|s) / pi_old(a|s)
    ratio = torch.exp(new_logp - old_logp)
    
    surr1 = ratio * advantages
    surr2 = torch.clamp(ratio, 1.0 - clip_ratio, 1.0 + clip_ratio) * advantages
    policy_loss = -torch.mean(torch.min(surr1, surr2))
    
    # Empirical divergence between old rollout policy and current updated policy
    approx_kl = torch.mean(old_logp - new_logp)
    
    # Reference policy divergence penalty (DeepSeek-R1 KL term)
    kl_penalty = kl_ref if kl_ref is not None else torch.tensor(0.0, device=device)
    
    total_loss = policy_loss + kl_coef * kl_penalty
    
    return GRPOR1LossOutput(
        policy_loss=policy_loss,
        kl_penalty=kl_penalty,
        approx_kl=approx_kl,
        total_loss=total_loss
    )

