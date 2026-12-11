"""End-to-End DeepSeek-R1 RLVR Training Loop.
Optimizes a modern transformer policy using GRPO on verifiable mathematical reasoning tasks.
No neural reward model is required.
"""
from __future__ import annotations
import argparse
import sys
import os
import json
from pathlib import Path
import torch
import torch.nn as nn

# Include part_3 and part_4 paths for modern architecture and tokenizer
CURRENT_DIR = Path(__file__).resolve().parent
REPO_ROOT = CURRENT_DIR.parent
sys.path.append(str(REPO_ROOT / "part_3"))
sys.path.append(str(REPO_ROOT / "part_4"))
sys.path.append(str(CURRENT_DIR))

from model_modern import GPTModern
from tokenizer import ByteTokenizer
from formatters_r1 import format_reasoning_prompt, extract_think_and_answer
from verifiers import compute_r1_reward
from dataset_reasoning import get_reasoning_dataset
from grpo_r1 import compute_group_relative_advantages, grpo_r1_loss


def shift_labels(x: torch.Tensor) -> torch.Tensor:
    return x[:, 1:].contiguous()


def gather_logprobs(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    logp = torch.log_softmax(logits, dim=-1)
    return logp.gather(-1, labels.unsqueeze(-1)).squeeze(-1)


def get_token_logprobs(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Returns log p(x[t+1] | x[:t]) for all tokens."""
    logits, _, _ = model(x, None)
    labels = shift_labels(x)
    return gather_logprobs(logits[:, :-1, :], labels)


def main():
    parser = argparse.ArgumentParser(description="Train DeepSeek-R1 style reasoning with GRPO & RLVR")
    parser.add_argument("--out", type=str, default="runs/r1-demo", help="Output directory for checkpoints")
    parser.add_argument("--steps", type=int, default=20, help="Number of GRPO optimization steps")
    parser.add_argument("--batch_prompts", type=int, default=2, help="Distinct reasoning prompts per step")
    parser.add_argument("--group_size", type=int, default=4, help="Completions per prompt (G)")
    parser.add_argument("--block_size", type=int, default=256, help="Maximum sequence context length")
    parser.add_argument("--max_new_tokens", type=int, default=80, help="Tokens to generate for reasoning & answer")
    parser.add_argument("--lr", type=float, default=2e-5, help="Learning rate for AdamW")
    parser.add_argument("--kl_coef", type=float, default=0.02, help="Coefficient for KL divergence penalty")
    parser.add_argument("--temperature", type=float, default=1.0, help="Sampling temperature")
    parser.add_argument("--n_layer", type=int, default=2, help="Transformer layers")
    parser.add_argument("--n_head", type=int, default=2, help="Attention heads")
    parser.add_argument("--n_embd", type=int, default=128, help="Embedding dimension")
    parser.add_argument("--cpu", action="store_true", help="Force CPU training")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"[DeepSeek-R1 RLVR] Device: {device} | Group Size G: {args.group_size} | Prompts/Step: {args.batch_prompts}")

    # Tokenizer
    tok = ByteTokenizer()
    vocab_size = tok.vocab_size

    # Initialize Policy Network (Modern LLaMA/DeepSeek architecture: RMSNorm + RoPE + SwiGLU)
    policy = GPTModern(
        vocab_size=vocab_size,
        block_size=args.block_size,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        use_rmsnorm=True,
        use_swiglu=True,
        rope=True
    ).to(device)

    # Initialize Frozen Reference Policy for KL Divergence constraint
    ref_policy = GPTModern(
        vocab_size=vocab_size,
        block_size=args.block_size,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        use_rmsnorm=True,
        use_swiglu=True,
        rope=True
    ).to(device)
    ref_policy.load_state_dict(policy.state_dict())
    for p in ref_policy.parameters():
        p.requires_grad = False
    ref_policy.eval()

    optimizer = torch.optim.AdamW(policy.parameters(), lr=args.lr, betas=(0.9, 0.99))

    # Dataset of reasoning problems
    problem_pool = get_reasoning_dataset(32)
    pool_idx = 0

    metrics_log = []

    print("\nStarting GRPO Reinforcement Learning with Verifiable Rewards (RLVR)...")
    print("-" * 75)

    for step in range(1, args.steps + 1):
        # 1. Fetch prompts
        prompts_batch = []
        for _ in range(args.batch_prompts):
            prompts_batch.append(problem_pool[pool_idx % len(problem_pool)])
            pool_idx += 1

        seq_list = []
        boundary_list = []
        prompt_group_ids = []
        raw_rewards = []
        fmt_flags = []
        acc_flags = []
        think_lens = []

        # 2. Rollout G completions per prompt
        policy.eval()
        with torch.no_grad():
            for pid, prob in enumerate(prompts_batch):
                prompt_text = format_reasoning_prompt(prob.instruction)
                p_ids = tok.encode(prompt_text).tolist()

                for g in range(args.group_size):
                    input_tensor = torch.tensor([p_ids], dtype=torch.long, device=device)
                    # Autoregressively generate reasoning rollout
                    out_ids = policy.generate(
                        input_tensor,
                        max_new_tokens=args.max_new_tokens,
                        temperature=args.temperature,
                        top_k=40
                    )[0].tolist()

                    boundary = len(p_ids[-args.block_size:])
                    resp_ids = out_ids[boundary:]
                    response_text = tok.decode(resp_ids)

                    # Deterministic Verifier Score (RLVR)
                    score_dict = compute_r1_reward(response_text, prob.ground_truth)

                    seq_list.append(torch.tensor(out_ids, dtype=torch.long))
                    boundary_list.append(boundary)
                    prompt_group_ids.append(pid)
                    raw_rewards.append(score_dict["reward"])
                    fmt_flags.append(1.0 if score_dict["is_strict_format"] else 0.0)
                    acc_flags.append(1.0 if score_dict["is_correct"] else 0.0)
                    thought_str = score_dict["thought"] or ""
                    think_lens.append(len(thought_str))

        # 3. Batch collation and response masking
        B = len(seq_list)
        max_seq_len = min(args.block_size, max(s.numel() for s in seq_list))
        seq_tensor = torch.zeros(B, max_seq_len, dtype=torch.long, device=device)
        act_mask = torch.zeros(B, max_seq_len - 1, dtype=torch.bool, device=device)

        for i, (ids, bnd) in enumerate(zip(seq_list, boundary_list)):
            cur_len = min(ids.numel(), max_seq_len)
            seq_tensor[i, :cur_len] = ids[:cur_len]
            # Response tokens only (exclude prompt tokens from policy gradient)
            resp_start = max(0, min(bnd - 1, max_seq_len - 2))
            resp_end = cur_len - 1
            if resp_end > resp_start:
                act_mask[i, resp_start:resp_end] = True

        # 4. Compute rollout log-probabilities and reference KL
        with torch.no_grad():
            old_logprobs_all = get_token_logprobs(policy, seq_tensor)
            ref_logprobs_all = get_token_logprobs(ref_policy, seq_tensor)

        old_logp_flat = old_logprobs_all[act_mask].detach()
        ref_logp_flat = ref_logprobs_all[act_mask].detach()
        kl_per_token = old_logp_flat - ref_logp_flat

        # 5. Group relative advantages
        rewards_tensor = torch.tensor(raw_rewards, dtype=torch.float, device=device)
        advantages_per_traj = compute_group_relative_advantages(rewards_tensor, group_size=args.group_size)

        # Broadcast trajectory advantage to token level
        traj_idx_for_token = []
        for i in range(B):
            n_tokens = int(act_mask[i].sum().item())
            traj_idx_for_token.extend([i] * n_tokens)
        traj_idx_tensor = torch.tensor(traj_idx_for_token, dtype=torch.long, device=device)

        if old_logp_flat.numel() > 0:
            advantages_flat = advantages_per_traj[traj_idx_tensor]
        else:
            advantages_flat = torch.zeros(0, dtype=torch.float, device=device)

        # 6. Policy update with GRPO loss
        policy.train()
        optimizer.zero_grad()

        new_logprobs_all = get_token_logprobs(policy, seq_tensor)
        new_logp_flat = new_logprobs_all[act_mask]

        loss_out = grpo_r1_loss(
            new_logp=new_logp_flat,
            old_logp=old_logp_flat,
            advantages=advantages_flat,
            kl_coef=args.kl_coef,
            kl_ref=kl_per_token.mean() if kl_per_token.numel() > 0 else None
        )

        loss_out.total_loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        optimizer.step()

        # Metrics
        mean_reward = float(rewards_tensor.mean().item())
        mean_fmt = float(sum(fmt_flags) / len(fmt_flags))
        mean_acc = float(sum(acc_flags) / len(acc_flags))
        mean_len = float(sum(think_lens) / len(think_lens))

        step_info = {
            "step": step,
            "total_loss": float(loss_out.total_loss.item()),
            "policy_loss": float(loss_out.policy_loss.item()),
            "mean_reward": mean_reward,
            "format_accuracy": mean_fmt,
            "math_accuracy": mean_acc,
            "mean_think_chars": mean_len
        }
        metrics_log.append(step_info)

        if step % 5 == 0 or step == args.steps:
            print(f"Step {step:02d}/{args.steps:02d} | Loss: {loss_out.total_loss.item():.4f} | "
                  f"Reward: {mean_reward:+.3f} | Format: {mean_fmt*100:4.1f}% | "
                  f"Math Acc: {mean_acc*100:4.1f}% | Think Len: {mean_len:4.1f} chars")

    # Save final model and metrics
    save_path = out_dir / "model_r1_final.pt"
    torch.save({
        "step": args.steps,
        "model": policy.state_dict(),
        "config": {
            "vocab_size": vocab_size,
            "block_size": args.block_size,
            "n_layer": args.n_layer,
            "n_head": args.n_head,
            "n_embd": args.n_embd,
        }
    }, save_path)

    with open(out_dir / "training_metrics.json", "w") as f:
        json.dump(metrics_log, f, indent=2)

    print(f"\nTraining complete. Checkpoint saved to: {save_path}")
    print(f"Metrics saved to: {out_dir / 'training_metrics.json'}")


if __name__ == "__main__":
    main()

