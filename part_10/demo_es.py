"""Interactive Demonstration of Evolution Strategies at Scale (ES-at-Scale).

Fine-tunes a modern transformer policy on verifiable mathematical and logical reasoning
using pure Evolution Strategies (zero backpropagation, zero activation memory graphs).

Paper: "Evolution Strategies at Scale: LLM Fine-Tuning Beyond Reinforcement Learning"
       (Cognizant AI Lab, MIT, UCLA, UT Austin; ICML 2026 / PMLR 2026).
"""
from __future__ import annotations
import argparse
import sys
import time
from pathlib import Path
import torch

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
from es_r1 import EvolutionStrategiesConfig, EvolutionStrategiesTrainer


def run_evolution_demo(
    steps: int = 5,
    population_size: int = 6,
    sigma: float = 0.02,
    lr: float = 2e-3,
    cpu: bool = True
):
    device = torch.device("cpu" if cpu or not torch.cuda.is_available() else "cuda")
    tok = ByteTokenizer()

    print("\n" + "=" * 78)
    print("      EVOLUTION STRATEGIES AT SCALE (ES-at-Scale) POST-TRAINING DEMO      ")
    print("          Zero-Backpropagation LLM Fine-Tuning Beyond RL (ICML 2026)      ")
    print("=" * 78)

    # 1. Initialize modern transformer policy
    block_size = 128
    n_layer = 2
    n_head = 2
    n_embd = 64

    policy = GPTModern(
        vocab_size=tok.vocab_size,
        block_size=block_size,
        n_layer=n_layer,
        n_head=n_head,
        n_embd=n_embd,
        use_rmsnorm=True,
        use_swiglu=True,
        rope=True
    ).to(device)

    total_params = sum(p.numel() for p in policy.parameters())
    print(f"\n[Model Architecture]: Modern GPT (RMSNorm + SwiGLU + RoPE)")
    print(f"  • Total Parameters:  {total_params:,}")
    print(f"  • Device:            {device}")
    print(f"  • Backpropagation:   DISABLED (0 bytes autograd activation memory)")
    print(f"  • Perturbation Std:  sigma = {sigma}")
    print(f"  • Population Size:   P = {population_size} mirrored pairs (2P = {population_size * 2} rollouts/step)")
    print(f"  • Learning Rate:     eta = {lr}")
    print(f"  • Optimizer:         Adam on Zeroth-Order Monte Carlo Pseudo-Gradient")

    # 2. Configure ES Trainer
    cfg = EvolutionStrategiesConfig(
        population_size=population_size,
        sigma=sigma,
        learning_rate=lr,
        optimizer_type="adam",
        standardize_rewards=True,
        max_new_tokens=48,
        temperature=0.7,
        top_k=20
    )

    trainer = EvolutionStrategiesTrainer(
        model=policy,
        config=cfg,
        tokenizer=tok,
        reward_fn=compute_r1_reward,
        device=device
    )

    # 3. Load reasoning benchmark prompts
    dataset = get_reasoning_dataset(n=12)
    prompt_pairs = [
        (format_reasoning_prompt(ex.instruction), ex.ground_truth)
        for ex in dataset
    ]

    # Pre-training baseline test
    test_q, test_gt = prompt_pairs[0]
    print("\n" + "-" * 78)
    print("INITIAL REASONING INSPECTION (Step 0 - Before Evolution):")
    print(f"Problem: {dataset[0].instruction} (Ground Truth: {test_gt})")
    with torch.no_grad():
        initial_reward, eval_res, initial_resp = trainer.evaluate_candidate(test_q, test_gt)
    print(f"Output:  {initial_resp.strip() if initial_resp.strip() else '(No output generated)'}")
    print(f"Reward:  {initial_reward:+.2f} | Strict XML: {eval_res.get('is_strict_format', False)} | Correct: {eval_res.get('is_correct', False)}")
    print("-" * 78)

    # 4. Evolution Optimization Loop
    print("\nStarting Evolutionary Post-Training Loop...")
    print(f"{'Step':>5} | {'Mean R':>8} | {'Max R':>8} | {'Min R':>8} | {'Format%':>8} | {'Acc%':>6} | {'||g||':>8} | {'Time (s)':>8}")
    print("-" * 78)

    for step_idx in range(1, steps + 1):
        # Pick 2 prompts for this step's population rollout
        batch_slice = prompt_pairs[(step_idx * 2) % len(prompt_pairs): (step_idx * 2 + 2) % len(prompt_pairs)]
        if len(batch_slice) < 2:
            batch_slice = prompt_pairs[:2]

        metrics = trainer.step(batch_slice)

        print(
            f"{metrics.step:>5} | "
            f"{metrics.mean_reward:>+8.2f} | "
            f"{metrics.max_reward:>+8.2f} | "
            f"{metrics.min_reward:>+8.2f} | "
            f"{metrics.format_compliance_rate * 100:>7.1f}% | "
            f"{metrics.accuracy_rate * 100:>5.1f}% | "
            f"{metrics.grad_norm:>8.4f} | "
            f"{metrics.step_duration_sec:>8.2f}s"
        )

    # 5. Post-evolution verification
    print("\n" + "=" * 78)
    print("POST-EVOLUTION EVALUATION & COMPARISON:")
    print("=" * 78)

    eval_samples = [
        ("What is 14 + 27?", "41"),
        ("Compute the value of 8 * 7 - 12.", "44"),
    ]

    for q_idx, (q_text, gt) in enumerate(eval_samples, start=1):
        p_formatted = format_reasoning_prompt(q_text)
        with torch.no_grad():
            r, res, resp = trainer.evaluate_candidate(p_formatted, gt)
        thought, ans, is_strict = extract_think_and_answer(resp)

        print(f"\n[Problem {q_idx}]: {q_text} -> Ground Truth: {gt}")
        print("Model Generation:")
        print(resp.strip() if resp.strip() else "(Empty)")
        print(f"Decomposition: Strict Format: {is_strict} | Thought: '{thought}' | Ans: '{ans}'")
        print(f"Verifier Reward: {r:+.2f} ({'✅ PASS' if res.get('is_correct') else '❌ FAIL'})")

    print("\n" + "=" * 78)
    print("Evolution Strategies Demonstration Successfully Completed! 🎉")
    print("Key Takeaways:")
    print("  1. No backpropagation: 100% of forward passes ran with zero autograd graphs.")
  
    print("  2. Memory footprint: Exactly 1 base model copy maintained via the Seed Trick.")
    print("  3. Direct parameter space exploration eliminates token-level reward hacking.")
    print("=" * 78 + "\n")


def main():
    parser = argparse.ArgumentParser(description="Evolution Strategies (ES-at-Scale) Post-Training Demo")
    parser.add_argument("--steps", type=int, default=5, help="Number of ES optimization steps")
    parser.add_argument("--population", type=int, default=4, help="Number of antithetic pairs (P)")
    parser.add_argument("--sigma", type=float, default=0.02, help="Noise standard deviation")
    parser.add_argument("--lr", type=float, default=2e-3, help="Learning rate for base parameter update")
    parser.add_argument("--cpu", action="store_true", default=True, help="Force CPU execution")
    args = parser.parse_args()

    run_evolution_demo(
        steps=args.steps,
        population_size=args.population,
        sigma=args.sigma,
        lr=args.lr,
        cpu=args.cpu
    )


if __name__ == "__main__":
    main()
