"""Interactive DeepSeek-R1 Reasoning & Verifier Demonstration.
Generates step-by-step reasoning solutions and validates them with the RLVR engine.
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path
import torch

CURRENT_DIR = Path(__file__).resolve().parent
REPO_ROOT = CURRENT_DIR.parent
sys.path.append(str(REPO_ROOT / "part_3"))
sys.path.append(str(CURRENT_DIR))

from model_modern import GPTModern
from tokenizer import ByteTokenizer
from formatters_r1 import format_reasoning_prompt, extract_think_and_answer
from verifiers import compute_r1_reward
from dataset_reasoning import get_reasoning_dataset


def run_reasoning_demo(checkpoint_path: str | None = None, cpu: bool = True):
    device = torch.device("cpu" if cpu or not torch.cuda.is_available() else "cuda")
    tok = ByteTokenizer()
    
    # Load configuration
    block_size = 256
    n_layer = 2
    n_head = 2
    n_embd = 128
    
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

    if checkpoint_path and Path(checkpoint_path).exists():
        print(f"Loading checkpoint from: {checkpoint_path}")
        ckpt = torch.load(checkpoint_path, map_location=device)
        policy.load_state_dict(ckpt["model"])
    else:
        print("Running in demonstration mode with initialized modern transformer...")

    policy.eval()

    test_questions = [
        ("What is 14 + 27?", "41"),
        ("Compute the value of 8 * 7 - 12.", "44"),
        ("Alice has 5 apples. She buys 3 boxes with 4 apples each. How many total apples does she have?", "17"),
    ]

    print("\n" + "=" * 70)
    print("      DEEPSEEK-R1 REASONING & VERIFIER DEMONSTRATION (RLVR)      ")
    print("=" * 70)

    for i, (question, ground_truth) in enumerate(test_questions, start=1):
        prompt_text = format_reasoning_prompt(question)
        input_ids = tok.encode(prompt_text).unsqueeze(0).to(device)

        with torch.no_grad():
            out_ids = policy.generate(
                input_ids,
                max_new_tokens=90,
                temperature=0.8,
                top_k=30
            )[0].tolist()

        boundary = input_ids.shape[1]
        response_ids = out_ids[boundary:]
        response_text = tok.decode(response_ids)

        thought, answer, is_strict = extract_think_and_answer(response_text)
        verifier_eval = compute_r1_reward(response_text, ground_truth)

        print(f"\n[Problem {i}]: {question}")
        print(f"[Ground Truth]: {ground_truth}")
        print("-" * 50)
        print("GENERATED MODEL OUTPUT:")
        print(response_text if response_text.strip() else "(Empty response)")
        print("-" * 50)
        print("VERIFIER DECOMPOSITION:")
        print(f"  • Strict XML Format:   {'✅ Valid' if is_strict else '⚠️ Incomplete/Malformed'}")
        print(f"  • Extracted Thought:   \"{thought}\"")
        print(f"  • Extracted Answer:    \"{answer}\"")
        print(f"  • Format Reward:       {verifier_eval['format_reward']:+.2f}")
        print(f"  • Accuracy Reward:     {verifier_eval['accuracy_reward']:+.2f}")
        print(f"  • Total Composite R:   {verifier_eval['reward']:+.2f}")
        print(f"  • Verification Status: {'🎉 PASS (Correct)' if verifier_eval['is_correct'] else '❌ FAIL (Incorrect)'}")
        print("=" * 70)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, default="runs/r1-demo/model_r1_final.pt")
    parser.add_argument("--cpu", action="store_true", default=True)
    args = parser.parse_args()

    run_reasoning_demo(checkpoint_path=args.ckpt, cpu=args.cpu)


if __name__ == "__main__":
    main()
