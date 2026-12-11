# Repository layout (Part 10 — DeepSeek-R1 Reasoning with RLVR & GRPO & Evolution Strategies)
#
#   part_10/
#     orchestrator.py          # runs unit tests + complete RLVR / ES training demo
#     README.md                # comprehensive concept notes on RLVR, GRPO, and ES-at-Scale
#     formatters_r1.py         # reasoning prompt template and <think>/<answer> extraction
#     verifiers.py             # deterministic rule-based reward engine (format + accuracy)
#     dataset_reasoning.py     # verifiable math and logic reasoning benchmark generator
#     grpo_r1.py               # group relative advantages and clipped policy surrogate loss
#     train_r1.py              # end-to-end RLVR training loop without value model
#     demo_r1.py               # interactive generation and real-time verifier inspection
#     es_r1.py                 # Evolution Strategies (ES-at-Scale) zero-backprop trainer
#     demo_es.py               # interactive ES post-training demonstration
#     tests/
#       test_formatters_r1.py  # prompt and tag extraction tests
#       test_verifiers.py      # deterministic reward tests
#       test_grpo_r1_loss.py   # GRPO advantage and loss tests
#       test_es.py             # Evolution Strategies zero-backprop & seed trick tests
#     runs/                    # (created at runtime) checkpoints and metrics
#
# Run from inside `part_10/`:
#   cd part_10
#   python3 orchestrator.py --demo
#   python3 orchestrator.py --es
#   pytest -v tests

from __future__ import annotations
import argparse
import pathlib
import subprocess
import sys
import shlex

ROOT = pathlib.Path(__file__).resolve().parent


def run(cmd: str):
    print(f"\n>>> {cmd}")
    res = subprocess.run(shlex.split(cmd), cwd=ROOT)
    if res.returncode != 0:
        sys.exit(res.returncode)


def main():
    p = argparse.ArgumentParser(description="Part 10 Orchestrator: DeepSeek-R1 RLVR & Evolution Strategies")
    p.add_argument("--demo", action="store_true", help="Run end-to-end GRPO training and generation demo")
    p.add_argument("--es", action="store_true", help="Run Evolution Strategies (ES-at-Scale) post-training demo")
    p.add_argument("--steps", type=int, default=10, help="Smoke training steps for demo")
    args = p.parse_args()

    py = sys.executable

    # 1. Run full unit test suite (including ES unit tests)
    print("Executing Part 10 Unit Tests (Verifiers, Formatters, GRPO Loss, Evolution Strategies)...")
    run(f"{py} -m pytest -v tests")

    # 2. If --demo, execute smoke RLVR GRPO training and evaluation demo
    if args.demo:
        print("\nRunning DeepSeek-R1 RLVR GRPO Training...")
        run(f"{py} train_r1.py --steps {args.steps} --batch_prompts 2 --group_size 4 --out runs/r1-demo --cpu")

        print("\nRunning DeepSeek-R1 Interactive Inference Demo...")
        run(f"{py} demo_r1.py --ckpt runs/r1-demo/model_r1_final.pt --cpu")

    # 3. If --es, execute Evolution Strategies post-training demo
    if args.es:
        print("\nRunning Evolution Strategies at Scale (ES-at-Scale) Demo...")
        run(f"{py} demo_es.py --steps 5 --population 4 --cpu")

    print("\nPart 10 checks complete. ✅")


if __name__ == "__main__":
    main()


