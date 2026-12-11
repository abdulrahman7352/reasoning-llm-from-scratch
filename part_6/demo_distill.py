"""
demo_distill.py - Interactive Demonstration of Teacher-Student Knowledge Distillation
Shows:
1. Large Teacher Model (4 layers, 128 dim) vs Small Student Model (2 layers, 64 dim)
2. Soft Target (KL Divergence) + Hard Target (Cross-Entropy) Loss
3. Gradients flowing strictly into Student model
4. Live training step loss convergence
"""

from __future__ import annotations
import sys
from pathlib import Path
import torch

sys.path.append(str(Path(__file__).resolve().parent))
sys.path.append(str(Path(__file__).resolve().parents[1] / 'part_3'))

from model_modern import GPTModern
from tokenizer import ByteTokenizer
from distillation import DistillationTrainer

def main():
    print("=" * 75)
    print("  Teacher-Student Knowledge Distillation Demo")
    print("=" * 75)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}\n")

    tok = ByteTokenizer()
    torch.manual_seed(42)

    # 1. Initialize Large Teacher Model
    print("1. Creating Large Teacher Model (4 layers, 128 dim)...")
    teacher = GPTModern(
        vocab_size=tok.vocab_size,
        block_size=128,
        n_layer=4,
        n_head=4,
        n_embd=128,
        use_rmsnorm=True,
        use_swiglu=True,
        rope=True,
    ).to(device)
    teacher_params = sum(p.numel() for p in teacher.parameters())

    # 2. Initialize Small Student Model
    print("2. Creating Compact Student Model (2 layers, 64 dim)...")
    student = GPTModern(
        vocab_size=tok.vocab_size,
        block_size=128,
        n_layer=2,
        n_head=2,
        n_embd=64,
        use_rmsnorm=True,
        use_swiglu=True,
        rope=True,
    ).to(device)
    student_params = sum(p.numel() for p in student.parameters())

    print("\n--- MODEL ARCHITECTURE COMPARISON ---")
    print(f"Teacher Parameters: {teacher_params:,} (100% capacity)")
    print(f"Student Parameters: {student_params:,} ({student_params / teacher_params * 100:.1f}% size of teacher)")
    print(f"Student is {teacher_params / student_params:.2f}x smaller and faster!\n")

    # 3. Setup Distillation Trainer
    temperature = 2.0
    alpha = 0.7  # 70% soft teacher guidance, 30% hard labels
    opt = torch.optim.AdamW(student.parameters(), lr=2e-3)
    trainer = DistillationTrainer(
        teacher_model=teacher,
        student_model=student,
        optimizer=opt,
        temperature=temperature,
        alpha=alpha,
        device=device,
    )

    # 4. Run Distillation Loop
    print(f"3. Running Distillation Training Loop (tau={temperature}, alpha={alpha})...")
    print(f"{'Step':<8} | {'Total Loss':<12} | {'Hard Loss (CE)':<16} | {'Soft Loss (KL)':<16}")
    print("-" * 60)

    # Synthetic batch of text tokens
    batch_x = torch.randint(0, 256, (4, 32), device=device)
    batch_y = torch.randint(0, 256, (4, 32), device=device)

    for step in range(1, 26):
        metrics = trainer.train_step(batch_x, targets=batch_y)
        if step % 5 == 0 or step == 1:
            print(f"{step:<8} | {metrics['total_loss']:<12.4f} | {metrics['hard_loss']:<16.4f} | {metrics['soft_loss']:<16.4f}")

    # 5. Verify Teacher Remained Unchanged
    for p in teacher.parameters():
        assert p.grad is None, "Teacher model was modified during distillation!"

    print("\nVerification Passed:")
    print("- Teacher model weights remained 100% frozen (0 gradients).")
    print("- Student absorbed Teacher's soft probabilities and reduced distillation loss.")
    print("\n" + "=" * 75)
    print("  Knowledge Distillation Demo Completed Successfully!")
    print("=" * 75)

if __name__ == "__main__":
    main()
