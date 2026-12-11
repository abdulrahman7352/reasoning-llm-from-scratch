from __future__ import annotations
import torch
import torch.nn as nn
import sys
from pathlib import Path

# Add paths
sys.path.append(str(Path(__file__).resolve().parents[1]))
sys.path.append(str(Path(__file__).resolve().parents[2] / 'part_3'))

from distillation import DistillationLoss, DistillationTrainer, generate_sequence_distillation_dataset
from model_modern import GPTModern

def test_distillation_loss_zero_when_identical():
    """When student logits equal teacher logits, KL divergence must be 0.0."""
    torch.manual_seed(42)
    criterion = DistillationLoss(temperature=2.0, alpha=1.0) # 100% soft loss

    logits = torch.randn(2, 8, 32)
    loss, metrics = criterion(student_logits=logits, teacher_logits=logits)

    assert abs(loss.item()) < 1e-5, f"KL divergence between identical distributions must be 0, got {loss.item()}"
    assert abs(metrics["kl_div"]) < 1e-5


def test_distillation_teacher_frozen_student_trained():
    """Teacher weights must never receive gradients; Student weights must receive gradients."""
    torch.manual_seed(42)
    teacher = nn.Linear(32, 64)
    student = nn.Linear(32, 64)
    opt = torch.optim.SGD(student.parameters(), lr=0.01)

    trainer = DistillationTrainer(teacher_model=teacher, student_model=student, optimizer=opt, temperature=2.0, alpha=0.5)

    x = torch.randn(4, 32)
    targets = torch.randint(0, 64, (4,))

    # Custom train step check
    metrics = trainer.train_step(x, targets=targets)
    assert "total_loss" in metrics

    # Verify teacher parameters have NO gradients
    for p in trainer.teacher.parameters():
        assert p.grad is None, "Teacher parameter must not receive gradients"

    # Verify student parameters received gradients
    for p in trainer.student.parameters():
        assert p.grad is not None, "Student parameter must receive gradients"


def test_temperature_scaling_softening():
    """Higher temperature must soften probability distributions (closer to uniform)."""
    logits = torch.tensor([[10.0, -10.0, 0.0]])

    probs_tau1 = torch.softmax(logits / 1.0, dim=-1)
    probs_tau5 = torch.softmax(logits / 5.0, dim=-1)

    # Standard temperature is heavily peaked
    assert probs_tau1[0, 0] > 0.99
    # Softened temperature spreads probability mass into secondary classes
    assert probs_tau5[0, 0] < 0.90
    assert probs_tau5[0, 2] > probs_tau1[0, 2]


def test_distillation_with_gpt_modern_models():
    """Verifies Teacher-Student distillation on real GPTModern transformer architectures."""
    torch.manual_seed(42)
    
    # Large Teacher: 4 layers, 128 embedding dim
    teacher = GPTModern(
        vocab_size=256,
        block_size=64,
        n_layer=4,
        n_head=4,
        n_embd=128,
        use_rmsnorm=True,
        use_swiglu=True,
        rope=True,
    )

    # Small Student: 2 layers, 64 embedding dim (half the size!)
    student = GPTModern(
        vocab_size=256,
        block_size=64,
        n_layer=2,
        n_head=2,
        n_embd=64,
        use_rmsnorm=True,
        use_swiglu=True,
        rope=True,
    )

    opt = torch.optim.AdamW(student.parameters(), lr=1e-3)
    trainer = DistillationTrainer(teacher_model=teacher, student_model=student, optimizer=opt, temperature=2.0, alpha=0.7)

    x = torch.randint(0, 256, (2, 16))
    targets = torch.randint(0, 256, (2, 16))

    metrics = trainer.train_step(x, targets=targets)
    assert metrics["total_loss"] > 0.0
    assert metrics["soft_loss"] > 0.0
    assert metrics["hard_loss"] > 0.0


def test_sequence_distillation_generator():
    """Verifies sequence-level distillation dataset generation."""
    torch.manual_seed(42)
    teacher = GPTModern(
        vocab_size=256,
        block_size=64,
        n_layer=2,
        n_head=2,
        n_embd=64,
        use_rmsnorm=True,
        use_swiglu=True,
        rope=True,
    )
    prompts = [torch.tensor([[10, 65, 66]])] # '\nAB'
    dataset = generate_sequence_distillation_dataset(teacher, prompts, max_new_tokens=5, temperature=0.0)

    assert len(dataset) == 1
    prompt_out, resp_out = dataset[0]
    assert prompt_out.shape == (1, 3)
    assert resp_out.shape == (1, 5)
