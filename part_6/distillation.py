from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class DistillationLoss(nn.Module):
    """
    Knowledge Distillation Loss (Geoffrey Hinton et al., 2015).
    Combines:
      1. Hard Target Loss: Standard Cross-Entropy with true target tokens.
      2. Soft Target Loss: Kullback-Leibler (KL) Divergence between softened
         Teacher logits and softened Student logits at temperature tau.
         
    Formula:
        L_total = (1 - alpha) * L_hard + alpha * (tau^2) * L_soft
        
    Where:
        - tau: Distillation Temperature (reveals 'dark knowledge' by softening distributions)
        - alpha: Weight given to the Teacher's soft guidance (e.g. 0.7)
        - tau^2: Multiplier restoring gradient magnitude balance
    """
    def __init__(self, temperature: float = 2.0, alpha: float = 0.7, ignore_index: int = -100):
        super().__init__()
        assert temperature > 0.0, "Temperature must be positive"
        assert 0.0 <= alpha <= 1.0, "Alpha must be between 0.0 and 1.0"
        self.temperature = temperature
        self.alpha = alpha
        self.ignore_index = ignore_index

    def forward(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """
        student_logits: (B, T, V) or (N, V)
        teacher_logits: (B, T, V) or (N, V)
        targets: (B, T) or (N,) ground-truth token indices (optional)
        """
        # Flatten tensors to 2D (Batch*SeqLen, Vocab)
        s_logits_flat = student_logits.view(-1, student_logits.size(-1))
        t_logits_flat = teacher_logits.view(-1, teacher_logits.size(-1))

        # 1. Soft Distillation Loss (KL Divergence at temperature tau)
        # Note: F.kl_div expects log-probabilities for input and probabilities for target.
        # reduction='batchmean' mathematically computes the true KL divergence.
        s_soft_log_probs = F.log_softmax(s_logits_flat / self.temperature, dim=-1)
        t_soft_probs = F.softmax(t_logits_flat / self.temperature, dim=-1)

        kl_loss = F.kl_div(s_soft_log_probs, t_soft_probs, reduction="batchmean")
        soft_loss = kl_loss * (self.temperature ** 2)

        # 2. Hard Target Loss (Cross-Entropy with ground-truth targets)
        if targets is not None and self.alpha < 1.0:
            targets_flat = targets.view(-1)
            hard_loss = F.cross_entropy(s_logits_flat, targets_flat, ignore_index=self.ignore_index)
            total_loss = (1.0 - self.alpha) * hard_loss + self.alpha * soft_loss
            metrics = {
                "total_loss": total_loss.item(),
                "hard_loss": hard_loss.item(),
                "soft_loss": soft_loss.item(),
                "kl_div": kl_loss.item(),
            }
        else:
            total_loss = soft_loss
            metrics = {
                "total_loss": total_loss.item(),
                "hard_loss": 0.0,
                "soft_loss": soft_loss.item(),
                "kl_div": kl_loss.item(),
            }

        return total_loss, metrics


class DistillationTrainer:
    """
    Orchestrates the Teacher-Student Knowledge Distillation training loop.
    Ensures:
      - Teacher Model is 100% frozen (no gradients, eval mode).
      - Student Model is active in training mode.
      - Gradients flow strictly into the Student model weights.
    """
    def __init__(
        self,
        teacher_model: nn.Module,
        student_model: nn.Module,
        optimizer: torch.optim.Optimizer,
        temperature: float = 2.0,
        alpha: float = 0.7,
        device: torch.device | str = "cpu",
    ):
        self.device = torch.device(device)
        self.teacher = teacher_model.to(self.device)
        self.student = student_model.to(self.device)
        self.optimizer = optimizer
        self.criterion = DistillationLoss(temperature=temperature, alpha=alpha)

        # Freeze Teacher completely
        self.teacher.eval()
        for p in self.teacher.parameters():
            p.requires_grad = False

        # Ensure Student is trainable
        self.student.train()

    def train_step(self, x: torch.Tensor, targets: torch.Tensor | None = None) -> dict[str, float]:
        """
        Executes a single Teacher-Student forward & backward distillation step.
        """
        x = x.to(self.device)
        if targets is not None:
            targets = targets.to(self.device)

        # 1. Teacher Forward Pass (No gradients computed)
        with torch.no_grad():
            teacher_out = self.teacher(x)
            teacher_logits = teacher_out[0] if isinstance(teacher_out, tuple) else teacher_out

        # 2. Student Forward Pass (Gradients tracked)
        student_out = self.student(x)
        student_logits = student_out[0] if isinstance(student_out, tuple) else student_out

        # 3. Compute Combined Distillation Loss
        loss, metrics = self.criterion(student_logits, teacher_logits, targets=targets)

        # 4. Backward Pass & Optimizer Step (Student ONLY)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.optimizer.step()

        return metrics


def generate_sequence_distillation_dataset(
    teacher_model: nn.Module,
    prompts: list[torch.Tensor],
    max_new_tokens: int = 50,
    temperature: float = 0.7,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """
    Sequence-Level Distillation (DeepSeek-R1 style):
    The large Teacher generates complete reasoning/answer sequences.
    Returns (prompt, teacher_response) pairs for Supervised Fine-Tuning of the Student.
    """
    teacher_model.eval()
    dataset = []
    with torch.no_grad():
        for prompt in prompts:
            out = teacher_model.generate(prompt, max_new_tokens=max_new_tokens, temperature=temperature)
            response = out[:, prompt.size(1):]
            dataset.append((prompt, response))
    return dataset
