from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
import sys
from pathlib import Path

# Add paths
sys.path.append(str(Path(__file__).resolve().parents[1]))
sys.path.append(str(Path(__file__).resolve().parents[2] / 'part_3'))

from lora import LoRALinear, QLoRALinear, apply_lora, merge_lora_weights, unmerge_lora_weights, print_trainable_parameters
from model_modern import GPTModern

def test_lora_initialization_zero_effect():
    """At step 0, LoRA matrix B is zero, so output must match base layer identically."""
    torch.manual_seed(42)
    base = nn.Linear(64, 128)
    lora = LoRALinear(base, r=4, lora_alpha=8.0)

    x = torch.randn(2, 64)
    base_out = base(x)
    lora_out = lora(x)

    assert torch.allclose(base_out, lora_out, atol=1e-6), "LoRA at step 0 must match base output"


def test_lora_gradients_only_on_adapters():
    """Only LoRA A and B must receive gradients. Base weights must NOT receive gradients."""
    torch.manual_seed(42)
    base = nn.Linear(32, 64)
    lora = LoRALinear(base, r=4)

    x = torch.randn(2, 32)
    out = lora(x).sum()
    out.backward()

    assert lora.base_layer.weight.grad is None, "Base weight must not receive gradients"
    assert lora.lora_A.grad is not None, "LoRA A must receive gradients"
    assert lora.lora_B.grad is not None, "LoRA B must receive gradients"


def test_lora_merge_and_unmerge():
    """Merging weights must preserve identical output without the LoRA adapter branch."""
    torch.manual_seed(42)
    base = nn.Linear(32, 64)
    lora = LoRALinear(base, r=4, lora_alpha=8.0)

    # Put non-zero values in B to simulate training
    nn.init.normal_(lora.lora_B, std=0.1)

    x = torch.randn(4, 32)
    unmerged_out = lora(x)

    # Merge
    lora.merge()
    assert lora.merged is True
    merged_out = lora(x)

    assert torch.allclose(unmerged_out, merged_out, atol=1e-5), "Merged output must match unmerged output"

    # Unmerge
    lora.unmerge()
    assert lora.merged is False
    restored_out = lora(x)
    assert torch.allclose(unmerged_out, restored_out, atol=1e-5), "Unmerged output must match original output"


def test_qlora_quantization_and_forward():
    """QLoRALinear must quantize base weights to int8 and run forward pass with LoRA adapter."""
    torch.manual_seed(42)
    base = nn.Linear(64, 128)
    qlora = QLoRALinear(base, r=4, lora_alpha=8.0, block_size=32)

    assert qlora.q_weights.dtype == torch.int8, "Base weights must be quantized to int8 buffers"
    x = torch.randn(2, 64)
    out = qlora(x)
    assert out.shape == (2, 128)

    loss = out.sum()
    loss.backward()
    assert qlora.lora_A.grad is not None
    assert qlora.lora_B.grad is not None


def test_apply_lora_on_gpt_modern_slashes_parameters():
    """Applying LoRA to GPTModern must freeze base model and leave <5% trainable parameters."""
    torch.manual_seed(42)
    model = GPTModern(
        vocab_size=256,
        block_size=128,
        n_layer=2,
        n_head=4,
        n_embd=128,
        use_rmsnorm=True,
        use_swiglu=True,
        rope=True,
    )

    # Total parameters before LoRA
    total_base_params = sum(p.numel() for p in model.parameters())

    # Apply LoRA on attention projection layers
    apply_lora(model, r=4, lora_alpha=8.0, target_modules=["wq", "wv", "proj"])

    trainable_params, all_params, percent = print_trainable_parameters(model)

    assert all_params >= total_base_params
    assert percent < 5.0, f"Expected <5% trainable parameters, got {percent:.2f}%"
    assert trainable_params > 0, "There must be trainable parameters"


def test_lora_training_step():
    """Verifies that an optimizer step updates LoRA A and B, but keeps base weights intact."""
    torch.manual_seed(42)
    base = nn.Linear(16, 32)
    original_base_weight = base.weight.clone()

    lora = LoRALinear(base, r=2, lora_alpha=4.0)
    optimizer = torch.optim.AdamW(lora.parameters(), lr=1e-2)

    x = torch.randn(2, 16)
    target = torch.randn(2, 32)

    # Training step
    optimizer.zero_grad()
    loss = F.mse_loss(lora(x), target)
    loss.backward()
    optimizer.step()

    # Base weight must be 100% identical
    assert torch.equal(lora.base_layer.weight, original_base_weight), "Base weight must not change"
    # LoRA B must no longer be all zeros
    assert not torch.all(lora.lora_B == 0), "LoRA B must have updated from zero"
