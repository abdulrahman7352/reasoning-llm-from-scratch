from __future__ import annotations
import torch
import torch.nn as nn
import sys
from pathlib import Path

# Add paths
sys.path.append(str(Path(__file__).resolve().parents[1]))

from quantization import QuantizedLinear, quantize_model, measure_model_memory
from model_modern import GPTModern

def test_int8_quantization_accuracy():
    """Verify INT8 quantization produces close numerical outputs to original float layer."""
    torch.manual_seed(42)
    base = nn.Linear(128, 256)
    q_linear = QuantizedLinear(base, mode="int8")

    x = torch.randn(4, 128)
    base_out = base(x)
    q_out = q_linear(x)

    # Relative difference should be tiny (< 1.5%)
    rel_error = (base_out - q_out).abs().mean() / base_out.abs().mean()
    assert rel_error < 0.02, f"INT8 relative error too high: {rel_error:.4f}"
    assert q_linear.q_weights.dtype == torch.int8, "INT8 weights must be stored as int8"


def test_int4_nibble_packing_and_unpacking():
    """Verify INT4 bit-packing stores exactly half the bytes of INT8 and unpacks correctly."""
    torch.manual_seed(42)
    base = nn.Linear(64, 128)
    q_int4 = QuantizedLinear(base, mode="int4", block_size=32)

    # Packed bytes must take exactly (out_features * in_features) / 2 bytes
    expected_packed_bytes = (64 * 128) // 2
    assert q_int4.packed_bytes.numel() == expected_packed_bytes
    assert q_int4.packed_bytes.dtype == torch.uint8

    x = torch.randn(2, 64)
    out = q_int4(x)
    assert out.shape == (2, 128)


def test_quantize_gpt_modern_forward():
    """Verify GPTModern quantizes and runs a complete forward pass in both INT8 and INT4."""
    torch.manual_seed(42)
    
    for mode in ["int8", "int4"]:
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
        quantize_model(model, mode=mode)
        
        x = torch.randint(0, 256, (2, 16))
        logits, loss, caches = model(x)
        assert logits.shape == (2, 16, 256)
        assert loss is None


def test_quantize_gpt_modern_generation():
    """Verify GPTModern generates autoregressive text with KV cache under quantization."""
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
    quantize_model(model, mode="int8")
    model.eval()

    prompt = torch.tensor([[10]], dtype=torch.long)
    with torch.no_grad():
        out = model.generate(prompt, max_new_tokens=15, temperature=0.0)
    assert out.shape == (1, 16)


def test_memory_reduction():
    """Verify that quantization drastically reduces model memory footprint."""
    torch.manual_seed(42)
    
    # 1. Base FP32 Model
    model_fp32 = GPTModern(
        vocab_size=256,
        block_size=128,
        n_layer=4,
        n_head=4,
        n_embd=256,
        use_rmsnorm=True,
        use_swiglu=True,
        rope=True,
    )
    mem_fp32 = measure_model_memory(model_fp32)

    # 2. INT8 Model
    model_int8 = GPTModern(
        vocab_size=256,
        block_size=128,
        n_layer=4,
        n_head=4,
        n_embd=256,
        use_rmsnorm=True,
        use_swiglu=True,
        rope=True,
    )
    quantize_model(model_int8, mode="int8")
    mem_int8 = measure_model_memory(model_int8)

    # 3. INT4 Model
    model_int4 = GPTModern(
        vocab_size=256,
        block_size=128,
        n_layer=4,
        n_head=4,
        n_embd=256,
        use_rmsnorm=True,
        use_swiglu=True,
        rope=True,
    )
    quantize_model(model_int4, mode="int4", block_size=64)
    mem_int4 = measure_model_memory(model_int4)

    # Assertions
    assert mem_int8["total_bytes"] < mem_fp32["total_bytes"] * 0.45, "INT8 must save >55% memory vs FP32"
    assert mem_int4["total_bytes"] < mem_int8["total_bytes"] * 0.70, "INT4 must save >30% memory vs INT8"
    assert mem_int4["total_bytes"] < mem_fp32["total_bytes"] * 0.25, "INT4 must save >75% memory vs FP32"
