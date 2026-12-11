"""
demo_quant.py - Interactive Demonstration of Post-Training Quantization (INT8 & INT4)
Compares:
1. Model memory footprint: FP32 vs INT8 vs INT4
2. Autoregressive generation speed and token output
3. Memory savings percentage
"""

from __future__ import annotations
import sys
import time
from pathlib import Path
import torch

sys.path.append(str(Path(__file__).resolve().parent))

from model_modern import GPTModern
from tokenizer import ByteTokenizer
from quantization import quantize_model, measure_model_memory

def main():
    print("=" * 75)
    print("  Post-Training Quantization (PTQ) Demo: FP32 vs INT8 vs INT4")
    print("=" * 75)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}\n")

    tok = ByteTokenizer()
    prompt = torch.tensor([[10]], dtype=torch.long, device=device) # newline
    num_tokens = 50

    # 1. Base FP32 Model
    print("1. Loading Base Model in FP32 (Full Precision)...")
    torch.manual_seed(42)
    model_fp32 = GPTModern(
        vocab_size=tok.vocab_size,
        block_size=128,
        n_layer=4,
        n_head=4,
        n_embd=256,
        use_rmsnorm=True,
        use_swiglu=True,
        rope=True,
    ).to(device)
    model_fp32.eval()
    mem_fp32 = measure_model_memory(model_fp32)

    with torch.no_grad():
        start = time.time()
        out_fp32 = model_fp32.generate(prompt, max_new_tokens=num_tokens, temperature=0.0)
        time_fp32 = time.time() - start

    # 2. INT8 Quantized Model
    print("2. Quantizing Model to INT8 (Symmetric 8-bit)...")
    torch.manual_seed(42)
    model_int8 = GPTModern(
        vocab_size=tok.vocab_size,
        block_size=128,
        n_layer=4,
        n_head=4,
        n_embd=256,
        use_rmsnorm=True,
        use_swiglu=True,
        rope=True,
    ).to(device)
    quantize_model(model_int8, mode="int8")
    model_int8.eval()
    mem_int8 = measure_model_memory(model_int8)

    with torch.no_grad():
        start = time.time()
        out_int8 = model_int8.generate(prompt, max_new_tokens=num_tokens, temperature=0.0)
        time_int8 = time.time() - start

    # 3. INT4 Quantized Model
    print("3. Quantizing Model to INT4 (Block-wise 4-bit with Nibble Packing)...")
    torch.manual_seed(42)
    model_int4 = GPTModern(
        vocab_size=tok.vocab_size,
        block_size=128,
        n_layer=4,
        n_head=4,
        n_embd=256,
        use_rmsnorm=True,
        use_swiglu=True,
        rope=True,
    ).to(device)
    quantize_model(model_int4, mode="int4", block_size=64)
    model_int4.eval()
    mem_int4 = measure_model_memory(model_int4)

    with torch.no_grad():
        start = time.time()
        out_int4 = model_int4.generate(prompt, max_new_tokens=num_tokens, temperature=0.0)
        time_int4 = time.time() - start

    # Print Comparison Table
    print("\n" + "=" * 75)
    print(f"{'Precision':<12} | {'Memory (MB)':<14} | {'Memory Saved':<15} | {'Gen Time (s)':<12}")
    print("-" * 75)
    saved_int8 = ((mem_fp32['total_bytes'] - mem_int8['total_bytes']) / mem_fp32['total_bytes']) * 100
    saved_int4 = ((mem_fp32['total_bytes'] - mem_int4['total_bytes']) / mem_fp32['total_bytes']) * 100
    print(f"{'FP32':<12} | {mem_fp32['total_mb']:<14.2f} | {'Baseline (0%)':<15} | {time_fp32:<12.3f}")
    print(f"{'INT8':<12} | {mem_int8['total_mb']:<14.2f} | {f'{saved_int8:.1f}% SAVED':<15} | {time_int8:<12.3f}")
    print(f"{'INT4':<12} | {mem_int4['total_mb']:<14.2f} | {f'{saved_int4:.1f}% SAVED':<15} | {time_int4:<12.3f}")
    print("=" * 75)

    print("\nGenerated Text Samples:")
    print(f"FP32:  {repr(tok.decode(out_fp32[0].cpu())[:40])}")
    print(f"INT8:  {repr(tok.decode(out_int8[0].cpu())[:40])}")
    print(f"INT4:  {repr(tok.decode(out_int4[0].cpu())[:40])}")
    print("\nPost-Training Quantization Demo Completed Successfully!")

if __name__ == "__main__":
    main()
