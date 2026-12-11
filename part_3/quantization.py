from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class QuantizedLinear(nn.Module):
    """
    Production-grade Post-Training Quantization (PTQ) Linear Layer.
    Supports:
      - 'int8': Per-channel symmetric 8-bit quantization.
      - 'int4': Block-wise symmetric 4-bit quantization with nibble bit-packing
                (packs two 4-bit integers into a single uint8 byte for true memory savings).
    """
    def __init__(self, base_layer: nn.Linear, mode: str = "int8", block_size: int = 64):
        super().__init__()
        assert mode in ("int8", "int4"), f"Unsupported quantization mode: {mode}. Choose 'int8' or 'int4'."
        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features
        self.mode = mode
        self.block_size = block_size
        self.orig_shape = base_layer.weight.shape
        self.orig_numel = base_layer.weight.numel()

        # Handle bias
        if base_layer.bias is not None:
            self.bias = nn.Parameter(base_layer.bias.data.clone(), requires_grad=False)
        else:
            self.bias = None

        # Quantize the weights immediately upon construction
        with torch.no_grad():
            w = base_layer.weight.data.clone().float()
            if self.mode == "int8":
                self._quantize_int8(w)
            elif self.mode == "int4":
                self._quantize_int4(w)

    def _quantize_int8(self, w: torch.Tensor):
        """
        Per-channel symmetric INT8 quantization.
        Each output row i gets its own scale: S_i = max(|W_i|) / 127.0
        """
        # w shape: (out_features, in_features)
        scales = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127.0
        q_weights = torch.round(w / scales).clamp(-127, 127).to(torch.int8)

        self.register_buffer("scales", scales)
        self.register_buffer("q_weights", q_weights)

    def _quantize_int4(self, w: torch.Tensor):
        """
        Block-wise symmetric INT4 quantization with true 4-bit nibble packing.
        Packs two signed 4-bit numbers [-7, +7] into one unsigned 8-bit byte.
        """
        w_flat = w.view(-1)
        pad_len = (self.block_size - (w_flat.numel() % self.block_size)) % self.block_size
        if pad_len > 0:
            w_flat = F.pad(w_flat, (0, pad_len))
        self.padded_numel = w_flat.numel()

        w_blocks = w_flat.view(-1, self.block_size)
        scales = w_blocks.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 7.0
        q_4bit = torch.round(w_blocks / scales).clamp(-7, 7).to(torch.int8).view(-1)

        # True nibble bit-packing: pack pairs of 4-bit signed integers into uint8
        # Convert [-7, 7] to unsigned 4-bit [0, 15] by adding 8 (offset encoding)
        q_unsigned = (q_4bit + 8).to(torch.uint8)
        if q_unsigned.numel() % 2 != 0:
            q_unsigned = F.pad(q_unsigned, (0, 1), value=8)

        low_nibbles = q_unsigned[0::2]
        high_nibbles = q_unsigned[1::2]
        packed_bytes = (high_nibbles << 4) | (low_nibbles & 0x0F)

        self.register_buffer("scales", scales)
        self.register_buffer("packed_bytes", packed_bytes)

    def dequantize(self) -> torch.Tensor:
        """Dequantizes weights back to floating point for the forward pass."""
        if self.mode == "int8":
            return (self.q_weights.float() * self.scales).view(self.orig_shape)
        
        elif self.mode == "int4":
            # Unpack two nibbles from each byte
            low_nibbles = (self.packed_bytes & 0x0F).int() - 8
            high_nibbles = ((self.packed_bytes >> 4) & 0x0F).int() - 8

            unpacked = torch.empty(self.packed_bytes.numel() * 2, dtype=torch.int8, device=self.packed_bytes.device)
            unpacked[0::2] = low_nibbles.to(torch.int8)
            unpacked[1::2] = high_nibbles.to(torch.int8)

            unpacked = unpacked[:self.padded_numel].view(-1, self.block_size)
            w_dequant = (unpacked.float() * self.scales).view(-1)
            return w_dequant[:self.orig_numel].view(self.orig_shape)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.dequantize().to(x.dtype)
        return F.linear(x, w, self.bias)

    def memory_footprint_bytes(self) -> int:
        """Calculates exact memory footprint in bytes for weights and scales."""
        total = 0
        for buf in self.buffers():
            total += buf.numel() * buf.element_size()
        if self.bias is not None:
            total += self.bias.numel() * self.bias.element_size()
        return total


def quantize_model(
    model: nn.Module,
    mode: str = "int8",
    block_size: int = 64,
    target_modules: list[str] | None = None,
) -> nn.Module:
    """
    Recursively scans model and converts all target nn.Linear layers to QuantizedLinear.
    Defaults to all transformer attention and feed-forward linear layers.
    """
    for name, module in model.named_modules():
        for child_name, child in module.named_children():
            if isinstance(child, nn.Linear):
                if target_modules is None or any(t in child_name for t in target_modules):
                    q_layer = QuantizedLinear(child, mode=mode, block_size=block_size)
                    setattr(module, child_name, q_layer)
    return model


def measure_model_memory(model: nn.Module) -> dict:
    """
    Calculates exact memory footprint (in bytes and MB) of all parameters and buffers in a model.
    """
    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    buffer_bytes = sum(b.numel() * b.element_size() for b in model.buffers())
    total_bytes = param_bytes + buffer_bytes
    total_mb = total_bytes / (1024 * 1024)
    total_params = sum(p.numel() for p in model.parameters())
    return {
        "param_bytes": param_bytes,
        "buffer_bytes": buffer_bytes,
        "total_bytes": total_bytes,
        "total_mb": total_mb,
        "total_elements": total_params,
    }
