from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class LoRALinear(nn.Module):
    """
    Low-Rank Adaptation (LoRA) Linear Layer.
    Wraps or replaces a standard nn.Linear layer.
    
    Formula:
        y = W_0 * x + (alpha / r) * (B * A) * x
        
    Where:
        - W_0: Frozen pretrained weights of shape (out_features, in_features)
        - A: Trainable low-rank matrix of shape (r, in_features), Gaussian initialized
        - B: Trainable low-rank matrix of shape (out_features, r), initialized to ZEROS
        - r: Rank (r << min(in_features, out_features))
        - alpha: Scaling constant (typically alpha = 2 * r)
    """
    def __init__(
        self,
        base_layer: nn.Linear,
        r: int = 4,
        lora_alpha: float = 8.0,
        lora_dropout: float = 0.0,
        merge_weights: bool = False,
    ):
        super().__init__()
        assert r > 0, "LoRA rank r must be greater than 0"
        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features
        self.r = r
        self.lora_alpha = lora_alpha
        self.scaling = self.lora_alpha / self.r

        # 1. Base Pretrained Weight (FROZEN)
        self.base_layer = base_layer
        self.base_layer.weight.requires_grad = False
        if self.base_layer.bias is not None:
            self.base_layer.bias.requires_grad = False

        # 2. Trainable Low-Rank Adapters
        self.lora_A = nn.Parameter(torch.empty((r, self.in_features)))
        self.lora_B = nn.Parameter(torch.empty((self.out_features, r)))

        # 3. Optional Dropout
        self.dropout = nn.Dropout(p=lora_dropout) if lora_dropout > 0.0 else nn.Identity()

        # 4. State tracking for inference merging
        self.merged = False
        self.merge_weights = merge_weights

        self.reset_parameters()

    def reset_parameters(self):
        """
        Critical LoRA initialization trick:
        - Matrix A is initialized with Kaiming uniform (normal distribution).
        - Matrix B is initialized to strictly ALL ZEROS.
        Therefore at step 0: B * A = 0, so output is 100% identical to the base model!
        """
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # If merged into base weights, run standard forward with zero overhead
        if self.merged:
            return self.base_layer(x)

        # Base output: W_0 * x
        result = self.base_layer(x)

        # LoRA branch: (alpha / r) * (x @ A^T @ B^T)
        # x: (..., in_features)
        # dropout(x) @ lora_A.T -> (..., r)
        # (..., r) @ lora_B.T   -> (..., out_features)
        lora_out = (self.dropout(x) @ self.lora_A.t()) @ self.lora_B.t()
        result = result + lora_out * self.scaling
        return result

    def merge(self):
        """
        Merges LoRA weights into the base layer for zero-latency inference:
        W_new = W_0 + (alpha / r) * (B * A)
        """
        if self.merged:
            return
        # lora_B is (out_features, r), lora_A is (r, in_features)
        # delta_W = (B @ A) * scaling -> (out_features, in_features)
        delta_w = (self.lora_B @ self.lora_A) * self.scaling
        self.base_layer.weight.data.add_(delta_w)
        self.merged = True

    def unmerge(self):
        """Reverses weight merge to resume fine-tuning."""
        if not self.merged:
            return
        delta_w = (self.lora_B @ self.lora_A) * self.scaling
        self.base_layer.weight.data.sub_(delta_w)
        self.merged = False


class QLoRALinear(nn.Module):
    """
    Quantized Low-Rank Adaptation (QLoRA) Linear Layer.
    Quantizes base weights to simulated 4-bit (NF4 / block-quantized) representations
    to slash base model memory, while keeping LoRA adapters in FP32/BF16.
    """
    def __init__(
        self,
        base_layer: nn.Linear,
        r: int = 4,
        lora_alpha: float = 8.0,
        lora_dropout: float = 0.0,
        block_size: int = 64,
    ):
        super().__init__()
        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features
        self.r = r
        self.lora_alpha = lora_alpha
        self.scaling = self.lora_alpha / self.r
        self.block_size = block_size

        # Quantize base layer weights into 4-bit block-scaled representation
        with torch.no_grad():
            w = base_layer.weight.data.clone()
            orig_shape = w.shape
            w_flat = w.view(-1)
            pad_len = (block_size - (w_flat.numel() % block_size)) % block_size
            if pad_len > 0:
                w_flat = F.pad(w_flat, (0, pad_len))
            w_blocks = w_flat.view(-1, block_size)
            
            # Symmetric 4-bit quantization: values mapped to [-7, 7]
            scales = w_blocks.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 7.0
            q_weights = torch.round(w_blocks / scales).clamp(-7, 7).to(torch.int8)

        # Register non-trainable quantized buffers
        self.register_buffer("q_weights", q_weights)
        self.register_buffer("scales", scales)
        self.orig_numel = base_layer.weight.numel()
        self.orig_shape = orig_shape
        
        if base_layer.bias is not None:
            self.bias = nn.Parameter(base_layer.bias.data.clone(), requires_grad=False)
        else:
            self.bias = None

        # Trainable LoRA Adapters
        self.lora_A = nn.Parameter(torch.empty((r, self.in_features)))
        self.lora_B = nn.Parameter(torch.empty((self.out_features, r)))
        self.dropout = nn.Dropout(p=lora_dropout) if lora_dropout > 0.0 else nn.Identity()

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def dequantize(self) -> torch.Tensor:
        """Dequantizes 4-bit integer weights back to float on the fly."""
        w_dequant = (self.q_weights.float() * self.scales).view(-1)
        w_orig = w_dequant[:self.orig_numel].view(self.orig_shape)
        return w_orig

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 1. On-the-fly dequantized base forward
        w = self.dequantize()
        base_out = F.linear(x, w, self.bias)

        # 2. Trainable LoRA adapter forward
        lora_out = (self.dropout(x) @ self.lora_A.t()) @ self.lora_B.t()
        return base_out + lora_out * self.scaling


def apply_lora(
    model: nn.Module,
    r: int = 4,
    lora_alpha: float = 8.0,
    lora_dropout: float = 0.0,
    target_modules: list[str] | None = None,
    use_qlora: bool = False,
) -> nn.Module:
    """
    Recursively replaces target linear layers with LoRA / QLoRA adapters.
    Freezes all non-LoRA parameters in the model.
    
    Default target modules for modern transformers:
        ['wq', 'wv', 'proj'] (Query, Value, and Projection heads)
    """
    if target_modules is None:
        target_modules = ["wq", "wv", "proj"]

    # First: Freeze the entire base model
    for param in model.parameters():
        param.requires_grad = False

    # Second: Traverse and replace target linear modules
    for name, module in model.named_modules():
        for child_name, child in module.named_children():
            if any(target in child_name for target in target_modules) and isinstance(child, nn.Linear):
                if use_qlora:
                    lora_layer = QLoRALinear(child, r=r, lora_alpha=lora_alpha, lora_dropout=lora_dropout)
                else:
                    lora_layer = LoRALinear(child, r=r, lora_alpha=lora_alpha, lora_dropout=lora_dropout)
                setattr(module, child_name, lora_layer)

    return model


def merge_lora_weights(model: nn.Module):
    """Merges all LoRALinear layers across the entire model for zero-overhead inference."""
    for module in model.modules():
        if isinstance(module, LoRALinear):
            module.merge()


def unmerge_lora_weights(model: nn.Module):
    """Unmerges all LoRALinear layers across the model to resume training."""
    for module in model.modules():
        if isinstance(module, LoRALinear):
            module.unmerge()


def print_trainable_parameters(model: nn.Module) -> tuple[int, int, float]:
    """
    Prints the parameter breakdown:
    Trainable parameters vs All parameters and percentage.
    """
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    all_params = sum(p.numel() for p in model.parameters())
    percent = (trainable_params / all_params) * 100 if all_params > 0 else 0.0
    print(f"Trainable params: {trainable_params:,} | All params: {all_params:,} | Trainable: {percent:.2f}%")
    return trainable_params, all_params, percent
