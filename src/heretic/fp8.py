# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

from __future__ import annotations

import os
import types
from typing import Any, cast

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.nn import Module

_FP8_DTYPE = torch.float8_e4m3fn
_FP8_MIN = torch.finfo(_FP8_DTYPE).min
_FP8_MAX = torch.finfo(_FP8_DTYPE).max
_UE8M0_MIN_EXP = -126
_UE8M0_MAX_EXP = 127
_FP4_E2M1_LUT = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)


def _is_ue8m0_dtype(dtype: torch.dtype) -> bool:
    ue8m0 = getattr(torch, "float8_e8m0fnu", None)
    return ue8m0 is not None and dtype == ue8m0


def _scales_to_dtype(scales: Tensor, dtype: torch.dtype) -> Tensor:
    # Raw uint8 scales encode E8M0 exponents as 2 ** (byte - 127).
    if scales.dtype == torch.uint8:
        return (scales.to(torch.float32) - 127.0).exp2().to(dtype)
    return scales.to(dtype)


def is_fp8_linear(module: Module) -> bool:
    """Return True for quantized 1-byte FP8 linear modules carrying weight_scale_inv."""
    weight = getattr(module, "weight", None)
    scale = getattr(module, "weight_scale_inv", None)
    return (
        isinstance(weight, Tensor)
        and isinstance(scale, Tensor)
        and weight.element_size() == 1
        and weight.dtype == _FP8_DTYPE
    )


def dequantize_fp8_weight(
    weight: Tensor,
    weight_scale_inv: Tensor,
    block_size: list[int] | tuple[int, int] | None,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Dequantize `(..., N, K)` FP8 weights with per-tensor or block-wise scales."""
    scale = _scales_to_dtype(weight_scale_inv, dtype)
    out = weight.to(dtype).clone()
    if block_size is None:
        return out.mul_(scale)

    block_m, block_n = int(block_size[0]), int(block_size[1])
    rows, cols = out.shape[-2:]
    full, rem = divmod(cols, block_n)
    expanded_rows = scale.repeat_interleave(block_m, dim=-2)[..., :rows, :]
    if full:
        out[..., : full * block_n].unflatten(-1, (full, block_n)).mul_(
            expanded_rows[..., :full, None]
        )
    if rem:
        out[..., full * block_n :].mul_(expanded_rows[..., full:])
    return out


def dequantize_base_weight(
    base_layer: Module,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Dequantize a wrapped LoRA base layer weight (bitsandbytes 4-bit, FP8, or dense)."""
    base_weight = cast(Tensor, base_layer.weight)
    quant_state = getattr(base_weight, "quant_state", None)
    if quant_state is not None:
        import bitsandbytes.functional as BNB_F

        return BNB_F.dequantize_4bit(base_weight.data, quant_state).to(dtype)
    if is_fp8_linear(base_layer):
        return dequantize_fp8_weight(
            base_weight,
            cast(Tensor, base_layer.weight_scale_inv),
            cast(
                list[int] | tuple[int, int] | None,
                getattr(base_layer, "block_size", None),
            ),
            dtype=dtype,
        )
    return base_weight.to(dtype)


def quantize_fp8_weight(
    weight: Tensor,
    block_size: list[int] | tuple[int, int] | None,
    scale_dtype: torch.dtype,
) -> tuple[Tensor, Tensor]:
    """Quantize `(..., N, K)` weights to E4M3FN with FP32 or UE8M0 inverse scales."""
    rows, cols = weight.shape[-2:]
    if block_size is None:
        block_m, block_n = rows, cols
    else:
        block_m, block_n = int(block_size[0]), int(block_size[1])

    if rows % block_m != 0 or cols % block_n != 0:
        raise ValueError(
            f"Weight shape ({rows}, {cols}) is not divisible by block size ({block_m}, {block_n})."
        )

    leading_shape = weight.shape[:-2]
    row_tiles = rows // block_m
    col_tiles = cols // block_n
    reshaped = weight.to(torch.float32).reshape(
        *leading_shape, row_tiles, block_m, col_tiles, block_n
    )
    max_abs = reshaped.abs().amax(dim=(-3, -1))
    safe_max_abs = torch.where(max_abs > 0, max_abs, torch.ones_like(max_abs))
    inv_scales = torch.where(
        max_abs > 0,
        safe_max_abs / _FP8_MAX,
        torch.ones_like(safe_max_abs),
    ).to(torch.float32)

    if _is_ue8m0_dtype(scale_dtype):
        exponents = torch.ceil(
            torch.log2(inv_scales.clamp(min=2.0**_UE8M0_MIN_EXP))
        ).clamp(_UE8M0_MIN_EXP, _UE8M0_MAX_EXP)
        inv_scales_fp32 = torch.pow(2.0, exponents)
        stored_scales = inv_scales_fp32.to(scale_dtype)
        forward_scales = 1.0 / stored_scales.to(torch.float32)
    else:
        stored_scales = inv_scales.to(scale_dtype)
        forward_scales = 1.0 / stored_scales.to(torch.float32)

    if block_size is None:
        stored_scales = stored_scales.reshape(())
        forward_scales_bc = forward_scales.reshape((1, 1))
        scaled = weight.to(torch.float32) * forward_scales_bc
    else:
        scaled = reshaped * forward_scales.unsqueeze(-1).unsqueeze(-3)

    quantized = (
        torch.clamp(scaled, min=_FP8_MIN, max=_FP8_MAX)
        .to(_FP8_DTYPE)
        .reshape(weight.shape)
    )
    return quantized, stored_scales


def dequantize_mxfp4_weight(
    weight: Tensor,
    weight_scale_inv: Tensor,
    dtype: torch.dtype = torch.float32,
    lut: Tensor | None = None,
) -> Tensor:
    """Unpack low-nibble-first E2M1 MXFP4 weights `(..., N, K//2)` and apply `[1, 32]` scales."""
    if lut is None:
        lut = torch.tensor(_FP4_E2M1_LUT, dtype=torch.float32, device=weight.device)
    u8 = weight.contiguous().view(torch.uint8)
    low = (u8 & 0xF).long()
    high = ((u8 >> 4) & 0xF).long()
    unpacked = torch.stack([lut[low], lut[high]], dim=-1).reshape(
        *weight.shape[:-1], 2 * weight.shape[-1]
    )
    rows, cols = unpacked.shape[-2:]
    scale_rows, scale_cols = weight_scale_inv.shape[-2:]
    if rows % scale_rows != 0 or cols % scale_cols != 0:
        raise ValueError(
            f"Weight shape ({rows}, {cols}) not divisible by scale grid ({scale_rows}, {scale_cols})."
        )
    block_m = rows // scale_rows
    block_n = cols // scale_cols
    scales = _scales_to_dtype(weight_scale_inv, torch.float32)
    q = unpacked.reshape(-1, scale_rows, block_m, scale_cols, block_n)
    s = scales.reshape(-1, scale_rows, scale_cols).unsqueeze(-1).unsqueeze(2)
    return (q * s).reshape(unpacked.shape).to(dtype)


def merge_fp8_lora_modules(peft_model: Module) -> int:
    """Fold active LoRA deltas into wrapped FP8Linear submodules and unwrap them."""
    merged_count = 0
    for name, module in list(peft_model.named_modules()):
        base_layer = getattr(module, "base_layer", None)
        if base_layer is None or not is_fp8_linear(base_layer):
            continue

        lora_A_dict = getattr(module, "lora_A", None)
        lora_B_dict = getattr(module, "lora_B", None)
        scaling_dict = getattr(module, "scaling", None)
        active_adapters = getattr(module, "active_adapters", ["default"])
        already_merged = bool(getattr(module, "merged", False))

        if (
            not already_merged
            and isinstance(lora_A_dict, torch.nn.ModuleDict)
            and isinstance(lora_B_dict, torch.nn.ModuleDict)
            and isinstance(scaling_dict, dict)
        ):
            base_weight = cast(Tensor, base_layer.weight)
            base_scale = cast(Tensor, base_layer.weight_scale_inv)
            merged_fp32 = dequantize_fp8_weight(
                base_weight,
                base_scale,
                cast(
                    list[int] | tuple[int, int] | None,
                    getattr(base_layer, "block_size", None),
                ),
                dtype=torch.float32,
            )
            fan_in_fan_out = bool(getattr(module, "fan_in_fan_out", False))
            for adapter in active_adapters:
                if adapter not in lora_A_dict or adapter not in lora_B_dict:
                    continue
                lora_a = cast(Tensor, lora_A_dict[adapter].weight).to(
                    device=merged_fp32.device, dtype=torch.float32
                )
                lora_b = cast(Tensor, lora_B_dict[adapter].weight).to(
                    device=merged_fp32.device, dtype=torch.float32
                )
                scaling = float(scaling_dict[adapter])
                delta = (lora_b @ lora_a) * scaling
                if fan_in_fan_out:
                    delta = delta.T
                merged_fp32 = merged_fp32 + delta

            q_weight, q_scale = quantize_fp8_weight(
                merged_fp32,
                block_size=cast(
                    list[int] | tuple[int, int] | None,
                    getattr(base_layer, "block_size", None),
                ),
                scale_dtype=base_scale.dtype,
            )
            base_layer.weight = torch.nn.Parameter(
                q_weight.to(base_weight.device),
                requires_grad=False,
            )
            base_layer.weight_scale_inv = torch.nn.Parameter(
                q_scale.to(base_scale.device),
                requires_grad=base_scale.dtype.is_floating_point
                and base_scale.requires_grad,
            )

        parent_name, _, attr = name.rpartition(".")
        parent = peft_model.get_submodule(parent_name) if parent_name else peft_model
        setattr(parent, attr, base_layer)
        merged_count += 1

    return merged_count


def should_use_fp8_torch_fallback() -> bool:
    """Return True when pure-PyTorch FP8/FP4 fallback should replace Triton kernels."""
    raw = os.environ.get("HERETIC_FP8_TORCH_FALLBACK", "").strip().lower()
    if raw in {"1", "true", "yes"}:
        return True
    if raw in {"0", "false", "no"}:
        return False
    return (
        getattr(torch.version, "hip", None) is not None or not torch.cuda.is_available()
    )


def _is_fp8_experts(module: Module) -> bool:
    if type(module).__name__ == "FP8Experts":
        return True
    return any(cls.__name__ == "FP8Experts" for cls in type(module).__mro__)


def _find_fp8_experts_forward(module: Module) -> Any | None:
    for cls in type(module).__mro__:
        if cls.__name__ == "FP8Experts":
            return getattr(cls, "forward", None)
    return None


def patch_fp8_modules_for_torch_fallback(
    model: Module,
    *,
    force: bool | None = None,
) -> int:
    """Replace FP8Linear/FP8Experts Triton dispatch with pure-PyTorch dequantization."""
    enabled = should_use_fp8_torch_fallback() if force is None else force
    if not enabled:
        return 0

    lut_cache: dict[torch.device, Tensor] = {}
    fp4_dtype = getattr(torch, "float4_e2m1fn_x2", None)
    patched = 0

    for module in model.modules():
        if _is_fp8_experts(module):
            base_forward = _find_fp8_experts_forward(module)
            if base_forward is not None:
                module.forward = types.MethodType(base_forward, module)

            def _torch_experts_linear(
                self_mod: Module,
                input: Tensor,
                weight: Tensor,
                weight_scale_inv: Tensor,
                activation_scale: Tensor | None = None,
            ) -> Tensor:
                if weight.element_size() > 1:
                    return F.linear(input, weight, None)
                if weight.dtype == torch.int8 or (
                    fp4_dtype is not None and weight.dtype == fp4_dtype
                ):
                    lut = lut_cache.get(weight.device)
                    if lut is None:
                        lut = torch.tensor(
                            _FP4_E2M1_LUT, dtype=torch.float32, device=weight.device
                        )
                        lut_cache[weight.device] = lut
                    dequant = dequantize_mxfp4_weight(
                        weight, weight_scale_inv, dtype=input.dtype, lut=lut
                    )
                else:
                    dequant = dequantize_fp8_weight(
                        weight,
                        weight_scale_inv,
                        cast(
                            list[int] | tuple[int, int] | None,
                            getattr(self_mod, "block_size", None),
                        ),
                        dtype=input.dtype,
                    )
                return F.linear(input, dequant, None)

            cast(Any, module).linear = types.MethodType(_torch_experts_linear, module)
            patched += 1
        elif (
            is_fp8_linear(module)
            and type(module).__name__ != "FP8GroupedLinear"
            and not hasattr(module, "n_groups")
        ):

            def _torch_fp8_forward(self_mod: Module, input: Tensor) -> Tensor:
                weight = cast(Tensor, self_mod.weight)
                bias = cast(Tensor | None, getattr(self_mod, "bias", None))
                if weight.element_size() > 1:
                    return F.linear(input, weight, bias)
                dequant = dequantize_fp8_weight(
                    weight,
                    cast(Tensor, self_mod.weight_scale_inv),
                    cast(
                        list[int] | tuple[int, int] | None,
                        getattr(self_mod, "block_size", None),
                    ),
                    dtype=input.dtype,
                )
                return F.linear(input, dequant, bias)

            module.forward = types.MethodType(_torch_fp8_forward, module)
            patched += 1

    return patched
