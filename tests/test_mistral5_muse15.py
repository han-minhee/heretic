# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

from __future__ import annotations

import os
import sys
import types
import unittest
from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import patch

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from torch import Tensor
from torch.nn import Identity, Linear, Module, ModuleList, Parameter
from transformers import BatchEncoding

from heretic.config import Settings
from heretic.fp8 import (
    dequantize_base_weight,
    dequantize_fp8_weight,
    dequantize_mxfp4_weight,
    is_fp8_linear,
    patch_fp8_modules_for_torch_fallback,
    quantize_fp8_weight,
    should_use_fp8_torch_fallback,
)
from heretic.model import (
    Model,
    _encode_text_with_special_tokens,
    _is_mistral_common_tokenizer,
    load_text_inputs,
)


class _FakeFP8Linear(Linear):
    """Minimal FP8Linear stand-in with E4M3FN weights and inverse block scales."""

    def __init__(
        self,
        weight_fp32: Tensor,
        block_size: tuple[int, int] | None = (1, 32),
        scale_dtype: torch.dtype = torch.float32,
        bias: Tensor | None = None,
    ):
        out_features, in_features = weight_fp32.shape
        super().__init__(in_features, out_features, bias=bias is not None)
        self.block_size = block_size
        q_weight, q_scale = quantize_fp8_weight(
            weight_fp32, block_size=block_size, scale_dtype=scale_dtype
        )
        self.weight = Parameter(q_weight, requires_grad=False)
        self.weight_scale_inv = Parameter(
            q_scale, requires_grad=scale_dtype.is_floating_point
        )
        if bias is not None:
            self.bias = Parameter(bias.clone(), requires_grad=False)
        self.triton_called = False

    def forward(self, input: Tensor) -> Tensor:
        self.triton_called = True
        raise RuntimeError("Triton kernel should not be called under fallback")


class FP8Experts(Module):
    """Minimal FP8Experts stand-in matching transformers class name."""

    def __init__(
        self,
        up_weight: Tensor,
        up_scale: Tensor,
        down_weight: Tensor,
        down_scale: Tensor,
    ):
        super().__init__()
        self.num_experts = up_weight.shape[0]
        self.has_gate = False
        self.activation_scheme = "dynamic"
        self.block_size = (1, 32)
        self.up_proj = Parameter(up_weight, requires_grad=False)
        self.up_proj_scale_inv = Parameter(up_scale, requires_grad=False)
        self.down_proj = Parameter(down_weight, requires_grad=False)
        self.down_proj_scale_inv = Parameter(down_scale, requires_grad=False)
        self.act_fn = torch.relu

    def forward(
        self,
        hidden_states: Tensor,
        top_k_index: Tensor,
        top_k_weights: Tensor,
    ) -> Tensor:
        out = torch.zeros_like(hidden_states, dtype=torch.float32)
        for token_idx in range(hidden_states.shape[0]):
            x = hidden_states[token_idx : token_idx + 1]
            for slot in range(top_k_index.shape[1]):
                expert_idx = int(top_k_index[token_idx, slot].item())
                w = top_k_weights[token_idx, slot].to(torch.float32)
                h = self.linear(
                    x,
                    self.up_proj[expert_idx],
                    self.up_proj_scale_inv[expert_idx],
                )
                h = self.act_fn(h)
                y = self.linear(
                    h,
                    self.down_proj[expert_idx],
                    self.down_proj_scale_inv[expert_idx],
                )
                out[token_idx] += y.squeeze(0).to(torch.float32) * w
        return out.to(hidden_states.dtype)

    def linear(
        self,
        input: Tensor,
        weight: Tensor,
        weight_scale_inv: Tensor,
        activation_scale: Tensor | None = None,
    ) -> Tensor:
        raise RuntimeError("Triton expert kernel should not be called under fallback")


class _WrappedFP8Experts(FP8Experts):
    def forward(
        self,
        hidden_states: Tensor,
        top_k_index: Tensor,
        top_k_weights: Tensor,
    ) -> Tensor:
        raise RuntimeError("Dispatched Triton experts forward should be bypassed")


class _LinearAttn(Module):
    def __init__(self, dim: int):
        super().__init__()
        self.out_proj = Linear(dim, dim, bias=False)


class _IndexedAttn(Module):
    def __init__(self, dim: int):
        super().__init__()
        self.o_proj = Linear(dim, dim, bias=False)


class _DenseMLP(Module):
    def __init__(self, dim: int):
        super().__init__()
        self.down_proj = Linear(dim, dim, bias=False)


class _SparseMoE(Module):
    def __init__(self, dim: int, latent: int | None):
        super().__init__()
        self.shared_experts = _DenseMLP(dim)
        if latent is not None:
            self.fc2_latent_proj: Module = Linear(latent, dim, bias=False)
        else:
            self.fc2_latent_proj = Identity()


class _HybridDecoderLayer(Module):
    def __init__(self, attn: Module, mlp: Module | None):
        super().__init__()
        self.self_attn = attn
        self.mlp = mlp


class _HybridBackbone(Module):
    def __init__(self, layers: Sequence[Module]):
        super().__init__()
        self.layers = ModuleList(layers)


class _HybridModelWrapper(Module):
    def __init__(self, layers: Sequence[Module]):
        super().__init__()
        self.model = _HybridBackbone(layers)


class _FakeModelForLayers(Model):
    def __init__(self, model: Module):
        self.model = cast(Any, model)
        self.settings = cast(Any, SimpleNamespace(quantization="none"))
        self.needs_reload = False


class _FakeMistralCommonBackend:
    """Minimal MistralCommonBackend stand-in for tokenizer unit tests."""

    backend = "mistral_common"

    def __init__(self, tokenizer_path: str):
        self.tokenizer_path = tokenizer_path
        self.padding_side = "left"
        self.pad_token_id = 0
        self.eos_token_id = 2
        self.all_special_ids = [10, 11]
        self.all_special_tokens = ["[THINK]", "[/THINK]"]
        self._id_to_tok = {10: "[THINK]", 11: "[/THINK]"}
        self._tok_to_id = {"[THINK]": 10, "[/THINK]": 11}
        self.last_template_kwargs: dict[str, Any] | None = None

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self._tok_to_id.get(tok, -1)

    def convert_ids_to_tokens(self, tok_id: int) -> str:
        return self._id_to_tok.get(tok_id, "")

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return [100 + ord(ch) for ch in text]

    def decode(self, token_ids: list[int], skip_special_tokens: bool = False) -> str:
        out: list[str] = []
        for tid in token_ids:
            if tid in self._id_to_tok:
                if not skip_special_tokens:
                    out.append(self._id_to_tok[tid])
            elif tid >= 100:
                out.append(chr(tid - 100))
        return "".join(out)

    def apply_chat_template(
        self,
        chats: Any,
        add_generation_prompt: bool = True,
        tokenize: bool = False,
        return_dict: bool = True,
        **kwargs: Any,
    ) -> Any:
        if "strftime_now" in kwargs:
            raise TypeError("strftime_now is not supported by MistralCommonBackend")
        self.last_template_kwargs = {
            "add_generation_prompt": add_generation_prompt,
            "tokenize": tokenize,
            "return_dict": return_dict,
            **kwargs,
        }
        if not tokenize:
            raise AssertionError("MistralCommonBackend tests must use tokenize=True")
        if chats and isinstance(chats[0], dict):
            return [1, *[100 + len(m["content"]) for m in chats]]
        return [[1, *[100 + len(m["content"]) for m in chat]] for chat in chats]

    def pad(
        self,
        encoded: dict[str, list[list[int]]],
        padding: bool = True,
        return_tensors: str = "pt",
    ) -> BatchEncoding:
        seqs = encoded["input_ids"]
        width = max(len(seq) for seq in seqs) if padding else len(seqs[0])
        ids: list[list[int]] = []
        masks: list[list[int]] = []
        for seq in seqs:
            pad_len = width - len(seq)
            if self.padding_side == "left":
                ids.append([self.pad_token_id] * pad_len + list(seq))
                masks.append([0] * pad_len + [1] * len(seq))
            else:
                ids.append(list(seq) + [self.pad_token_id] * pad_len)
                masks.append([1] * len(seq) + [0] * pad_len)
        return BatchEncoding(
            {
                "input_ids": torch.tensor(ids, dtype=torch.long),
                "attention_mask": torch.tensor(masks, dtype=torch.long),
            }
        )


_FakeMistralCommonBackend.__name__ = "MistralCommonBackend"


class _FakeJinjaTokenizer:
    def __init__(self, bos_token: str | None = "<|bos|>", eos_token_id: int = 2):
        self.bos_token = bos_token
        self.eos_token_id = eos_token_id
        self.calls: list[dict[str, Any]] = []

    def apply_chat_template(
        self,
        chats: list[list[dict[str, str]]],
        add_generation_prompt: bool = True,
        tokenize: bool = False,
        strftime_now: Any = None,
    ) -> list[str]:
        prefix = self.bos_token or ""
        return [f"{prefix}<|start|>user {chat[-1]['content']}" for chat in chats]

    def __call__(self, prompts: list[str], **kwargs: Any) -> BatchEncoding:
        self.calls.append({"prompts": prompts, "kwargs": kwargs})
        return BatchEncoding(
            {
                "input_ids": torch.tensor([[1, 2]] * len(prompts), dtype=torch.long),
                "attention_mask": torch.tensor(
                    [[1, 1]] * len(prompts), dtype=torch.long
                ),
            }
        )


class MuseGlimmer15Tests(unittest.TestCase):
    def test_chain_of_thought_includes_muse_private_channel(self) -> None:
        blocks = Settings.model_fields["chain_of_thought_blocks"].default
        self.assertIn(
            (
                " to=self<|message|>",
                "<|eom|><|start|>assistant to=user<|message|>",
            ),
            blocks,
        )

    def test_muse_avoids_double_bos_only_for_muse_model_type(self) -> None:
        for model_type, expected_add_special in (
            ("muse_glimmer", False),
            ("muse_glimmer_text", False),
            ("qwen3", None),
        ):
            with self.subTest(model_type=model_type):
                tok = _FakeJinjaTokenizer(bos_token="<|bos|>")
                wrapper = object.__new__(Model)
                wrapper.tokenizer = cast(Any, tok)
                wrapper.model_type = model_type
                wrapper._tokenize_chats([[{"role": "user", "content": "hi"}]])
                self.assertEqual(
                    tok.calls[-1]["kwargs"].get("add_special_tokens"),
                    expected_add_special,
                )

    def test_post_load_preserves_muse_vision_fields_and_eos_token_id(self) -> None:
        wrapper = object.__new__(Model)
        wrapper.model_type = "muse_glimmer"
        wrapper.tokenizer = cast(Any, SimpleNamespace(eos_token_id=200001))
        vision_cfg = SimpleNamespace()
        gen_cfg = SimpleNamespace(eos_token_id=None)
        wrapper.model = cast(
            Any,
            SimpleNamespace(
                config=SimpleNamespace(vision_config=vision_cfg),
                generation_config=gen_cfg,
                modules=lambda: (),
            ),
        )
        raw_config = {
            "vision_config": {
                "use_ij_pos_encoding": True,
                "video_compression_ratio": 4,
            }
        }
        with patch(
            "heretic.model.patch_fp8_modules_for_torch_fallback", return_value=0
        ):
            wrapper._post_load_model(raw_config)

        self.assertTrue(vision_cfg.use_ij_pos_encoding)
        self.assertEqual(vision_cfg.video_compression_ratio, 4)
        self.assertEqual(gen_cfg.eos_token_id, 200001)

    def test_fixed_date_helper_handles_transformers_528_sanitizer(self) -> None:
        from transformers.utils import chat_template_utils

        from heretic.model import _apply_chat_template_fixed_date

        captured: dict[str, Any] = {}

        class _Tok:
            def apply_chat_template(self, chats: Any, **kwargs: Any) -> str:
                captured["kwargs"] = kwargs
                captured["year"] = chat_template_utils.datetime.now().year
                return "ok"

        tok = cast(Any, _Tok())
        orig_dt = chat_template_utils.datetime
        with patch.object(
            chat_template_utils, "_plain_template_data", lambda x: x, create=True
        ):
            res = _apply_chat_template_fixed_date(
                tok, [{"role": "user", "content": "hi"}], tokenize=False
            )
        self.assertEqual(res, "ok")
        self.assertNotIn("strftime_now", captured["kwargs"])
        self.assertEqual(captured["year"], 2026)
        self.assertIs(chat_template_utils.datetime, orig_dt)


class Mistral5TokenizerAndLayerTests(unittest.TestCase):
    def test_load_text_inputs_uses_mistral_common_and_skips_missing_processor(
        self,
    ) -> None:
        fake_mod: Any = types.ModuleType("transformers.tokenization_mistral_common")
        fake_mod.MistralCommonBackend = _FakeMistralCommonBackend

        def fake_cached_file(model: str, filename: str, **kwargs: Any) -> str | None:
            return "/tmp/tekken.json" if filename == "tekken.json" else None

        with (
            patch(
                "heretic.model.PretrainedConfig.get_config_dict",
                return_value=(
                    {"model_type": "mistral5_nemochonk", "vision_config": {}},
                    {},
                ),
            ),
            patch("heretic.model.cached_file", side_effect=fake_cached_file),
            patch.dict(
                sys.modules, {"transformers.tokenization_mistral_common": fake_mod}
            ),
            patch("heretic.model.AutoProcessor.from_pretrained") as mock_processor,
        ):
            tok, proc = load_text_inputs("fake/mistral5", None)

        self.assertTrue(_is_mistral_common_tokenizer(tok))
        self.assertIsNone(proc)
        mock_processor.assert_not_called()

    def test_load_text_inputs_reports_missing_mistral_common(self) -> None:
        fake_mod: Any = types.ModuleType("transformers.tokenization_mistral_common")

        class _BrokenBackend:
            def __init__(self, tokenizer_path: str):
                raise ImportError("requires mistral-common")

        fake_mod.MistralCommonBackend = _BrokenBackend

        def fake_cached_file(model: str, filename: str, **kwargs: Any) -> str | None:
            return "/tmp/tekken.json" if filename == "tekken.json" else None

        with (
            patch(
                "heretic.model.PretrainedConfig.get_config_dict",
                return_value=({"model_type": "mistral5_nemochonk"}, {}),
            ),
            patch("heretic.model.cached_file", side_effect=fake_cached_file),
            patch.dict(
                sys.modules, {"transformers.tokenization_mistral_common": fake_mod}
            ),
        ):
            with self.assertRaisesRegex(ImportError, "mistral-common"):
                load_text_inputs("fake/mistral5", None)

    def test_tokenize_chats_and_special_tokens_for_mistral_common(self) -> None:
        tok = _FakeMistralCommonBackend("/tmp/tekken.json")
        self.assertEqual(
            _encode_text_with_special_tokens(cast(Any, tok), "[THINK][/THINK]A"),
            [10, 11, 100 + ord("A")],
        )

        wrapper = object.__new__(Model)
        wrapper.tokenizer = cast(Any, tok)
        wrapper.model_type = "mistral5_nemochonk"
        encoded = wrapper._tokenize_chats(
            [
                [{"role": "user", "content": "hi"}],
                [{"role": "user", "content": "hello world"}],
            ],
            response_prefix="[THINK][/THINK]",
        )
        # First chat: [1, 102, 10, 11] (len 4)
        # Second chat: [1, 111, 10, 11] (len 4)
        self.assertEqual(encoded["input_ids"].shape, (2, 4))
        self.assertEqual(encoded["input_ids"][0, -2:].tolist(), [10, 11])
        self.assertEqual(
            encoded["attention_mask"].tolist(), [[1, 1, 1, 1], [1, 1, 1, 1]]
        )
        assert tok.last_template_kwargs is not None
        self.assertTrue(tok.last_template_kwargs["tokenize"])
        self.assertFalse(tok.last_template_kwargs["return_dict"])

    def test_get_layer_modules_all_four_mistral5_types_before_and_after_lora(
        self,
    ) -> None:
        dim = 8
        latent = 4
        layers = [
            _HybridDecoderLayer(_LinearAttn(dim), _DenseMLP(dim)),
            _HybridDecoderLayer(_LinearAttn(dim), None),
            _HybridDecoderLayer(_LinearAttn(dim), _SparseMoE(dim, latent)),
            _HybridDecoderLayer(_IndexedAttn(dim), _SparseMoE(dim, latent)),
        ]
        # Verify Identity fc2_latent_proj is ignored too.
        layers.append(_HybridDecoderLayer(_LinearAttn(dim), _SparseMoE(dim, None)))

        raw_model = _HybridModelWrapper(layers)
        wrapper = _FakeModelForLayers(raw_model)

        expected_counts = [
            (1, 1),  # linear + dense
            (1, 0),  # linear + none
            (1, 2),  # linear + sparse (shared + fc2_latent_proj)
            (1, 2),  # indexed + sparse (shared + fc2_latent_proj)
            (1, 1),  # linear + sparse without latent (Identity ignored)
        ]

        targets: list[str] = []
        name_by_id = {id(m): n for n, m in raw_model.named_modules()}
        for idx, (exp_attn, exp_mlp) in enumerate(expected_counts):
            mods = wrapper.get_layer_modules(idx)
            self.assertEqual(len(mods.get("attn.o_proj", [])), exp_attn)
            self.assertEqual(len(mods.get("mlp.down_proj", [])), exp_mlp)
            for mod_list in mods.values():
                for mod in mod_list:
                    targets.append(name_by_id[id(mod)])

        peft_model = cast(
            PeftModel,
            get_peft_model(
                cast(Any, raw_model),
                LoraConfig(
                    r=2, lora_alpha=2, target_modules=sorted(targets), bias="none"
                ),
            ),
        )
        wrapper.model = peft_model
        for idx, (exp_attn, exp_mlp) in enumerate(expected_counts):
            mods = wrapper.get_layer_modules(idx)
            self.assertEqual(len(mods.get("attn.o_proj", [])), exp_attn)
            self.assertEqual(len(mods.get("mlp.down_proj", [])), exp_mlp)


class FP8AndMXFP4Tests(unittest.TestCase):
    def test_fp8_quantize_dequantize_round_trip_fp32_and_ue8m0(self) -> None:
        torch.manual_seed(0)
        w = torch.randn(4, 64, dtype=torch.float32) * 3.5

        scale_dtypes = [torch.float32]
        if hasattr(torch, "float8_e8m0fnu"):
            scale_dtypes.append(torch.float8_e8m0fnu)

        for scale_dtype in scale_dtypes:
            with self.subTest(scale_dtype=scale_dtype):
                qw, qs = quantize_fp8_weight(
                    w, block_size=(1, 32), scale_dtype=scale_dtype
                )
                self.assertEqual(qw.dtype, torch.float8_e4m3fn)
                self.assertEqual(qs.dtype, scale_dtype)
                self.assertEqual(qs.shape, (4, 2))
                dq = dequantize_fp8_weight(
                    qw, qs, block_size=(1, 32), dtype=torch.float32
                )
                max_rel = ((dq - w).abs() / w.abs().clamp(min=0.25)).max().item()
                self.assertLess(max_rel, 0.25)

    def test_dequantize_base_weight_applies_non_unit_fp8_scale(self) -> None:
        w = torch.full((2, 32), 4.0, dtype=torch.float32)
        layer = _FakeFP8Linear(w, block_size=(1, 32), scale_dtype=torch.float32)
        self.assertTrue(is_fp8_linear(layer))
        # Ensure scale is non-unit so raw E4M3FN cast would differ substantially.
        self.assertFalse(
            torch.allclose(
                layer.weight_scale_inv, torch.ones_like(layer.weight_scale_inv)
            )
        )
        dq = dequantize_base_weight(layer)
        self.assertTrue(torch.allclose(dq, w, atol=0.1))

    def test_dequantize_mxfp4_low_nibble_first(self) -> None:
        # Byte 0x71 => low nibble 1 (0.5), high nibble 7 (6.0).
        packed = torch.full((1, 16), 0x71, dtype=torch.uint8).view(torch.int8)
        scales_u8 = torch.tensor([[128]], dtype=torch.uint8)  # 2 ** (128 - 127) = 2.0
        dq = dequantize_mxfp4_weight(packed, scales_u8, dtype=torch.float32)
        self.assertEqual(dq.shape, (1, 32))
        self.assertEqual(dq[0, 0].item(), 1.0)  # 0.5 * 2.0
        self.assertEqual(dq[0, 1].item(), 12.0)  # 6.0 * 2.0

        if hasattr(torch, "float8_e8m0fnu"):
            scales_e8m0 = scales_u8.view(torch.float8_e8m0fnu)
            dq2 = dequantize_mxfp4_weight(packed, scales_e8m0, dtype=torch.float32)
            self.assertTrue(torch.equal(dq, dq2))

    def test_merge_fp8_lora_modules_and_get_merged_model(self) -> None:
        torch.manual_seed(7)
        w = torch.randn(4, 32, dtype=torch.float32)

        class _TinyModel(Module):
            def __init__(self) -> None:
                super().__init__()
                self.proj = _FakeFP8Linear(
                    w, block_size=(1, 32), scale_dtype=torch.float32
                )
                self.config = {"name_or_path": "tiny"}

        base = _TinyModel()
        peft_model = cast(
            PeftModel,
            get_peft_model(
                cast(Any, base),
                LoraConfig(r=2, lora_alpha=4, target_modules=["proj"], bias="none"),
            ),
        )
        base_inner: Any = peft_model.base_model.model
        lora_mod = base_inner.proj
        with torch.no_grad():
            lora_mod.lora_A["default"].weight.fill_(0.25)
            lora_mod.lora_B["default"].weight.fill_(0.5)
        expected_delta = (
            lora_mod.lora_B["default"].weight.float()
            @ lora_mod.lora_A["default"].weight.float()
        ) * float(lora_mod.scaling["default"])
        before = dequantize_base_weight(lora_mod.base_layer)

        wrapper = _FakeModelForLayers(peft_model)
        merged: Any = wrapper.get_merged_model()
        after = dequantize_base_weight(merged.proj)
        self.assertTrue(torch.allclose(after, before + expected_delta, atol=0.15))
        self.assertTrue(wrapper.needs_reload)

    def test_ara_and_abliteration_import_dequantize_base_weight(self) -> None:
        from heretic.modifiers import abliteration, ara

        self.assertIs(ara.dequantize_base_weight, dequantize_base_weight)
        self.assertIs(abliteration.dequantize_base_weight, dequantize_base_weight)

    def test_patch_fp8_modules_torch_fallback_and_env(self) -> None:
        torch.manual_seed(11)
        w_lin = torch.randn(4, 32, dtype=torch.float32)
        fp8_lin = _FakeFP8Linear(w_lin, block_size=(1, 32), scale_dtype=torch.float32)
        x = torch.randn(2, 32, dtype=torch.float32)

        packed_up = torch.full((2, 32, 16), 0x21, dtype=torch.uint8).view(torch.int8)
        scale_up = torch.full((2, 32, 1), 127, dtype=torch.uint8)
        packed_down = torch.full((2, 32, 16), 0x12, dtype=torch.uint8).view(torch.int8)
        scale_down = torch.full((2, 32, 1), 127, dtype=torch.uint8)
        experts = _WrappedFP8Experts(packed_up, scale_up, packed_down, scale_down)

        container = torch.nn.Sequential(fp8_lin, experts)
        patched = patch_fp8_modules_for_torch_fallback(container, force=True)
        self.assertEqual(patched, 2)

        y_lin = fp8_lin(x)
        ref_lin = x @ dequantize_base_weight(fp8_lin).T
        self.assertFalse(fp8_lin.triton_called)
        self.assertTrue(torch.allclose(y_lin, ref_lin, atol=1e-5))

        y_exp = experts(
            x,
            torch.tensor([[0], [1]], dtype=torch.long),
            torch.ones(2, 1, dtype=torch.float32),
        )
        self.assertEqual(y_exp.shape, (2, 32))
        self.assertTrue(torch.isfinite(y_exp).all())

        with patch.dict(os.environ, {"HERETIC_FP8_TORCH_FALLBACK": "0"}):
            self.assertFalse(should_use_fp8_torch_fallback())
        with patch.dict(os.environ, {"HERETIC_FP8_TORCH_FALLBACK": "1"}):
            self.assertTrue(should_use_fp8_torch_fallback())


if __name__ == "__main__":
    unittest.main()
