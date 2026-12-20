# SPDX-License-Identifier: AGPL-3.0-or-later
import unittest
from unittest.mock import patch

from transformers import AutoModelForCausalLM, AutoModelForImageTextToText

from heretic.model import get_model_class, load_text_inputs


class CheckpointInputTests(unittest.TestCase):
    def test_loader_uses_pinned_config_and_ignores_null_vision(self):
        with patch("heretic.model.PretrainedConfig.get_config_dict") as read:
            read.return_value = ({"vision_config": None}, {})
            self.assertIs(get_model_class("local", "pin"), AutoModelForCausalLM)
            read.assert_called_once_with("local", revision="pin")
            for family in (
                "gemma4",
                "muse_glimmer",
                "deepseek_v41",
                "mistral5_nemochonk",
            ):
                read.return_value = ({"model_type": family, "vision_config": {}}, {})
                self.assertIs(get_model_class("local"), AutoModelForImageTextToText)

    def test_qwen_compat_uses_one_revision_for_all_components(self):
        with (
            patch(
                "heretic.model.PretrainedConfig.get_config_dict",
                return_value=({"model_type": "qwen4_moe"}, {}),
            ),
            patch("heretic.model.cached_file", return_value="config") as find,
            patch("heretic.model.AutoTokenizer.from_pretrained") as tok,
            patch("transformers.AutoImageProcessor.from_pretrained") as img,
            patch("transformers.AutoVideoProcessor.from_pretrained") as vid,
            patch("transformers.Qwen3VLProcessor") as proc,
        ):
            t, p = load_text_inputs("checkpoint", "pin")
            self.assertIs(t, tok.return_value)
            self.assertIs(p, proc.return_value)
            self.assertEqual(find.call_args.kwargs["revision"], "pin")
            tok.assert_called_once_with(
                "checkpoint",
                revision="pin",
                subfolder="tokenizer-compat",
                trust_remote_code=False,
            )
            for loader in (img, vid):
                loader.assert_called_once_with(
                    "checkpoint", revision="pin", trust_remote_code=False
                )
            find.return_value = None
            tok.reset_mock()
            load_text_inputs("export", None)
            tok.assert_called_once_with("export", revision=None)
