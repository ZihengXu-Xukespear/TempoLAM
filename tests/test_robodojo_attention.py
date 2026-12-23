import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from tempolam.robodojo_attention import native_attention, select_attention


class AttentionTests(unittest.TestCase):
    def test_auto_probes_binary_and_strict_mode_propagates_failure(self):
        with patch("tempolam.robodojo_attention.import_module") as load:
            self.assertEqual(select_attention("auto"), "flash_attention_2")
            load.assert_called_once_with("flash_attn")
            for error in (ImportError("GLIBC_2.32 not found"), OSError("undefined symbol")):
                load.side_effect = error
                with self.assertWarnsRegex(RuntimeWarning, "sdpa"):
                    self.assertEqual(select_attention("auto"), "sdpa")
                with self.assertRaises(type(error)):
                    select_attention("flash_attention_2")

    def test_sdpa_is_local_to_xr1_construction_and_restored_on_failure(self):
        original = SimpleNamespace(_from_config=Mock(return_value="model"))
        xr1 = SimpleNamespace(Qwen3VLForConditionalGeneration=original)
        with patch.dict(os.environ, TEMPOLAM_ROBODOJO_ATTENTION="sdpa"), \
                patch("tempolam.robodojo_attention.import_module", return_value=xr1) as load:
            with self.assertRaisesRegex(RuntimeError, "bad checkpoint"):
                with native_attention():
                    result = xr1.Qwen3VLForConditionalGeneration._from_config(
                        "config", attn_implementation="flash_attention_2", dtype="bf16")
                    self.assertEqual(result, "model")
                    raise RuntimeError("bad checkpoint")
            load.assert_called_once_with("mibot.models.VLA.xr1")
        original._from_config.assert_called_once_with("config", attn_implementation="sdpa", dtype="bf16")
        self.assertIs(xr1.Qwen3VLForConditionalGeneration, original)

    def test_explicit_backend_and_validation(self):
        with patch("tempolam.robodojo_attention.import_module") as load:
            self.assertEqual(select_attention("sdpa"), "sdpa")
            load.assert_not_called()
            with self.assertRaises(ValueError):
                select_attention("invalid")
            with native_attention("flash_attention_2"):
                load.assert_called_once_with("flash_attn")
