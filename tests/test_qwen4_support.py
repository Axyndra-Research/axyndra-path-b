"""Unit tests for Qwen4-35B-A3B tokenizer/decode helpers, `<think>` dedup, and PEFT LoRA export."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn as nn
from safetensors.torch import load_file

from path_b.eval.frontier_eval import decode_generated_ids, encode_chat_prompt_ids, is_qwen4_tokenizer
from path_b.train.lora import inject_lora, export_peft_lora_adapter
from path_b.train.qwen4_sft_eval import tokenize_qwen4_sft


class FakeQwen4Tokenizer:
    """Minimal mock mimicking `Qwen4Tokenizer` special-token & `reasoning_effort` semantics."""

    def __init__(self) -> None:
        self.eos_token_id = 248046
        self.pad_token_id = 248044
        self.vocab = {
            "<|im_end|>": 248046,
            "<|endoftext|>": 248044,
            "<think>": 248068,
            "</think>": 248069,
        }
        self.inv = {v: k for k, v in self.vocab.items()}
        self.calls: list[dict] = []

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self.vocab.get(tok, -1)

    def apply_chat_template(self, msgs, tokenize=True, add_generation_prompt=True, reasoning_effort="high"):
        self.calls.append({"tokenize": tokenize, "reasoning_effort": reasoning_effort})
        if reasoning_effort == "off":
            return {"input_ids": [[10, 20, 248068, 248069]]}
        return {"input_ids": [[10, 20, 248068]]}

    def __call__(self, text: str, add_special_tokens: bool = False):
        ids = []
        i = 0
        while i < len(text):
            matched = False
            for tok, tid in self.vocab.items():
                if text.startswith(tok, i):
                    ids.append(tid)
                    i += len(tok)
                    matched = True
                    break
            if not matched:
                ids.append(100 + (ord(text[i]) % 50))
                i += 1
        return {"input_ids": ids}

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        out = []
        for tid in ids:
            if tid in self.inv:
                if not skip_special_tokens:
                    out.append(self.inv[tid])
            else:
                out.append("x")
        return "".join(out)


# Rename class so `is_qwen4_tokenizer` matches real Qwen4Tokenizer
FakeQwen4Tokenizer.__name__ = "Qwen4Tokenizer"


class TestQwen4Support(unittest.TestCase):
    def test_encode_chat_prompt_ids_routes_reasoning_effort(self) -> None:
        tok = FakeQwen4Tokenizer()
        self.assertTrue(is_qwen4_tokenizer(tok))
        on_ids = encode_chat_prompt_ids(tok, "2+2?", enable_thinking=True, reasoning_effort="high")
        off_ids = encode_chat_prompt_ids(tok, "2+2?", enable_thinking=False)
        self.assertEqual(on_ids, [10, 20, 248068])
        self.assertEqual(off_ids, [10, 20, 248068, 248069])
        self.assertEqual(tok.calls[0]["reasoning_effort"], "high")
        self.assertEqual(tok.calls[1]["reasoning_effort"], "off")

    def test_decode_generated_ids_preserves_end_think_and_prepends_open(self) -> None:
        tok = FakeQwen4Tokenizer()
        # Closed thinking trace followed by EOS
        ids_closed = [101, 102, 248069, 103, 248046, 104]
        dec_closed = decode_generated_ids(tok, ids_closed, prepend_open_think=True)
        self.assertTrue(dec_closed.startswith("<think>"))
        self.assertIn("</think>", dec_closed)
        self.assertEqual(dec_closed, "<think>xx</think>x")

        # Truncated thinking trace (no </think>, no EOS)
        ids_trunc = [101, 102, 103]
        dec_trunc = decode_generated_ids(tok, ids_trunc, prepend_open_think=True)
        self.assertEqual(dec_trunc, "<think>xxx")

    def test_tokenize_qwen4_sft_dedups_leading_think_token(self) -> None:
        tok = FakeQwen4Tokenizer()
        assistant = "<think>\nabc\n</think>\n4"
        pair = tokenize_qwen4_sft(tok, "2+2?", assistant, max_seq_len=128)
        self.assertIsNotNone(pair)
        assert pair is not None
        inp_ids, lbls = pair
        # Only ONE <think> token (248068) should exist, inside the masked prompt!
        self.assertEqual(inp_ids.count(248068), 1)
        self.assertEqual(inp_ids[:3], [10, 20, 248068])
        self.assertEqual(lbls[:3], [-100, -100, -100])
        self.assertNotEqual(lbls[3], 248068)
        self.assertEqual(inp_ids[-1], tok.eos_token_id)
        self.assertEqual(lbls[-1], tok.eos_token_id)

    def test_export_peft_lora_adapter(self) -> None:
        class DummyNet(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.q_proj = nn.Linear(8, 8, bias=False)
                self.in_proj_qkv = nn.Linear(8, 16, bias=False)

        net = DummyNet()
        mods, names = inject_lora(net, target_suffixes=("q_proj", "in_proj_qkv"), r=4, alpha=8.0)
        with torch.no_grad():
            mods[0].lora_B.fill_(0.25)

        with tempfile.TemporaryDirectory() as td:
            meta = export_peft_lora_adapter(
                td,
                mods,
                names,
                base_model_name="Qwen/Qwen4-35B-A3B-FP8",
                target_modules=["q_proj", "in_proj_qkv"],
                meta={"step": 10},
            )
            cfg = json.loads((Path(td) / "adapter_config.json").read_text(encoding="utf-8"))
            self.assertEqual(cfg["peft_type"], "LORA")
            self.assertEqual(cfg["r"], 4)
            self.assertEqual(cfg["lora_alpha"], 8)
            self.assertEqual(cfg["base_model_name_or_path"], "Qwen/Qwen4-35B-A3B-FP8")
            st = load_file(str(Path(td) / "adapter_model.safetensors"))
            self.assertIn("base_model.model.q_proj.lora_A.weight", st)
            self.assertIn("base_model.model.q_proj.lora_B.weight", st)
            self.assertIn("base_model.model.in_proj_qkv.lora_B.weight", st)
            self.assertTrue(torch.allclose(st["base_model.model.q_proj.lora_B.weight"], mods[0].lora_B.float()))
            self.assertEqual(meta["n_adapters"], 2)
            self.assertTrue((Path(td) / "axyndra_export_meta.json").exists())


if __name__ == "__main__":
    unittest.main()
