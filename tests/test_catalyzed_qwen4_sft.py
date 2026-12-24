"""Unit tests for Dual-LoRA Catalyzed Qwen4-35B reasoning SFT trainer (`PB-E010`)."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn as nn

from path_b.train.catalyzed_qwen4_sft import (
    DualLoRALinear,
    count_nonzero_grads,
    export_task_peft_adapter,
    inject_dual_lora,
    load_catalyst_state,
    save_catalyst_state,
    set_phase,
)


class _ToyQwen4(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.q_proj = nn.Linear(8, 8, bias=False)
        self.in_proj_qkv = nn.Linear(8, 12, bias=False)
        self.experts_gate = nn.Linear(8, 4, bias=False)
        self.visual_proj = nn.Linear(8, 8, bias=False)
        self.lm_head = nn.Linear(8, 6, bias=False)


class TestCatalyzedQwen4SFT(unittest.TestCase):
    def test_inject_skips_experts_visual_and_lm_head(self) -> None:
        m = _ToyQwen4()
        mods, names = inject_dual_lora(m, cat_r=2, cat_alpha=4.0, task_r=2, task_alpha=4.0)
        self.assertEqual(sorted(names), ["in_proj_qkv", "q_proj"])
        self.assertFalse(isinstance(m.experts_gate, DualLoRALinear))
        self.assertFalse(isinstance(m.visual_proj, DualLoRALinear))
        self.assertFalse(isinstance(m.lm_head, DualLoRALinear))

    def test_phase_isolation_and_catalyst_roundtrip(self) -> None:
        torch.manual_seed(0)
        m = _ToyQwen4()
        mods, names = inject_dual_lora(m, cat_r=2, cat_alpha=4.0, task_r=2, task_alpha=4.0)
        x = torch.randn(2, 8)

        set_phase(mods, "base")
        y_base = m.q_proj(x).detach()

        # Phase A trains ONLY catalyst branch
        set_phase(mods, "catalyst")
        loss_a = m.q_proj(x).pow(2).mean()
        loss_a.backward()
        self.assertEqual(count_nonzero_grads(mods, "catalyst"), 1)
        self.assertEqual(count_nonzero_grads(mods, "task"), 0)

        with torch.no_grad():
            for mod in mods:
                mod.cat_B.fill_(0.15)
        y_cat = m.q_proj(x).detach()
        self.assertGreater((y_cat - y_base).abs().max().item(), 1e-4)

        # Phase B keeps catalyst active & frozen, trains task
        m.zero_grad(set_to_none=True)
        set_phase(mods, "task_with_catalyst")
        loss_b = (m.q_proj(x).sum() + m.in_proj_qkv(x).sum())
        loss_b.backward()
        self.assertEqual(count_nonzero_grads(mods, "catalyst"), 0)
        self.assertEqual(count_nonzero_grads(mods, "task"), 2)

        with torch.no_grad():
            for mod in mods:
                mod.task_B.fill_(0.25)
        # Transplant lambda scaling linearity check
        set_phase(mods, "transplant", transplant_lambda=1.0)
        d1 = m.q_proj(x).detach() - y_base
        set_phase(mods, "transplant", transplant_lambda=0.5)
        d05 = m.q_proj(x).detach() - y_base
        self.assertTrue(torch.allclose(d05, 0.5 * d1, atol=1e-5))

        # Round-trip save/load catalyst + task-only PEFT export
        with tempfile.TemporaryDirectory() as td:
            ck = Path(td) / "cat.pt"
            save_catalyst_state(mods, names, ck, {"tag": "unit"})
            for mod in mods:
                mod.cat_B.zero_()
            meta = load_catalyst_state(mods, names, ck)
            self.assertEqual(meta["tag"], "unit")
            self.assertTrue(torch.allclose(mods[0].cat_B, torch.full_like(mods[0].cat_B, 0.15)))

            # Verify prefix-normalized loading (VLM `model.language_model.` <-> CausalLM `model.`)
            ck_vlm = Path(td) / "cat_vlm.pt"
            torch.save(
                {
                    "names": [f"model.language_model.{n}" for n in reversed(names)],
                    "cat_A": [m.cat_A.detach().cpu() for m in reversed(mods)],
                    "cat_B": [torch.full_like(m.cat_B, 0.42).cpu() for m in reversed(mods)],
                    "meta": {"src": "vlm"},
                },
                ck_vlm,
            )
            meta_v = load_catalyst_state(mods, [f"model.{n}" for n in names], ck_vlm)
            self.assertEqual(meta_v["src"], "vlm")
            self.assertTrue(torch.allclose(mods[0].cat_B, torch.full_like(mods[0].cat_B, 0.42)))

            info = export_task_peft_adapter(
                mods, names, out_dir=Path(td) / "peft", base_model="Qwen/Qwen4-35B-A3B-FP8", transplant_lambda=0.75
            )
            self.assertEqual(info["n_task_layers"], 2)
            cfg = json.loads((Path(td) / "peft" / "adapter_config.json").read_text())
            self.assertEqual(cfg["target_modules"], ["in_proj_qkv", "q_proj"])
            from safetensors.torch import load_file

            st = load_file(str(Path(td) / "peft" / "adapter_model.safetensors"))
            self.assertFalse(any("cat_" in k for k in st))
            self.assertTrue(torch.allclose(st["base_model.model.q_proj.lora_B.weight"], torch.full((8, 2), 0.1875)))


if __name__ == "__main__":
    unittest.main()
