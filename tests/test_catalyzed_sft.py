"""Unit test verifying exact Catalyzed Finetuning transplant math (`arXiv:2612.34081`)."""
from __future__ import annotations

import copy
import unittest

import torch
import torch.nn as nn

from path_b.train.lora import inject_lora, merge_lora_weights, unwrap_merged_lora


class TinyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.q_proj = nn.Linear(8, 8, bias=False)
        self.v_proj = nn.Linear(8, 8, bias=False)


class TestCatalyzedSFT(unittest.TestCase):
    def test_exact_catalyst_subtraction_and_lambda_transplant(self) -> None:
        torch.manual_seed(0)
        base = TinyModel()
        theta_post = {k: v.detach().clone() for k, v in base.state_dict().items()}

        # Phase A: merge catalyst Delta_cat into theta_post -> theta_sim
        theta_sim_model = copy.deepcopy(base)
        cat_mods, _ = inject_lora(theta_sim_model, r=4, alpha=8.0)
        with torch.no_grad():
            for m in cat_mods:
                m.lora_A.normal_(0, 0.2)
                m.lora_B.normal_(0, 0.2)
        merge_lora_weights(theta_sim_model, cat_mods, strict=True, scale=1.0)
        unwrap_merged_lora(theta_sim_model)
        theta_sim = {k: v.detach().clone() for k, v in theta_sim_model.state_dict().items()}
        # Confirm catalyst genuinely shifted weights
        self.assertGreater((theta_sim["q_proj.weight"] - theta_post["q_proj.weight"]).abs().max().item(), 1e-3)

        # Phase B: learn Delta_task on theta_sim -> theta_sim_ft
        task_mods, _ = inject_lora(theta_sim_model, r=2, alpha=4.0)
        with torch.no_grad():
            saved_ab = []
            for m in task_mods:
                m.lora_A.normal_(0, 0.15)
                m.lora_B.normal_(0, 0.15)
                saved_ab.append((m.lora_A.detach().clone(), m.lora_B.detach().clone()))
        merge_lora_weights(theta_sim_model, task_mods, strict=True, scale=1.0)
        unwrap_merged_lora(theta_sim_model)
        theta_sim_ft = {k: v.detach().clone() for k, v in theta_sim_model.state_dict().items()}

        # Phase C: transplant ONLY lambda * Delta_task onto untouched theta_post
        lam = 0.75
        transplanted = copy.deepcopy(base)
        t_mods, _ = inject_lora(transplanted, r=2, alpha=4.0)
        with torch.no_grad():
            for m, (a, b) in zip(t_mods, saved_ab):
                m.lora_A.copy_(a)
                m.lora_B.copy_(b)
        merge_lora_weights(transplanted, t_mods, strict=True, scale=lam)
        unwrap_merged_lora(transplanted)
        theta_final = transplanted.state_dict()

        # Verify theta_final == theta_post + lam * (theta_sim_ft - theta_sim) to < 1e-6
        for k in theta_post:
            expected = theta_post[k] + lam * (theta_sim_ft[k] - theta_sim[k])
            max_diff = (theta_final[k] - expected).abs().max().item()
            self.assertLess(max_diff, 1e-6, f"Mismatch on {k}: {max_diff}")
            # Strictly excludes Delta_cat
            with_cat = theta_post[k] + (theta_sim[k] - theta_post[k]) + lam * (theta_sim_ft[k] - theta_sim[k])
            self.assertGreater((theta_final[k] - with_cat).abs().max().item(), 1e-3)


if __name__ == "__main__":
    unittest.main()
