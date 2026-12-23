"""Core unit tests for `axyndra-path-b` (thinking parser, verifiers, decontamination, guards)."""
from __future__ import annotations

import unittest

from path_b.data.decontaminate import DecontaminationRegistry, normalize_text
from path_b.verifiers.code_sandbox import evaluate_python_tests, extract_python_code
from path_b.verifiers.thinking_math import (
    extract_last_boxed,
    math_answers_equivalent,
    parse_thinking_response,
    verify_math_thinking,
)


class TestThinkingParserAndMathVerifier(unittest.TestCase):
    def test_strict_post_think_extraction(self) -> None:
        raw = "<think>First guess \\boxed{999} wait no 17*24=408.</think>\nFinal answer: \\boxed{408}."
        res = verify_math_thinking(raw, "408", style="boxed", expect_thinking=True)
        self.assertTrue(res["correct"])
        self.assertEqual(res["pred"], "408")
        self.assertTrue(res["has_closed_think"])
        self.assertGreater(res["think_tokens"], 0)
        self.assertGreater(res["answer_tokens"], 0)

    def test_unclosed_think_is_strictly_incorrect(self) -> None:
        raw = "<think>Wait 17*24 = 408 so \\boxed{408} let me double check..."
        res = verify_math_thinking(raw, "408", style="boxed", expect_thinking=True, truncated=True)
        self.assertFalse(res["correct"])
        self.assertFalse(res["has_closed_think"])
        self.assertEqual(res["pred"], "")
        self.assertLess(res["reward"], 0.0)

    def test_boxed_only_inside_think_fails(self) -> None:
        raw = "<think>Answer is \\boxed{42}</think>\nSorry, I forgot to write it."
        res = verify_math_thinking(raw, "42", style="boxed", expect_thinking=True)
        self.assertFalse(res["correct"])

    def test_nested_boxed_and_latex_sympy_equiv(self) -> None:
        self.assertEqual(extract_last_boxed(r"Thus \boxed{\frac{1}{2}}."), r"\frac{1}{2}")
        self.assertTrue(math_answers_equivalent(r"\frac{2}{4}", "0.5"))
        self.assertTrue(math_answers_equivalent(r"\dfrac{\sqrt{12}}{2}", r"\sqrt{3}"))
        self.assertTrue(math_answers_equivalent("1,024", "1024"))
        self.assertFalse(math_answers_equivalent("407", "408"))

    def test_token_efficiency_reward_shaping(self) -> None:
        short_raw = "<think>17*24=408</think>\\boxed{408}"
        long_raw = "<think>" + " ".join(["step"] * 400) + "</think>\\boxed{408}"
        r_short = verify_math_thinking(short_raw, "408", max_tokens_budget=500, sweet_spot_tokens=100)
        r_long = verify_math_thinking(long_raw, "408", max_tokens_budget=500, sweet_spot_tokens=100)
        self.assertTrue(r_short["correct"] and r_long["correct"])
        self.assertGreater(r_short["reward"], r_long["reward"])


class TestCodeSandboxThinking(unittest.TestCase):
    def test_ignores_code_inside_think(self) -> None:
        raw = (
            "<think>```python\ndef add(a, b): return a - b\n```</think>\n"
            "```python\ndef add(a, b): return a + b\n```"
        )
        code = extract_python_code(raw)
        res = evaluate_python_tests(code, ["assert add(2, 3) == 5", "assert add(-1, 1) == 0"])
        self.assertTrue(res["passed_all"])

    def test_unclosed_think_extracts_empty_code(self) -> None:
        raw = "<think>```python\ndef add(a, b): return a + b\n```"
        self.assertEqual(extract_python_code(raw), "")


class TestDecontaminationRegistry(unittest.TestCase):
    def test_exact_and_13gram_blocking(self) -> None:
        reg = DecontaminationRegistry(ngram_size=13)
        eval_q = (
            "Find the sum of all positive integers n less than one hundred such that "
            "n squared plus three n plus two is divisible by seven."
        )
        reg.add_item("MATH-500", eval_q, item_id="m500:1")

        # Exact normalized match
        hit1, reason1 = reg.is_contaminated(eval_q.upper() + "   ")
        self.assertTrue(hit1)
        self.assertEqual(reason1, "exact_normalized")

        # 13-gram substring paraphrase match
        paraphrase = "Competition problem: " + eval_q + " Express your answer clearly."
        hit2, reason2 = reg.is_contaminated(paraphrase)
        self.assertTrue(hit2)
        self.assertEqual(reason2, "ngram_overlap")

        # Blocked ID
        hit3, reason3 = reg.is_contaminated("completely different text", item_id="m500:1")
        self.assertTrue(hit3)
        self.assertEqual(reason3, "blocked_id")

        # Disjoint problem passes
        hit4, _ = reg.is_contaminated("Compute the determinant of a two by two matrix with entries 1, 2, 3, 4.")
        self.assertFalse(hit4)
        self.assertEqual(normalize_text("Hello,  World!"), "hello world")


class TestAnchorLoRASFT(unittest.TestCase):
    def test_assistant_masking_and_one_step_lora_anchor_backward(self) -> None:
        import types
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        from path_b.train.anchor_kl import compute_anchor_topk_kl, precompute_anchor_topk
        from path_b.train.anchor_sft import tokenize_sft_example
        from path_b.train.lora import inject_lora, lora_disabled, lora_frobenius_norm, merge_lora_weights, trainable_lora_params, unwrap_merged_lora, LoRALinear

        class TinyTok:
            eos_token_id = 2

            def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True):
                return f"<user>{msgs[0]['content']}</user><think_mode={int(enable_thinking)}>"

            def __call__(self, text, add_special_tokens=False):
                # Simple deterministic byte-level token IDs in [3, 60]
                return {"input_ids": [3 + (ord(c) % 57) for c in text]}

        tok = TinyTok()
        pair = tokenize_sft_example(tok, "2+2?", "<think>4</think>\\boxed{4}", max_seq_len=256)
        self.assertIsNotNone(pair)
        inp_ids, lbls = pair
        self.assertEqual(inp_ids[-1], 2)
        self.assertTrue(all(x == -100 for x in lbls[:10]))
        self.assertGreater(sum(1 for x in lbls if x != -100), 8)

        class TinyLM(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.emb = nn.Embedding(64, 16)
                self.q_proj = nn.Linear(16, 16, bias=False)
                self.head = nn.Linear(16, 64, bias=False)

            def forward(self, input_ids, labels=None, use_cache=False):
                h = torch.tanh(self.q_proj(self.emb(input_ids)))
                logits = self.head(h)
                loss = None
                if labels is not None:
                    shift_l = logits[:, :-1, :].reshape(-1, 64)
                    shift_y = labels[:, 1:].reshape(-1)
                    loss = F.cross_entropy(shift_l, shift_y, ignore_index=-100)
                return types.SimpleNamespace(logits=logits, loss=loss)

        m = TinyLM()
        mods, _ = inject_lora(m, target_suffixes=("q_proj",), r=4, alpha=8.0)
        self.assertEqual(len(mods), 1)
        self.assertEqual(lora_frobenius_norm(mods), 0.0)
        with lora_disabled(mods):
            anc = precompute_anchor_topk(m, tok, anchors=[("hi", "hello world!")], k=8)
        # Step 0 KL must be ~0
        kl0 = compute_anchor_topk_kl(m, anc, [0], entropy_normalize=True, reference_entropy=3.8)
        self.assertLess(float(kl0.item()), 1e-5)

        opt = torch.optim.AdamW(trainable_lora_params(mods), lr=1e-2)
        inp_t = torch.tensor([inp_ids], dtype=torch.long)
        lbl_t = torch.tensor([lbls], dtype=torch.long)
        out = m(inp_t, labels=lbl_t)
        loss = out.loss + 0.25 * compute_anchor_topk_kl(m, anc, [0])
        loss.backward()
        grads_finite = all(p.grad is not None and torch.isfinite(p.grad).all() for p in trainable_lora_params(mods))
        self.assertTrue(grads_finite)
        opt.step()
        self.assertGreater(lora_frobenius_norm(mods), 0.0)
        # Verify merge + unwrap removes every wrapper
        self.assertEqual(merge_lora_weights(m, mods, strict=True), 1)
        self.assertEqual(unwrap_merged_lora(m), 1)
        self.assertEqual(sum(1 for mod in m.modules() if isinstance(mod, LoRALinear)), 0)

    def test_chunked_causal_lm_loss_backward_exact_parity(self) -> None:
        import types
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        from path_b.train.anchor_sft import chunked_causal_lm_loss_backward

        torch.manual_seed(123)

        class Backbone(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.emb = nn.Embedding(32, 12)
                self.proj = nn.Linear(12, 12)

            def forward(self, input_ids, use_cache=False):
                return types.SimpleNamespace(last_hidden_state=torch.tanh(self.proj(self.emb(input_ids))))

        class ToyCausal(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.model = Backbone()
                self.lm_head = nn.Linear(12, 32, bias=False)

        m = ToyCausal()
        inp = torch.randint(0, 32, (2, 19))
        lbl = inp.clone()
        lbl[:, :7] = -100  # mask prompt prefix

        # Exact reference
        h_ref = m.model(inp).last_hidden_state[:, :-1, :]
        logits_ref = m.lm_head(h_ref).float()
        loss_ref = F.cross_entropy(logits_ref.reshape(-1, 32), lbl[:, 1:].reshape(-1), ignore_index=-100) * 0.25
        loss_ref.backward()
        g_head_ref = m.lm_head.weight.grad.clone()
        g_proj_ref = m.model.proj.weight.grad.clone()
        m.zero_grad()

        # True decoupled per-chunk backward (tiny chunk_size=4 to hit masked-only + tail chunks)
        val_chk = chunked_causal_lm_loss_backward(m, inp, lbl, chunk_size=4, loss_scale=0.25)
        g_head_chk = m.lm_head.weight.grad.clone()
        g_proj_chk = m.model.proj.weight.grad.clone()

        self.assertLess(abs(float(loss_ref.item()) - val_chk), 1e-5)
        self.assertLess(float((g_head_ref - g_head_chk).abs().max().item()), 1e-5)
        self.assertLess(float((g_proj_ref - g_proj_chk).abs().max().item()), 1e-5)

    def test_thinking_grpo_chunked_logprobs_and_step(self) -> None:
        import types
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        from path_b.train.thinking_grpo import chunked_grpo_rollout_backward, chunked_token_logprobs_nograd

        torch.manual_seed(7)

        class Backbone(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.emb = nn.Embedding(32, 12)
                self.proj = nn.Linear(12, 12)

            def forward(self, input_ids, use_cache=False):
                return types.SimpleNamespace(last_hidden_state=torch.tanh(self.proj(self.emb(input_ids))))

        class ToyCausal(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.model = Backbone()
                self.lm_head = nn.Linear(12, 32, bias=False)

        m = ToyCausal()
        full_ids = torch.randint(0, 32, (1, 18))
        prompt_len, gen_len = 6, 12
        ref_lp = chunked_token_logprobs_nograd(m, full_ids, prompt_len, gen_len, chunk_size=5)

        # Dense reference log-probs & GRPO backward
        h = m.model(full_ids).last_hidden_state[0, prompt_len - 1 : prompt_len - 1 + gen_len, :]
        logits = m.lm_head(h).float()
        logp = F.log_softmax(logits, dim=-1).gather(-1, full_ids[0, prompt_len:].unsqueeze(-1)).squeeze(-1)
        self.assertLess(float((ref_lp - logp.detach()).abs().max().item()), 1e-5)

        adv, beta_kl, G = 1.25, 0.04, 6
        diff = (ref_lp - logp).clamp(-10.0, 10.0)
        k3 = (torch.exp(diff) - diff - 1.0).clamp_min(0.0)
        loss_ref = (-adv * logp + beta_kl * k3).sum() / float(gen_len * G)
        loss_ref.backward()
        g_head_ref = m.lm_head.weight.grad.clone()
        g_proj_ref = m.model.proj.weight.grad.clone()
        m.zero_grad()

        val_chk, kl_chk = chunked_grpo_rollout_backward(
            m, full_ids, prompt_len, gen_len, ref_lp, adv, beta_kl=beta_kl, group_size=G, chunk_size=5
        )
        g_head_chk = m.lm_head.weight.grad.clone()
        g_proj_chk = m.model.proj.weight.grad.clone()

        self.assertLess(kl_chk, 1e-6)  # K3 KL must be 0 when pol == ref
        self.assertLess(abs(float(loss_ref.item()) - val_chk), 1e-5)
        self.assertLess(float((g_head_ref - g_head_chk).abs().max().item()), 1e-5)
        self.assertLess(float((g_proj_ref - g_proj_chk).abs().max().item()), 1e-5)


if __name__ == "__main__":
    unittest.main()
