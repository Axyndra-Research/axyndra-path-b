"""CPU unit tests for Axyndra Tier 1 evaluator & verifiers."""
from __future__ import annotations

import json
import unittest

from path_b.eval.tier1_eval import (
    check_ifeval_instruction,
    extract_mcq_letter,
    run_evalplus_code,
    run_lcb_stdin_cases,
    score_ifeval_item,
)


class TestTier1Eval(unittest.TestCase):
    def test_extract_mcq_strict_post_think(self) -> None:
        self.assertEqual(extract_mcq_letter("<think>Maybe \\boxed{A}</think>\nTherefore \\boxed{C}", "ABCD"), "C")
        self.assertIsNone(extract_mcq_letter("<think>still thinking \\boxed{B}", "ABCD"))
        self.assertEqual(extract_mcq_letter("The correct answer is (H).", "ABCDEFGHIJ"), "H")
        self.assertIsNone(extract_mcq_letter("Answer: (H)", "ABCD"))

    def test_ifeval_verifiers(self) -> None:
        self.assertTrue(check_ifeval_instruction("no commas here at all", "punctuation:no_comma", {}))
        self.assertFalse(check_ifeval_instruction("oops, a comma", "punctuation:no_comma", {}))
        self.assertTrue(check_ifeval_instruction('{"ok": true}', "detectable_format:json_format", {}))
        self.assertTrue(check_ifeval_instruction("<<My Title>>\nBody text.", "detectable_format:title", {}))
        self.assertTrue(check_ifeval_instruction("* a\n* b\n* c", "detectable_format:number_bullet_lists", {"num_bullets": 3}))
        self.assertTrue(check_ifeval_instruction("hello world", "change_case:english_lowercase", {}))
        self.assertTrue(check_ifeval_instruction("one two three four", "length_constraints:number_words", {"num_words": 4, "relation": "at least"}))
        res = score_ifeval_item(
            "<think>plan, with comma</think>\n<<Title>>\nalpha beta gamma",
            {
                "instruction_id_list": ["punctuation:no_comma", "detectable_format:title"],
                "kwargs": [{}, {}],
            },
        )
        self.assertTrue(res["prompt_pass"])
        self.assertEqual(res["inst_passed"], 2)

    def test_code_runners(self) -> None:
        ok, err = run_evalplus_code("def add(a, b):\n    return a + b\n", "def check(fn):\n    assert fn(2, 3) == 5\n", "add")
        self.assertTrue(ok, err)
        bad, _ = run_evalplus_code("def add(a, b):\n    return a - b\n", "def check(fn):\n    assert fn(2, 3) == 5\n", "add")
        self.assertFalse(bad)

        ok_lcb, err_lcb = run_lcb_stdin_cases(
            "import sys\nprint(int(sys.stdin.read().strip()) * 2)\n",
            json.dumps([{"input": "21\n", "output": "42\n", "testtype": "stdin"}]),
        )
        self.assertTrue(ok_lcb, err_lcb)


if __name__ == "__main__":
    unittest.main()
