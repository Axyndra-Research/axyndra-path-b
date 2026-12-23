"""Unit tests for Stage B4 ARC-AGI-1 Evolutionary Thinking Solver."""
from __future__ import annotations

import unittest

from path_b.arc.evolutionary_solver import (
    analyze_arc_task,
    evaluate_arc_program,
    extract_post_think_python,
    parse_arc_prompt_examples,
    parse_raw_arc_grid,
    probe_exact_priors,
    score_arc_grid,
    solve_arc_evolutionary,
)


SAMPLE_PROMPT = """Solve the grid transformation puzzle.

Example 1 Input:
01
23
Example 1 Output:
20
31

Example 2 Input:
45
67
Example 2 Output:
64
75

Test Input:
89
01
"""


class TestArcEvolutionary(unittest.TestCase):
    def test_parse_and_analyze_arc_task(self) -> None:
        pairs, test_inp = parse_arc_prompt_examples(SAMPLE_PROMPT)
        self.assertEqual(len(pairs), 2)
        self.assertEqual(pairs[0][0], [[0, 1], [2, 3]])
        self.assertEqual(pairs[0][1], [[2, 0], [3, 1]])
        self.assertEqual(test_inp, [[8, 9], [0, 1]])
        diag = analyze_arc_task(pairs, test_inp)
        self.assertIn("same shape", diag)
        self.assertIn("Test input shape: 2x2", diag)

    def test_probe_exact_priors_rot90_and_color_map(self) -> None:
        pairs, test_inp = parse_arc_prompt_examples(SAMPLE_PROMPT)
        hit = probe_exact_priors(pairs, test_inp)
        self.assertIsNotNone(hit)
        assert hit is not None
        self.assertEqual(hit["prior_name"], "rot90")
        self.assertEqual(hit["test_output"], [[0, 8], [1, 9]])

        # Bijective color map test (not a geometric prior)
        cmap_pairs = [
            ([[0, 1, 0], [1, 2, 0]], [[3, 4, 3], [4, 5, 3]]),
            ([[2, 0, 1], [0, 2, 1]], [[5, 3, 4], [3, 5, 4]]),
        ]
        cmap_test = [[1, 0, 2], [2, 1, 0]]
        hit2 = probe_exact_priors(cmap_pairs, cmap_test)
        self.assertIsNotNone(hit2)
        assert hit2 is not None
        self.assertEqual(hit2["prior_name"], "bijective_color_map")
        self.assertEqual(hit2["test_output"], [[4, 3, 5], [5, 4, 3]])

    def test_extract_post_think_python(self) -> None:
        # Must ignore code inside <think> and extract final block after </think>
        txt = (
            "<think>\n```python\ndef transform(grid): return [[0]]\n```\n"
            "Wait that's wrong!\n</think>\n"
            "```python\ndef transform(grid):\n    return [[c + 1 for c in r] for r in grid]\n```"
        )
        code = extract_post_think_python(txt)
        self.assertIn("c + 1", code)
        self.assertNotIn("return [[0]]", code)

        # Unclosed <think> must be strictly rejected
        unclosed = "<think>\n```python\ndef transform(grid): return grid\n```"
        self.assertEqual(extract_post_think_python(unclosed), "")

        # Thinking-OFF (no tags) works directly
        plain = "```python\ndef transform(grid):\n    return grid\n```"
        self.assertIn("def transform", extract_post_think_python(plain))

    def test_evaluate_arc_program_cases(self) -> None:
        pairs = [([[0, 1], [2, 0]], [[0, 3], [2, 0]])]
        test_inp = [[1, 0], [0, 2]]

        ev_ok = evaluate_arc_program(
            "def transform(grid):\n    return [[3 if c == 1 else c for c in r] for r in grid]",
            pairs,
            test_inp,
        )
        self.assertTrue(ev_ok["all_train_passed"])
        self.assertEqual(ev_ok["test_output"], [[3, 0], [0, 2]])

        ev_syn = evaluate_arc_program("def transform(grid):\n    return [", pairs, test_inp)
        self.assertFalse(ev_syn["ok"])
        self.assertEqual(ev_syn["error"], "SyntaxError")

        ev_diff = evaluate_arc_program("def transform(grid):\n    return grid", pairs, test_inp)
        self.assertTrue(ev_diff["ok"])
        self.assertFalse(ev_diff["all_train_passed"])
        self.assertAlmostEqual(ev_diff["mean_cell_acc"], 0.75, places=4)
        self.assertIn("(0,1): got 1, expected 3", ev_diff["feedback"])

        ev_shape = evaluate_arc_program("def transform(grid):\n    return [[0]]", pairs, test_inp)
        self.assertAlmostEqual(ev_shape["mean_cell_acc"], 0.0, places=4)
        self.assertIn("wrong shape: got 1x1, expected 2x2", ev_shape["feedback"])

        ev_to = evaluate_arc_program(
            "def transform(grid):\n    while True: pass",
            pairs,
            test_inp,
            timeout_s=0.4,
        )
        self.assertFalse(ev_to["ok"])
        self.assertEqual(ev_to["error"], "TimeoutExpired")

    def test_solve_arc_evolutionary_repair_and_majority_vote(self) -> None:
        # Custom puzzle not matched by simple priors: replace 1 with 9 ONLY on row 0
        prompt = """Example 1 Input:
010
100
Example 1 Output:
090
100

Example 2 Input:
110
011
Example 2 Output:
990
011

Test Input:
101
110
"""
        calls = {"n": 0}

        def mock_batch_gen(prompts: list[str], max_tok: int, temp: float, do_sample: bool) -> list[tuple[str, int]]:
            calls["n"] += 1
            if calls["n"] == 1:
                # Round 0: wrong candidates (replaces ALL 1s instead of only row 0)
                bad = (
                    "<think>try replacing 1</think>\n"
                    "```python\ndef transform(grid):\n"
                    "    return [[9 if v == 1 else v for v in r] for r in grid]\n```"
                )
                return [(bad, 20) for _ in prompts]
            # Round 1: repair prompt MUST include cell diff feedback
            self.assertIn("got 9, expected 1", prompts[0])
            # Two concise solutions predicting [[9,0,9],[1,1,0]] and one weird alt predicting [[0,0,0],[0,0,0]]
            good1 = (
                "<think>only row 0</think>\n"
                "```python\ndef transform(grid):\n"
                "    return [[9 if (r == 0 and v == 1) else v for v in row] for r, row in enumerate(grid)]\n```"
            )
            good2 = (
                "<think>only row 0 alt</think>\n"
                "```python\ndef transform(grid):\n"
                "    out = [list(row) for row in grid]\n"
                "    out[0] = [9 if v == 1 else v for v in out[0]]\n"
                "    return out\n```"
            )
            alt = (
                "<think>overfit</think>\n"
                "```python\ndef transform(grid):\n"
                "    if grid == [[0,1,0],[1,0,0]]: return [[0,9,0],[1,0,0]]\n"
                "    if grid == [[1,1,0],[0,1,1]]: return [[9,9,0],[0,1,1]]\n"
                "    return [[0,0,0],[0,0,0]]\n```"
            )
            return [(good1, 30), (good2, 30), (alt, 30), (bad := good1, 30)][: len(prompts)]

        res = solve_arc_evolutionary(
            prompt,
            batch_generate_fn=mock_batch_gen,
            max_rounds=3,
            pop_size=4,
            repair_pop=4,
        )
        self.assertTrue(res["all_train_passed"])
        self.assertEqual(res["solved_round"], 1)
        self.assertEqual(res["test_output"], [[9, 0, 9], [1, 1, 0]])
        self.assertEqual(score_arc_grid(res["test_output"], [[9, 0, 9], [1, 1, 0]]), (1, 1.0))

    def test_parse_raw_arc_grid(self) -> None:
        raw = "<think>99\n99</think>\nAnswer:\n01\n23\n"
        self.assertEqual(parse_raw_arc_grid(raw, out_shape=(2, 2)), [[0, 1], [2, 3]])
        self.assertEqual(parse_raw_arc_grid("<think>01\n23"), [])

    def test_budget_forced_closing_suffix_parses_cleanly(self) -> None:
        unclosed_think = "<think>\nAnalyzing grid objects and bounding boxes..."
        closing_suffix = "\n</think>\n```python\n"
        continuation = "def transform(grid):\n    return [[c for c in r] for r in grid]\n```"
        code = extract_post_think_python(unclosed_think + closing_suffix + continuation)
        self.assertIn("def transform(grid):", code)
        self.assertNotIn("Analyzing grid objects", code)


if __name__ == "__main__":
    unittest.main()
