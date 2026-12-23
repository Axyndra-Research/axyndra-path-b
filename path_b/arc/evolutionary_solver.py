"""Stage B4: Zero-leakage Evolutionary Thinking-ON ARC-AGI-1 Program-Synthesis Solver.

Key design guarantees:
  - Strict split hygiene: CLI loads ONLY `dev_items` with `benchmark == "arc_agi_1"`.
    Zero access to `confirmation_items`.
  - Zero test-time leakage: structural diagnostics, exact-prior probing, candidate
    verification, repair feedback, and majority-vote selection inspect ONLY public
    training `(input, output)` pairs (plus `test_input` grid dimensions/colors).
  - Isolated execution: every candidate `def transform(grid):` executes inside
    `python -I` with a strict wall-clock timeout.
  - Safe fallback: if no program passes all train pairs or achieves high verified
    fit, falls back cleanly to raw Thinking-OFF zero-shot grid prediction.
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable

import torch

from path_b.eval.frontier_eval import format_prompt
from path_b.models.guards import assert_gpu_name, reset_peak_vram, seed_everything, vram_snapshot
from path_b.verifiers.code_sandbox import check_python_syntax, extract_python_code

Grid = list[list[int]]
BatchGenerateFn = Callable[[list[str], int, float, bool], list[tuple[str, int]]]

DEFAULT_SPLIT_MANIFEST = Path(
    r"c:\Users\chris\Desktop\Archives\axyndra-qgenesis\configs\q14\eval\split_manifest.json"
)

_EX_PAIR_RE = re.compile(
    r"Example\s+\d+\s+Input:\s*\n([\d\s,|]+?)\n\s*Example\s+\d+\s+Output:\s*\n([\d\s,|]+?)(?=\n\s*(?:Example\s+\d+\s+Input:|Test\s+Input:))",
    flags=re.IGNORECASE,
)
_TEST_IN_RE = re.compile(
    r"Test\s+Input:\s*\n([\d\s,|]+?)(?=\n\s*Test\s+Output:|\Z)",
    flags=re.IGNORECASE,
)


def _parse_grid_block(block: str) -> Grid:
    rows: Grid = []
    for ln in block.strip().splitlines():
        s = re.sub(r"[\s,|]+", "", ln.strip())
        if s and s.isdigit():
            rows.append([int(ch) for ch in s])
    return rows


def format_grid(grid: Grid) -> str:
    return "\n".join("".join(str(int(c)) for c in row) for row in grid)


def parse_arc_prompt_examples(prompt: str) -> tuple[list[tuple[Grid, Grid]], Grid]:
    """Extract public train `(input_grid, output_grid)` pairs and `test_input` grid from prompt."""
    pairs: list[tuple[Grid, Grid]] = []
    for m in _EX_PAIR_RE.finditer(prompt):
        inp = _parse_grid_block(m.group(1))
        out = _parse_grid_block(m.group(2))
        if inp and out:
            pairs.append((inp, out))
    m_t = _TEST_IN_RE.search(prompt)
    test_inp = _parse_grid_block(m_t.group(1)) if m_t else []
    return pairs, test_inp


def parse_raw_arc_grid(text: str, out_shape: tuple[int, int] | None = None) -> Grid:
    """Parse the last valid digit grid block after stripping `<think>...</think>`."""
    if "</think>" in text:
        text = text.split("</think>")[-1]
    elif "<think>" in text:
        return []
    blocks: list[Grid] = []
    cur: Grid = []
    for ln in text.splitlines():
        s = re.sub(r"[\s,|]+", "", ln.strip())
        if s and s.isdigit() and len(s) <= 40:
            cur.append([int(ch) for ch in s])
        else:
            if cur:
                blocks.append(cur)
                cur = []
    if cur:
        blocks.append(cur)
    if not blocks:
        return []
    if out_shape is not None:
        gh, gw = out_shape
        for b in reversed(blocks):
            if len(b) == gh and all(len(r) == gw for r in b):
                return b
    return blocks[-1]


def score_arc_grid(pred: Grid, gold: Grid) -> tuple[int, float]:
    """Score `(exact_match_int, cell_accuracy_float)` compatible with Path A `PA-E006C`."""
    if not gold:
        return 0, 0.0
    if pred == gold:
        return 1, 1.0
    gh = len(gold)
    gw = len(gold[0]) if gold else 0
    if len(pred) != gh or any(len(r) != gw for r in pred):
        return 0, 0.0
    matches = sum(int(pred[r][c] == gold[r][c]) for r in range(gh) for c in range(gw))
    return 0, matches / max(1, gh * gw)


def _grid_shape(g: Grid) -> tuple[int, int]:
    return (len(g), len(g[0]) if g else 0)


def _dominant_color(g: Grid) -> int:
    cnt: collections.Counter[int] = collections.Counter()
    for r in g:
        cnt.update(r)
    return cnt.most_common(1)[0][0] if cnt else 0


def _grid_colors(g: Grid) -> list[int]:
    return sorted({c for r in g for c in r})


def _connected_components_4(g: Grid, bg: int, max_objs: int = 8) -> list[dict[str, Any]]:
    h, w = _grid_shape(g)
    seen = [[False] * w for _ in range(h)]
    objs: list[dict[str, Any]] = []
    for r in range(h):
        for c in range(w):
            if seen[r][c] or g[r][c] == bg:
                continue
            stack = [(r, c)]
            seen[r][c] = True
            r0 = r1 = r
            c0 = c1 = c
            size = 0
            colors: set[int] = set()
            while stack:
                cr, cc = stack.pop()
                size += 1
                colors.add(g[cr][cc])
                if cr < r0:
                    r0 = cr
                if cr > r1:
                    r1 = cr
                if cc < c0:
                    c0 = cc
                if cc > c1:
                    c1 = cc
                for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nr, nc = cr + dr, cc + dc
                    if 0 <= nr < h and 0 <= nc < w and not seen[nr][nc] and g[nr][nc] != bg:
                        seen[nr][nc] = True
                        stack.append((nr, nc))
            objs.append(
                {
                    "bbox": (r0, c0, r1, c1),
                    "shape": (r1 - r0 + 1, c1 - c0 + 1),
                    "size": size,
                    "colors": sorted(colors),
                }
            )
    objs.sort(key=lambda o: (-o["size"], o["bbox"]))
    return objs[:max_objs]


def analyze_arc_task(train_pairs: list[tuple[Grid, Grid]], test_input: Grid) -> str:
    """Compute concise symbolic diagnostics strictly from public train pairs and test input."""
    lines: list[str] = []
    shapes_in = [_grid_shape(inp) for inp, _ in train_pairs]
    shapes_out = [_grid_shape(out) for _, out in train_pairs]
    all_same_shape = all(si == so for si, so in zip(shapes_in, shapes_out))
    const_out_shape = len(set(shapes_out)) == 1

    if all_same_shape:
        lines.append("- Shape rule: output ALWAYS has same shape as input.")
    elif const_out_shape and shapes_out:
        lines.append(f"- Shape rule: output ALWAYS has fixed shape {shapes_out[0][0]}x{shapes_out[0][1]}.")
    else:
        ratios = set()
        valid_ratio = True
        for (ih, iw), (oh, ow) in zip(shapes_in, shapes_out):
            if ih > 0 and iw > 0 and oh % ih == 0 and ow % iw == 0:
                ratios.add((oh // ih, ow // iw))
            else:
                valid_ratio = False
                break
        if valid_ratio and len(ratios) == 1:
            rh, rw = next(iter(ratios))
            lines.append(f"- Shape rule: constant integer scale factor ({rh}x height, {rw}x width).")
        else:
            pairs_str = ", ".join(f"{ih}x{iw}->{oh}x{ow}" for (ih, iw), (oh, ow) in zip(shapes_in, shapes_out))
            lines.append(f"- Shape rule: varies ({pairs_str}).")

    th, tw = _grid_shape(test_input)
    lines.append(f"- Test input shape: {th}x{tw}, colors={_grid_colors(test_input)}, bg={_dominant_color(test_input)}")

    for i, (inp, out) in enumerate(train_pairs, 1):
        in_cols = set(_grid_colors(inp))
        out_cols = set(_grid_colors(out))
        added = sorted(out_cols - in_cols)
        removed = sorted(in_cols - out_cols)
        bg = _dominant_color(inp)
        ih, iw = _grid_shape(inp)
        oh, ow = _grid_shape(out)
        parts = [f"Ex{i}: {ih}x{iw}->{oh}x{ow}", f"bg={bg}", f"in_c={sorted(in_cols)}", f"out_c={sorted(out_cols)}"]
        if added:
            parts.append(f"added={added}")
        if removed:
            parts.append(f"removed={removed}")
        if (ih, iw) == (oh, ow):
            changed = [(r, c) for r in range(ih) for c in range(iw) if inp[r][c] != out[r][c]]
            if changed:
                r0 = min(r for r, _ in changed)
                r1 = max(r for r, _ in changed)
                c0 = min(c for _, c in changed)
                c1 = max(c for _, c in changed)
                parts.append(f"changed={len(changed)} cells in bbox=({r0}..{r1},{c0}..{c1})")
            else:
                parts.append("changed=0 cells")
        objs = _connected_components_4(inp, bg, max_objs=6)
        if objs:
            obj_desc = "; ".join(
                f"sz={o['size']}@{o['bbox'][0]}..{o['bbox'][2]},{o['bbox'][1]}..{o['bbox'][3]}c={o['colors']}"
                for o in objs
            )
            parts.append(f"non-bg objs({len(objs)}): {obj_desc}")
        lines.append("- " + " | ".join(parts))

    return "\n".join(lines)


def _rot90(g: Grid) -> Grid:
    h, w = _grid_shape(g)
    return [[g[h - 1 - r][c] for r in range(h)] for c in range(w)]


def _rot180(g: Grid) -> Grid:
    return [list(reversed(r)) for r in reversed(g)]


def _rot270(g: Grid) -> Grid:
    h, w = _grid_shape(g)
    return [[g[r][w - 1 - c] for r in range(h)] for c in range(w)]


def _flip_h(g: Grid) -> Grid:
    return [list(reversed(r)) for r in g]


def _flip_v(g: Grid) -> Grid:
    return [list(r) for r in reversed(g)]


def _transpose(g: Grid) -> Grid:
    h, w = _grid_shape(g)
    return [[g[r][c] for r in range(h)] for c in range(w)]


def _anti_transpose(g: Grid) -> Grid:
    h, w = _grid_shape(g)
    return [[g[h - 1 - r][w - 1 - c] for r in range(h)] for c in range(w)]


def _crop_non_bg(g: Grid) -> Grid:
    bg = _dominant_color(g)
    h, w = _grid_shape(g)
    pts = [(r, c) for r in range(h) for c in range(w) if g[r][c] != bg]
    if not pts:
        return [list(r) for r in g]
    r0 = min(r for r, _ in pts)
    r1 = max(r for r, _ in pts)
    c0 = min(c for _, c in pts)
    c1 = max(c for _, c in pts)
    return [g[r][c0 : c1 + 1] for r in range(r0, r1 + 1)]


def probe_exact_priors(train_pairs: list[tuple[Grid, Grid]], test_input: Grid) -> dict[str, Any] | None:
    """Pure-Python check of universal geometric, crop, and bijective color-map priors."""
    if not train_pairs or not test_input:
        return None
    priors: list[tuple[str, Callable[[Grid], Grid]]] = [
        ("identity", lambda g: [list(r) for r in g]),
        ("rot90", _rot90),
        ("rot180", _rot180),
        ("rot270", _rot270),
        ("flip_h", _flip_h),
        ("flip_v", _flip_v),
        ("transpose", _transpose),
        ("anti_transpose", _anti_transpose),
        ("crop_non_bg", _crop_non_bg),
    ]
    for name, fn in priors:
        try:
            if all(fn(inp) == out for inp, out in train_pairs):
                t_out = fn(test_input)
                if t_out:
                    return {
                        "prior_name": name,
                        "test_output": t_out,
                        "code": f"# exact_prior: {name}",
                    }
        except Exception:
            continue

    # Bijective pixel color map (same-shape pairs only, must cover all test colors)
    if all(_grid_shape(inp) == _grid_shape(out) for inp, out in train_pairs):
        cmap: dict[int, int] = {}
        ok = True
        for inp, out in train_pairs:
            for r in range(len(inp)):
                for c in range(len(inp[0])):
                    src, dst = inp[r][c], out[r][c]
                    if src in cmap and cmap[src] != dst:
                        ok = False
                        break
                    cmap[src] = dst
                if not ok:
                    break
            if not ok:
                break
        if ok and len(set(cmap.values())) == len(cmap):
            test_cols = set(_grid_colors(test_input))
            if test_cols.issubset(cmap.keys()):
                t_out = [[cmap[v] for v in r] for r in test_input]
                return {
                    "prior_name": "bijective_color_map",
                    "test_output": t_out,
                    "code": f"# exact_prior: color_map {cmap}",
                }
    return None


def extract_post_think_python(raw_text: str) -> str:
    """Strictly extract Python code AFTER `</think>`. Unclosed `<think>` returns `""`."""
    if "</think>" in raw_text:
        tail = raw_text.split("</think>")[-1]
        return extract_python_code(tail)
    if "<think>" in raw_text:
        return ""
    return extract_python_code(raw_text)


def evaluate_arc_program(
    code: str,
    train_pairs: list[tuple[Grid, Grid]],
    test_input: Grid,
    *,
    timeout_s: float = 2.5,
) -> dict[str, Any]:
    """Execute `def transform(grid):` inside isolated `python -I` subprocess."""
    if not code.strip() or not check_python_syntax(code):
        return {
            "ok": False,
            "n_passed": 0,
            "n_total": len(train_pairs),
            "all_train_passed": False,
            "mean_cell_acc": 0.0,
            "valid_shape_frac": 0.0,
            "test_output": [],
            "error": "SyntaxError" if code.strip() else "EmptyCode",
            "feedback": "Code failed Python syntax parsing (SyntaxError or missing code after </think>).",
        }

    runner = (
        "import json, copy, sys\n"
        f"code = {code!r}\n"
        f"pairs = {json.dumps(train_pairs)!r}\n"
        f"test_inp = {json.dumps(test_input)!r}\n"
        "pairs = json.loads(pairs)\n"
        "test_inp = json.loads(test_inp)\n"
        "ns = {}\n"
        "try:\n"
        "    exec(code, ns)\n"
        "except Exception as e:\n"
        "    print('__ARC__' + json.dumps({'ok': False, 'error': f'{type(e).__name__}: {e}'}))\n"
        "    sys.exit(0)\n"
        "fn = ns.get('transform')\n"
        "if not callable(fn):\n"
        "    print('__ARC__' + json.dumps({'ok': False, 'error': 'Missing callable transform(grid)'}))\n"
        "    sys.exit(0)\n"
        "n_pass = 0\n"
        "n_shape_ok = 0\n"
        "cell_accs = []\n"
        "fbs = []\n"
        "for i, (inp, gold) in enumerate(pairs):\n"
        "    try:\n"
        "        pred = fn(copy.deepcopy(inp))\n"
        "        if not isinstance(pred, list) or not all(isinstance(r, list) for r in pred):\n"
        "            raise TypeError('transform must return list[list[int]]')\n"
        "        pred = [[int(v) for v in r] for r in pred]\n"
        "    except Exception as e:\n"
        "        cell_accs.append(0.0)\n"
        "        if len(fbs) < 2:\n"
        "            fbs.append(f'Example {i+1} raised {type(e).__name__}: {e}')\n"
        "        continue\n"
        "    if pred == gold:\n"
        "        n_pass += 1\n"
        "        n_shape_ok += 1\n"
        "        cell_accs.append(1.0)\n"
        "    else:\n"
        "        gh, gw = len(gold), len(gold[0]) if gold else 0\n"
        "        ph, pw = len(pred), len(pred[0]) if pred else 0\n"
        "        if ph == gh and all(len(r) == gw for r in pred):\n"
        "            n_shape_ok += 1\n"
        "            diffs = []\n"
        "            m = 0\n"
        "            for r in range(gh):\n"
        "                for c in range(gw):\n"
        "                    if pred[r][c] == gold[r][c]:\n"
        "                        m += 1\n"
        "                    elif len(diffs) < 15:\n"
        "                        diffs.append(f'({r},{c}): got {pred[r][c]}, expected {gold[r][c]}')\n"
        "            cell_accs.append(m / max(1, gh * gw))\n"
        "            if len(fbs) < 2:\n"
        "                ps = '\\n'.join(''.join(str(x) for x in r) for r in pred[:12])\n"
        "                fbs.append(\n"
        "                    f'Example {i+1} shape matched ({gh}x{gw}), {m}/{gh*gw} cells right. '\n"
        "                    f'Diffs: ' + '; '.join(diffs) + f'\\nPredicted (up to 12 rows):\\n{ps}'\n"
        "                )\n"
        "        else:\n"
        "            cell_accs.append(0.0)\n"
        "            if len(fbs) < 2:\n"
        "                fbs.append(f'Example {i+1} wrong shape: got {ph}x{pw}, expected {gh}x{gw}.')\n"
        "test_out = []\n"
        "test_err = ''\n"
        "if test_inp:\n"
        "    try:\n"
        "        raw_t = fn(copy.deepcopy(test_inp))\n"
        "        if isinstance(raw_t, list) and raw_t and all(isinstance(r, list) and r for r in raw_t):\n"
        "            cand_t = [[int(v) for v in r] for r in raw_t]\n"
        "            w0 = len(cand_t[0])\n"
        "            if all(len(r) == w0 for r in cand_t):\n"
        "                test_out = cand_t\n"
        "    except Exception as e:\n"
        "        test_err = f'{type(e).__name__}: {e}'\n"
        "n_tot = len(pairs)\n"
        "print('__ARC__' + json.dumps({\n"
        "    'ok': True, 'n_passed': n_pass, 'n_total': n_tot,\n"
        "    'valid_shape_frac': n_shape_ok / max(1, n_tot),\n"
        "    'mean_cell_acc': sum(cell_accs) / max(1, n_tot),\n"
        "    'test_output': test_out, 'error': test_err,\n"
        "    'feedback': '\\n\\n'.join(fbs),\n"
        "}))\n"
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", runner],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        out = proc.stdout or ""
        idx = out.rfind("__ARC__")
        if idx == -1:
            return {
                "ok": False,
                "n_passed": 0,
                "n_total": len(train_pairs),
                "all_train_passed": False,
                "mean_cell_acc": 0.0,
                "valid_shape_frac": 0.0,
                "test_output": [],
                "error": (proc.stderr or "NoResult")[:180],
                "feedback": "Execution produced no result.",
            }
        rec = json.loads(out[idx + 7 :].splitlines()[0])
        if not rec.get("ok"):
            err = str(rec.get("error", "ExecError"))[:180]
            return {
                "ok": False,
                "n_passed": 0,
                "n_total": len(train_pairs),
                "all_train_passed": False,
                "mean_cell_acc": 0.0,
                "valid_shape_frac": 0.0,
                "test_output": [],
                "error": err,
                "feedback": err,
            }
        n_pass = int(rec["n_passed"])
        n_tot = int(rec["n_total"])
        return {
            "ok": True,
            "n_passed": n_pass,
            "n_total": n_tot,
            "all_train_passed": (n_tot > 0 and n_pass == n_tot),
            "mean_cell_acc": round(float(rec["mean_cell_acc"]), 5),
            "valid_shape_frac": round(float(rec["valid_shape_frac"]), 5),
            "test_output": list(rec.get("test_output", [])),
            "error": str(rec.get("error", ""))[:180],
            "feedback": str(rec.get("feedback", ""))[:1200],
        }
    except subprocess.TimeoutExpired:
        return {
            "ok": False,
            "n_passed": 0,
            "n_total": len(train_pairs),
            "all_train_passed": False,
            "mean_cell_acc": 0.0,
            "valid_shape_frac": 0.0,
            "test_output": [],
            "error": "TimeoutExpired",
            "feedback": f"Program timed out (>{timeout_s}s).",
        }


def _candidate_rank_key(ev: dict[str, Any]) -> tuple[int, int, float, float, int]:
    return (
        int(bool(ev.get("all_train_passed"))),
        int(ev.get("n_passed", 0)),
        float(ev.get("mean_cell_acc", 0.0)),
        float(ev.get("valid_shape_frac", 0.0)),
        1 if ev.get("test_output") else 0,
    )


def _format_examples_block(train_pairs: list[tuple[Grid, Grid]]) -> str:
    blocks = []
    for i, (inp, out) in enumerate(train_pairs, 1):
        ih, iw = _grid_shape(inp)
        oh, ow = _grid_shape(out)
        blocks.append(
            f"Example {i} ({ih}x{iw} -> {oh}x{ow}):\nInput:\n{format_grid(inp)}\nOutput:\n{format_grid(out)}"
        )
    return "\n\n".join(blocks)


def _build_initial_prompt(exs_str: str, diagnostics: str, test_inp: Grid, *, concise_direct: bool = False) -> str:
    th, tw = _grid_shape(test_inp)
    if concise_direct:
        lead = (
            "You are solving an ARC-AGI grid transformation puzzle.\n"
            "Write a brief 2-3 sentence rule hypothesis, then immediately output a self-contained pure-Python function "
            "`def transform(grid: list[list[int]]) -> list[list[int]]:` (Python standard library only, no numpy/external libs) "
            "inside a single ```python``` block.\n\n"
        )
    else:
        lead = (
            "You are solving an ARC-AGI grid transformation puzzle.\n"
            "First analyze the exact general rule in detail (objects, shapes, colors, symmetry, alignment, copying, or arithmetic). "
            "Then write a clean, self-contained pure-Python function "
            "`def transform(grid: list[list[int]]) -> list[list[int]]:` (Python standard library only, no numpy/external libs) "
            "that implements the exact rule for ALL examples and generalizes to the test input.\n"
            "Put your final code inside a single ```python``` block.\n\n"
        )
    return (
        f"{lead}"
        f"Structural Diagnostics (public train pairs + test input {th}x{tw}):\n{diagnostics}\n\n"
        f"{exs_str}"
    )


def _build_repair_prompt(exs_str: str, diagnostics: str, parent_code: str, parent_ev: dict[str, Any]) -> str:
    return (
        "Your previous `def transform(grid):` function did NOT pass all training examples. "
        "Inspect the exact diffs/error below, diagnose why the rule failed, and write a corrected general pure-Python "
        "`def transform(grid: list[list[int]]) -> list[list[int]]:` (standard library only) inside a single ```python``` block.\n\n"
        f"Structural Diagnostics:\n{diagnostics}\n\n"
        f"{exs_str}\n\n"
        f"Previous code:\n```python\n{parent_code}\n```\n\n"
        f"Verification feedback ({parent_ev.get('n_passed', 0)}/{parent_ev.get('n_total', 0)} exact passed, "
        f"mean_cell_acc={parent_ev.get('mean_cell_acc', 0.0):.3f}):\n{parent_ev.get('feedback', '')}"
    )


def solve_arc_evolutionary(
    arc_prompt: str,
    *,
    batch_generate_fn: BatchGenerateFn,
    rescue_generate_fn: Callable[[list[str]], list[tuple[str, int]]] | None = None,
    concise_direct: bool = False,
    max_rounds: int = 3,
    pop_size: int = 6,
    repair_pop: int = 4,
    max_new_tokens: int = 768,
    timeout_s: float = 2.5,
) -> dict[str, Any]:
    """Solve one ARC puzzle using exact priors + batched Thinking-ON evolutionary synthesis."""
    t0 = time.perf_counter()
    train_pairs, test_inp = parse_arc_prompt_examples(arc_prompt)
    if not train_pairs or not test_inp:
        return {
            "used_synthesis": False,
            "source": "parse_failed",
            "all_train_passed": False,
            "best_n_passed": 0,
            "n_train": len(train_pairs),
            "best_cell_acc": 0.0,
            "valid_shape_frac": 0.0,
            "test_output": [],
            "winning_code": "",
            "solved_round": -1,
            "rounds_run": 0,
            "n_programs_evaluated": 0,
            "extra_tokens": 0,
            "wall_s": round(time.perf_counter() - t0, 4),
        }

    # Fast exact universal prior check (strictly verified on all public train pairs)
    prior_hit = probe_exact_priors(train_pairs, test_inp)
    if prior_hit is not None:
        return {
            "used_synthesis": True,
            "source": f"exact_prior:{prior_hit['prior_name']}",
            "all_train_passed": True,
            "best_n_passed": len(train_pairs),
            "n_train": len(train_pairs),
            "best_cell_acc": 1.0,
            "valid_shape_frac": 1.0,
            "test_output": prior_hit["test_output"],
            "winning_code": prior_hit["code"],
            "solved_round": -1,
            "rounds_run": 0,
            "n_programs_evaluated": 0,
            "extra_tokens": 0,
            "wall_s": round(time.perf_counter() - t0, 4),
        }

    exs_str = _format_examples_block(train_pairs)
    diagnostics = analyze_arc_task(train_pairs, test_inp)
    archive: list[tuple[tuple[int, int, float, float, int], str, dict[str, Any], int]] = []
    seen_codes: set[str] = set()
    passing_candidates: list[tuple[str, dict[str, Any], int]] = []
    extra_tokens = 0
    n_evaluated = 0
    rounds_run = 0

    for rnd in range(max_rounds):
        rounds_run = rnd + 1
        if rnd == 0:
            init_user = _build_initial_prompt(exs_str, diagnostics, test_inp, concise_direct=concise_direct)
            prompts = [init_user] * pop_size
            temp = 0.7
            do_sample = True
        else:
            # Take top-2 distinct parents (prefer valid Python code with highest score)
            valid_archive = [a for a in archive if a[1].strip() and a[2].get("error") != "SyntaxError"]
            if valid_archive:
                valid_archive.sort(key=lambda x: x[0], reverse=True)
                parents = valid_archive[:2]
            else:
                # No syntactically valid programs yet — resample fresh Round-0 prompt
                init_user = _build_initial_prompt(exs_str, diagnostics, test_inp, concise_direct=concise_direct)
                prompts = [init_user] * repair_pop
                parents = []
            if parents:
                if len(parents) == 1:
                    p_list = [parents[0]] * repair_pop
                else:
                    half = repair_pop // 2
                    p_list = [parents[0]] * (repair_pop - half) + [parents[1]] * half
                prompts = [_build_repair_prompt(exs_str, diagnostics, p[1], p[2]) for p in p_list]
            temp = 0.6
            do_sample = True

        outputs = batch_generate_fn(prompts, max_new_tokens, temp, do_sample)
        for raw_txt, n_tok in outputs:
            extra_tokens += int(n_tok)
            code = extract_post_think_python(raw_txt)
            code_key = code.strip()
            if not code_key or code_key in seen_codes:
                continue
            seen_codes.add(code_key)
            ev = evaluate_arc_program(code_key, train_pairs, test_inp, timeout_s=timeout_s)
            n_evaluated += 1
            rank = _candidate_rank_key(ev)
            archive.append((rank, code_key, ev, rnd))
            if ev["all_train_passed"] and ev["test_output"]:
                passing_candidates.append((code_key, ev, rnd))

        if passing_candidates:
            break

    # Optional budget-forced Thinking-ON rescue round (only if still unsolved!)
    if not passing_candidates and rescue_generate_fn is not None:
        rnd = max_rounds
        rounds_run = rnd + 1
        valid_archive = [a for a in archive if a[1].strip() and a[2].get("error") != "SyntaxError"]
        if valid_archive:
            valid_archive.sort(key=lambda x: x[0], reverse=True)
            p0 = valid_archive[0]
            rescue_prompts = [
                _build_repair_prompt(exs_str, diagnostics, p0[1], p0[2]),
                _build_initial_prompt(exs_str, diagnostics, test_inp, concise_direct=False),
            ]
        else:
            init_t = _build_initial_prompt(exs_str, diagnostics, test_inp, concise_direct=False)
            rescue_prompts = [init_t, init_t]
        for raw_txt, n_tok in rescue_generate_fn(rescue_prompts):
            extra_tokens += int(n_tok)
            code = extract_post_think_python(raw_txt)
            code_key = code.strip()
            if not code_key or code_key in seen_codes:
                continue
            seen_codes.add(code_key)
            ev = evaluate_arc_program(code_key, train_pairs, test_inp, timeout_s=timeout_s)
            n_evaluated += 1
            rank = _candidate_rank_key(ev)
            archive.append((rank, code_key, ev, rnd))
            if ev["all_train_passed"] and ev["test_output"]:
                passing_candidates.append((code_key, ev, rnd))

    # Zero-leakage candidate selection
    if passing_candidates:
        vote_counter: collections.Counter[str] = collections.Counter()
        grid_by_key: dict[str, Grid] = {}
        best_code_by_key: dict[str, tuple[int, int, str, dict[str, Any]]] = {}
        for code_s, ev, rnd in passing_candidates:
            g_key = json.dumps(ev["test_output"])
            vote_counter[g_key] += 1
            grid_by_key[g_key] = ev["test_output"]
            prev = best_code_by_key.get(g_key)
            cand_meta = (rnd, len(code_s), code_s, ev)
            if prev is None or (len(code_s) < prev[1]):
                best_code_by_key[g_key] = cand_meta
        # Highest majority vote; tie-break by shortest code length
        chosen_key = max(
            vote_counter.keys(),
            key=lambda gk: (vote_counter[gk], -best_code_by_key[gk][1]),
        )
        win_rnd, _, win_code, win_ev = best_code_by_key[chosen_key]
        return {
            "used_synthesis": True,
            "source": "evo_all_train_passed",
            "all_train_passed": True,
            "best_n_passed": int(win_ev["n_passed"]),
            "n_train": len(train_pairs),
            "best_cell_acc": 1.0,
            "valid_shape_frac": 1.0,
            "test_output": grid_by_key[chosen_key],
            "winning_code": win_code,
            "solved_round": win_rnd,
            "rounds_run": rounds_run,
            "n_programs_evaluated": n_evaluated,
            "extra_tokens": extra_tokens,
            "wall_s": round(time.perf_counter() - t0, 4),
        }

    if archive:
        archive.sort(key=lambda x: x[0], reverse=True)
        _, b_code, b_ev, b_rnd = archive[0]
        use_partial = bool(
            b_ev.get("test_output")
            and (
                int(b_ev.get("n_passed", 0)) >= 1
                or (float(b_ev.get("mean_cell_acc", 0.0)) >= 0.85 and float(b_ev.get("valid_shape_frac", 0.0)) >= 1.0)
            )
        )
        return {
            "used_synthesis": use_partial,
            "source": "evo_partial_verified" if use_partial else "fallback_raw",
            "all_train_passed": False,
            "best_n_passed": int(b_ev.get("n_passed", 0)),
            "n_train": len(train_pairs),
            "best_cell_acc": float(b_ev.get("mean_cell_acc", 0.0)),
            "valid_shape_frac": float(b_ev.get("valid_shape_frac", 0.0)),
            "test_output": b_ev.get("test_output", []) if use_partial else [],
            "winning_code": b_code if use_partial else "",
            "solved_round": b_rnd if use_partial else -1,
            "rounds_run": rounds_run,
            "n_programs_evaluated": n_evaluated,
            "extra_tokens": extra_tokens,
            "wall_s": round(time.perf_counter() - t0, 4),
        }

    return {
        "used_synthesis": False,
        "source": "fallback_raw",
        "all_train_passed": False,
        "best_n_passed": 0,
        "n_train": len(train_pairs),
        "best_cell_acc": 0.0,
        "valid_shape_frac": 0.0,
        "test_output": [],
        "winning_code": "",
        "solved_round": -1,
        "rounds_run": rounds_run,
        "n_programs_evaluated": n_evaluated,
        "extra_tokens": extra_tokens,
        "wall_s": round(time.perf_counter() - t0, 4),
    }


@torch.no_grad()
def _hf_batch_generate(
    model: Any,
    tokenizer: Any,
    user_prompts: list[str],
    *,
    enable_thinking: bool,
    max_new_tokens: int,
    temperature: float,
    do_sample: bool,
    micro_batch_size: int = 6,
) -> list[tuple[str, int]]:
    """Left-padded batched HF generation with micro-batching fallback to stay under 24 GiB."""
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    device = next(model.parameters()).device
    formatted = [format_prompt(tokenizer, p, enable_thinking) for p in user_prompts]
    # Auto-clamp micro-batch size to 1 for huge multi-example ARC prompts to prevent 24 GiB OOM / WDDM swap
    eff_mbs = micro_batch_size
    if eff_mbs > 1:
        max_prompt_toks = max(len(tokenizer(fp, add_special_tokens=False)["input_ids"]) for fp in formatted)
        if max_prompt_toks > 1600:
            eff_mbs = 1
    results: list[tuple[str, int]] = []
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id
    try:
        for s in range(0, len(formatted), eff_mbs):
            chunk = formatted[s : s + eff_mbs]
            enc = tokenizer(chunk, return_tensors="pt", padding=True, truncation=False).to(device)
            in_len = int(enc["input_ids"].shape[1])
            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": max_new_tokens,
                "do_sample": do_sample,
                "pad_token_id": pad_id,
                "eos_token_id": eos_id,
                "use_cache": True,
            }
            if do_sample:
                gen_kwargs["temperature"] = temperature
                gen_kwargs["top_p"] = 0.95
            gen = model.generate(**enc, **gen_kwargs)
            for i in range(len(chunk)):
                g_list = gen[i, in_len:].tolist()
                cut = len(g_list)
                for k, tid in enumerate(g_list):
                    if tid == eos_id or tid == pad_id:
                        cut = k
                        break
                kept = g_list[:cut]
                results.append((tokenizer.decode(kept, skip_special_tokens=True), len(kept)))
            del enc, gen
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    finally:
        tokenizer.padding_side = orig_side
    return results


@torch.no_grad()
def _hf_batch_generate_budget_forced(
    model: Any,
    tokenizer: Any,
    user_prompts: list[str],
    *,
    think_budget: int = 1200,
    code_budget: int = 512,
    temperature: float = 0.6,
    micro_batch_size: int = 2,
) -> list[tuple[str, int]]:
    """Two-stage Thinking-ON generator that forces `</think>\\n```python\\n` if unclosed."""
    stage1 = _hf_batch_generate(
        model,
        tokenizer,
        user_prompts,
        enable_thinking=True,
        max_new_tokens=think_budget,
        temperature=temperature,
        do_sample=True,
        micro_batch_size=micro_batch_size,
    )
    closing_suffix = "\n</think>\n```python\n"
    device = next(model.parameters()).device
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id
    out_results: list[tuple[str, int]] = []
    for user_p, (txt1, n_tok1) in zip(user_prompts, stage1):
        if "</think>" in txt1:
            out_results.append((txt1, n_tok1))
            continue
        # Force close thinking and emit deterministic executable Python continuation
        forced_prefix = format_prompt(tokenizer, user_p, True) + txt1 + closing_suffix
        enc = tokenizer([forced_prefix], return_tensors="pt", add_special_tokens=False).to(device)
        in_len = int(enc["input_ids"].shape[1])
        gen = model.generate(
            **enc,
            max_new_tokens=code_budget,
            do_sample=False,
            pad_token_id=pad_id,
            eos_token_id=eos_id,
            use_cache=True,
        )
        g_list = gen[0, in_len:].tolist()
        cut = len(g_list)
        for k, tid in enumerate(g_list):
            if tid == eos_id or tid == pad_id:
                cut = k
                break
        tail_txt = tokenizer.decode(g_list[:cut], skip_special_tokens=True)
        del enc, gen
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        combined = txt1 + closing_suffix + tail_txt
        out_results.append((combined, n_tok1 + cut))
    return out_results


def main() -> int:
    ap = argparse.ArgumentParser(description="Path B Stage B4 ARC-AGI-1 Evolutionary Solver (DEV ONLY)")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--expected-gpu", default="4090")
    ap.add_argument("--manifest", default=str(DEFAULT_SPLIT_MANIFEST))
    ap.add_argument("--thinking-mode", choices=["off", "hybrid", "on"], default="hybrid")
    ap.add_argument("--max-rounds", type=int, default=3)
    ap.add_argument("--pop-size", type=int, default=6)
    ap.add_argument("--repair-pop", type=int, default=4)
    ap.add_argument("--micro-batch-size", type=int, default=3)
    ap.add_argument("--start-idx", type=int, default=0)
    ap.add_argument("--end-idx", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=768)
    ap.add_argument("--think-budget", type=int, default=1200)
    ap.add_argument("--code-budget", type=int, default=512)
    ap.add_argument("--timeout-s", type=float, default=2.5)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=20261222)
    args = ap.parse_args()

    t_all = time.perf_counter()
    seed_everything(args.seed)
    gpu_info = assert_gpu_name(args.expected_gpu, 0)

    man = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    # STRICTLY dev_items ONLY (never touch confirmation_items!)
    arc_dev = [x for x in man["dev_items"] if x["benchmark"] == "arc_agi_1"]
    assert len(arc_dev) == 16, f"Expected 16 arc_agi_1 dev_items, got {len(arc_dev)}"
    print(f"[{args.run_id}] Loaded {len(arc_dev)} arc_agi_1 DEV items (0 confirmation access)", flush=True)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"

    load_kw: dict[str, Any] = {
        "dtype": torch.bfloat16,
        "device_map": {"": "cuda:0"},
        "trust_remote_code": False,
        "attn_implementation": "sdpa",
    }
    try:
        import triton  # noqa: F401
    except ImportError:
        load_kw["use_kernels"] = False
    model = AutoModelForCausalLM.from_pretrained(args.model, **load_kw)
    model.eval()
    reset_peak_vram(0)

    round_enable_thinking = args.thinking_mode == "on"

    def _is_oom(exc: BaseException) -> bool:
        return isinstance(exc, torch.cuda.OutOfMemoryError) or ("out of memory" in str(exc).lower())

    def _batch_gen_main(prompts: list[str], max_tok: int, temp: float, do_sample: bool) -> list[tuple[str, int]]:
        try:
            return _hf_batch_generate(
                model,
                tokenizer,
                prompts,
                enable_thinking=round_enable_thinking,
                max_new_tokens=max_tok,
                temperature=temp,
                do_sample=do_sample,
                micro_batch_size=args.micro_batch_size,
            )
        except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
            if not _is_oom(exc):
                raise
            torch.cuda.empty_cache()
            print(f"  [WARN] OOM at micro_batch_size={args.micro_batch_size}; retrying with 1", flush=True)
            return _hf_batch_generate(
                model,
                tokenizer,
                prompts,
                enable_thinking=round_enable_thinking,
                max_new_tokens=max_tok,
                temperature=temp,
                do_sample=do_sample,
                micro_batch_size=1,
            )

    rescue_fn: Callable[[list[str]], list[tuple[str, int]]] | None = None
    if args.thinking_mode == "hybrid":
        def _rescue_gen(prompts: list[str]) -> list[tuple[str, int]]:
            try:
                return _hf_batch_generate_budget_forced(
                    model,
                    tokenizer,
                    prompts,
                    think_budget=args.think_budget,
                    code_budget=args.code_budget,
                    temperature=0.6,
                    micro_batch_size=min(2, args.micro_batch_size),
                )
            except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
                if not _is_oom(exc):
                    raise
                torch.cuda.empty_cache()
                print("  [WARN] Rescue OOM; retrying with micro_batch_size=1", flush=True)
                return _hf_batch_generate_budget_forced(
                    model,
                    tokenizer,
                    prompts,
                    think_budget=args.think_budget,
                    code_budget=args.code_budget,
                    temperature=0.6,
                    micro_batch_size=1,
                )
        rescue_fn = _rescue_gen

    raw_exact = 0
    raw_cells: list[float] = []
    raw_toks = 0
    evo_exact = 0
    evo_cells: list[float] = []
    evo_toks = 0
    used_synth = 0
    all_train_ok = 0
    rescued_by_round: dict[str, int] = {}
    per_item: list[dict[str, Any]] = []

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    end_idx = min(len(arc_dev), args.end_idx)
    start_idx = max(0, args.start_idx)

    def _build_output_obj(done_count: int) -> dict[str, Any]:
        denom = max(1, done_count)
        snap_cur = vram_snapshot(0)
        return {
            "run_id": args.run_id,
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "model": args.model,
            "gpu": gpu_info,
            "config": {
                "thinking_mode": args.thinking_mode,
                "max_rounds": args.max_rounds,
                "pop_size": args.pop_size,
                "repair_pop": args.repair_pop,
                "micro_batch_size": args.micro_batch_size,
                "start_idx": start_idx,
                "end_idx": end_idx,
                "max_new_tokens": args.max_new_tokens,
                "think_budget": args.think_budget,
                "code_budget": args.code_budget,
                "timeout_s": args.timeout_s,
                "seed": args.seed,
            },
            "elapsed_sec": round(time.perf_counter() - t_all, 2),
            "peak_vram_gib": snap_cur["peak_alloc_gib"],
            "split_hygiene": "dev_items_only_zero_confirmation_access",
            "n_dev_items": done_count,
            "raw_zeroshot": {
                "exact": raw_exact,
                "exact_rate": round(raw_exact / denom, 4),
                "mean_cell_acc": round(sum(raw_cells) / denom, 4),
                "total_tokens": raw_toks,
            },
            "evo_thinking": {
                "exact": evo_exact,
                "exact_rate": round(evo_exact / denom, 4),
                "mean_cell_acc": round(sum(evo_cells) / denom, 4),
                "total_tokens": evo_toks,
                "used_synthesis_count": used_synth,
                "all_train_passed_count": all_train_ok,
                "rescued_by_round": rescued_by_round,
            },
            "path_a_reference": {
                "run_id": "PA-E006C-ARC-14B-DEV-4090",
                "exact": 0,
                "mean_cell_acc": 0.5586,
            },
            "items": per_item,
        }

    for idx in range(start_idx, end_idx):
        it = arc_dev[idx]
        gold = it["reference"]["gold_grid"]
        osh = tuple(it.get("metadata", {}).get("out_shape", ()))
        shape_arg = (int(osh[0]), int(osh[1])) if len(osh) == 2 else None

        # Raw Thinking-OFF zero-shot baseline (same budget as Path A PA-E006C)
        raw_out = _hf_batch_generate(
            model,
            tokenizer,
            [it["prompt"]],
            enable_thinking=False,
            max_new_tokens=512,
            temperature=0.0,
            do_sample=False,
            micro_batch_size=1,
        )
        raw_txt, r_nt = raw_out[0]
        raw_toks += r_nt
        raw_grid = parse_raw_arc_grid(raw_txt, out_shape=shape_arg)
        r_ex, r_cell = score_arc_grid(raw_grid, gold)
        raw_exact += r_ex
        raw_cells.append(r_cell)

        # Evolutionary synthesis verified strictly on public train pairs
        e_res = solve_arc_evolutionary(
            it["prompt"],
            batch_generate_fn=_batch_gen_main,
            rescue_generate_fn=rescue_fn,
            concise_direct=(args.thinking_mode != "on"),
            max_rounds=args.max_rounds,
            pop_size=args.pop_size,
            repair_pop=args.repair_pop,
            max_new_tokens=args.max_new_tokens,
            timeout_s=args.timeout_s,
        )
        evo_toks += int(e_res["extra_tokens"])
        if e_res["used_synthesis"] and e_res["test_output"]:
            cand_grid = e_res["test_output"]
            used_synth += 1
            if e_res["all_train_passed"]:
                all_train_ok += 1
        else:
            cand_grid = raw_grid

        e_ex, e_cell = score_arc_grid(cand_grid, gold)
        evo_exact += e_ex
        evo_cells.append(e_cell)
        if e_ex == 1:
            rk = str(e_res["solved_round"])
            rescued_by_round[rk] = rescued_by_round.get(rk, 0) + 1

        rec: dict[str, Any] = {
            "item_id": it.get("item_id", f"arc_dev_{idx}"),
            "n_train_pairs": int(e_res["n_train"]),
            "raw_exact": r_ex,
            "raw_cell": round(r_cell, 4),
            "evo_exact": e_ex,
            "evo_cell": round(e_cell, 4),
            "source": e_res["source"],
            "used_synthesis": bool(e_res["used_synthesis"]),
            "all_train_passed": bool(e_res["all_train_passed"]),
            "train_passed": int(e_res["best_n_passed"]),
            "train_total": int(e_res["n_train"]),
            "best_train_cell_acc": round(float(e_res["best_cell_acc"]), 4),
            "solved_round": int(e_res["solved_round"]),
            "rounds_run": int(e_res["rounds_run"]),
            "n_programs_evaluated": int(e_res["n_programs_evaluated"]),
            "extra_tokens": int(e_res["extra_tokens"]),
            "wall_s": float(e_res["wall_s"]),
        }
        if e_ex == 1 or e_res["all_train_passed"]:
            rec["winning_code"] = e_res["winning_code"]
        per_item.append(rec)
        print(
            f"  [{idx+1:2d}/{len(arc_dev)}] {rec['item_id']} | raw={r_ex} ({r_cell:.3f}) | "
            f"evo={e_ex} ({e_cell:.3f}) | src={e_res['source']} | "
            f"train={e_res['best_n_passed']}/{e_res['n_train']} | ev={e_res['n_programs_evaluated']} | "
            f"rnd={e_res['rounds_run']} | tok={e_res['extra_tokens']} | {e_res['wall_s']:.1f}s",
            flush=True,
        )
        out_p.write_text(json.dumps(_build_output_obj(len(per_item)), indent=2), encoding="utf-8")

    n = len(per_item)
    snap = vram_snapshot(0)
    out_obj = _build_output_obj(n)
    out_p.write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
    print(
        f"[{args.run_id} DONE] raw={raw_exact}/{n} ({out_obj['raw_zeroshot']['mean_cell_acc']:.4f}) | "
        f"evo={evo_exact}/{n} ({out_obj['evo_thinking']['mean_cell_acc']:.4f}) | "
        f"all_train_ok={all_train_ok}/{n} | peak={snap['peak_alloc_gib']:.2f}G | "
        f"elapsed={out_obj['elapsed_sec']}s -> {out_p}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
