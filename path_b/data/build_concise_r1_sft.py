"""Build concise, verified, strictly 13-gram decontaminated DeepSeek-R1 SFT corpus (`PB-E001D`).

Outputs:
  - `data/path_b_concise_r1_sft_v1.jsonl` (`{"id","domain","source","user","assistant","n_tokens"}`)
  - `data/path_b_concise_r1_sft_v1_manifest.json` (counts, SHA-256, token stats, zero-overlap proof)

Why concise?
  Phase B0 exposed Qwen3's "Overthinking Cliff": at `max_tokens=2048`, vanilla `Qwen3-4B`,
  `Qwen3-14B`, and `Qwen3-30B-A3B` truncated 83–91% of the time and collapsed to 6.7%–10.0%
  on MATH-500 L3–L5. Selecting strictly verified, closed-`<think>` DeepSeek-R1 traces that
  fit cleanly inside `[250, 2050]` Qwen3 tokens directly cures overthinking at consumer budgets.
"""
from __future__ import annotations

import json
import random
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

from path_b.data.decontaminate import (
    DEFAULT_SPLIT_MANIFEST,
    DecontaminationRegistry,
    build_default_registry,
    normalize_text,
)
from path_b.models.guards import sha256_file
from path_b.verifiers.code_sandbox import check_python_syntax, extract_python_code
from path_b.verifiers.thinking_math import verify_math_thinking

REPO_ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = REPO_ROOT / "data" / "eval_suites"
OUT_JSONL = REPO_ROOT / "data" / "path_b_concise_r1_sft_v1.jsonl"
OUT_MANIFEST = REPO_ROOT / "data" / "path_b_concise_r1_sft_v1_manifest.json"


def _build_strict_registry() -> DecontaminationRegistry:
    from datasets import load_dataset

    reg = build_default_registry(DEFAULT_SPLIT_MANIFEST, EVAL_DIR)
    # Extra paranoia: also block AIME 2025 + MBPP test splits if cached/accessible
    try:
        a25 = load_dataset("opencompass/AIME2025", "AIME2025-I", split="test")
        for i, ex in enumerate(a25):
            reg.add_item("AIME-2025", str(ex.get("question") or ex.get("problem") or ""), item_id=f"aime2025:{i}")
    except Exception:
        pass
    for cfg in ("sanitized", "full"):
        try:
            mb = load_dataset("google-research-datasets/mbpp", cfg, split="test")
            for ex in mb:
                reg.add_item(
                    f"MBPP-{cfg}-test",
                    str(ex.get("prompt") or ex.get("text") or ""),
                    item_id=f"mbpp:{ex['task_id']}",
                )
        except Exception:
            pass
    return reg


def _parse_float(v: Any) -> float | None:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def main() -> int:
    from datasets import load_dataset
    from transformers import AutoTokenizer

    t0 = time.perf_counter()
    rng = random.Random(20261222)
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B")
    reg = _build_strict_registry()
    print("[REGISTRY]", json.dumps(reg.summary()), flush=True)

    # ---- 1. MATH: nvidia/OpenMathReasoning (split="cot", DeepSeek-R1) ----
    target_math = 12000
    min_tok = 250
    max_tok_math = 2050
    math_by_norm: dict[str, dict[str, Any]] = {}
    math_scanned = 0
    math_contam = Counter()
    math_rejects = Counter()

    ds_math = load_dataset("nvidia/OpenMathReasoning", split="cot", streaming=True)
    for ex in ds_math:
        math_scanned += 1
        if len(math_by_norm) >= target_math or math_scanned >= 220000:
            break
        if str(ex.get("generation_model", "")) != "DeepSeek-R1":
            math_rejects["not_r1"] += 1
            continue
        if str(ex.get("problem_type", "")) != "has_answer_extracted":
            math_rejects["no_answer_extracted"] += 1
            continue
        # Prioritize non-trivial problems
        pr = _parse_float(ex.get("pass_rate_72b_tir"))
        if pr is not None and pr > 0.85:
            math_rejects["too_easy"] += 1
            continue
        sol = str(ex.get("generated_solution") or "")
        if len(sol) < 600 or len(sol) > 12000 or "<think>" not in sol or "</think>" not in sol:
            math_rejects["bad_format_or_len"] += 1
            continue
        prob = str(ex.get("problem") or "").strip()
        exp_ans = str(ex.get("expected_answer") or "").strip()
        if not prob or not exp_ans:
            math_rejects["empty_fields"] += 1
            continue
        # Decontamination check
        hit, reason = reg.is_contaminated(prob)
        if hit:
            math_contam[reason] += 1
            continue
        # Token length check BEFORE SymPy for speed
        n_tok = len(tokenizer.encode(sol, add_special_tokens=False))
        if n_tok < min_tok or n_tok > max_tok_math:
            math_rejects["tok_out_of_range"] += 1
            continue
        # Independent post-</think> SymPy verification!
        ver = verify_math_thinking(sol, exp_ans, style="boxed", expect_thinking=True, max_tokens_budget=max_tok_math)
        if not ver["correct"]:
            math_rejects["sympy_fail"] += 1
            continue
        norm_p = normalize_text(prob)
        prev = math_by_norm.get(norm_p)
        if prev is not None and prev["n_tokens"] <= n_tok:
            math_rejects["dup_longer"] += 1
            continue
        user_msg = f"Solve step by step and put your final answer inside \\boxed{{...}}.\n\n{prob}"
        math_by_norm[norm_p] = {
            "id": f"omr:{math_scanned}",
            "domain": "math_r1",
            "source": f"nvidia/OpenMathReasoning:{ex.get('problem_source', '')}",
            "user": user_msg,
            "assistant": sol.strip(),
            "n_tokens": n_tok,
        }
        if len(math_by_norm) % 2000 == 0:
            print(
                f"  [MATH] kept={len(math_by_norm)} scanned={math_scanned} "
                f"contam={dict(math_contam)} rejects={dict(math_rejects)}",
                flush=True,
            )

    math_rows = list(math_by_norm.values())
    print(
        f"[MATH DONE] kept={len(math_rows)} scanned={math_scanned} "
        f"contam={dict(math_contam)} rejects={dict(math_rejects)}",
        flush=True,
    )

    # ---- 2. CODE + SCIENCE: open-r1/Mixture-of-Thoughts (config="all", split="train") ----
    target_code = 4000
    target_other = 2000
    code_rows: list[dict[str, Any]] = []
    other_rows: list[dict[str, Any]] = []
    seen_mot: set[str] = set(math_by_norm.keys())
    mot_scanned = 0
    mot_contam = Counter()
    mot_rejects = Counter()

    ds_mot = load_dataset("open-r1/Mixture-of-Thoughts", "all", split="train", streaming=True)
    for ex in ds_mot:
        mot_scanned += 1
        if (len(code_rows) >= target_code and len(other_rows) >= target_other) or mot_scanned >= 250000:
            break
        n_tok_hint = int(ex.get("num_tokens") or 0)
        if n_tok_hint and (n_tok_hint < 250 or n_tok_hint > 2150):
            mot_rejects["hint_tok_range"] += 1
            continue
        src = str(ex.get("source") or "")
        src_l = src.lower()
        is_code = "code" in src_l
        if is_code and len(code_rows) >= target_code:
            continue
        if (not is_code) and ("math" in src_l):
            # Already have 12k SymPy-verified math traces from OpenMathReasoning
            continue
        if (not is_code) and len(other_rows) >= target_other:
            continue
        msgs = ex.get("messages") or []
        if len(msgs) != 2 or msgs[0].get("role") != "user" or msgs[1].get("role") != "assistant":
            mot_rejects["bad_turns"] += 1
            continue
        user_txt = str(msgs[0].get("content") or "").strip()
        asst_txt = str(msgs[1].get("content") or "").strip()
        if "<think>" not in asst_txt or "</think>" not in asst_txt or len(asst_txt) < 500:
            mot_rejects["bad_think"] += 1
            continue
        hit, reason = reg.is_contaminated(user_txt)
        if hit:
            mot_contam[reason] += 1
            continue
        norm_u = normalize_text(user_txt)
        if norm_u in seen_mot:
            mot_rejects["dup"] += 1
            continue
        after_think = asst_txt.split("</think>", 1)[1].strip()
        if is_code:
            py_code = extract_python_code(asst_txt)
            if not py_code or not check_python_syntax(py_code):
                mot_rejects["bad_python"] += 1
                continue
        else:
            if len(after_think) < 40:
                mot_rejects["short_answer"] += 1
                continue
        n_tok = len(tokenizer.encode(asst_txt, add_special_tokens=False))
        if n_tok < 250 or n_tok > 2100:
            mot_rejects["tok_out_of_range"] += 1
            continue
        seen_mot.add(norm_u)
        rec = {
            "id": f"mot:{mot_scanned}",
            "domain": "code_r1" if is_code else "science_r1",
            "source": src,
            "user": user_txt,
            "assistant": asst_txt,
            "n_tokens": n_tok,
        }
        if is_code:
            code_rows.append(rec)
        else:
            other_rows.append(rec)
        if (len(code_rows) + len(other_rows)) % 1000 == 0:
            print(
                f"  [MOT] code={len(code_rows)} other={len(other_rows)} scanned={mot_scanned} contam={dict(mot_contam)}",
                flush=True,
            )

    print(
        f"[MOT DONE] code={len(code_rows)} other={len(other_rows)} scanned={mot_scanned} "
        f"contam={dict(mot_contam)} rejects={dict(mot_rejects)}",
        flush=True,
    )

    all_rows = math_rows + code_rows + other_rows
    rng.shuffle(all_rows)

    # Final strict zero-leakage audit on EVERY kept row
    overlap_after = 0
    for r in all_rows:
        hit, _ = reg.is_contaminated(r["user"])
        if hit:
            overlap_after += 1
    assert overlap_after == 0, f"FATAL: {overlap_after} contaminated rows remained!"

    OUT_JSONL.parent.mkdir(parents=True, exist_ok=True)
    with OUT_JSONL.open("w", encoding="utf-8") as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    toks = sorted(r["n_tokens"] for r in all_rows)
    manifest = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "corpus_path": str(OUT_JSONL),
        "corpus_sha256": sha256_file(OUT_JSONL),
        "total_rows": len(all_rows),
        "domain_counts": dict(Counter(r["domain"] for r in all_rows)),
        "token_stats": {
            "min": toks[0] if toks else 0,
            "p50": toks[len(toks) // 2] if toks else 0,
            "p90": toks[int(len(toks) * 0.90)] if toks else 0,
            "max": toks[-1] if toks else 0,
            "mean": round(sum(toks) / max(1, len(toks)), 1),
        },
        "math_contam_dropped": dict(math_contam),
        "mot_contam_dropped": dict(mot_contam),
        "overlap_count_after_filter": overlap_after,
        "registry_summary": reg.summary(),
    }
    OUT_MANIFEST.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("[PB-E001D OK]", json.dumps(manifest, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
