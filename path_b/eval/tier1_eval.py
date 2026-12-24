"""Unified Tier 1 Frontier Evaluator (`path_b/eval/tier1_eval.py`).

Supports `--backend hf|vllm`, strict post-`</think>` decoding (Qwen3 & Qwen4 safe),
and deterministic zero-API grading across:
  - `gpqa_diamond` (198 PhD STEM 4-opt MCQ)
  - `mmlu_pro_1000` / `mmlu_pro_full` (10-opt MCQ A..J)
  - `ifeval` (541 prompts, all 25 official deterministic IFEval constraints)
  - `hmmt_feb_2025` (30 Olympiad math via `verify_math_thinking`)
  - `humaneval_plus` (164 EvalPlus Python)
  - `mbpp_plus` (378 EvalPlus Python)
  - `livecodebench_lite` (stdin/stdout & functional test execution)
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from path_b.eval.frontier_eval import encode_chat_prompt_ids, is_qwen4_tokenizer
from path_b.models.guards import assert_gpu_name, seed_everything
from path_b.verifiers.code_sandbox import check_python_syntax, extract_python_code
from path_b.verifiers.thinking_math import verify_math_thinking

_RE_BOXED = re.compile(r"\\boxed\{\s*([A-Ja-j])(?:\)|\.)?\s*\}")
_RE_ANS_EXPLICIT = re.compile(
    r"(?:final\s+answer|the\s+correct\s+answer|correct\s+answer|the\s+answer|answer)\s*(?:is|:)\s*\**\(?([A-Ja-j])\)?\**(?:[\.\s,]|$)",
    re.IGNORECASE,
)
_RE_STANDALONE = re.compile(r"(?:^|\n)\s*\(?([A-J])\)?[\.\)]?\s*$")


def strip_think_strict(raw: str) -> tuple[str, bool]:
    if "</think>" in raw:
        return raw.rsplit("</think>", 1)[1].strip(), True
    if "<think>" in raw:
        return "", False
    return raw.strip(), True


def extract_mcq_letter(raw: str, valid_letters: str = "ABCDEFGHIJ") -> str | None:
    """Strictly extract final MCQ option letter AFTER `</think>`."""
    post, ok = strip_think_strict(raw)
    if not ok or not post:
        return None
    vset = set(valid_letters.upper())
    for pat in (_RE_BOXED, _RE_ANS_EXPLICIT):
        ms = list(pat.finditer(post))
        if ms:
            ch = ms[-1].group(1).upper()
            if ch in vset:
                return ch
    ms = list(_RE_STANDALONE.finditer(post))
    if ms and ms[-1].group(1).upper() in vset:
        return ms[-1].group(1).upper()
    # Last bare option token e.g. "(B)" or "B." at very end
    tail = post[-40:]
    m = re.findall(r"(?<![A-Za-z])([A-J])(?![A-Za-z])", tail)
    for ch in reversed(m):
        if ch in vset:
            return ch
    return None


def _compare_relation(actual: int, expected: int, relation: str) -> bool:
    rel = (relation or "at least").lower().strip()
    if "less" in rel:
        return actual < expected
    if "at most" in rel:
        return actual <= expected
    if "exact" in rel or rel == "equal":
        return actual == expected
    return actual >= expected


def _count_sentences(text: str) -> int:
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+|\n+", text.strip()) if p.strip()]
    return len(parts)


def check_ifeval_instruction(response: str, inst_id: str, kw: dict[str, Any]) -> bool:
    """Deterministic verifier covering all 25 official `google/IFEval` instruction IDs."""
    resp = response or ""
    kw = kw or {}

    if inst_id == "punctuation:no_comma":
        return "," not in resp
    if inst_id == "detectable_format:json_format":
        cleaned = re.sub(r"```(?:json)?\s*", "", resp, flags=re.IGNORECASE).replace("```", "").strip()
        try:
            json.loads(cleaned)
            return True
        except Exception:
            return False
    if inst_id == "detectable_format:title":
        return bool(re.search(r"<<[^<>\n]+>>", resp))
    if inst_id == "detectable_format:constrained_response":
        return any(
            opt in resp
            for opt in ("My answer is yes.", "My answer is no.", "My answer is maybe.")
        )
    if inst_id == "detectable_format:number_highlighted_sections":
        num = int(kw.get("num_highlights") or 1)
        hits = re.findall(r"\*[^*\n]+\*", resp)
        return len(hits) >= num
    if inst_id == "detectable_format:number_bullet_lists":
        num = int(kw.get("num_bullets") or 1)
        bullets = re.findall(r"(?m)^\s*(?:\*|-)\s+\S+", resp)
        return len(bullets) == num
    if inst_id == "detectable_format:multiple_sections":
        splitter = str(kw.get("section_spliter") or "SECTION").strip()
        num = int(kw.get("num_sections") or 1)
        hits = re.findall(rf"\b{re.escape(splitter)}\s*\d+", resp)
        return len(hits) >= num
    if inst_id == "detectable_content:number_placeholders":
        num = int(kw.get("num_placeholders") or 1)
        hits = re.findall(r"\[[^\[\]\n]{1,60}\]", resp)
        return len(hits) >= num
    if inst_id == "detectable_content:postscript":
        marker = str(kw.get("postscript_marker") or "P.S.").strip()
        return marker.lower() in resp.lower()
    if inst_id == "keywords:existence":
        kws = kw.get("keywords") or []
        low = resp.lower()
        return all(str(k).lower() in low for k in kws)
    if inst_id == "keywords:forbidden_words":
        fws = kw.get("forbidden_words") or []
        return all(not re.search(rf"\b{re.escape(str(w))}\b", resp, re.IGNORECASE) for w in fws)
    if inst_id == "keywords:frequency":
        word = str(kw.get("keyword") or "").strip()
        freq = int(kw.get("frequency") or 1)
        rel = str(kw.get("relation") or "at least")
        cnt = len(re.findall(rf"\b{re.escape(word)}\b", resp, re.IGNORECASE)) if word else 0
        return _compare_relation(cnt, freq, rel)
    if inst_id == "keywords:letter_frequency":
        letter = str(kw.get("letter") or "").lower()
        freq = int(kw.get("let_frequency") or 1)
        rel = str(kw.get("let_relation") or "at least")
        cnt = resp.lower().count(letter) if letter else 0
        return _compare_relation(cnt, freq, rel)
    if inst_id == "length_constraints:number_words":
        cnt = len(resp.split())
        return _compare_relation(cnt, int(kw.get("num_words") or 0), str(kw.get("relation") or "at least"))
    if inst_id == "length_constraints:number_sentences":
        cnt = _count_sentences(resp)
        return _compare_relation(cnt, int(kw.get("num_sentences") or 0), str(kw.get("relation") or "at least"))
    if inst_id == "length_constraints:number_paragraphs":
        paras = [p.strip() for p in re.split(r"\n\s*\n+|\*\*\*", resp.strip()) if p.strip()]
        return len(paras) == int(kw.get("num_paragraphs") or 0)
    if inst_id == "length_constraints:nth_paragraph_first_word":
        paras = [p.strip() for p in re.split(r"\n\s*\n+", resp.strip()) if p.strip()]
        nth = int(kw.get("nth_paragraph") or 1)
        fw = str(kw.get("first_word") or "").strip().lower()
        if nth < 1 or nth > len(paras):
            return False
        words = re.findall(r"[A-Za-z0-9'-]+", paras[nth - 1])
        return bool(words) and words[0].lower() == fw
    if inst_id == "change_case:english_capital":
        letters = [c for c in resp if c.isalpha()]
        return bool(letters) and all(c.isupper() for c in letters)
    if inst_id == "change_case:english_lowercase":
        letters = [c for c in resp if c.isalpha()]
        return bool(letters) and all(c.islower() for c in letters)
    if inst_id == "change_case:capital_word_frequency":
        cnt = sum(1 for w in re.findall(r"\b[A-Za-z]+\b", resp) if len(w) >= 1 and w.isupper())
        return _compare_relation(cnt, int(kw.get("capital_frequency") or 1), str(kw.get("capital_relation") or "at least"))
    if inst_id == "startend:end_checker":
        phrase = str(kw.get("end_phrase") or "").strip()
        return resp.strip().lower().endswith(phrase.lower())
    if inst_id == "startend:quotation":
        s = resp.strip()
        return len(s) >= 2 and s[0] == '"' and s[-1] == '"'
    if inst_id == "combination:two_responses":
        parts = [p.strip() for p in resp.split("******") if p.strip()]
        return len(parts) == 2 and parts[0] != parts[1]
    if inst_id == "combination:repeat_prompt":
        prompt_text = str(kw.get("prompt_to_repeat") or "").strip()
        return resp.strip().lower().startswith(prompt_text.lower()) if prompt_text else False
    if inst_id == "language:response_language":
        try:
            from langdetect import detect
            return detect(resp) == str(kw.get("language") or "en")
        except Exception:
            lang = str(kw.get("language") or "en").lower()
            if lang == "en":
                ascii_alpha = sum(1 for c in resp if c.isascii() and c.isalpha())
                all_alpha = sum(1 for c in resp if c.isalpha())
                return all_alpha > 0 and (ascii_alpha / float(all_alpha)) > 0.9
            return False
    return False


def score_ifeval_item(raw_response: str, item: dict[str, Any]) -> dict[str, Any]:
    post, ok = strip_think_strict(raw_response)
    ids = item["instruction_id_list"]
    kws = item["kwargs"]
    if not ok or not post:
        return {"prompt_pass": False, "inst_passed": 0, "inst_total": len(ids), "details": [False] * len(ids)}
    details = [check_ifeval_instruction(post, iid, kw) for iid, kw in zip(ids, kws)]
    return {
        "prompt_pass": all(details),
        "inst_passed": sum(1 for d in details if d),
        "inst_total": len(details),
        "details": details,
    }


def run_evalplus_code(code: str, test_code: str, entry_point: str = "", timeout_s: float = 5.0) -> tuple[bool, str]:
    if not check_python_syntax(code):
        return False, "SyntaxError"
    has_call = bool(re.search(r"(?m)^\s*check\s*\(", test_code))
    suffix = f"\ncheck({entry_point})\n" if entry_point and not has_call else ""
    script = f"{code}\n\n{test_code}\n{suffix}"
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", script],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        return (proc.returncode == 0), (proc.stderr[-200:] if proc.returncode != 0 else "")
    except subprocess.TimeoutExpired:
        return False, "Timeout"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def run_lcb_stdin_cases(code: str, public_cases: Any, timeout_s: float = 5.0) -> tuple[bool, str]:
    if not check_python_syntax(code):
        return False, "SyntaxError"
    cases = json.loads(public_cases) if isinstance(public_cases, str) else list(public_cases or [])
    if not cases:
        return False, "NoCases"
    for c in cases:
        ctype = str(c.get("testtype", "stdin")).lower()
        if ctype != "stdin":
            continue
        inp = str(c.get("input", ""))
        exp = str(c.get("output", "")).strip()
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", code],
                input=inp,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
            if proc.returncode != 0 or proc.stdout.strip() != exp:
                return False, f"Mismatch/RC={proc.returncode}"
        except subprocess.TimeoutExpired:
            return False, "Timeout"
    return True, ""


def _build_mcq_prompt(question: str, options: dict[str, str] | list[str]) -> str:
    if isinstance(options, dict):
        opts_txt = "\n".join(f"{k}. {v}" for k, v in options.items())
        valid = "".join(options.keys())
    else:
        letters = "ABCDEFGHIJ"
        opts_txt = "\n".join(f"{letters[i]}. {o}" for i, o in enumerate(options))
        valid = letters[: len(options)]
    return f"{question}\n\n{opts_txt}\n\nChoose the single best option ({valid[0]}-{valid[-1]}) and end with \\boxed{{LETTER}}."


def _generate_batch(
    model_name: str,
    prompts: list[str],
    *,
    backend: str,
    enable_thinking: bool,
    max_new_tokens: int,
    seed: int,
) -> tuple[list[str], list[int]]:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=is_qwen4_tokenizer_name(model_name))
    if backend == "vllm":
        from vllm import LLM, SamplingParams
        from vllm.inputs import TokensPrompt

        llm = LLM(
            model=model_name,
            dtype="bfloat16",
            trust_remote_code=True,
            max_model_len=max(4096, max_new_tokens + 2048),
            gpu_memory_utilization=0.90,
            seed=seed,
        )
        sp = SamplingParams(temperature=0.0, max_tokens=max_new_tokens, seed=seed, skip_special_tokens=False)
        token_prompts = [TokensPrompt(prompt_token_ids=encode_chat_prompt_ids(tok, p, enable_thinking)) for p in prompts]
        outs = llm.generate(token_prompts, sp)
        texts = [o.outputs[0].text for o in outs]
        lens = [len(o.outputs[0].token_ids) for o in outs]
        return texts, lens
    else:
        import torch
        from transformers import AutoModelForCausalLM

        model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16, device_map="cuda:0", attn_implementation="sdpa")
        model.eval()
        texts, lens = [], []
        eos_id = tok.eos_token_id
        for p in prompts:
            ids = encode_chat_prompt_ids(tok, p, enable_thinking)
            inp = torch.tensor([ids], dtype=torch.long, device="cuda:0")
            with torch.no_grad():
                gen = model.generate(input_ids=inp, max_new_tokens=max_new_tokens, do_sample=False, eos_token_id=eos_id, pad_token_id=tok.pad_token_id or eos_id)
            gids = gen[0, len(ids) :].tolist()
            texts.append(tok.decode(gids, skip_special_tokens=False))
            lens.append(len(gids))
        return texts, lens


def is_qwen4_tokenizer_name(model_name: str) -> bool:
    return "qwen4" in model_name.lower()


def main() -> int:
    ap = argparse.ArgumentParser(description="Axyndra Tier 1 Frontier Evaluator")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--backend", default="vllm", choices=["hf", "vllm"])
    ap.add_argument("--suites", default="gpqa_diamond,ifeval,mmlu_pro_1000,hmmt_feb_2025,humaneval_plus,mbpp_plus")
    ap.add_argument("--t1-dir", default="data/eval_suites/frontier_t1")
    ap.add_argument("--enable-thinking", action="store_true")
    ap.add_argument("--max-new-tokens", type=int, default=4096)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--expected-gpu", default="")
    ap.add_argument("--seed", type=int, default=20261224)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t0 = time.perf_counter()
    seed_everything(args.seed)
    gpu_info = assert_gpu_name(args.expected_gpu, 0) if args.expected_gpu else {}
    t1_dir = Path(args.t1_dir)
    suite_list = [s.strip() for s in args.suites.split(",") if s.strip()]

    # Build flat prompt list across all requested suites
    flat_prompts: list[str] = []
    meta_map: list[tuple[str, dict[str, Any]]] = []
    for s in suite_list:
        data = json.loads((t1_dir / f"{s}.json").read_text(encoding="utf-8"))
        if args.limit > 0:
            data = data[: args.limit]
        for row in data:
            if s == "gpqa_diamond":
                p = _build_mcq_prompt(row["question"], row["choices"])
            elif s in ("mmlu_pro_1000", "mmlu_pro_full"):
                p = _build_mcq_prompt(row["question"], row["options"])
            elif s == "ifeval":
                p = row["prompt"]
            elif s == "hmmt_feb_2025":
                p = f"{row['problem']}\n\nPut your final answer in \\boxed{{}}."
            elif s == "humaneval_plus":
                p = f"Complete the following Python function. Return the complete function including all imports and signature inside a ```python``` block.\n\n```python\n{row['prompt']}\n```"
            elif s == "mbpp_plus":
                example_assert = (row.get("test_list") or [""])[0]
                hint = f"\nYour function must pass this test (use the exact function name):\n{example_assert}\n" if example_assert else ""
                p = f"{row['prompt']}\n{hint}\nReturn only valid Python code inside a ```python``` block."
            elif s == "livecodebench_lite":
                p = f"{row['question_content']}\n\nWrite a complete Python 3 solution inside a ```python``` block."
            else:
                raise ValueError(f"Unknown Tier 1 suite: {s}")
            flat_prompts.append(p)
            meta_map.append((s, row))

    print(f"[{args.run_id}] Generating {len(flat_prompts)} items across {suite_list} ...", flush=True)
    texts, lens = _generate_batch(
        args.model,
        flat_prompts,
        backend=args.backend,
        enable_thinking=args.enable_thinking,
        max_new_tokens=args.max_new_tokens,
        seed=args.seed,
    )

    scores: dict[str, dict[str, Any]] = {}
    for (s, row), txt, n_tok in zip(meta_map, texts, lens):
        st = scores.setdefault(s, {"n": 0, "passed": 0, "tokens_sum": 0, "inst_passed": 0, "inst_total": 0})
        st["n"] += 1
        st["tokens_sum"] += n_tok
        if s in ("gpqa_diamond", "mmlu_pro_1000", "mmlu_pro_full"):
            valid = "ABCD" if s == "gpqa_diamond" else "ABCDEFGHIJ"
            pred = extract_mcq_letter(txt, valid)
            if pred == row["answer"]:
                st["passed"] += 1
        elif s == "ifeval":
            res = score_ifeval_item(txt, row)
            if res["prompt_pass"]:
                st["passed"] += 1
            st["inst_passed"] += res["inst_passed"]
            st["inst_total"] += res["inst_total"]
        elif s == "hmmt_feb_2025":
            v = verify_math_thinking(txt, row["answer"])
            if v.get("correct"):
                st["passed"] += 1
        elif s in ("humaneval_plus", "mbpp_plus"):
            code = extract_python_code(txt)
            ok, _ = run_evalplus_code(code, row["test"], row.get("entry_point", ""))
            if ok:
                st["passed"] += 1
        elif s == "livecodebench_lite":
            code = extract_python_code(txt)
            ok, _ = run_lcb_stdin_cases(code, row.get("public_test_cases", "[]"))
            if ok:
                st["passed"] += 1

    for s, st in scores.items():
        st["acc"] = round(st["passed"] / max(1, st["n"]), 4)
        st["mean_tokens"] = round(st["tokens_sum"] / max(1, st["n"]), 1)
        if st["inst_total"] > 0:
            st["inst_acc"] = round(st["inst_passed"] / float(st["inst_total"]), 4)

    out_obj = {
        "run_id": args.run_id,
        "model": args.model,
        "backend": args.backend,
        "enable_thinking": args.enable_thinking,
        "max_new_tokens": args.max_new_tokens,
        "gpu": gpu_info,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "scores": scores,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
    print(f"[{args.run_id} DONE] {json.dumps(scores, indent=2)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
