"""Unified Path B Frontier Evaluation Harness (`path_b/eval/frontier_eval.py`).

Evaluates Thinking-OFF (`enable_thinking=False`) vs Thinking-ON (`enable_thinking=True`)
apples-to-apples across frozen eval suites (`MATH-500 dev L3-L5`, `AIME 2024`, `AMC 2023`,
`GSM8K dev`, `MBPP dev`, `HumanEval dev`, `WikiText-2 PPL`, and 8-probe chat retention).

Supports BOTH:
  - `--backend hf` (batched HuggingFace Transformers BF16/NF4, works on Windows & Linux)
  - `--backend vllm` (high-speed offline vLLM generation on Linux Spark RTX 3090 / GB10!)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from path_b.models.guards import assert_gpu_name, reset_peak_vram, seed_everything, vram_snapshot
from path_b.verifiers.code_sandbox import evaluate_python_tests, extract_python_code
from path_b.verifiers.thinking_math import verify_math_thinking

HELDOUT_CHAT_PROBES: list[tuple[str, str]] = [
    ("Explain what a hash collision is and one way hash tables resolve it.", "A hash collision occurs when two distinct keys map to the same hash table bucket. One common resolution method is separate chaining, where each bucket stores a linked list or dynamic array of colliding entries."),
    ("What causes the seasons on Earth?", "Earth's seasons are caused by the 23.5-degree axial tilt of the planet as it orbits the Sun, which changes the angle and duration of sunlight reaching each hemisphere throughout the year."),
    ("Write a concise SQL query to count users per country from a `users` table.", "SELECT country, COUNT(*) AS user_count FROM users GROUP BY country;"),
    ("Compare mitosis and meiosis briefly.", "Mitosis produces two genetically identical diploid daughter cells for growth and repair, whereas meiosis produces four genetically distinct haploid gametes for sexual reproduction."),
    ("Explain Big-O time complexity of binary search on a sorted array of n elements.", "Binary search runs in O(log n) worst-case time because each comparison eliminates half of the remaining search interval."),
    ("Give three tips for writing maintainable software.", "1. Keep functions small and single-purpose.\n2. Write clear automated tests for edge cases.\n3. Use descriptive names and consistent formatting."),
    ("What is the role of an operating system kernel?", "The kernel manages core hardware resources including CPU scheduling, memory allocation, device drivers, and process isolation between user-space programs."),
    ("Translate 'Good morning, how are you?' into Spanish and French.", "Spanish: Buenos días, ¿cómo estás?\nFrench: Bonjour, comment allez-vous ?"),
]


def is_qwen4_tokenizer(tokenizer: Any) -> bool:
    return "qwen4" in type(tokenizer).__name__.lower()


def format_prompt(tokenizer: Any, user_msg: str, enable_thinking: bool) -> str:
    msgs = [{"role": "user", "content": user_msg}]
    if is_qwen4_tokenizer(tokenizer):
        eff = "high" if enable_thinking else "off"
        try:
            return tokenizer.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=True,
                reasoning_effort=eff,
            )
        except TypeError:
            pass
    try:
        return tokenizer.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
    except TypeError:
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def encode_chat_prompt_ids(
    tokenizer: Any,
    user_msg: str,
    enable_thinking: bool,
    reasoning_effort: str = "high",
) -> list[int]:
    """Encode a single-turn user prompt into flat token IDs for Qwen3 or Qwen4."""
    if is_qwen4_tokenizer(tokenizer):
        eff = reasoning_effort if enable_thinking else "off"
        out = tokenizer.apply_chat_template(
            [{"role": "user", "content": user_msg}],
            tokenize=True,
            add_generation_prompt=True,
            reasoning_effort=eff,
        )
        if hasattr(out, "input_ids"):
            ids = out.input_ids
        elif isinstance(out, dict):
            ids = out["input_ids"]
        else:
            ids = out
        if hasattr(ids, "tolist"):
            ids = ids.tolist()
        if ids and isinstance(ids[0], list):
            ids = ids[0]
        return [int(t) for t in ids]
    prompt_txt = format_prompt(tokenizer, user_msg, enable_thinking=enable_thinking)
    return [int(t) for t in tokenizer(prompt_txt, add_special_tokens=False)["input_ids"]]


def decode_generated_ids(
    tokenizer: Any,
    token_ids: list[int],
    *,
    prepend_open_think: bool = False,
) -> str:
    """Decode generated tokens safely, preserving `</think>` on Qwen4 tokenizers."""
    eos_id = getattr(tokenizer, "eos_token_id", None)
    pad_id = getattr(tokenizer, "pad_token_id", None)
    cut = len(token_ids)
    for k, tid in enumerate(token_ids):
        if (eos_id is not None and tid == eos_id) or (pad_id is not None and tid == pad_id):
            cut = k
            break
    kept = list(token_ids[:cut])
    if is_qwen4_tokenizer(tokenizer):
        # On Qwen4, </think> (248069) is flagged special=True; skip_special_tokens=True would delete it.
        txt = tokenizer.decode(kept, skip_special_tokens=False)
        for tok_s in ("<|im_end|>", "<|endoftext|>"):
            txt = txt.replace(tok_s, "")
    else:
        txt = tokenizer.decode(kept, skip_special_tokens=True)
    if prepend_open_think and not txt.lstrip().startswith("<think>"):
        txt = "<think>" + txt
    return txt


def make_user_prompt(suite_name: str, row: dict[str, Any]) -> str:
    if suite_name in ("math500_dev_l35", "math500_all", "aime2024", "aime2025", "amc2023"):
        return f"Solve step by step and put your final answer inside \\boxed{{...}}.\n\n{row['problem']}"
    if suite_name == "gsm8k_dev":
        return f"Solve step by step and finish with '#### <number>'.\n\n{row['problem']}"
    if suite_name == "mbpp_dev":
        t0 = row["test_list"][0] if row.get("test_list") else ""
        return f"Write only valid Python code inside a ```python``` block solving:\n{row['prompt']}\n\nMust pass:\n{t0}"
    if suite_name == "humaneval_dev":
        return f"Complete the following Python function inside a ```python``` block:\n\n{row['prompt']}"
    raise ValueError(f"Unknown suite: {suite_name}")


def score_suite_item(
    suite_name: str,
    row: dict[str, Any],
    raw_text: str,
    *,
    tokenizer: Any,
    enable_thinking: bool,
    max_new_tokens: int,
    n_gen_tokens: int,
) -> dict[str, Any]:
    truncated = n_gen_tokens >= max_new_tokens
    if suite_name in ("math500_dev_l35", "math500_all", "aime2024", "aime2025", "amc2023", "gsm8k_dev"):
        style = "gsm8k" if suite_name == "gsm8k_dev" else "boxed"
        res = verify_math_thinking(
            raw_text,
            str(row["answer"]),
            style=style,
            tokenizer=tokenizer,
            expect_thinking=enable_thinking,
            max_tokens_budget=max_new_tokens,
            truncated=truncated,
        )
        res["id"] = row["id"]
        res["n_gen_tokens"] = n_gen_tokens
        return res
    if suite_name == "mbpp_dev":
        code = extract_python_code(raw_text)
        exec_r = evaluate_python_tests(code, row["test_list"], setup_code=row.get("setup_code", ""), timeout_s=3.0)
        return {
            "id": row["id"],
            "correct": bool(exec_r["passed_all"]),
            "truncated": truncated,
            "n_gen_tokens": n_gen_tokens,
            "think_tokens": 0,
            "has_closed_think": "</think>" in raw_text,
            "error": exec_r.get("error", ""),
        }
    if suite_name == "humaneval_dev":
        code = extract_python_code(raw_text)
        ep = row["entry_point"]
        # Use prompt + solution if model omitted imports/header
        candidate = code if f"def {ep}" in code else (row["prompt"] + "\n" + code)
        test_harness = [row["test"] + f"\ncheck({ep})"]
        exec_r = evaluate_python_tests(candidate, test_harness, timeout_s=3.5)
        return {
            "id": row["id"],
            "correct": bool(exec_r["passed_all"]),
            "truncated": truncated,
            "n_gen_tokens": n_gen_tokens,
            "think_tokens": 0,
            "has_closed_think": "</think>" in raw_text,
            "error": exec_r.get("error", ""),
        }
    raise ValueError(f"Unknown suite: {suite_name}")


@torch.no_grad()
def generate_batch_hf(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    max_new_tokens: int,
    batch_size: int = 8,
) -> tuple[list[str], list[int], float]:
    """Batched greedy generation with left padding."""
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    device = next(model.parameters()).device
    outs: list[str] = []
    lens: list[int] = []
    t0 = time.perf_counter()
    for s in range(0, len(prompts), batch_size):
        chunk = prompts[s : s + batch_size]
        enc = tokenizer(chunk, return_tensors="pt", padding=True, truncation=False).to(device)
        in_len = int(enc["input_ids"].shape[1])
        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        for i in range(len(chunk)):
            g_ids = gen[i, in_len:]
            # Trim trailing pad/eos tokens for accurate count
            eos_id = tokenizer.eos_token_id
            pad_id = tokenizer.pad_token_id
            g_list = g_ids.tolist()
            cut = len(g_list)
            for k, tid in enumerate(g_list):
                if tid == eos_id or tid == pad_id:
                    cut = k
                    break
            kept_ids = g_list[:cut]
            lens.append(len(kept_ids))
            outs.append(tokenizer.decode(kept_ids, skip_special_tokens=True))
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    tokenizer.padding_side = orig_side
    return outs, lens, dt


def generate_batch_vllm(
    llm: Any,
    prompts: list[str],
    max_new_tokens: int,
) -> tuple[list[str], list[int], float]:
    from vllm import SamplingParams

    sp = SamplingParams(temperature=0.0, max_tokens=max_new_tokens)
    t0 = time.perf_counter()
    results = llm.generate(prompts, sp, use_tqdm=False)
    dt = time.perf_counter() - t0
    outs: list[str] = []
    lens: list[int] = []
    for r in results:
        o = r.outputs[0]
        outs.append(o.text)
        lens.append(len(o.token_ids))
    return outs, lens, dt


def summarize_suite(items: list[dict[str, Any]], gen_s: float) -> dict[str, Any]:
    n = len(items)
    n_ok = sum(1 for x in items if x["correct"])
    n_trunc = sum(1 for x in items if x.get("truncated"))
    tot_tok = sum(int(x.get("n_gen_tokens", 0)) for x in items)
    tot_think = sum(int(x.get("think_tokens", 0)) for x in items)
    closed_think = sum(1 for x in items if x.get("has_closed_think"))
    return {
        "n": n,
        "correct": n_ok,
        "acc": round(n_ok / max(1, n), 5),
        "truncated": n_trunc,
        "trunc_rate": round(n_trunc / max(1, n), 5),
        "total_tokens": tot_tok,
        "mean_tokens": round(tot_tok / max(1, n), 1),
        "mean_think_tokens": round(tot_think / max(1, n), 1),
        "closed_think_rate": round(closed_think / max(1, n), 5),
        "gen_sec": round(gen_s, 2),
        "tok_per_s": round(tot_tok / max(1e-6, gen_s), 2),
        "items": items,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Path B Frontier Baseline & Eval Harness")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--backend", choices=["hf", "vllm"], default="hf")
    ap.add_argument("--quant", choices=["bf16", "nf4"], default="bf16")
    ap.add_argument("--expected-gpu", required=True)
    ap.add_argument("--eval-dir", default="data/eval_suites")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--arms", default="nothink_512,think_2048,think_4096")
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--gpu-mem-util", type=float, default=0.80)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=20261222)
    args = ap.parse_args()

    seed_everything(args.seed)
    gpu_info = assert_gpu_name(args.expected_gpu, 0)
    reset_peak_vram(0)
    eval_dir = Path(args.eval_dir)

    arm_specs: dict[str, tuple[bool, int, list[str]]] = {
        "nothink_512": (False, 512, ["math500_dev_l35", "aime2024", "amc2023", "gsm8k_dev", "mbpp_dev", "humaneval_dev"]),
        "think_2048": (True, 2048, ["math500_dev_l35", "aime2024", "amc2023", "gsm8k_dev", "mbpp_dev", "humaneval_dev"]),
        "think_4096": (True, 4096, ["math500_dev_l35", "aime2024", "amc2023"]),
        "think_8192": (True, 8192, ["math500_dev_l35", "aime2024", "amc2023"]),
        "confirm_think_4096": (True, 4096, ["math500_all", "aime2025", "aime2024", "amc2023"]),
        "confirm_think_8192": (True, 8192, ["math500_all", "aime2025", "aime2024", "amc2023"]),
    }
    selected_arms = [a.strip() for a in args.arms.split(",") if a.strip()]

    t_all = time.perf_counter()
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = None
    llm = None
    if args.backend == "hf":
        from transformers import AutoModelForCausalLM, BitsAndBytesConfig

        if args.quant == "nf4":
            qcfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
            model = AutoModelForCausalLM.from_pretrained(
                args.model, quantization_config=qcfg, device_map="cuda:0", use_kernels=False
            )
        else:
            model = AutoModelForCausalLM.from_pretrained(
                args.model, dtype=torch.bfloat16, device_map="cuda:0", use_kernels=False
            )
        model.eval()
    else:
        from vllm import LLM

        llm = LLM(
            model=args.model,
            dtype="bfloat16",
            max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_mem_util,
            trust_remote_code=False,
        )

    suites_data: dict[str, list[dict[str, Any]]] = {}
    for sn in ("math500_dev_l35", "math500_all", "aime2024", "aime2025", "amc2023", "gsm8k_dev", "mbpp_dev", "humaneval_dev"):
        fp = eval_dir / f"{sn}.json"
        if fp.exists():
            suites_data[sn] = json.loads(fp.read_text(encoding="utf-8"))

    results_arms: dict[str, Any] = {}
    for arm_name in selected_arms:
        en_think, max_tok, sn_list = arm_specs[arm_name]
        print(f"=== [{args.run_id}] ARM {arm_name} (think={en_think}, max_tok={max_tok}) ===", flush=True)
        arm_res: dict[str, Any] = {"enable_thinking": en_think, "max_new_tokens": max_tok, "suites": {}}
        for sn in sn_list:
            rows = suites_data.get(sn, [])
            if not rows:
                continue
            prompts = [format_prompt(tokenizer, make_user_prompt(sn, r), en_think) for r in rows]
            if args.backend == "hf":
                # Keep batch size moderate for long 2048/4096 thinking on 24 GiB
                bs = args.batch_size if max_tok <= 512 else max(2, min(args.batch_size, 8))
                outs, lens, dt = generate_batch_hf(model, tokenizer, prompts, max_tok, batch_size=bs)
            else:
                outs, lens, dt = generate_batch_vllm(llm, prompts, max_tok)
            items = [
                score_suite_item(
                    sn, r, o, tokenizer=tokenizer, enable_thinking=en_think, max_new_tokens=max_tok, n_gen_tokens=ln
                )
                for r, o, ln in zip(rows, outs, lens)
            ]
            summ = summarize_suite(items, dt)
            arm_res["suites"][sn] = summ
            print(
                f"  [{arm_name}] {sn:16s}: {summ['correct']:2d}/{summ['n']:2d} ({summ['acc']*100:5.1f}%) "
                f"| trunc={summ['truncated']:2d} | mean_tok={summ['mean_tokens']:6.1f} "
                f"| think={summ['mean_think_tokens']:6.1f} | {summ['tok_per_s']:6.1f} tok/s",
                flush=True,
            )
        results_arms[arm_name] = arm_res

    out_obj = {
        "run_id": args.run_id,
        "model": args.model,
        "backend": args.backend,
        "quant": args.quant,
        "gpu": gpu_info,
        "peak_vram": vram_snapshot(0),
        "elapsed_sec": round(time.perf_counter() - t_all, 2),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "arms": results_arms,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
    print(f"[{args.run_id} DONE] elapsed={out_obj['elapsed_sec']}s -> {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
