"""PB-E000T: Spark GB10 vLLM offline teacher throughput & pass@1 probe.

Benchmarks `Qwen/Qwen3-30B-A3B` (cached in `/qgenesis/hf_cache`) on 32 hard MATH L4-L5
training problems with thinking enabled (`max_tokens=2048`), reporting aggregate tok/s,
`<think>...</think>` closure rate, mean think tokens, and SymPy-verified pass@1.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from path_b.verifiers.thinking_math import verify_math_thinking


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-30B-A3B")
    ap.add_argument("--pool", default="data/path_b_hard_pool_v1.jsonl")
    ap.add_argument("--n-prompts", type=int, default=32)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--gpu-mem-util", type=float, default=0.65)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t0 = time.perf_counter()
    rows: list[dict[str, Any]] = []
    with Path(args.pool).open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("domain") in ("math_l35", "hard_math") and r.get("gold"):
                rows.append(r)
            if len(rows) >= args.n_prompts:
                break
    assert len(rows) >= 8, f"Need >=8 hard math prompts, got {len(rows)}"

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(args.model)
    prompts: list[str] = []
    for r in rows:
        msgs = [{
            "role": "user",
            "content": f"Solve step by step and put your final answer inside \\boxed{{...}}.\n\n{r['problem']}",
        }]
        try:
            p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)
        except TypeError:
            p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        prompts.append(p)

    t_load = time.perf_counter()
    llm = LLM(
        model=args.model,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_mem_util,
        trust_remote_code=False,
    )
    load_sec = time.perf_counter() - t_load

    sp = SamplingParams(temperature=args.temperature, top_p=args.top_p, max_tokens=args.max_tokens)
    t_gen = time.perf_counter()
    outs = llm.generate(prompts, sp, use_tqdm=False)
    gen_sec = time.perf_counter() - t_gen

    items: list[dict[str, Any]] = []
    tot_tok = 0
    for r, o in zip(rows, outs):
        res_o = o.outputs[0]
        n_tok = len(res_o.token_ids)
        tot_tok += n_tok
        ver = verify_math_thinking(
            res_o.text,
            str(r["gold"]),
            style="boxed",
            tokenizer=tok,
            expect_thinking=True,
            max_tokens_budget=args.max_tokens,
            truncated=(n_tok >= args.max_tokens),
        )
        ver["task_id"] = r["task_id"]
        ver["n_gen_tokens"] = n_tok
        items.append(ver)

    n_ok = sum(1 for x in items if x["correct"])
    n_closed = sum(1 for x in items if x["has_closed_think"])
    n_trunc = sum(1 for x in items if x["truncated"])
    tok_per_s = tot_tok / max(1e-6, gen_sec)
    # Projection for 10,000 verified traces at observed pass@1
    sec_per_prompt = gen_sec / len(rows)
    proj_10k_verified_hours = (10000.0 / max(0.05, n_ok / len(rows))) * sec_per_prompt / 3600.0

    summary = {
        "run_id": "PB-E000T",
        "model": args.model,
        "n_prompts": len(rows),
        "max_tokens": args.max_tokens,
        "load_sec": round(load_sec, 2),
        "gen_sec": round(gen_sec, 2),
        "total_tokens": tot_tok,
        "mean_tokens": round(tot_tok / len(rows), 1),
        "agg_tok_per_s": round(tok_per_s, 2),
        "pass_at_1": round(n_ok / len(rows), 4),
        "n_correct": n_ok,
        "closed_think_rate": round(n_closed / len(rows), 4),
        "trunc_rate": round(n_trunc / len(rows), 4),
        "est_hours_10k_verified_1x": round(proj_10k_verified_hours, 2),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "items_sample": items[:5],
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[PB-E000T DONE]", json.dumps({k: v for k, v in summary.items() if k != "items_sample"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
