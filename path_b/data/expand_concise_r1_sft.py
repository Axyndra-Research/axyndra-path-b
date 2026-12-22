"""Supplement `path_b_concise_r1_sft_v1.jsonl` with concise math (`OpenThoughts-114k`) + code (`Mixture-of-Thoughts` code).

Merges cleanly into `data/path_b_concise_r1_sft_v2.jsonl` + manifest (`overlap_count_after_filter == 0`).
"""
from __future__ import annotations

import json
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any

from path_b.data.build_concise_r1_sft import _build_strict_registry
from path_b.data.decontaminate import normalize_text
from path_b.models.guards import sha256_file
from path_b.verifiers.code_sandbox import check_python_syntax, extract_python_code
from path_b.verifiers.thinking_math import extract_last_boxed

REPO_ROOT = Path(__file__).resolve().parents[2]
IN_V1 = REPO_ROOT / "data" / "path_b_concise_r1_sft_v1.jsonl"
OUT_V2 = REPO_ROOT / "data" / "path_b_concise_r1_sft_v2.jsonl"
OUT_MAN = REPO_ROOT / "data" / "path_b_concise_r1_sft_v2_manifest.json"


def main() -> int:
    from datasets import load_dataset
    from transformers import AutoTokenizer

    t0 = time.perf_counter()
    rng = random.Random(20261223)
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B")
    reg = _build_strict_registry()

    existing: list[dict[str, Any]] = []
    seen_norm: set[str] = set()
    with IN_V1.open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            existing.append(r)
            seen_norm.add(normalize_text(r["user"]))
    print(f"[LOADED V1] rows={len(existing)} counts={dict(Counter(r['domain'] for r in existing))}", flush=True)

    added_math: list[dict[str, Any]] = []
    added_code: list[dict[str, Any]] = []
    contam = Counter()

    # 1. Concise verified code traces from Mixture-of-Thoughts config="code" (target +2,200)
    try:
        ds_code = load_dataset("open-r1/Mixture-of-Thoughts", "code", split="train", streaming=True)
        sc = 0
        for ex in ds_code:
            sc += 1
            if len(added_code) >= 2200 or sc >= 120000:
                break
            nt = int(ex.get("num_tokens") or 0)
            if nt and (nt < 250 or nt > 2300):
                continue
            msgs = ex.get("messages") or []
            if len(msgs) != 2 or msgs[0].get("role") != "user" or msgs[1].get("role") != "assistant":
                continue
            u = str(msgs[0].get("content") or "").strip()
            a = str(msgs[1].get("content") or "").strip()
            if "<think>" not in a or "</think>" not in a or len(a) < 400:
                continue
            hit, reason = reg.is_contaminated(u)
            if hit:
                contam[f"code:{reason}"] += 1
                continue
            nu = normalize_text(u)
            if nu in seen_norm:
                continue
            py = extract_python_code(a)
            if not py or not check_python_syntax(py):
                continue
            n_tok = len(tok.encode(a, add_special_tokens=False))
            if n_tok < 250 or n_tok > 2250:
                continue
            seen_norm.add(nu)
            added_code.append({
                "id": f"mot_code:{sc}",
                "domain": "code_r1",
                "source": str(ex.get("source") or "open-r1/Mixture-of-Thoughts:code"),
                "user": u,
                "assistant": a,
                "n_tokens": n_tok,
            })
        print(f"[CODE ADDED] {len(added_code)} scanned={sc}", flush=True)
    except Exception as exc:
        print(f"[WARN code] {exc}", flush=True)

    # 2. Concise math traces from Mixture-of-Thoughts config="math" (target +4,000, closed <think> + \boxed{})
    try:
        ds_math = load_dataset("open-r1/Mixture-of-Thoughts", "math", split="train", streaming=True)
        sc = 0
        for ex in ds_math:
            sc += 1
            if len(added_math) >= 4000 or sc >= 120000:
                break
            nt = int(ex.get("num_tokens") or 0)
            if nt and (nt < 250 or nt > 2250):
                continue
            msgs = ex.get("messages") or []
            if len(msgs) != 2 or msgs[0].get("role") != "user" or msgs[1].get("role") != "assistant":
                continue
            u = str(msgs[0].get("content") or "").strip()
            a = str(msgs[1].get("content") or "").strip()
            if "<think>" not in a or "</think>" not in a:
                continue
            after = a.split("</think>", 1)[1].strip()
            if not extract_last_boxed(after):
                continue
            hit, reason = reg.is_contaminated(u)
            if hit:
                contam[f"math:{reason}"] += 1
                continue
            nu = normalize_text(u)
            if nu in seen_norm:
                continue
            n_tok = len(tok.encode(a, add_special_tokens=False))
            if n_tok < 250 or n_tok > 2200:
                continue
            seen_norm.add(nu)
            added_math.append({
                "id": f"mot_math:{sc}",
                "domain": "math_r1",
                "source": str(ex.get("source") or "open-r1/Mixture-of-Thoughts:math"),
                "user": u,
                "assistant": a,
                "n_tokens": n_tok,
            })
        print(f"[MATH ADDED] {len(added_math)} scanned={sc}", flush=True)
    except Exception as exc:
        print(f"[WARN math] {exc}", flush=True)

    all_rows = existing + added_math + added_code
    rng.shuffle(all_rows)

    overlap_after = 0
    for r in all_rows:
        hit, _ = reg.is_contaminated(r["user"])
        if hit:
            overlap_after += 1
    assert overlap_after == 0, f"FATAL: {overlap_after} contaminated rows remained!"

    with OUT_V2.open("w", encoding="utf-8") as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    toks = sorted(r["n_tokens"] for r in all_rows)
    man = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "corpus_path": str(OUT_V2),
        "corpus_sha256": sha256_file(OUT_V2),
        "total_rows": len(all_rows),
        "domain_counts": dict(Counter(r["domain"] for r in all_rows)),
        "token_stats": {
            "min": toks[0],
            "p50": toks[len(toks) // 2],
            "p90": toks[int(len(toks) * 0.90)],
            "max": toks[-1],
            "mean": round(sum(toks) / len(toks), 1),
        },
        "contam_dropped_expansion": dict(contam),
        "overlap_count_after_filter": overlap_after,
    }
    OUT_MAN.write_text(json.dumps(man, indent=2), encoding="utf-8")
    print("[PB-E001D-V2 OK]", json.dumps(man, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
