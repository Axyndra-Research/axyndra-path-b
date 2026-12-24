"""Freeze ALL Tier 1 & Tier 3 Frontier Text/Reasoning/Coding Benchmarks (`$0`, deterministic).

Outputs:
  - `data/eval_suites/frontier_t1/`:
      1. `gpqa_diamond.json` (198 PhD STEM MCQ, 4-option shuffled A..D)
      2. `ifeval.json` (541 instruction-following prompts, deterministic constraint checks)
      3. `mmlu_pro_full.json` + stratified `mmlu_pro_1000.json` (10-option A..J)
      4. `hmmt_feb_2025.json` (30 Olympiad math items)
      5. `humaneval_plus.json` (164 EvalPlus Python items)
      6. `mbpp_plus.json` (378 EvalPlus Python items)
      7. `livecodebench_lite.json` (deduplicated competitive programming test..test6)
      + `tier1_manifest.json`
  - `data/eval_suites/frontier_t3/`:
      8. `simpleqa.json` + `simpleqa_500.json` (OpenAI SimpleQA factuality)
      9. `arena_hard_v01.json` (500 Arena-Hard-Auto v0.1 prompts)
     10. `mt_bench.json` (80 multi-turn MT-Bench prompts)
     11. `hle.json` / `hle_text.json` (cais/hle if token accepted, else status record)
      + `tier3_manifest.json`

NEVER prints, logs, or commits any HuggingFace token.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

LETTERS = list("ABCDEFGHIJ")
DEFAULT_TOKEN = Path(r"C:\Users\chris\Desktop\Archives\axyndra-qgenesis\.research-state\.hf_axyndra_token.txt")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, obj: Any) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    return {
        "file": str(path),
        "n": len(obj) if isinstance(obj, list) else None,
        "sha256": sha256_file(path),
    }


def load_hf_token() -> str | None:
    if DEFAULT_TOKEN.exists():
        tok = DEFAULT_TOKEN.read_text(encoding="utf-8").strip()
        if tok.startswith("hf_"):
            return tok
    return None


def freeze_gpqa_diamond(t1_dir: Path, seed: int) -> dict[str, Any]:
    csv_path = t1_dir / "raw_gpqa_diamond.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing {csv_path}")
    rng = random.Random(seed)
    items: list[dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader):
            q = str(row.get("Question", "")).strip()
            correct = str(row.get("Correct Answer", "")).strip()
            wrongs = [
                str(row.get("Incorrect Answer 1", "")).strip(),
                str(row.get("Incorrect Answer 2", "")).strip(),
                str(row.get("Incorrect Answer 3", "")).strip(),
            ]
            if not q or not correct or any(not w for w in wrongs):
                continue
            opts = [correct] + wrongs
            order = [0, 1, 2, 3]
            rng.shuffle(order)
            choices = {LETTERS[i]: opts[order[i]] for i in range(4)}
            ans_letter = LETTERS[order.index(0)]
            items.append({
                "id": f"gpqa_d_{idx:03d}",
                "question": q,
                "choices": choices,
                "answer": ans_letter,
                "subdomain": str(row.get("Subdomain", "")).strip(),
                "high_level_domain": str(row.get("High-level domain", "")).strip(),
            })
    return write_json(t1_dir / "gpqa_diamond.json", items)


def freeze_ifeval(t1_dir: Path) -> dict[str, Any]:
    from datasets import load_dataset

    ds = load_dataset("google/IFEval", split="train")
    items = []
    for ex in ds:
        items.append({
            "key": int(ex["key"]),
            "prompt": str(ex["prompt"]),
            "instruction_id_list": list(ex["instruction_id_list"]),
            "kwargs": [dict(k) if isinstance(k, dict) else {} for k in ex["kwargs"]],
        })
    return write_json(t1_dir / "ifeval.json", items)


def freeze_mmlu_pro(t1_dir: Path, seed: int) -> dict[str, Any]:
    from datasets import load_dataset

    ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
    full: list[dict[str, Any]] = []
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ex in ds:
        rec = {
            "question_id": int(ex["question_id"]),
            "question": str(ex["question"]),
            "options": [str(o) for o in ex["options"]],
            "answer": str(ex["answer"]).strip().upper(),
            "category": str(ex.get("category", "unknown")),
        }
        full.append(rec)
        by_cat[rec["category"]].append(rec)

    full_info = write_json(t1_dir / "mmlu_pro_full.json", full)

    # Category-stratified 1,000-item slice
    rng = random.Random(seed)
    target = min(1000, len(full))
    allocs: list[tuple[float, str, list[dict[str, Any]], int]] = []
    for cat in sorted(by_cat.keys()):
        grp = list(by_cat[cat])
        rng.shuffle(grp)
        exact = target * len(grp) / float(len(full))
        take = int(exact)
        allocs.append((exact - take, cat, grp, take))
    used = sum(t for _, _, _, t in allocs)
    allocs.sort(key=lambda x: (-x[0], x[1]))
    sub: list[dict[str, Any]] = []
    for i, (_, _, grp, take) in enumerate(allocs):
        if i < (target - used) and take < len(grp):
            take += 1
        sub.extend(grp[:take])
    rng.shuffle(sub)
    sub_info = write_json(t1_dir / "mmlu_pro_1000.json", sub)
    return {"full": full_info, "stratified_1000": sub_info, "categories": dict(sorted(Counter(r["category"] for r in sub).items()))}


def freeze_hmmt_feb_2025(t1_dir: Path) -> dict[str, Any]:
    from datasets import load_dataset

    ds = load_dataset("MathArena/hmmt_feb_2025", split="train")
    items = []
    for idx, ex in enumerate(ds):
        items.append({
            "id": str(ex.get("problem_idx", idx)),
            "problem": str(ex.get("problem", "")).strip(),
            "answer": str(ex.get("answer", "")).strip(),
            "problem_type": ex.get("problem_type"),
        })
    return write_json(t1_dir / "hmmt_feb_2025.json", items)


def freeze_evalplus(t1_dir: Path) -> dict[str, Any]:
    from datasets import load_dataset

    he_ds = load_dataset("evalplus/humanevalplus", split="test")
    he_items = [
        {
            "task_id": str(ex["task_id"]),
            "prompt": str(ex["prompt"]),
            "canonical_solution": str(ex.get("canonical_solution", "")),
            "test": str(ex["test"]),
            "entry_point": str(ex["entry_point"]),
        }
        for ex in he_ds
    ]
    he_info = write_json(t1_dir / "humaneval_plus.json", he_items)

    mb_ds = load_dataset("evalplus/mbppplus", split="test")
    mb_items = [
        {
            "task_id": str(ex["task_id"]),
            "prompt": str(ex["prompt"]),
            "code": str(ex.get("code", "")),
            "test_list": list(ex.get("test_list") or []),
            "test": str(ex.get("test", "")),
            "test_imports": list(ex.get("test_imports") or []),
        }
        for ex in mb_ds
    ]
    mb_info = write_json(t1_dir / "mbpp_plus.json", mb_items)
    return {"humaneval_plus": he_info, "mbpp_plus": mb_info}


def freeze_livecodebench(t1_dir: Path) -> dict[str, Any]:
    from huggingface_hub import hf_hub_download

    seen: dict[str, dict[str, Any]] = {}
    files_loaded: dict[str, int] = {}
    for fn in ("test.jsonl", "test2.jsonl", "test3.jsonl", "test4.jsonl", "test5.jsonl", "test6.jsonl"):
        local_p = hf_hub_download(
            repo_id="livecodebench/code_generation_lite",
            filename=fn,
            repo_type="dataset",
        )
        cnt = 0
        with open(local_p, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                ex = json.loads(line)
                qid = str(ex["question_id"])
                cnt += 1
                seen[qid] = {
                    "question_id": qid,
                    "question_title": str(ex.get("question_title", "")),
                    "question_content": str(ex.get("question_content", "")),
                    "platform": str(ex.get("platform", "")),
                    "contest_date": str(ex.get("contest_date", "")),
                    "difficulty": str(ex.get("difficulty", "")),
                    "starter_code": str(ex.get("starter_code", "")),
                    "public_test_cases": ex.get("public_test_cases", "[]"),
                    "private_test_cases": ex.get("private_test_cases", ""),
                    "metadata": ex.get("metadata", "{}"),
                }
        files_loaded[fn] = cnt
    items = list(seen.values())
    info = write_json(t1_dir / "livecodebench_lite.json", items)
    info["files_loaded"] = files_loaded
    info["by_difficulty"] = dict(sorted(Counter(r["difficulty"] for r in items).items()))
    return info


def freeze_tier3(t3_dir: Path, seed: int) -> dict[str, Any]:
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download

    out: dict[str, Any] = {}

    # 1. SimpleQA
    csv_p = hf_hub_download(
        repo_id="basicv8vc/SimpleQA",
        filename="simple_qa_test_set.csv",
        repo_type="dataset",
    )
    sqa: list[dict[str, Any]] = []
    with open(csv_p, "r", encoding="utf-8", newline="") as f:
        for idx, row in enumerate(csv.DictReader(f)):
            sqa.append({
                "id": f"simpleqa_{idx:04d}",
                "problem": str(row.get("problem", "")).strip(),
                "answer": str(row.get("answer", "")).strip(),
                "metadata": str(row.get("metadata", "")).strip(),
            })
    out["simpleqa_full"] = write_json(t3_dir / "simpleqa.json", sqa)
    rng = random.Random(seed)
    sqa_500 = list(sqa)
    rng.shuffle(sqa_500)
    out["simpleqa_500"] = write_json(t3_dir / "simpleqa_500.json", sqa_500[: min(500, len(sqa_500))])

    # 2. Arena-Hard-Auto v0.1
    ah_ds = load_dataset("lmarena-ai/arena-hard-auto-v0.1", split="train")
    ah_items = [dict(ex) for ex in ah_ds]
    out["arena_hard_v01"] = write_json(t3_dir / "arena_hard_v01.json", ah_items)

    # 3. MT-Bench prompts
    mt_ds = load_dataset("HuggingFaceH4/mt_bench_prompts", split="train")
    mt_items = [dict(ex) for ex in mt_ds]
    out["mt_bench"] = write_json(t3_dir / "mt_bench.json", mt_items)

    # 4. HLE (gated=auto; try with saved HF token without ever logging it)
    tok = load_hf_token()
    try:
        import pyarrow.parquet as pq

        pq_p = hf_hub_download(
            repo_id="cais/hle",
            filename="data/test-00000-of-00001.parquet",
            repo_type="dataset",
            token=tok,
        )
        tbl = pq.read_table(pq_p)
        cols = [c for c in tbl.column_names if c != "image_preview"]
        rows = tbl.select(cols).to_pylist()
        text_only = [
            {
                "id": str(r.get("id", "")),
                "question": str(r.get("question", "")),
                "answer": str(r.get("answer", "")),
                "answer_type": str(r.get("answer_type", "")),
                "category": str(r.get("category", "")),
                "raw_subject": str(r.get("raw_subject", "")),
            }
            for r in rows
            if not r.get("image")
        ]
        meta_all = [
            {
                "id": str(r.get("id", "")),
                "has_image": bool(r.get("image")),
                "answer_type": str(r.get("answer_type", "")),
                "category": str(r.get("category", "")),
                "raw_subject": str(r.get("raw_subject", "")),
            }
            for r in rows
        ]
        out["hle"] = {
            "status": "downloaded",
            "n_total": len(rows),
            "text_only": write_json(t3_dir / "hle_text.json", text_only),
            "meta": write_json(t3_dir / "hle_meta.json", meta_all),
        }
    except Exception as exc:
        out["hle"] = {
            "status": "needs_1click_hf_accept",
            "url": "https://huggingface.co/datasets/cais/hle",
            "error_type": type(exc).__name__,
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data/eval_suites")
    ap.add_argument("--seed", type=int, default=20261224)
    args = ap.parse_args()

    t0 = time.perf_counter()
    root = Path(args.data_root)
    t1_dir = root / "frontier_t1"
    t3_dir = root / "frontier_t3"
    t1_dir.mkdir(parents=True, exist_ok=True)
    t3_dir.mkdir(parents=True, exist_ok=True)

    print("[T1] Freezing GPQA Diamond ...", flush=True)
    gpqa = freeze_gpqa_diamond(t1_dir, args.seed)
    print("[T1] Freezing IFEval ...", flush=True)
    ifeval = freeze_ifeval(t1_dir)
    print("[T1] Freezing MMLU-Pro ...", flush=True)
    mmlu_pro = freeze_mmlu_pro(t1_dir, args.seed)
    print("[T1] Freezing HMMT Feb 2025 ...", flush=True)
    hmmt = freeze_hmmt_feb_2025(t1_dir)
    print("[T1] Freezing EvalPlus (HumanEval+ / MBPP+) ...", flush=True)
    evp = freeze_evalplus(t1_dir)
    print("[T1] Freezing LiveCodeBench Lite ...", flush=True)
    lcb = freeze_livecodebench(t1_dir)

    t1_manifest = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seed": args.seed,
        "gpqa_diamond": gpqa,
        "ifeval": ifeval,
        "mmlu_pro": mmlu_pro,
        "hmmt_feb_2025": hmmt,
        "humaneval_plus": evp["humaneval_plus"],
        "mbpp_plus": evp["mbpp_plus"],
        "livecodebench_lite": lcb,
    }
    (t1_dir / "tier1_manifest.json").write_text(json.dumps(t1_manifest, indent=2), encoding="utf-8")

    print("[T3] Freezing SimpleQA / Arena-Hard / MT-Bench / HLE ...", flush=True)
    t3_info = freeze_tier3(t3_dir, args.seed)
    t3_manifest = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seed": args.seed,
        **t3_info,
    }
    (t3_dir / "tier3_manifest.json").write_text(json.dumps(t3_manifest, indent=2), encoding="utf-8")

    print(f"[DONE in {time.perf_counter()-t0:.1f}s]")
    print("T1 summary:", {k: (v.get("n") if isinstance(v, dict) and "n" in v else "dict") for k, v in t1_manifest.items() if isinstance(v, dict)})
    print("T3 summary:", {k: (v.get("status") or v.get("n")) for k, v in t3_info.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
