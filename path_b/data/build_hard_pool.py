"""Build frozen Path B evaluation suites + decontaminated hard training pool (`PB-E000D`).

Outputs:
  - `data/eval_suites/{math500_all,math500_dev_l35,aime2024,amc2023,gsm8k_dev,mbpp_dev,humaneval_dev}.json`
  - `data/eval_suites/eval_suites_manifest.json` (SHA-256 of every frozen eval file)
  - `data/path_b_hard_pool_v1.jsonl` (verified hard math + code + logic tasks)
  - `data/path_b_hard_pool_v1_manifest.json` (counts, SHA-256, `overlap_count_after_filter == 0` proof)
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

from path_b.data.decontaminate import DEFAULT_SPLIT_MANIFEST, DecontaminationRegistry, normalize_text
from path_b.models.guards import sha256_file
from path_b.verifiers.thinking_math import extract_last_boxed, normalize_latex_expr

REPO_ROOT = Path(__file__).resolve().parents[2]
PATH_A_POOL = Path(r"c:\Users\chris\Desktop\Axyndra Research\axyndra-path-a\data\expanded_rlvr_pool_v1.json")
EVAL_DIR = REPO_ROOT / "data" / "eval_suites"
OUT_POOL = REPO_ROOT / "data" / "path_b_hard_pool_v1.jsonl"
OUT_MANIFEST = REPO_ROOT / "data" / "path_b_hard_pool_v1_manifest.json"


def _write_json(path: Path, data: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return sha256_file(path)


def _load_first_available(candidates: list[tuple[str, str | None, str]]) -> tuple[Any, str]:
    from datasets import load_dataset

    last_err: Exception | None = None
    for repo, cfg, split in candidates:
        try:
            ds = load_dataset(repo, cfg, split=split) if cfg else load_dataset(repo, split=split)
            return ds, f"{repo}:{cfg or ''}:{split}"
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"Failed all dataset candidates {candidates}: {last_err}")


def _extract_short_math_gold(ans: Any) -> str:
    s = str(ans or "").strip()
    if not s:
        return ""
    if "\\boxed{" in s:
        box = extract_last_boxed(s)
        if box:
            s = box
    s = s.strip().strip("$").strip()
    # Reject proofs, essays, or multi-sentence non-verifiable targets
    if len(s) > 64 or "proof" in s.lower() or "show that" in s.lower() or "\n" in s:
        return ""
    if re.search(r"[a-zA-Z]{4,}", normalize_latex_expr(s).replace("sqrt", "")):
        return ""
    return s


def build_eval_suites(eval_dir: Path = EVAL_DIR) -> tuple[dict[str, str], DecontaminationRegistry]:
    """Download/cache all frozen Path B eval suites and return `(hashes, strict_registry)`."""
    from datasets import load_dataset

    eval_dir.mkdir(parents=True, exist_ok=True)
    hashes: dict[str, str] = {}
    reg = DecontaminationRegistry(ngram_size=13)

    # 1. Sealed split_manifest.json (1,609 confirmation_items + dev_items)
    if DEFAULT_SPLIT_MANIFEST.exists():
        man = json.loads(DEFAULT_SPLIT_MANIFEST.read_text(encoding="utf-8"))
        for part in ("confirmation_items", "dev_items"):
            for it in man.get(part, []):
                iid = str(it["item_id"]) if it.get("item_id") else None
                if it.get("benchmark") and it.get("metadata", {}).get("task_id") is not None:
                    reg.blocked_ids.add(f"{it['benchmark']}:{it['metadata']['task_id']}")
                reg.add_item(f"manifest:{part}", str(it.get("prompt", "")), item_id=iid)
                for key in ("question", "problem"):
                    v = it.get("metadata", {}).get(key)
                    if v:
                        reg.add_item(f"manifest:{part}:{key}", str(v))
    else:
        raise FileNotFoundError(f"Missing sealed split manifest: {DEFAULT_SPLIT_MANIFEST}")

    # 2. Full MATH-500 (500 items — ALL blocked from training; first 30 L3-L5 = Path A dev continuity)
    m500 = load_dataset("HuggingFaceH4/MATH-500", split="test")
    m500_rows: list[dict[str, Any]] = []
    m500_dev_l35: list[dict[str, Any]] = []
    for idx, ex in enumerate(m500):
        row = {
            "id": str(ex.get("unique_id") or f"math500:{idx}"),
            "problem": str(ex["problem"]),
            "answer": str(ex["answer"]),
            "level": str(ex.get("level", "")),
            "subject": str(ex.get("subject", "")),
        }
        m500_rows.append(row)
        reg.add_item("MATH-500", row["problem"], item_id=row["id"])
        lvl = re.search(r"(\d)", row["level"])
        if lvl and int(lvl.group(1)) >= 3 and len(m500_dev_l35) < 30:
            m500_dev_l35.append(row)
    hashes["math500_all.json"] = _write_json(eval_dir / "math500_all.json", m500_rows)
    hashes["math500_dev_l35.json"] = _write_json(eval_dir / "math500_dev_l35.json", m500_dev_l35)

    # 3. AIME 2024 (30 items — ALL blocked from training)
    aime24_ds, aime24_src = _load_first_available([
        ("HuggingFaceH4/aime_2024", None, "train"),
        ("Maxwell-Jia/AIME_2024", None, "train"),
        ("AI-MO/aimo-validation-aime", None, "train"),
    ])
    aime24_rows: list[dict[str, Any]] = []
    for idx, ex in enumerate(aime24_ds):
        prob = str(ex.get("problem") or ex.get("Problem") or ex.get("question") or "")
        ans = str(ex.get("answer") or ex.get("Answer") or "").strip()
        row = {"id": f"aime2024:{ex.get('id', ex.get('ID', idx))}", "problem": prob, "answer": ans, "source": aime24_src}
        aime24_rows.append(row)
        reg.add_item("AIME-2024", prob, item_id=row["id"])
    # Also block AIME 2025 if publicly available (best-effort)
    try:
        aime25_ds, _ = _load_first_available([
            ("opencompass/AIME2025", "AIME2025-I", "test"),
            ("math-ai/aime25", None, "test"),
        ])
        for idx, ex in enumerate(aime25_ds):
            prob = str(ex.get("question") or ex.get("problem") or "")
            reg.add_item("AIME-2025", prob, item_id=f"aime2025:{idx}")
    except Exception:
        pass
    hashes["aime2024.json"] = _write_json(eval_dir / "aime2024.json", aime24_rows)

    # 4. AMC 2023 (40 items — ALL blocked from training)
    amc23_ds, amc23_src = _load_first_available([
        ("math-ai/amc23", None, "test"),
        ("AI-MO/aimo-validation-amc", None, "train"),
    ])
    amc23_rows: list[dict[str, Any]] = []
    for idx, ex in enumerate(amc23_ds):
        prob = str(ex.get("question") or ex.get("problem") or "")
        ans = str(ex.get("answer") or "").strip()
        row = {"id": f"amc2023:{ex.get('id', idx)}", "problem": prob, "answer": ans, "source": amc23_src}
        amc23_rows.append(row)
        reg.add_item("AMC-2023", prob, item_id=row["id"])
    hashes["amc2023.json"] = _write_json(eval_dir / "amc2023.json", amc23_rows)

    # 5. GSM8K dev (50 items — test[:50], matching Path A dev slice)
    gsm = load_dataset("openai/gsm8k", "main", split="test")
    gsm_dev: list[dict[str, Any]] = []
    for i in range(min(50, len(gsm))):
        ex = gsm[i]
        m = re.search(r"####\s*(-?[\d,]+(?:\.\d+)?)", str(ex["answer"]))
        gold = m.group(1).replace(",", "") if m else ""
        gsm_dev.append({"id": f"gsm8k_test:{i}", "problem": str(ex["question"]), "answer": gold})
        reg.add_item("GSM8K-dev", str(ex["question"]), item_id=f"gsm8k_test:{i}")
    hashes["gsm8k_dev.json"] = _write_json(eval_dir / "gsm8k_dev.json", gsm_dev)

    # 6. MBPP sanitized dev (25 items — test[:25]) + block ALL MBPP test splits
    mbpp_test = load_dataset("google-research-datasets/mbpp", "sanitized", split="test")
    mbpp_dev: list[dict[str, Any]] = []
    for i, ex in enumerate(mbpp_test):
        tid = f"mbpp:{ex['task_id']}"
        reg.add_item("MBPP-test", str(ex.get("prompt", "")), item_id=tid)
        if i < 25:
            mbpp_dev.append({
                "id": tid,
                "prompt": str(ex["prompt"]),
                "test_list": list(ex["test_list"]),
                "setup_code": "\n".join(ex.get("test_imports", [])),
            })
    try:
        mbpp_full = load_dataset("google-research-datasets/mbpp", "full", split="test")
        for ex in mbpp_full:
            reg.add_item("MBPP-full-test", str(ex.get("text", "")), item_id=f"mbpp:{ex['task_id']}")
    except Exception:
        pass
    hashes["mbpp_dev.json"] = _write_json(eval_dir / "mbpp_dev.json", mbpp_dev)

    # 7. HumanEval ALL 164 blocked; first 35 = dev slice
    he = load_dataset("openai/openai_humaneval", split="test")
    he_dev: list[dict[str, Any]] = []
    for i, ex in enumerate(he):
        tid = str(ex["task_id"])
        reg.add_item("HumanEval", str(ex["prompt"]), item_id=tid)
        if ex.get("entry_point"):
            reg.blocked_ids.add(f"humaneval_ep:{ex['entry_point']}")
        if i < 35:
            he_dev.append({
                "id": tid,
                "prompt": str(ex["prompt"]),
                "canonical_solution": str(ex.get("canonical_solution", "")),
                "test": str(ex["test"]),
                "entry_point": str(ex["entry_point"]),
            })
    hashes["humaneval_dev.json"] = _write_json(eval_dir / "humaneval_dev.json", he_dev)

    manifest = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "files_sha256": hashes,
        "registry_summary": reg.summary(),
        "counts": {
            "math500_all": len(m500_rows),
            "math500_dev_l35": len(m500_dev_l35),
            "aime2024": len(aime24_rows),
            "amc2023": len(amc23_rows),
            "gsm8k_dev": len(gsm_dev),
            "mbpp_dev": len(mbpp_dev),
            "humaneval_dev": len(he_dev),
        },
        "sources": {"aime2024": aime24_src, "amc2023": amc23_src},
    }
    _write_json(eval_dir / "eval_suites_manifest.json", manifest)
    print("[EVAL SUITES OK]", json.dumps(manifest["counts"]))
    return hashes, reg


def build_hard_pool(
    reg: DecontaminationRegistry,
    *,
    numina_target: int = 10000,
    code_target: int = 2500,
    seed: int = 20261222,
) -> dict[str, Any]:
    """Assemble decontaminated `path_b_hard_pool_v1.jsonl`."""
    from datasets import load_dataset

    rng = random.Random(seed)
    seen_texts: set[str] = set()
    kept: list[dict[str, Any]] = []
    dropped_contam: Counter[str] = Counter()
    dropped_dup = 0

    def try_add(row: dict[str, Any], dedup_text: str) -> bool:
        nonlocal dropped_dup
        hit, reason = reg.is_contaminated(dedup_text, item_id=row.get("task_id"))
        if hit:
            dropped_contam[reason] += 1
            return False
        norm = normalize_text(dedup_text)
        if not norm or norm in seen_texts:
            dropped_dup += 1
            return False
        seen_texts.add(norm)
        kept.append(row)
        return True

    # Source 1: Verified Path A expanded pool (9,146 tasks)
    if PATH_A_POOL.exists():
        pa_rows = json.loads(PATH_A_POOL.read_text(encoding="utf-8"))
        for r in pa_rows:
            body = str(r.get("prompt_user", ""))
            # Strip Path A's wrapper prefix for cleaner dedup matching
            core = body.split("\n\n", 1)[1] if "\n\n" in body else body
            try_add(
                {
                    "task_id": f"pa:{r['task_id']}",
                    "domain": str(r["domain"]),
                    "source": "path_a_v1",
                    "problem": core,
                    "gold": str(r.get("gold", "")),
                    "extra": dict(r.get("extra", {})),
                },
                core,
            )
    print(f"[SRC 1 path_a_v1] kept={len(kept)} contam={dict(dropped_contam)} dup={dropped_dup}")

    # Source 2: Hard competition math (NuminaMath-1.5 streaming to stay fast & light)
    numina_added = 0
    numina_source_used = ""
    preferred_sources = {"olympiads", "amc_aime", "math", "aops_forum", "cn_k12"}
    for repo, split in [("AI-MO/NuminaMath-1.5", "train"), ("AI-MO/NuminaMath-CoT", "train")]:
        try:
            ds_stream = load_dataset(repo, split=split, streaming=True)
            numina_source_used = repo
            scanned = 0
            for ex in ds_stream:
                scanned += 1
                if numina_added >= numina_target or scanned >= 120000:
                    break
                src_tag = str(ex.get("source", "")).lower()
                if src_tag and src_tag not in preferred_sources:
                    continue
                prob = str(ex.get("problem", "")).strip()
                if len(prob) < 35 or len(prob) > 2000:
                    continue
                if "prove that" in prob.lower() or "show that" in prob.lower():
                    continue
                gold = _extract_short_math_gold(ex.get("answer") or ex.get("solution") or "")
                if not gold:
                    continue
                ok = try_add(
                    {
                        "task_id": f"numina:{scanned}",
                        "domain": "hard_math",
                        "source": f"{repo}:{src_tag or 'unknown'}",
                        "problem": prob,
                        "gold": gold,
                        "extra": {"style": "boxed", "orig_source": src_tag},
                    },
                    prob,
                )
                if ok:
                    numina_added += 1
            if numina_added > 0:
                break
        except Exception as exc:
            print(f"[WARN] Numina source {repo} failed: {exc}")
    print(f"[SRC 2 {numina_source_used}] added={numina_added} total={len(kept)} contam={dict(dropped_contam)}")

    # Source 3: Algorithmic Python coding (MBPP-clean / LeetCodeDataset / CodeContests-like)
    code_added = 0
    code_source_used = ""
    for repo, split in [
        ("newfacade/LeetCodeDataset", "train"),
        ("greengerong/leetcode", "train"),
    ]:
        try:
            ds_code = load_dataset(repo, split=split)
            code_source_used = repo
            idxs = list(range(len(ds_code)))
            rng.shuffle(idxs)
            for i in idxs:
                if code_added >= code_target:
                    break
                ex = ds_code[i]
                prompt = str(ex.get("problem_description") or ex.get("content") or ex.get("prompt") or "").strip()
                starter = str(ex.get("starter_code") or "").strip()
                test_code = str(ex.get("test") or "").strip()
                entry_point = str(ex.get("entry_point") or "").strip()
                if len(prompt) < 30 or not test_code:
                    continue
                if "humaneval_ep:" + entry_point in reg.blocked_ids:
                    dropped_contam["blocked_id"] += 1
                    continue
                ok = try_add(
                    {
                        "task_id": f"leetcode:{ex.get('task_id', i)}",
                        "domain": "algo_code",
                        "source": repo,
                        "problem": prompt,
                        "gold": "",
                        "extra": {
                            "starter_code": starter,
                            "entry_point": entry_point,
                            "test_code": test_code,
                            "difficulty": str(ex.get("difficulty", "")),
                        },
                    },
                    prompt,
                )
                if ok:
                    code_added += 1
            if code_added > 0:
                break
        except Exception as exc:
            print(f"[WARN] Code source {repo} failed: {exc}")
    print(f"[SRC 3 {code_source_used}] added={code_added} total={len(kept)}")

    # Final independent decontamination audit over EVERY kept item
    overlap_after = 0
    for row in kept:
        hit, _ = reg.is_contaminated(row["problem"], item_id=row["task_id"])
        if hit:
            overlap_after += 1
    assert overlap_after == 0, f"FATAL: {overlap_after} overlaps remained after decontamination!"

    OUT_POOL.parent.mkdir(parents=True, exist_ok=True)
    with OUT_POOL.open("w", encoding="utf-8") as f:
        for row in kept:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    domain_counts = Counter(r["domain"] for r in kept)
    manifest = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "pool_path": str(OUT_POOL),
        "pool_sha256": sha256_file(OUT_POOL),
        "total_tasks": len(kept),
        "domain_counts": dict(domain_counts),
        "numina_source": numina_source_used,
        "code_source": code_source_used,
        "dropped_contaminated": dict(dropped_contam),
        "dropped_duplicates": dropped_dup,
        "overlap_count_after_filter": overlap_after,
        "registry_summary": reg.summary(),
    }
    _write_json(OUT_MANIFEST, manifest)
    print("[HARD POOL OK]", json.dumps(manifest, indent=2))
    return manifest


def main() -> int:
    t0 = time.perf_counter()
    _, reg = build_eval_suites(EVAL_DIR)
    build_hard_pool(reg)
    print(f"[PB-E000D DONE] elapsed={time.perf_counter() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
