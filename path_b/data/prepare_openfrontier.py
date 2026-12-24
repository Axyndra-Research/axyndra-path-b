"""Download, filter, decontaminate, and split `aimar00/OpenFrontier-10K` for Round-2 continual learning.

Guarantees `overlap_count_after_filter == 0` under exact normalized text and 13-gram word overlap
against ALL prompts/problems in `data/eval_suites/*.json`. Produces a deterministic domain-stratified
split (`seed=20261224`) into:
  - `data/openfrontier10k_heldout_500.jsonl` (`n=500`, strictly sealed from training)
  - `data/openfrontier10k_train_clean.jsonl` (remaining decontaminated rows)
  - `data/openfrontier10k_manifest.json` (counts, drops, overlap audit, SHA-256 digests)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

_WS = re.compile(r"\s+")
_NON_ALNUM = re.compile(r"[^a-z0-9 ]+")


def norm_text(s: str) -> str:
    return _WS.sub(" ", _NON_ALNUM.sub(" ", s.lower())).strip()


def word_ngrams(s: str, n: int = 13) -> set[str]:
    toks = norm_text(s).split()
    if len(toks) < n:
        return set()
    return {" ".join(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class TextDecontaminator:
    def __init__(self, ngram_n: int = 13) -> None:
        self.ngram_n = ngram_n
        self.exact: set[str] = set()
        self.ngrams: set[str] = set()

    def register(self, text: str) -> None:
        nt = norm_text(text)
        if nt:
            self.exact.add(nt)
            self.ngrams.update(word_ngrams(nt, self.ngram_n))

    def is_contaminated(self, text: str) -> str | None:
        nt = norm_text(text)
        if not nt:
            return None
        if nt in self.exact:
            return "exact"
        if word_ngrams(nt, self.ngram_n) & self.ngrams:
            return "ngram_13"
        return None


def register_eval_suites(eval_dir: Path, decon: TextDecontaminator) -> dict[str, int]:
    registered: dict[str, int] = {}
    for jp in sorted(eval_dir.glob("*.json")):
        if "manifest" in jp.name:
            continue
        data = json.loads(jp.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            continue
        cnt = 0
        for row in data:
            if not isinstance(row, dict):
                continue
            txt = str(row.get("problem") or row.get("prompt") or "").strip()
            if txt:
                decon.register(txt)
                cnt += 1
        registered[jp.name] = cnt
    # Also register Q14 sealed split_manifest if present on host
    sm = Path(r"c:\Users\chris\Desktop\Archives\axyndra-qgenesis\configs\q14\eval\split_manifest.json")
    if sm.exists():
        man = json.loads(sm.read_text(encoding="utf-8"))
        mcnt = 0
        for part in ("confirmation_items", "dev_items"):
            for it in man.get(part, []):
                for val in (it.get("prompt"), (it.get("metadata") or {}).get("question"), (it.get("metadata") or {}).get("problem")):
                    if val and str(val).strip():
                        decon.register(str(val).strip())
                        mcnt += 1
        registered["q14_split_manifest.json"] = mcnt
    return registered


def stratified_split(rows: list[dict[str, Any]], heldout_n: int, seed: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rng = random.Random(seed)
    by_dom: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_dom[str(r.get("domain", "unknown"))].append(r)

    total = len(rows)
    assert heldout_n < total, f"heldout_n={heldout_n} must be < total={total}"
    heldout: list[dict[str, Any]] = []
    train: list[dict[str, Any]] = []
    allocs: list[tuple[float, str, list[dict[str, Any]], int]] = []
    for dom in sorted(by_dom.keys()):
        grp = list(by_dom[dom])
        rng.shuffle(grp)
        exact = heldout_n * len(grp) / float(total)
        take = int(exact)
        allocs.append((exact - take, dom, grp, take))
    used = sum(t for _, _, _, t in allocs)
    allocs.sort(key=lambda x: (-x[0], x[1]))
    for i, (_, _, grp, take) in enumerate(allocs):
        if i < (heldout_n - used) and take < len(grp):
            take += 1
        heldout.extend(grp[:take])
        train.extend(grp[take:])
    rng.shuffle(train)
    rng.shuffle(heldout)
    return train, heldout


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--heldout-n", type=int, default=500)
    ap.add_argument("--seed", type=int, default=20261224)
    args = ap.parse_args()

    t0 = time.perf_counter()
    data_root = Path(args.data_root)
    eval_dir = data_root / "eval_suites"
    decon = TextDecontaminator(ngram_n=13)
    reg_counts = register_eval_suites(eval_dir, decon)
    print(f"[OF10K] Registered eval suites: {reg_counts}", flush=True)

    from datasets import load_dataset

    ds = load_dataset("aimar00/OpenFrontier-10K", "default", split="train")
    raw_n = len(ds)
    dropped: Counter[str] = Counter()
    clean: list[dict[str, Any]] = []

    for ex in ds:
        if ex.get("verified") is not True:
            dropped["unverified"] += 1
            continue
        prompt = str(ex.get("prompt") or "").strip()
        solution = str(ex.get("solution") or "").strip()
        reasoning = str(ex.get("reasoning") or "").strip()
        if not prompt or not solution:
            dropped["empty_prompt_or_solution"] += 1
            continue
        reason = decon.is_contaminated(prompt)
        if reason is not None:
            dropped[f"contam_{reason}"] += 1
            continue
        asst = f"<think>\n{reasoning}\n</think>\n{solution}" if reasoning else f"<think>\n</think>\n{solution}"
        clean.append({
            "id": str(ex.get("id", "")),
            "domain": str(ex.get("domain", "unknown")),
            "source": str(ex.get("source", "")),
            "model": str(ex.get("model", "")),
            "difficulty": str(ex.get("difficulty", "")),
            "output_tokens": int(ex.get("output_tokens") or 0),
            "user": prompt,
            "assistant": asst,
        })

    overlap_after = sum(1 for r in clean if decon.is_contaminated(r["user"]) is not None)
    assert overlap_after == 0, f"Decontamination failed: overlap_after={overlap_after}"

    train_rows, heldout_rows = stratified_split(clean, heldout_n=args.heldout_n, seed=args.seed)
    assert not (set(r["id"] for r in train_rows) & set(r["id"] for r in heldout_rows))

    train_p = data_root / "openfrontier10k_train_clean.jsonl"
    held_p = data_root / "openfrontier10k_heldout_500.jsonl"
    train_p.write_text("\n".join(json.dumps(r) for r in train_rows) + "\n", encoding="utf-8")
    held_p.write_text("\n".join(json.dumps(r) for r in heldout_rows) + "\n", encoding="utf-8")

    manifest = {
        "dataset": "aimar00/OpenFrontier-10K",
        "config": "default",
        "split": "train",
        "seed": args.seed,
        "raw_n": raw_n,
        "clean_n": len(clean),
        "dropped": dict(sorted(dropped.items())),
        "eval_suites_registered": reg_counts,
        "overlap_count_after_filter": overlap_after,
        "train": {
            "n": len(train_rows),
            "jsonl": str(train_p),
            "sha256": sha256_file(train_p),
            "by_domain": dict(sorted(Counter(r["domain"] for r in train_rows).items())),
            "by_model": dict(sorted(Counter(r["model"] for r in train_rows).items())),
        },
        "heldout": {
            "n": len(heldout_rows),
            "jsonl": str(held_p),
            "sha256": sha256_file(held_p),
            "by_domain": dict(sorted(Counter(r["domain"] for r in heldout_rows).items())),
        },
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    mp = data_root / "openfrontier10k_manifest.json"
    mp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("[OF10K DONE]", json.dumps(manifest, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
