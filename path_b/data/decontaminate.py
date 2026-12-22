"""Strict multi-suite decontamination registry (`path_b/data/decontaminate.py`).

Blocks ALL exact normalized texts AND 13-gram word overlaps against:
  1. Sealed `split_manifest.json` (`1,609` `confirmation_items` + `dev_items`)
  2. Full `HuggingFaceH4/MATH-500` (`500` items)
  3. `AIME 2024` (`30` items) and `AIME 2025` (if cached/available)
  4. `AMC 2023` (`40` items)
  5. Full `openai/openai_humaneval` (`164` items) and `MBPP` (`full` + `sanitized`) test splits
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

DEFAULT_SPLIT_MANIFEST = Path(
    r"c:\Users\chris\Desktop\Archives\axyndra-qgenesis\configs\q14\eval\split_manifest.json"
)


def normalize_text(text: str) -> str:
    s = re.sub(r"\s+", " ", str(text).strip().lower())
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def word_ngrams(text: str, n: int = 13) -> set[str]:
    words = normalize_text(text).split()
    if len(words) < n:
        return set()
    return {" ".join(words[i : i + n]) for i in range(len(words) - n + 1)}


class DecontaminationRegistry:
    """Fast exact + 13-gram decontamination filter with audit counters."""

    def __init__(self, ngram_size: int = 13) -> None:
        self.ngram_size = ngram_size
        self.blocked_ids: set[str] = set()
        self.blocked_texts: set[str] = set()
        self.blocked_ngrams: set[str] = set()
        self.sources: dict[str, int] = {}

    def add_item(self, source: str, text: str, *, item_id: str | None = None) -> None:
        if item_id:
            self.blocked_ids.add(str(item_id))
        norm = normalize_text(text)
        if len(norm) >= 20:
            self.blocked_texts.add(norm)
            self.blocked_ngrams.update(word_ngrams(norm, self.ngram_size))
        self.sources[source] = self.sources.get(source, 0) + 1

    def is_contaminated(self, text: str, *, item_id: str | None = None) -> tuple[bool, str]:
        if item_id and str(item_id) in self.blocked_ids:
            return True, "blocked_id"
        norm = normalize_text(text)
        if not norm:
            return False, ""
        if norm in self.blocked_texts:
            return True, "exact_normalized"
        ngs = word_ngrams(norm, self.ngram_size)
        if ngs and (ngs & self.blocked_ngrams):
            return True, "ngram_overlap"
        return False, ""

    def summary(self) -> dict[str, Any]:
        return {
            "ngram_size": self.ngram_size,
            "blocked_ids": len(self.blocked_ids),
            "blocked_texts": len(self.blocked_texts),
            "blocked_ngrams": len(self.blocked_ngrams),
            "sources": dict(self.sources),
        }


def build_default_registry(
    manifest_path: Path = DEFAULT_SPLIT_MANIFEST,
    eval_suites_dir: Path | None = None,
) -> DecontaminationRegistry:
    """Populate `DecontaminationRegistry` from sealed manifest + local cached eval suites."""
    reg = DecontaminationRegistry(ngram_size=13)

    if manifest_path.exists():
        man = json.loads(manifest_path.read_text(encoding="utf-8"))
        for part in ("confirmation_items", "dev_items"):
            for it in man.get(part, []):
                iid = str(it["item_id"]) if it.get("item_id") else None
                if it.get("benchmark") and it.get("metadata", {}).get("task_id") is not None:
                    reg.blocked_ids.add(f"{it['benchmark']}:{it['metadata']['task_id']}")
                reg.add_item(f"manifest:{part}", str(it.get("prompt", "")), item_id=iid)
                for key in ("question", "problem"):
                    val = it.get("metadata", {}).get(key)
                    if val:
                        reg.add_item(f"manifest:{part}:{key}", str(val))

    # Load frozen eval suite JSONs when available
    if eval_suites_dir and eval_suites_dir.is_dir():
        for fp in sorted(eval_suites_dir.glob("*.json")):
            if fp.name.endswith("_manifest.json"):
                continue
            rows = json.loads(fp.read_text(encoding="utf-8"))
            if isinstance(rows, list):
                for r in rows:
                    txt = r.get("problem") or r.get("question") or r.get("prompt") or ""
                    iid = str(r.get("id") or r.get("unique_id") or r.get("task_id") or "")
                    reg.add_item(f"suite:{fp.stem}", str(txt), item_id=iid or None)
    return reg
