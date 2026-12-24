"""Atomically push polished bespoke Model Cards, 300-DPI assets, and HF Collections.

Reads token from --token-file (default: .research-state/.hf_axyndra_token.txt).
NEVER prints, logs, or commits the token.

Usage:
  python release/push_model_cards.py --only Axyndra-35B-A3B-R1-LoRA
  python release/push_model_cards.py --all --collections
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TOKEN = Path(r"C:\Users\chris\Desktop\Archives\axyndra-qgenesis\.research-state\.hf_axyndra_token.txt")

CARDS = {
    "Axyndra-4B-R1": (
        "model_cards/Axyndra-4B-R1.md",
        [
            "figures/axyndra_4b_hero_launch_card.png",
            "figures/axyndra_4b_family_vs_base.png",
        ],
    ),
    "Axyndra-4B-R1-CatRLVR": (
        "model_cards/Axyndra-4B-R1-CatRLVR.md",
        [
            "figures/axyndra_catalyzed_breakthrough_card.png",
            "figures/axyndra_4b_family_vs_base.png",
        ],
    ),
    "Axyndra-4B-R1-Catalyzed": (
        "model_cards/Axyndra-4B-R1-Catalyzed.md",
        [
            "figures/axyndra_catalyzed_breakthrough_card.png",
        ],
    ),
    "Axyndra-4B-R1-Soup": (
        "model_cards/Axyndra-4B-R1-Soup.md",
        [
            "figures/axyndra_4b_family_vs_base.png",
        ],
    ),
    "Axyndra-14B-R1": (
        "model_cards/Axyndra-14B-R1.md",
        [
            "figures/axyndra_14b_vs_base.png",
        ],
    ),
    "Axyndra-35B-A3B-R1-LoRA": (
        "model_cards/Axyndra-35B-A3B-R1-LoRA.md",
        [
            "figures/axyndra_35b_vs_base.png",
        ],
    ),
}

COLLECTIONS = [
    (
        "Axyndra Path B — 4B Frontier Reasoning",
        "Consumer-hardware 4B reasoning models trained for $0 cloud spend that beat untouched Qwen3-14B (3.5× larger) on MATH-500, AIME 2024/2025, and AMC 2023. Paper #8 DOI: 10.5281/zenodo.25585237.",
        [
            ("Axyndra-4B-R1", "Flagship 4B-RLVR: 86.2% MATH-500, 40.0% AIME25, 50.0% AIME24, -35.8% tok, PPL 19.82"),
            ("Axyndra-4B-R1-CatRLVR", "4096 Cliff Breaker: 26.7% AIME24 @ 4096 record, 85.0% AMC23 @ 8192"),
            ("Axyndra-4B-R1-Catalyzed", "Pure Catalyzed SFT (arXiv:2612.34081): 53.3% AIME24 & 59/100 Olympiad records"),
            ("Axyndra-4B-R1-Soup", "50/50 BF16 Soup: 85.7% HumanEval @ 2048, lowest 8192 MATH truncs (38/500)"),
        ],
    ),
    (
        "Axyndra Path B — Scale-Up & Research",
        "14B scale-up winning all 8/8 confirmation cells plus honest Qwen4-35B-A3B-FP8 regime-boundary research adapter. Paper #8 DOI: 10.5281/zenodo.25585237.",
        [
            ("Axyndra-14B-R1", "86.8% MATH-500, 85.0% AMC23, WT2 PPL 13.74 (-12.5%), 8/8 wins vs Base 14B"),
            ("Axyndra-35B-A3B-R1-LoRA", "Honest regime-boundary PEFT adapter on Qwen4-35B-A3B-FP8 (PPL -7.0%, MBPP 96%)"),
        ],
    ),
]


def load_token(token_file: str) -> str:
    tok = os.environ.get("HF_TOKEN", "").strip()
    if tok:
        return tok
    p = Path(token_file) if token_file else DEFAULT_TOKEN
    if p.exists():
        tok = p.read_text(encoding="utf-8").strip()
        if tok:
            return tok
    raise RuntimeError("Missing HuggingFace token.")


def sync_collections(api: HfApi, namespace: str) -> None:
    existing = {c.title: c for c in api.list_collections(owner=namespace)}
    for title, desc, items in COLLECTIONS:
        if title in existing:
            col = existing[title]
            print(f"[COLLECTION_EXISTS] {col.slug} -> https://huggingface.co/collections/{col.slug}", flush=True)
        else:
            col = api.create_collection(title=title, namespace=namespace, description=desc, private=False)
            print(f"[COLLECTION_CREATED] {col.slug} -> https://huggingface.co/collections/{col.slug}", flush=True)
        present = {it.item_id for it in (getattr(col, "items", None) or [])}
        for repo_name, note in items:
            rid = f"{namespace}/{repo_name}"
            if rid in present:
                continue
            api.add_collection_item(
                collection_slug=col.slug,
                item_id=rid,
                item_type="model",
                note=note,
                exists_ok=True,
            )
            print(f"  + {rid}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--namespace", default="axyndra1")
    ap.add_argument("--token-file", default="")
    ap.add_argument("--collections", action="store_true")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--only", choices=sorted(CARDS.keys()))
    g.add_argument("--all", action="store_true")
    args = ap.parse_args()

    tok = load_token(args.token_file)
    api = HfApi(token=tok)
    who = api.whoami().get("name", "")
    print(f"[HF_WHOAMI] {who}", flush=True)

    targets = list(CARDS.keys()) if args.all else [args.only]
    for name in targets:
        card_rel, assets = CARDS[name]
        card_path = ROOT / card_rel
        assert card_path.exists(), f"Missing {card_path}"
        repo_id = f"{args.namespace}/{name}"
        ops = [CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=str(card_path))]
        for a in assets:
            apth = ROOT / a
            assert apth.exists(), f"Missing asset {apth}"
            ops.append(CommitOperationAdd(path_in_repo=f"assets/{apth.name}", path_or_fileobj=str(apth)))
        api.create_commit(
            repo_id=repo_id,
            repo_type="model",
            operations=ops,
            commit_message="Add model-index eval badges, callout blocks, and 300-DPI charts",
        )
        print(f"[CARD_OK] https://huggingface.co/{repo_id} ({len(assets)} assets)", flush=True)

    if args.collections:
        sync_collections(api, args.namespace)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
