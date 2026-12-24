"""Atomically push polished bespoke Model Cards + embedded 300-DPI assets to HuggingFace.

Reads token from --token-file (default: .research-state/.hf_axyndra_token.txt).
NEVER prints, logs, or commits the token.

Usage:
  python release/push_model_cards.py --only Axyndra-35B-A3B-R1-LoRA
  python release/push_model_cards.py --all
"""

from __future__ import annotations

import argparse
import os
import sys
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--namespace", default="axyndra1")
    ap.add_argument("--token-file", default="")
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
        ops = [
            CommitOperationAdd(
                path_in_repo="README.md",
                path_or_fileobj=str(card_path),
            )
        ]
        for a in assets:
            apth = ROOT / a
            assert apth.exists(), f"Missing asset {apth}"
            ops.append(
                CommitOperationAdd(
                    path_in_repo=f"assets/{apth.name}",
                    path_or_fileobj=str(apth),
                )
            )
        api.create_commit(
            repo_id=repo_id,
            repo_type="model",
            operations=ops,
            commit_message="Polish Model Card with full verified tables, quickstart, and 300-DPI charts",
        )
        print(f"[CARD_OK] https://huggingface.co/{repo_id} ({len(assets)} assets)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
