"""Upload all 6 verified Path B v1.0.0 models to HuggingFace Hub (CPU-only).

NEVER prints, echoes, or logs the HuggingFace token.

Usage (on Spark inside container with HF_HUB_OFFLINE=0):
  python3 -u release/upload_hf_models.py --namespace axyndra1 --token-file /run/hf_token
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]

UPLOAD_JOBS = [
    {
        "export_dir": "exports/Axyndra-35B-A3B-R1-LoRA",
        "repo_name": "Axyndra-35B-A3B-R1-LoRA",
        "card_file": "model_cards/Axyndra-35B-A3B-R1-LoRA.md",
        "banner": "",
    },
    {
        "export_dir": "exports/Axyndra-4B-R1-RLVR",
        "repo_name": "Axyndra-4B-R1",
        "card_file": "model_cards/Axyndra-4B-R1.md",
        "banner": "> **This repository hosts `4B-RLVR` (Flagship `Axyndra-4B-R1`)** — `SFT1` (4.8k traces) + 120u Adaptive-Budget Thinking RLVR: `MATH-500 86.2%`, `AIME 2025 40.0%` (record), `AIME 2024 50.0%`, `WT2 PPL 19.82`.\n\n",
    },
    {
        "export_dir": "exports/Axyndra-4B-R1-CatRLVR",
        "repo_name": "Axyndra-4B-R1-CatRLVR",
        "card_file": "model_cards/Axyndra-4B-R1.md",
        "banner": "> **This repository hosts `4B-CatRLVR`** — Catalyzed Finetuning (`arXiv:2612.34081`, 4.8k traces) + 120u Adaptive-Budget Thinking RLVR: `4096` records (`AIME 2024 26.7%`, Olympiad `36/100`), `8192 AMC 2023 85.0%` (tied record), `WT2 PPL 22.98`.\n\n",
    },
    {
        "export_dir": "exports/Axyndra-4B-R1-Catalyzed",
        "repo_name": "Axyndra-4B-R1-Catalyzed",
        "card_file": "model_cards/Axyndra-4B-R1.md",
        "banner": "> **This repository hosts `4B-Catalyzed`** — pure Catalyzed Finetuning (`arXiv:2612.34081`, 4.8k traces, zero Anchor-KL, zero RLVR): `8192 AIME 2024 53.3%` (all-time 4B record) and Olympiad `59/100` (all-time 4B record), `WT2 PPL 23.02`.\n\n",
    },
    {
        "export_dir": "exports/Axyndra-4B-R1-Soup",
        "repo_name": "Axyndra-4B-R1-Soup",
        "card_file": "model_cards/Axyndra-4B-R1.md",
        "banner": "> **This repository hosts `4B-Soup`** — 50/50 BF16 weight-space average of `4B-RLVR` and `4B-CatRLVR`: best `think_2048` `HumanEval 85.7%` (30/35), lowest `8192 MATH-500` truncations (`38/500`, `86.0%`), `AIME 2024 50.0%`, `WT2 PPL 21.16`.\n\n",
    },
    {
        "export_dir": "exports/Axyndra-14B-R1-SFT",
        "repo_name": "Axyndra-14B-R1",
        "card_file": "model_cards/Axyndra-14B-R1.md",
        "banner": "",
    },
]


def render_model_card(card_path: Path, repo_id: str, banner: str) -> str:
    txt = card_path.read_text(encoding="utf-8").replace("<REPO_ID>", repo_id)
    if banner and txt.startswith("---\n"):
        end_fm = txt.find("\n---\n", 4)
        if end_fm != -1:
            split_idx = end_fm + len("\n---\n")
            txt = txt[:split_idx] + "\n" + banner + txt[split_idx:].lstrip("\n")
    return txt


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--namespace", required=True)
    ap.add_argument("--token-file", default="")
    args = ap.parse_args()

    if args.token_file:
        tok = Path(args.token_file).read_text(encoding="utf-8").strip()
    else:
        tok = os.environ.get("HF_TOKEN", "").strip()
    if not tok.startswith("hf_"):
        print("[ERROR] Invalid or missing HuggingFace token.", file=sys.stderr)
        return 2

    api = HfApi(token=tok)
    who = api.whoami()
    acct = who.get("name", "")
    print(f"[HF_WHOAMI] authenticated as: {acct}", flush=True)
    if acct != args.namespace:
        orgs = {o.get("name") for o in who.get("orgs", [])}
        if args.namespace not in orgs:
            print(f"[ERROR] Token does not match namespace '{args.namespace}' (user={acct}, orgs={sorted(orgs)})", file=sys.stderr)
            return 3

    manifest: list[dict] = []
    t_all = time.perf_counter()

    for idx, job in enumerate(UPLOAD_JOBS, start=1):
        t0 = time.perf_counter()
        exp_dir = ROOT / job["export_dir"]
        if not exp_dir.exists():
            print(f"[ERROR] Missing export dir: {exp_dir}", file=sys.stderr)
            return 4
        repo_id = f"{args.namespace}/{job['repo_name']}"
        card_txt = render_model_card(ROOT / job["card_file"], repo_id, job["banner"])
        readme_path = exp_dir / "README.md"
        readme_path.write_text(card_txt, encoding="utf-8")

        print(f"[{idx}/{len(UPLOAD_JOBS)}] Creating/verifying repo: {repo_id}", flush=True)
        api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True, private=False)

        print(f"[{idx}/{len(UPLOAD_JOBS)}] Uploading folder {job['export_dir']} -> {repo_id} ...", flush=True)
        commit_info = api.upload_folder(
            folder_path=str(exp_dir),
            repo_id=repo_id,
            repo_type="model",
            commit_message="Upload verified Path B v1.0.0 weights and Model Card",
            ignore_patterns=["*.tmp", "*.lock", "__pycache__/*"],
        )
        dt = round(time.perf_counter() - t0, 2)
        entry = {
            "repo_id": repo_id,
            "url": f"https://huggingface.co/{repo_id}",
            "export_dir": job["export_dir"],
            "commit_oid": getattr(commit_info, "oid", None) or str(commit_info),
            "elapsed_sec": dt,
        }
        manifest.append(entry)
        print(f"[UPLOAD_OK] {repo_id} ({dt}s) -> {entry['url']}", flush=True)

    out_path = ROOT / "results" / "hf_upload_manifest.json"
    out_path.write_text(
        json.dumps(
            {
                "namespace": args.namespace,
                "total_elapsed_sec": round(time.perf_counter() - t_all, 2),
                "models": manifest,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[ALL_HF_UPLOADS_OK] saved {out_path} ({len(manifest)} repos, {time.perf_counter()-t_all:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
