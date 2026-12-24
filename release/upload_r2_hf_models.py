"""Upload Axyndra-4B-R2 release models, figures, and Model Cards to HuggingFace Hub.

NEVER prints, echoes, or logs the HuggingFace token.

Usage:
  python release/upload_r2_hf_models.py --namespace Axyndra-Research --dry-run
  python release/upload_r2_hf_models.py --namespace Axyndra-Research --upload
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TOKEN_FILE = Path(r"C:\Users\chris\Desktop\Archives\axyndra-qgenesis\.research-state\.hf_axyndra_token.txt")

FIGURES = [
    "figures/axyndra_4b_r2_hero_card.png",
    "figures/paper9_lambda_inverted_u.png",
    "figures/paper9_r2_pareto_frontier.png",
]

UPLOAD_JOBS = [
    {
        "export_dir": "exports/Axyndra-4B-R2-Soup",
        "repo_name": "Axyndra-4B-R2",
        "card_file": "model_cards/Axyndra-4B-R2.md",
        "banner": "> **This repository hosts the flagship `Axyndra-4B-R2` (`Soup`: `0.5 × R2-Cat-L050 + 0.5 × R2-CatRLVR`)** — All-time Axyndra 4B record: **`933/1,200 (77.8%)`** Math (`MATH-500 85.2%`, `AIME24 46.7%`, `AMC23 85.0%`), **`1,488/2,311 (64.4%)`** Tier 1 (`MBPP+ 74.9%` record), `WT2 16K = 18.51`, `5.0×` less KL drift than standard SFT.\n\n",
    },
    {
        "export_dir": "exports/Axyndra-4B-R2-CatRLVR",
        "repo_name": "Axyndra-4B-R2-CatRLVR",
        "card_file": "model_cards/Axyndra-4B-R2.md",
        "banner": "> **This repository hosts `Axyndra-4B-R2-CatRLVR`** — Round-2 Catalyzed (`L075`) + 120u Adaptive-Budget Verifier RLVR: **`902/1,200 (75.2%)`** Math, **`1,478/2,311 (64.0%)`** Tier 1 (`GPQA 33.3%`, `MBPP+ 74.3%`, `HMMT25 10.0%`), plus concise **`think_2048 = 147/210 (70.0%)`** (`MATH-500 dev 73.3%`, `MBPP 88.0%`).\n\n",
    },
    {
        "export_dir": "exports/Axyndra-4B-R2-Cat-L050",
        "repo_name": "Axyndra-4B-R2-Cat-L050",
        "card_file": "model_cards/Axyndra-4B-R2.md",
        "banner": "> **This repository hosts `Axyndra-4B-R2-Cat-L050`** — Round-2 Continual Catalyzed SFT (`λ=0.50`, ZERO RLVR): **Tier 1 Champion `1,497/2,311 (64.8%)`** (`GPQA 34.3%` / `2.6×` Base, `MMLU-Pro 62.1%`, `IFEval 75.8%`, `MBPP+ 74.1%`), **`896/1,200 (74.7%)`** Math (`8K: 477/600 = 79.5%, MATH-500 85.2%`), lowest drift **`mean_kl = 0.0226`**, `WT2 16K = 18.49`.\n\n",
    },
]


def render_card(card_path: Path, repo_id: str, banner: str) -> str:
    txt = card_path.read_text(encoding="utf-8").replace("<REPO_ID>", repo_id)
    if banner and txt.startswith("---\n"):
        end_fm = txt.find("\n---\n", 4)
        if end_fm != -1:
            split_idx = end_fm + len("\n---\n")
            txt = txt[:split_idx] + "\n" + banner + txt[split_idx:].lstrip("\n")
    return txt


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--namespace", default="Axyndra-Research")
    ap.add_argument("--token-file", default=str(DEFAULT_TOKEN_FILE))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--upload", action="store_true")
    args = ap.parse_args()

    if not args.dry_run and not args.upload:
        print("[ERROR] Pass either --dry-run or --upload", file=sys.stderr)
        return 2

    # Validate all local inputs first
    for fig_rel in FIGURES:
        fp = ROOT / fig_rel
        assert fp.exists(), f"Missing figure: {fp}"
    for job in UPLOAD_JOBS:
        exp_dir = ROOT / job["export_dir"]
        card_p = ROOT / job["card_file"]
        assert exp_dir.is_dir(), f"Missing export dir: {exp_dir}"
        assert (exp_dir / "model.safetensors").exists(), f"Missing model.safetensors in {exp_dir}"
        assert (exp_dir / "config.json").exists(), f"Missing config.json in {exp_dir}"
        assert card_p.exists(), f"Missing card: {card_p}"
        repo_id = f"{args.namespace}/{job['repo_name']}"
        rendered = render_card(card_p, repo_id, job["banner"])
        print(f"[CHECK OK] {job['export_dir']} -> {repo_id} (card={len(rendered)} chars)")

    if args.dry_run:
        print(f"[DRY-RUN OK] All {len(UPLOAD_JOBS)} repos and {len(FIGURES)} figures validated.")
        return 0

    tok = os.environ.get("HF_TOKEN", "").strip()
    if not tok and args.token_file and Path(args.token_file).exists():
        tok = Path(args.token_file).read_text(encoding="utf-8").strip()
    if not tok.startswith("hf_"):
        print("[ERROR] Invalid or missing HuggingFace token.", file=sys.stderr)
        return 3

    from huggingface_hub import HfApi

    api = HfApi(token=tok)
    who = api.whoami()
    acct = who.get("name", "")
    orgs = {o.get("name") for o in who.get("orgs", [])}
    print(f"[HF_WHOAMI] authenticated as: {acct} (orgs={sorted(orgs)})", flush=True)
    if acct != args.namespace and args.namespace not in orgs:
        print(f"[ERROR] Token lacks access to namespace '{args.namespace}'", file=sys.stderr)
        return 4

    manifest = []
    t_all = time.perf_counter()
    for idx, job in enumerate(UPLOAD_JOBS, start=1):
        t0 = time.perf_counter()
        exp_dir = ROOT / job["export_dir"]
        repo_id = f"{args.namespace}/{job['repo_name']}"
        (exp_dir / "README.md").write_text(
            render_card(ROOT / job["card_file"], repo_id, job["banner"]),
            encoding="utf-8",
        )
        fig_dst = exp_dir / "figures"
        fig_dst.mkdir(parents=True, exist_ok=True)
        for fig_rel in FIGURES:
            shutil.copy2(ROOT / fig_rel, fig_dst / Path(fig_rel).name)

        print(f"[{idx}/{len(UPLOAD_JOBS)}] Creating/verifying repo: {repo_id}", flush=True)
        api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True, private=False)
        print(f"[{idx}/{len(UPLOAD_JOBS)}] Uploading {job['export_dir']} -> {repo_id} ...", flush=True)
        commit_info = api.upload_folder(
            folder_path=str(exp_dir),
            repo_id=repo_id,
            repo_type="model",
            commit_message="Upload Axyndra-4B-R2 release weights, Model Card, and Paper #9 charts",
            ignore_patterns=["*.tmp", "*.lock", "__pycache__/*"],
        )
        dt = round(time.perf_counter() - t0, 2)
        print(f"[{idx}/{len(UPLOAD_JOBS)}] DONE {repo_id} in {dt}s", flush=True)
        manifest.append({
            "repo_id": repo_id,
            "export_dir": job["export_dir"],
            "commit_url": str(getattr(commit_info, "commit_url", "")),
            "elapsed_sec": dt,
        })

    # Create/update HF Collection on Axyndra-Research
    col_title = "Axyndra-4B-R2 (Round-2 Catalyzed + RLVR + Soup)"
    try:
        cols = list(api.list_collections(owner=args.namespace))
        existing = next((c for c in cols if "Axyndra-4B-R2" in c.title), None)
        if existing is None:
            col = api.create_collection(
                title=col_title,
                namespace=args.namespace,
                description="Continual Catalyzed Finetuning, Adaptive-Budget Verifier RLVR, and Weight-Space Synergy (Paper #9).",
                private=False,
            )
            col_slug = col.slug
        else:
            col_slug = existing.slug
        for job in UPLOAD_JOBS:
            api.add_collection_item(
                collection_slug=col_slug,
                item_id=f"{args.namespace}/{job['repo_name']}",
                item_type="model",
                exists_ok=True,
            )
        print(f"[COLLECTION OK] {col_slug}", flush=True)
    except Exception as exc:
        print(f"[COLLECTION WARN] {exc}", flush=True)

    out_p = ROOT / "results" / "hf_r2_upload_manifest.json"
    out_p.write_text(
        json.dumps({"namespace": args.namespace, "elapsed_sec": round(time.perf_counter() - t_all, 2), "repos": manifest}, indent=2),
        encoding="utf-8",
    )
    print(f"[ALL DONE] Saved {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
