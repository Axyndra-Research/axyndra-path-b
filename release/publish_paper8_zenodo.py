"""Publish Paper #8 PDF + LaTeX source bundle to Zenodo via official REST API.

Reads the Zenodo Personal Access Token (scopes: `deposit:write`, `deposit:actions`) from:
  1. `ZENODO_TOKEN` environment variable, or
  2. `C:\\Users\\chris\\Desktop\\Archives\\axyndra-qgenesis\\.research-state\\.zenodo_token`

NEVER prints token contents.

Usage:
  python release/publish_paper8_zenodo.py --dry-run
  python release/publish_paper8_zenodo.py --publish
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
QGENESIS_TOKEN_PATH = Path(r"C:\Users\chris\Desktop\Archives\axyndra-qgenesis\.research-state\.zenodo_token")
QGENESIS_PUBS_PATH = Path(r"C:\Users\chris\Desktop\Archives\axyndra-qgenesis\.research-state\zenodo_publications.json")
API_BASE = "https://zenodo.org/api"

PDF_NAME = "Axyndra_Paper8_PathB_Overthinking_Cliff_Catalyzed_RLVR.pdf"
TAR_NAME = "paper8-arxiv-submission.tar.gz"


def load_token() -> str:
    tok = os.environ.get("ZENODO_TOKEN", "").strip()
    if tok:
        return tok
    if QGENESIS_TOKEN_PATH.exists():
        tok = QGENESIS_TOKEN_PATH.read_text(encoding="utf-8").strip()
        if tok:
            return tok
    raise RuntimeError(
        "No Zenodo token found. Set ZENODO_TOKEN or configure .research-state/.zenodo_token."
    )


def api_json(method: str, url: str, token: str, payload: dict | None = None) -> dict:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Authorization": f"Bearer {token}"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw) if raw.strip() else {}
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Zenodo API {method} {url} -> HTTP {exc.code}: {body}") from exc


def upload_file_bucket(bucket_url: str, local_path: Path, remote_name: str, token: str) -> dict:
    url = f"{bucket_url}/{remote_name}"
    data = local_path.read_bytes()
    req = urllib.request.Request(
        url,
        data=data,
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/octet-stream",
        },
        method="PUT",
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Zenodo upload {remote_name} -> HTTP {exc.code}: {body}") from exc


METADATA = {
    "title": (
        "Breaking the Overthinking Cliff on Consumer Hardware: "
        "Concise-R1 Distillation, Catalyzed Finetuning, and Adaptive-Budget Thinking RLVR"
    ),
    "upload_type": "publication",
    "publication_type": "preprint",
    "description": (
        "Axyndra Path B eliminates the reasoning overthinking cliff at practical consumer-hardware "
        "token budgets (2,048-4,096 tokens) with zero cloud spend ($0.00) on RTX 4090, RTX 3090, and "
        "DGX Spark GB10. Using 4,800-9,738 strictly 13-gram decontaminated, programmatically verified "
        "concise DeepSeek-R1 <think> traces (p50=1,403 tokens) and 120 updates of memory-lean "
        "decoupled chunked Adaptive-Budget Thinking DAPO/GRPO RLVR (10.61 GiB peak VRAM), our Qwen3-4B "
        "models achieve a full weight-class jump, beating untouched Qwen3-14B (3.5x larger) on all 4/4 "
        "confirmation suites (MATH-500 n=500, AIME 2025 n=30, AIME 2024 n=30, AMC 2023 n=40) at both "
        "4096 and 8192 budgets. In a matched 2x2 factorial ablation on identical 4,800 traces, Catalyzed "
        "Finetuning (arXiv:2612.34081; zero Anchor-KL, zero RLVR) lifts AIME 2024 from 10/30 (33.3%) "
        "to 16/30 (53.3%, +20.0 pp) and combined 8192 Olympiad score from 51/100 to 59/100 with 1.66x "
        "plasticity. Stacking RLVR onto the Catalyzed checkpoint (4B-CatRLVR) sets 4096 4B records "
        "(AIME 2024 8/30 = 26.7%, Olympiad 36/100) while monotonically improving chat retention "
        "(NLL 2.374->2.358) and tying 8192 AMC 2023 (34/40 = 85.0%). A 50/50 BF16 weight-space model "
        "soup (4B-Soup) reaches best think_2048 HumanEval (30/35 = 85.7%), lowest 8192 MATH-500 "
        "truncations (38/500, 86.0%), and WT2 PPL 21.16 (-17.1% vs base 25.53). Scaling to Qwen3-14B "
        "(Axyndra-14B-R1-SFT) improves all 8/8 confirmation cells (MATH-500 8192: 412->434/500 = 86.8%, "
        "-27.8% tok; AMC 2023: 25->34/40 = 85.0%; WT2 PPL: 15.70->13.74). Honest negative results "
        "(Qwen4-35B-A3B-FP8 off-policy conciseness boundary and ARC-AGI-1 dev 0/16 exact solves despite "
        "+12.4 pp cell accuracy) are reported in full."
    ),
    "creators": [
        {
            "name": "Aleman, Christopher",
            "affiliation": "Axyndra Research",
        }
    ],
    "access_right": "open",
    "license": "cc-by-4.0",
    "keywords": [
        "large language models",
        "reasoning",
        "catalyzed finetuning",
        "RLVR",
        "GRPO",
        "DAPO",
        "model soups",
        "consumer hardware",
        "MATH-500",
        "AIME",
    ],
    "notes": (
        "Companion repository: https://github.com/Axyndra-Research/axyndra-path-b (v1.0.0). "
        "Prior paper: Axyndra Paper #7 (DOI: 10.5281/zenodo.25538007)."
    ),
}


def main() -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--dry-run", action="store_true")
    g.add_argument("--publish", action="store_true")
    args = ap.parse_args()

    pdf_path = ROOT / "paper8" / "main.pdf"
    tar_path = ROOT / "paper8" / "arxiv-submission.tar.gz"
    assert pdf_path.exists(), f"Missing {pdf_path}"
    assert tar_path.exists(), f"Missing {tar_path}"

    print(f"[INFO] PDF: {pdf_path} ({pdf_path.stat().st_size:,} bytes)")
    print(f"[INFO] TAR: {tar_path} ({tar_path.stat().st_size:,} bytes)")
    print(f"[INFO] Title: {METADATA['title']}")

    if args.dry_run:
        tok_ok = bool(os.environ.get("ZENODO_TOKEN", "").strip()) or QGENESIS_TOKEN_PATH.exists()
        print(f"[DRY-RUN] Token available: {tok_ok}")
        print("[DRY-RUN] Metadata keys:", sorted(METADATA.keys()))
        return 0

    token = load_token()
    dep = api_json("POST", f"{API_BASE}/deposit/depositions", token, {})
    dep_id = dep["id"]
    bucket_url = dep["links"]["bucket"]
    print(f"[INFO] Created Zenodo draft deposition id={dep_id}")

    api_json("PUT", f"{API_BASE}/deposit/depositions/{dep_id}", token, {"metadata": METADATA})
    upload_file_bucket(bucket_url, pdf_path, PDF_NAME, token)
    print(f"[INFO] Uploaded {PDF_NAME}")
    upload_file_bucket(bucket_url, tar_path, TAR_NAME, token)
    print(f"[INFO] Uploaded {TAR_NAME}")

    pub = api_json("POST", f"{API_BASE}/deposit/depositions/{dep_id}/actions/publish", token, None)
    doi = pub.get("doi") or pub.get("metadata", {}).get("doi")
    record_url = pub.get("links", {}).get("record_html") or f"https://zenodo.org/records/{dep_id}"
    result = {
        "paper": "Paper #8",
        "title": METADATA["title"],
        "deposition_id": dep_id,
        "doi": doi,
        "doi_url": f"https://doi.org/{doi}" if doi else "",
        "record_url": record_url,
        "pdf_file": PDF_NAME,
        "source_bundle": TAR_NAME,
    }
    out_p = ROOT / "results" / "paper8_zenodo.json"
    out_p.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("[ZENODO_PUBLISH_OK]", json.dumps(result, indent=2))

    if QGENESIS_PUBS_PATH.exists():
        try:
            pubs = json.loads(QGENESIS_PUBS_PATH.read_text(encoding="utf-8"))
            if isinstance(pubs, list):
                pubs.append(result)
            elif isinstance(pubs, dict) and "publications" in pubs and isinstance(pubs["publications"], list):
                pubs["publications"].append(result)
            QGENESIS_PUBS_PATH.write_text(json.dumps(pubs, indent=2), encoding="utf-8")
        except Exception as exc:
            print(f"[WARN] Could not append to {QGENESIS_PUBS_PATH}: {exc}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
