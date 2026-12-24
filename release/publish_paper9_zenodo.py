"""Publish Paper #9 PDF + LaTeX source bundle to Zenodo via official REST API.

NEVER prints token contents.

Usage:
  python release/publish_paper9_zenodo.py --dry-run
  python release/publish_paper9_zenodo.py --publish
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

PDF_NAME = "Axyndra_Paper9_Continual_Catalyzed_Finetuning_Weight_Space_Synergy.pdf"
TAR_NAME = "paper9-arxiv-submission.tar.gz"


def load_token() -> str:
    tok = os.environ.get("ZENODO_TOKEN", "").strip()
    if tok:
        return tok
    if QGENESIS_TOKEN_PATH.exists():
        tok = QGENESIS_TOKEN_PATH.read_text(encoding="utf-8").strip()
        if tok:
            return tok
    raise RuntimeError("No Zenodo token found.")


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


def upload_file_bucket(bucket_url: str, local_path: Path, remote_name: str, token: str, retries: int = 3) -> dict:
    import time
    url = f"{bucket_url}/{remote_name}"
    payload = local_path.read_bytes()
    for attempt in range(1, retries + 1):
        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Authorization": f"Bearer {token}", "Content-Type": "application/octet-stream"},
            method="PUT",
        )
        try:
            with urllib.request.urlopen(req, timeout=240) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            if exc.code in (500, 502, 503, 504) and attempt < retries:
                print(f"[WARN] HTTP {exc.code} uploading {remote_name} (attempt {attempt}/{retries}), retrying...", flush=True)
                time.sleep(5 * attempt)
                continue
            raise RuntimeError(f"Zenodo upload {remote_name} -> HTTP {exc.code}: {body}") from exc
    raise RuntimeError(f"Exhausted retries uploading {remote_name}")


METADATA = {
    "title": (
        "Continual Catalyzed Finetuning and Weight-Space Synergy: "
        "A Universal lambda=0.75 Optimum and Super-Additive Model Souping for Consumer-Hardware Reasoning Models"
    ),
    "upload_type": "publication",
    "publication_type": "preprint",
    "description": (
        "Building on Axyndra Path B v1.0 (Paper #8), we study Continual Catalyzed Finetuning (arXiv:2612.34081) "
        "using strictly 13-gram decontaminated OpenFrontier-10K traces (9,525 train / 500 held-out, overlap=0) "
        "at $0.00 cloud spend on consumer GPUs (RTX 4090, Spark RTX 3090, Spark GB10). We report four key findings: "
        "(1) a universal lambda=0.75 inverted-U optimum across both dense Qwen3-4B reasoning (think_2048: 148/210) "
        "and sparse FP8 MoE Qwen4-35B-A3B-FP8 VLM desktop GUI grounding (ScreenSpot-Pro dev300: 38.33%, ScreenSpot-v2 "
        "Desktop: 96.11%, 3-for-3 retention gate pass); (2) a sharp loss-capability dissociation in an exact matched "
        "lambda=0.75 control (standard SFT collapses to 740/1,200 despite lower NLL 1.21 vs 1.36, whereas Catalyzed "
        "sweeps 8/8 cells at 899/1,200, +159/+13.3 pp, -57.1% KL drift); (3) stackable Adaptive-Budget GRPO RLVR "
        "(Axyndra-4B-R2-CatRLVR: 902/1,200, Tier 1 1,478/2,311, held-out mean KL=0.000589); and (4) super-additive "
        "weight-space synergy via an equal FP32 linear soup (Axyndra-4B-R2 = 0.5*R2-Cat-L050 + 0.5*R2-CatRLVR), which "
        "beats BOTH parents on BOTH budgets (4K: 451 vs 419/436; 8K: 482 vs 477/466), setting all-time Axyndra 4B "
        "records of 933/1,200 (77.8%; MATH-500 85.2%, AMC 2023 85.0%, AIME 2024 46.7%) and 1,488/2,311 (64.4%, "
        "MBPP+ 74.9% record) with 5.0x less KL drift than standard SFT and improved WT2 16K PPL (18.51 vs 18.62)."
    ),
    "creators": [{"name": "Aleman, Christopher", "affiliation": "Axyndra Research"}],
    "access_right": "open",
    "license": "cc-by-4.0",
    "keywords": [
        "large language models",
        "continual learning",
        "catalyzed finetuning",
        "model soups",
        "RLVR",
        "GRPO",
        "reasoning",
        "consumer hardware",
        "GUI grounding",
    ],
    "notes": (
        "Companion HuggingFace org: https://huggingface.co/Axyndra-Research. "
        "Models: Axyndra-4B-R2, Axyndra-4B-R2-CatRLVR, Axyndra-4B-R2-Cat-L050."
    ),
}


def main() -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--dry-run", action="store_true")
    g.add_argument("--publish", action="store_true")
    ap.add_argument("--deposition-id", type=int, default=0, help="Reuse existing draft deposition id")
    args = ap.parse_args()

    pdf_path = ROOT / "paper9" / "main.pdf"
    tar_path = ROOT / "paper9" / "arxiv-submission.tar.gz"
    assert pdf_path.exists(), f"Missing {pdf_path}"
    assert tar_path.exists(), f"Missing {tar_path}"

    print(f"[INFO] PDF: {pdf_path} ({pdf_path.stat().st_size:,} bytes)")
    print(f"[INFO] TAR: {tar_path} ({tar_path.stat().st_size:,} bytes)")
    if args.dry_run:
        tok_ok = bool(os.environ.get("ZENODO_TOKEN", "").strip()) or QGENESIS_TOKEN_PATH.exists()
        print(f"[DRY-RUN] Token available: {tok_ok}")
        return 0

    token = load_token()
    if args.deposition_id > 0:
        dep_id = args.deposition_id
        dep = api_json("GET", f"{API_BASE}/deposit/depositions/{dep_id}", token, None)
        print(f"[INFO] Reusing Zenodo draft deposition id={dep_id}", flush=True)
    else:
        dep = api_json("POST", f"{API_BASE}/deposit/depositions", token, {})
        dep_id = dep["id"]
        print(f"[INFO] Created Zenodo draft deposition id={dep_id}", flush=True)
    bucket_url = dep["links"]["bucket"]
    existing_files = {f.get("filename") for f in (dep.get("files") or [])}

    api_json("PUT", f"{API_BASE}/deposit/depositions/{dep_id}", token, {"metadata": METADATA})
    if PDF_NAME not in existing_files:
        upload_file_bucket(bucket_url, pdf_path, PDF_NAME, token)
        print(f"[INFO] Uploaded {PDF_NAME}", flush=True)
    else:
        print(f"[INFO] {PDF_NAME} already in deposition {dep_id}", flush=True)
    if TAR_NAME not in existing_files:
        upload_file_bucket(bucket_url, tar_path, TAR_NAME, token)
        print(f"[INFO] Uploaded {TAR_NAME}", flush=True)
    else:
        print(f"[INFO] {TAR_NAME} already in deposition {dep_id}", flush=True)

    pub = api_json("POST", f"{API_BASE}/deposit/depositions/{dep_id}/actions/publish", token, None)
    doi = pub.get("doi") or pub.get("metadata", {}).get("doi")
    record_url = pub.get("links", {}).get("record_html") or f"https://zenodo.org/records/{dep_id}"
    result = {
        "paper": "Paper #9",
        "title": METADATA["title"],
        "deposition_id": dep_id,
        "doi": doi,
        "doi_url": f"https://doi.org/{doi}" if doi else "",
        "record_url": record_url,
        "pdf_file": PDF_NAME,
        "source_bundle": TAR_NAME,
    }
    out_p = ROOT / "results" / "paper9_zenodo.json"
    out_p.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("[ZENODO_PUBLISH_OK]", json.dumps(result, indent=2), flush=True)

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
