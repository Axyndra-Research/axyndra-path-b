"""Linear Weight-Space Model Soup Merger for Safetensors Checkpoints.

Computes `alpha * model_a + (1 - alpha) * model_b` in FP32 and casts back to
`model_a`'s tensor dtype for all floating-point tensors across matching single or
sharded `.safetensors` files. Copies non-safetensors metadata/tokenizer files from
`model_a` and writes `axyndra_soup_meta.json` (plus optional `--out-meta`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path
from typing import Any


def sha256_file(path: Path, chunk_bytes: int = 16 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description="Linear weight-space model soup for safetensors checkpoints")
    ap.add_argument("--model-a", required=True)
    ap.add_argument("--model-b", required=True)
    ap.add_argument("--alpha", type=float, default=0.5, help="Weight for model-a (1-alpha for model-b)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--out-meta", default="")
    args = ap.parse_args()

    t0 = time.perf_counter()
    import torch
    from safetensors.torch import load_file, save_file

    dir_a = Path(args.model_a)
    dir_b = Path(args.model_b)
    out_dir = Path(args.out_dir)
    assert dir_a.is_dir(), f"Missing model-a dir: {dir_a}"
    assert dir_b.is_dir(), f"Missing model-b dir: {dir_b}"
    alpha = float(args.alpha)
    beta = 1.0 - alpha

    sf_a = sorted(p.name for p in dir_a.glob("*.safetensors"))
    sf_b = sorted(p.name for p in dir_b.glob("*.safetensors"))
    assert sf_a, f"No .safetensors files in {dir_a}"
    assert sf_a == sf_b, f"Safetensors shard mismatch: {sf_a} vs {sf_b}"

    out_dir.mkdir(parents=True, exist_ok=True)
    n_tensors = 0
    n_merged_float = 0
    n_copied_nonfloat = 0
    shas: dict[str, str] = {}

    for fname in sf_a:
        print(f"[model_soup] Merging {fname} (alpha={alpha}, beta={beta}) ...", flush=True)
        sd_a = load_file(str(dir_a / fname), device="cpu")
        sd_b = load_file(str(dir_b / fname), device="cpu")
        assert set(sd_a.keys()) == set(sd_b.keys()), (
            f"Key mismatch in {fname}: "
            f"only_a={len(set(sd_a)-set(sd_b))}, only_b={len(set(sd_b)-set(sd_a))}"
        )
        merged: dict[str, torch.Tensor] = {}
        for k in sd_a:
            ta = sd_a[k]
            tb = sd_b[k]
            assert ta.shape == tb.shape, f"Shape mismatch for {k}: {ta.shape} vs {tb.shape}"
            if ta.is_floating_point():
                merged[k] = (alpha * ta.float() + beta * tb.float()).to(ta.dtype).contiguous()
                n_merged_float += 1
            else:
                merged[k] = ta.contiguous()
                n_copied_nonfloat += 1
            n_tensors += 1
        del sd_a, sd_b
        out_fp = out_dir / fname
        save_file(merged, str(out_fp), metadata={"format": "pt"})
        del merged
        shas[fname] = sha256_file(out_fp)
        print(f"[model_soup] Saved {out_fp} (sha256={shas[fname][:12]}...)", flush=True)

    copied_files: list[str] = []
    for p in sorted(dir_a.iterdir()):
        if p.is_file() and not p.name.endswith(".safetensors") and p.name != "axyndra_soup_meta.json":
            shutil.copy2(p, out_dir / p.name)
            copied_files.append(p.name)

    meta: dict[str, Any] = {
        "model_a": str(dir_a),
        "model_b": str(dir_b),
        "alpha": alpha,
        "beta": beta,
        "out_dir": str(out_dir),
        "n_shards": len(sf_a),
        "n_tensors": n_tensors,
        "n_merged_float": n_merged_float,
        "n_copied_nonfloat": n_copied_nonfloat,
        "safetensors_sha256": shas,
        "copied_files": copied_files,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    meta_txt = json.dumps(meta, indent=2)
    (out_dir / "axyndra_soup_meta.json").write_text(meta_txt, encoding="utf-8")
    if args.out_meta:
        mp = Path(args.out_meta)
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(meta_txt, encoding="utf-8")
    print(
        f"[model_soup DONE] tensors={n_tensors} (float={n_merged_float}, nonfloat={n_copied_nonfloat}) "
        f"elapsed={meta['elapsed_sec']}s -> {out_dir}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
