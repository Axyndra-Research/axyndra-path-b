"""Standalone zero-wrapper BF16 HuggingFace exporter for Path B LoRA checkpoints."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from path_b.models.guards import sha256_file
from path_b.train.lora import (
    LoRALinear,
    inject_lora,
    load_lora_checkpoint,
    merge_lora_weights,
    unwrap_merged_lora,
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--scale", type=float, default=1.0)
    args = ap.parse_args()

    t0 = time.perf_counter()
    dtype = getattr(torch, args.dtype)
    tok = AutoTokenizer.from_pretrained(args.base_model)
    m = AutoModelForCausalLM.from_pretrained(args.base_model, dtype=dtype, device_map="cpu")
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    sample = next(iter(ck["adapters"].values()))
    mods, names = inject_lora(m, r=int(sample["r"]), alpha=float(sample["alpha"]))
    meta = load_lora_checkpoint(args.ckpt, mods, names)
    n_merged = merge_lora_weights(m, mods, strict=True, scale=args.scale)
    n_unwrapped = unwrap_merged_lora(m)
    rem = sum(1 for x in m.modules() if isinstance(x, LoRALinear))
    assert rem == 0, f"Expected 0 remaining wrappers, got {rem}"
    out_p = Path(args.out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    m.save_pretrained(out_p, safe_serialization=True)
    tok.save_pretrained(out_p)
    info = {
        "base_model": args.base_model,
        "ckpt": args.ckpt,
        "out_dir": str(out_p),
        "n_merged": n_merged,
        "scale": float(args.scale),
        "n_unwrapped": n_unwrapped,
        "remaining_wrappers": rem,
        "ckpt_meta": meta,
        "safetensors_sha256": {sf.name: sha256_file(sf) for sf in sorted(out_p.glob("*.safetensors"))},
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (out_p / "axyndra_export_meta.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print("[PATH_B_EXPORT_OK]", json.dumps(info, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
