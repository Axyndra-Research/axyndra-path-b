"""Single-Load Multi-lambda Frontier Evaluator for `Qwen4-35B-A3B-FP8` PEFT LoRAs.

Reuses `DualLoRALinear` and `run_frontier_eval_phase` from `path_b.train` so scores,
prompts, chat retention KL, and WikiText-2 PPL are 100% apples-to-apples with
`PB-E005-BASE-35B-GB10.json` and `PB-E005-SFT-35B-EVAL.json`.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch

from path_b.models.guards import assert_gpu_name, reset_peak_vram, seed_everything
from path_b.train.catalyzed_qwen4_sft import DualLoRALinear, branch_frobenius, set_phase
from path_b.train.qwen4_sft_eval import eval_qwen4_chat_retention, run_frontier_eval_phase


def _attach_task_lora(model: Any, adapter_dir: Path) -> list[DualLoRALinear]:
    from safetensors.torch import load_file as load_sf

    cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    st = load_sf(str(adapter_dir / "adapter_model.safetensors"))
    r = int(cfg["r"])
    alpha = float(cfg["lora_alpha"])
    prefix = "base_model.model."
    module_names = sorted(
        {
            k[len(prefix) : -len(".lora_A.weight")]
            for k in st
            if k.startswith(prefix) and k.endswith(".lora_A.weight")
        }
    )
    wrapped: list[DualLoRALinear] = []
    for full_name in module_names:
        parent_name = full_name.rsplit(".", 1)[0] if "." in full_name else ""
        leaf = full_name.rsplit(".", 1)[-1]
        parent = model.get_submodule(parent_name) if parent_name else model
        base_mod = getattr(parent, leaf)
        dl = DualLoRALinear(base_mod, cat_r=0, cat_alpha=0.0, task_r=r, task_alpha=alpha)
        with torch.no_grad():
            dl.task_A.copy_(
                st[f"{prefix}{full_name}.lora_A.weight"].to(device=dl.task_A.device, dtype=dl.task_A.dtype)
            )
            dl.task_B.copy_(
                st[f"{prefix}{full_name}.lora_B.weight"].to(device=dl.task_B.device, dtype=dl.task_B.dtype)
            )
        dl.set_phase("base")
        setattr(parent, leaf, dl)
        wrapped.append(dl)
    assert len(wrapped) > 0, f"No LoRA layers loaded from {adapter_dir}"
    return wrapped


def main() -> int:
    ap = argparse.ArgumentParser(description="Single-load multi-lambda frontier eval for Qwen4-35B-A3B-FP8 LoRAs")
    ap.add_argument("--run-prefix", required=True)
    ap.add_argument("--model", default="Qwen/Qwen4-35B-A3B-FP8")
    ap.add_argument("--expected-gpu", default="GB10")
    ap.add_argument("--adapter-dir", required=True)
    ap.add_argument("--lambdas", default="0.75,0.5")
    ap.add_argument("--arms", default="nothink_512,think_2048,think_4096")
    ap.add_argument("--eval-dir", default="data/eval_suites")
    ap.add_argument("--wt-json", default="data/wikitext2_test_paragraphs.json")
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--seed", type=int, default=20261224)
    args = ap.parse_args()

    t0 = time.perf_counter()
    seed_everything(args.seed)
    gpu_info = assert_gpu_name(args.expected_gpu, 0)
    reset_peak_vram(0)

    from transformers import AutoModelForImageTextToText, AutoTokenizer

    lambdas = [float(x.strip()) for x in args.lambdas.split(",") if x.strip()]
    assert lambdas, "At least one lambda is required"
    selected_arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    eval_dir = Path(args.eval_dir)
    suites_data: dict[str, list[dict[str, Any]]] = {}
    for sn in ("math500_dev_l35", "aime2024", "amc2023", "gsm8k_dev", "mbpp_dev", "humaneval_dev"):
        fp = eval_dir / f"{sn}.json"
        if fp.exists():
            suites_data[sn] = json.loads(fp.read_text(encoding="utf-8"))
    assert suites_data, f"No eval suites found in {eval_dir}"
    wt_p = Path(args.wt_json) if args.wt_json else None

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, trust_remote_code=True, device_map="cuda:0"
    )
    adapter_dir = Path(args.adapter_dir)
    wrapped = _attach_task_lora(model, adapter_dir)
    model.eval()
    print(
        f"[{args.run_prefix}] GPU={gpu_info['name']} | loaded {len(wrapped)} LoRA layers from {adapter_dir}",
        flush=True,
    )

    set_phase(wrapped, "base")
    base_ret, base_logits_cache = eval_qwen4_chat_retention(model, tok, None)
    print(f"[{args.run_prefix}] BASE chat_retention={base_ret}", flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for lam in lambdas:
        if lam == 0.0:
            set_phase(wrapped, "base")
            tag = "BASE"
            dw = 0.0
        else:
            set_phase(wrapped, "transplant", transplant_lambda=lam)
            tag = f"L{int(round(lam * 100)):03d}"
            dw = branch_frobenius(wrapped, "task") * lam
        run_id = f"{args.run_prefix}-{tag}"
        res = run_frontier_eval_phase(
            model,
            tok,
            suites_data,
            selected_arms,
            base_logits_cache,
            run_id=run_id,
            model_name=args.model,
            gpu_info=gpu_info,
            dw=dw,
            wt_json_path=wt_p,
            extra={
                "adapter_dir": str(adapter_dir),
                "transplant_lambda": lam,
                "n_lora_layers": len(wrapped),
            },
        )
        out_p = out_dir / f"{run_id}.json"
        out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
        arm_parts = []
        for arm_name, ad in res.get("arms", {}).items():
            c = sum(s["correct"] for s in ad["suites"].values())
            n = sum(s["n"] for s in ad["suites"].values())
            arm_parts.append(f"{arm_name}={c}/{n} ({100.0 * c / max(1, n):.1f}%)")
        print(f"[{run_id} DONE] {' | '.join(arm_parts)} -> {out_p}", flush=True)

    print(f"[{args.run_prefix} ALL DONE] elapsed={time.perf_counter()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
