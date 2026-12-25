"""Colab A100-80GB apples-to-apples n=600 (4K + 8K = n=1,200) confirmation eval for PB-R2-CAT-14B.

Reuses `path_b.verifiers.thinking_math.verify_math_thinking` from `/content/repo` so grading is
100% bit-for-bit identical to PB-E006-CONFIRM-BASE-14B, PB-E006-CONFIRM-14B-SFT, and Axyndra-4B-R2.

Adapters in `<out-dir>/adapters/lam_0p75` and `lam_0p50` already have `lambda` baked into `lora_B`,
so they are applied with exact PEFT scale `lora_alpha / r`.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path("/content/repo")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from path_b.verifiers.thinking_math import verify_math_thinking  # noqa: E402

MODEL_NAME = "Qwen/Qwen3-14B"
STATUS_PATH = Path("/content/eval_status.txt")


def write_status(msg: str) -> None:
    ts = time.strftime("%H:%M:%S", time.gmtime())
    clean = " ".join(str(msg).replace("\r", " ").replace("\n", " ").split())
    line = f"[{ts}Z] {clean}"[:218]
    try:
        STATUS_PATH.parent.mkdir(parents=True, exist_ok=True)
        STATUS_PATH.write_text(line + "\n", encoding="utf-8")
    except Exception:
        pass
    print(f"EVAL_STATUS: {line}", flush=True)


def _extract_gold_answer(row: dict[str, Any]) -> str:
    import re as _re

    ans = str(row.get("answer") or "").strip()
    if ans:
        return ans
    sol = str(row.get("solution") or "").strip()
    if sol:
        m = list(_re.finditer(r"\\boxed\{([^{}]+)\}", sol))
        if m:
            return m[-1].group(1).strip()
        return sol
    return ""


def load_suites() -> dict[str, list[dict[str, Any]]]:
    from datasets import load_dataset

    specs = [
        ("math500_all", "HuggingFaceH4/MATH-500", "test", 500),
        ("aime2025", "math-ai/aime25", "test", 30),
        ("aime2024", "math-ai/aime24", "test", 30),
        ("amc2023", "math-ai/amc23", "test", 40),
    ]
    suites: dict[str, list[dict[str, Any]]] = {}
    for name, repo, split, exp_n in specs:
        ds = load_dataset(repo, split=split)
        rows: list[dict[str, Any]] = []
        for idx, row in enumerate(ds):
            prob = str(row.get("problem") or row.get("question") or "").strip()
            ans = _extract_gold_answer(row)
            rid = str(row.get("unique_id") or row.get("id") or f"{name}_{idx}")
            if prob and ans:
                rows.append({"id": rid, "problem": prob, "answer": ans})
        assert len(rows) == exp_n, f"Suite {name} ({repo}) loaded {len(rows)} rows, expected {exp_n}"
        suites[name] = rows
    print("[SUITES]", {k: len(v) for k, v in suites.items()}, flush=True)
    return suites


def format_math_prompt(tokenizer: Any, problem: str) -> str:
    msg = f"Solve step by step and put your final answer inside \\boxed{{...}}.\n\n{problem}"
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": msg}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True,
    )


def lam_tag(lam: float) -> str:
    return f"lam_0p{int(round(lam * 100)):02d}" if lam < 1.0 else "lam_1p00"


def lam_label(lam: float) -> str:
    return f"L{int(round(lam * 100)):03d}"


def score_suite(
    suite_rows: list[dict[str, Any]],
    outputs: list[str],
    tok_lens: list[int],
    *,
    tokenizer: Any,
    max_new_tokens: int,
    gen_sec: float,
) -> dict[str, Any]:
    items: list[dict[str, Any]] = []
    correct = 0
    truncated_n = 0
    total_tok = 0
    think_tok = 0
    closed_n = 0
    for row, txt, n_tok in zip(suite_rows, outputs, tok_lens):
        trunc = n_tok >= max_new_tokens
        res = verify_math_thinking(
            txt,
            row["answer"],
            style="boxed",
            tokenizer=tokenizer,
            expect_thinking=True,
            max_tokens_budget=max_new_tokens,
            truncated=trunc,
        )
        res["id"] = row["id"]
        res["n_gen_tokens"] = n_tok
        items.append(res)
        if res.get("correct"):
            correct += 1
        if trunc:
            truncated_n += 1
        total_tok += int(n_tok)
        think_tok += int(res.get("think_tokens", 0))
        if res.get("has_closed_think"):
            closed_n += 1
    n = len(suite_rows)
    return {
        "n": n,
        "correct": correct,
        "acc": round(correct / max(1, n), 5),
        "truncated": truncated_n,
        "trunc_rate": round(truncated_n / max(1, n), 5),
        "total_tokens": total_tok,
        "mean_tokens": round(total_tok / max(1, n), 1),
        "mean_think_tokens": round(think_tok / max(1, n), 1),
        "closed_think_rate": round(closed_n / max(1, n), 5),
        "gen_sec": round(gen_sec, 2),
        "tok_per_s": round(total_tok / max(1e-6, gen_sec), 2),
        "items": items,
    }


def merge_peft_inplace(model: Any, adapter_dir: Path) -> int:
    from safetensors.torch import load_file

    cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    st = load_file(str(adapter_dir / "adapter_model.safetensors"))
    scale = float(cfg["lora_alpha"]) / float(cfg["r"])
    prefix = "base_model.model."
    mod_names = sorted({
        k[len(prefix) : -len(".lora_A.weight")]
        for k in st
        if k.startswith(prefix) and k.endswith(".lora_A.weight")
    })
    assert len(mod_names) > 0, f"No LoRA keys found in {adapter_dir}"
    with torch.no_grad():
        for name in mod_names:
            mod = model.get_submodule(name)
            dev = mod.weight.device
            A = st[f"{prefix}{name}.lora_A.weight"].to(device=dev, dtype=torch.float32)
            B = st[f"{prefix}{name}.lora_B.weight"].to(device=dev, dtype=torch.float32)
            delta = (B @ A) * scale
            mod.weight.data.copy_((mod.weight.data.float() + delta).to(mod.weight.dtype))
    return len(mod_names)


@torch.no_grad()
def generate_hf_adaptive(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    *,
    max_new_tokens: int,
    init_bs: int,
) -> tuple[list[str], list[int], float]:
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id

    outs: list[str] = []
    lens: list[int] = []
    bs = init_bs
    idx = 0
    t0 = time.perf_counter()
    while idx < len(prompts):
        chunk = prompts[idx : idx + bs]
        try:
            enc = tokenizer(chunk, return_tensors="pt", padding=True, truncation=False).to("cuda:0")
            in_len = int(enc["input_ids"].shape[1])
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=pad_id,
                eos_token_id=eos_id,
            )
            for i in range(len(chunk)):
                g_list = gen[i, in_len:].tolist()
                cut = len(g_list)
                for k, tid in enumerate(g_list):
                    if tid == eos_id or tid == pad_id:
                        cut = k
                        break
                kept = g_list[:cut]
                lens.append(len(kept))
                outs.append(tokenizer.decode(kept, skip_special_tokens=True))
            del enc, gen
            idx += len(chunk)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            if bs <= 1:
                raise
            bs = max(1, bs // 2)
            print(f"[HF OOM] Halving batch size -> {bs} at idx={idx}", flush=True)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    tokenizer.padding_side = orig_side
    return outs, lens, dt


def run_with_vllm(
    out_dir: Path,
    adapters_dir: Path,
    suites: dict[str, list[dict[str, Any]]],
    tokenizer: Any,
    lambdas: list[float],
    arms: list[tuple[str, int]],
) -> list[Path]:
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    write_status("BACKEND=vllm loading Qwen3-14B BF16 enable_lora=True")
    llm = LLM(
        model=MODEL_NAME,
        dtype="bfloat16",
        enable_lora=True,
        max_lora_rank=32,
        max_model_len=9216,
        gpu_memory_utilization=0.90,
        seed=20261224,
    )
    saved: list[Path] = []
    prompts_by_suite = {
        sname: [format_math_prompt(tokenizer, r["problem"]) for r in rows]
        for sname, rows in suites.items()
    }
    for l_idx, lam in enumerate(lambdas, start=1):
        t_lam = time.perf_counter()
        lbl = lam_label(lam)
        ad_dir = adapters_dir / lam_tag(lam)
        assert (ad_dir / "adapter_model.safetensors").exists(), f"Missing adapter: {ad_dir}"
        lora_req = LoRARequest(f"cat14b_{lbl}", l_idx, str(ad_dir))

        arm_results: dict[str, Any] = {}
        for arm_name, max_tok in arms:
            sp = SamplingParams(temperature=0.0, max_tokens=max_tok)
            s_out: dict[str, Any] = {}
            parts: list[str] = []
            for sname, rows in suites.items():
                t0 = time.perf_counter()
                res_list = llm.generate(prompts_by_suite[sname], sp, lora_request=lora_req, use_tqdm=False)
                dt = time.perf_counter() - t0
                outs = [r.outputs[0].text for r in res_list]
                lens = [len(r.outputs[0].token_ids) for r in res_list]
                sc = score_suite(rows, outs, lens, tokenizer=tokenizer, max_new_tokens=max_tok, gen_sec=dt)
                s_out[sname] = sc
                parts.append(f"{sname}={sc['correct']}/{sc['n']}")
                write_status(f"vllm {lbl} {max_tok} {sname}={sc['correct']}/{sc['n']} ({dt:.0f}s)")
            tot_c = sum(v["correct"] for v in s_out.values())
            tot_n = sum(v["n"] for v in s_out.values())
            arm_results[arm_name] = {
                "enable_thinking": True,
                "max_new_tokens": max_tok,
                "total_correct": tot_c,
                "total_n": tot_n,
                "acc": round(tot_c / max(1, tot_n), 5),
                "suites": s_out,
            }
            print(f"[{lbl} {arm_name}] {tot_c}/{tot_n} ({100*tot_c/tot_n:.2f}%) | {', '.join(parts)}", flush=True)

        comb_c = sum(v["total_correct"] for v in arm_results.values())
        comb_n = sum(v["total_n"] for v in arm_results.values())
        out_p = out_dir / f"PB-R2-CAT-14B-{lbl}-CONFIRM-N600.json"
        out_p.write_text(
            json.dumps(
                {
                    "run_id": f"PB-R2-CAT-14B-{lbl}-CONFIRM-N600",
                    "model": MODEL_NAME,
                    "adapter_dir": str(ad_dir),
                    "transplant_lambda": lam,
                    "backend": "vllm",
                    "quant": "bf16",
                    "combined_correct": comb_c,
                    "combined_n": comb_n,
                    "combined_acc": round(comb_c / max(1, comb_n), 5),
                    "elapsed_sec": round(time.perf_counter() - t_lam, 2),
                    "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "arms": arm_results,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        saved.append(out_p)
    return saved


def run_with_hf(
    out_dir: Path,
    adapters_dir: Path,
    suites: dict[str, list[dict[str, Any]]],
    tokenizer: Any,
    lambdas: list[float],
    arms: list[tuple[str, int]],
) -> list[Path]:
    from transformers import AutoModelForCausalLM

    saved: list[Path] = []
    prompts_by_suite = {
        sname: [format_math_prompt(tokenizer, r["problem"]) for r in rows]
        for sname, rows in suites.items()
    }
    for lam in lambdas:
        t_lam = time.perf_counter()
        lbl = lam_label(lam)
        ad_dir = adapters_dir / lam_tag(lam)
        assert (ad_dir / "adapter_model.safetensors").exists(), f"Missing adapter: {ad_dir}"
        write_status(f"BACKEND=hf loading+merging {lbl} Qwen3-14B BF16")
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            dtype=torch.bfloat16,
            device_map="cuda:0",
            attn_implementation="sdpa",
        )
        n_merged = merge_peft_inplace(model, ad_dir)
        model.eval()
        print(f"[HF] Merged {n_merged} LoRA layers for {lbl} from {ad_dir}", flush=True)

        arm_results: dict[str, Any] = {}
        for arm_name, max_tok in arms:
            init_bs = 32 if max_tok <= 4096 else 20
            s_out: dict[str, Any] = {}
            parts: list[str] = []
            for sname, rows in suites.items():
                outs, lens, dt = generate_hf_adaptive(
                    model,
                    tokenizer,
                    prompts_by_suite[sname],
                    max_new_tokens=max_tok,
                    init_bs=init_bs,
                )
                sc = score_suite(rows, outs, lens, tokenizer=tokenizer, max_new_tokens=max_tok, gen_sec=dt)
                s_out[sname] = sc
                parts.append(f"{sname}={sc['correct']}/{sc['n']}")
                write_status(f"hf {lbl} {max_tok} {sname}={sc['correct']}/{sc['n']} ({dt:.0f}s)")
            tot_c = sum(v["correct"] for v in s_out.values())
            tot_n = sum(v["n"] for v in s_out.values())
            arm_results[arm_name] = {
                "enable_thinking": True,
                "max_new_tokens": max_tok,
                "total_correct": tot_c,
                "total_n": tot_n,
                "acc": round(tot_c / max(1, tot_n), 5),
                "suites": s_out,
            }
            print(f"[{lbl} {arm_name}] {tot_c}/{tot_n} ({100*tot_c/tot_n:.2f}%) | {', '.join(parts)}", flush=True)

        comb_c = sum(v["total_correct"] for v in arm_results.values())
        comb_n = sum(v["total_n"] for v in arm_results.values())
        out_p = out_dir / f"PB-R2-CAT-14B-{lbl}-CONFIRM-N600.json"
        out_p.write_text(
            json.dumps(
                {
                    "run_id": f"PB-R2-CAT-14B-{lbl}-CONFIRM-N600",
                    "model": MODEL_NAME,
                    "adapter_dir": str(ad_dir),
                    "transplant_lambda": lam,
                    "backend": "hf_merged_bf16",
                    "quant": "bf16",
                    "combined_correct": comb_c,
                    "combined_n": comb_n,
                    "combined_acc": round(comb_c / max(1, comb_n), 5),
                    "elapsed_sec": round(time.perf_counter() - t_lam, 2),
                    "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "arms": arm_results,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        saved.append(out_p)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    return saved


def update_release_zip(out_dir: Path, eval_paths: list[Path]) -> None:
    zip_path = Path("/content/axyndra_14b_r2_release.zip")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        rep = out_dir / "PB-R2-CAT-14B.json"
        if rep.exists():
            zf.write(rep, arcname="PB-R2-CAT-14B.json")
        lam1 = out_dir / "adapters" / "lam_1p00"
        if lam1.is_dir():
            for fp in sorted(lam1.iterdir()):
                if fp.is_file():
                    zf.write(fp, arcname=f"adapters/lam_1p00/{fp.name}")
        for ep in eval_paths:
            if ep.exists():
                zf.write(ep, arcname=ep.name)
    print(f"[ZIP] Updated {zip_path} ({zip_path.stat().st_size / (1024**2):.2f} MB)", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="/content/axyndra_14b_r2")
    ap.add_argument("--lambdas", default="0.75,0.50")
    ap.add_argument("--backend", choices=["auto", "vllm", "hf"], default="auto")
    args = ap.parse_args()

    t_all = time.perf_counter()
    out_dir = Path(args.out_dir)
    adapters_dir = out_dir / "adapters"
    lambdas = [float(x.strip()) for x in args.lambdas.split(",") if x.strip()]
    arms = [("confirm_think_4096", 4096), ("confirm_think_8192", 8192)]

    from transformers import AutoTokenizer

    write_status("INIT loading tokenizer and n=600 math suites")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    suites = load_suites()

    use_vllm = False
    if args.backend == "vllm":
        use_vllm = True
    elif args.backend == "auto":
        try:
            import vllm  # noqa: F401
            use_vllm = True
        except Exception:
            use_vllm = False

    if use_vllm:
        saved = run_with_vllm(out_dir, adapters_dir, suites, tokenizer, lambdas, arms)
    else:
        saved = run_with_hf(out_dir, adapters_dir, suites, tokenizer, lambdas, arms)

    update_release_zip(out_dir, saved)
    parts = []
    for sp in saved:
        d = json.loads(sp.read_text(encoding="utf-8"))
        parts.append(f"{lam_label(d['transplant_lambda'])}={d['combined_correct']}/{d['combined_n']}")
    write_status(f"EVAL_ALL_DONE {time.perf_counter()-t_all:.0f}s {' '.join(parts)}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        msg = str(exc).strip()
        last = msg.splitlines()[-1][:150] if msg else ""
        write_status(f"EVAL_ERROR: {type(exc).__name__}: {last}")
        raise
