"""Colab A100-80GB end-to-end runner for PB-R2-CATRLVR-14B & PB-R2-SOUP-14B.

Pipeline:
  Step A: Merge Qwen/Qwen3-14B + lam_0p50 adapter -> /tmp/axyndra_14b_l050_base (BF16)
  Step B: Build strictly decontaminated RLVR pool (/content/axyndra_14b_r2/rlvr_pool.jsonl)
  Step C: Run 60u DAPO/GRPO adaptive-budget Thinking RLVR (path_b.train.thinking_grpo)
  Step D: Build 0.5/0.5 FP32 linear weight soup (/tmp/axyndra_14b_soup)
  Step E: Evaluate BOTH CatRLVR-14B and Soup-14B via vLLM BF16 on exact n=600 x 2 (4K+8K=1,200)
  Step F: Archive outputs into /content/axyndra_14b_r2_rlvr_bundle.zip
"""
from __future__ import annotations

import gc
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path("/content/repo")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

BASE_MODEL = "Qwen/Qwen3-14B"
OUT_ROOT = Path("/content/axyndra_14b_r2")
L050_ADAPTER = OUT_ROOT / "adapters" / "lam_0p50"
L050_MERGED = Path("/tmp/axyndra_14b_l050_base")
RLVR_OUT = OUT_ROOT / "rlvr_out"
CATRLVR_MERGED = Path("/tmp/axyndra_14b_catrlvr_merged")
SOUP_MERGED = Path("/tmp/axyndra_14b_soup")
POOL_PATH = OUT_ROOT / "rlvr_pool.jsonl"
STATUS_PATH = Path("/content/rlvr_status.txt")

_WS = re.compile(r"\s+")
_NON_ALNUM = re.compile(r"[^a-z0-9 ]+")


def write_status(msg: str) -> None:
    ts = time.strftime("%H:%M:%S", time.gmtime())
    clean = " ".join(str(msg).replace("\r", " ").replace("\n", " ").split())
    line = f"[{ts}Z] {clean}"[:218]
    try:
        STATUS_PATH.parent.mkdir(parents=True, exist_ok=True)
        STATUS_PATH.write_text(line + "\n", encoding="utf-8")
    except Exception:
        pass
    print(f"RLVR_STATUS: {line}", flush=True)


def norm_text(s: str) -> str:
    return _WS.sub(" ", _NON_ALNUM.sub(" ", s.lower())).strip()


def word_ngrams(s: str, n: int = 13) -> set[str]:
    toks = norm_text(s).split()
    if len(toks) < n:
        return set()
    return {" ".join(toks[i : i + n]) for i in range(len(toks) - n + 1)}


class TextDecontaminator:
    def __init__(self, n: int = 13) -> None:
        self.n = n
        self.exact: set[str] = set()
        self.ngrams: set[str] = set()

    def register(self, text: str) -> None:
        nt = norm_text(text)
        if nt:
            self.exact.add(nt)
            self.ngrams.update(word_ngrams(nt, self.n))

    def is_contaminated(self, text: str) -> bool:
        nt = norm_text(text)
        if not nt:
            return False
        if nt in self.exact:
            return True
        return bool(word_ngrams(nt, self.n) & self.ngrams)


def register_repo_eval_suites(decon: TextDecontaminator) -> dict[str, int]:
    eval_dir = REPO_ROOT / "data" / "eval_suites"
    counts: dict[str, int] = {}
    for jp in sorted(eval_dir.glob("*.json")):
        if "manifest" in jp.name:
            continue
        data = json.loads(jp.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            continue
        cnt = 0
        for row in data:
            if not isinstance(row, dict):
                continue
            txt = str(row.get("problem") or row.get("question") or row.get("prompt") or "").strip()
            if txt:
                decon.register(txt)
                cnt += 1
        counts[jp.name] = cnt
    return counts


def extract_boxed(text: str) -> str:
    ms = list(re.finditer(r"\\boxed\{([^{}]+)\}", text or ""))
    return ms[-1].group(1).strip() if ms else ""


def step_a_merge_l050() -> None:
    if (L050_MERGED / "config.json").exists() and any(L050_MERGED.glob("*.safetensors")):
        write_status("STEP_A reuse existing /tmp/axyndra_14b_l050_base")
        return
    write_status("STEP_A merging Qwen3-14B + lam_0p50 -> /tmp/axyndra_14b_l050_base")
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    assert (L050_ADAPTER / "adapter_model.safetensors").exists(), f"Missing {L050_ADAPTER}"
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        dtype=torch.bfloat16,
        device_map="cpu",
    )
    cfg = json.loads((L050_ADAPTER / "adapter_config.json").read_text(encoding="utf-8"))
    st = load_file(str(L050_ADAPTER / "adapter_model.safetensors"))
    scale = float(cfg["lora_alpha"]) / float(cfg["r"])
    prefix = "base_model.model."
    mod_names = sorted({
        k[len(prefix) : -len(".lora_A.weight")]
        for k in st
        if k.startswith(prefix) and k.endswith(".lora_A.weight")
    })
    assert len(mod_names) > 0, "No LoRA layers found in lam_0p50"
    with torch.no_grad():
        for name in mod_names:
            mod = model.get_submodule(name)
            A = st[f"{prefix}{name}.lora_A.weight"].to(dtype=torch.float32)
            B = st[f"{prefix}{name}.lora_B.weight"].to(dtype=torch.float32)
            mod.weight.data.copy_((mod.weight.data.float() + (B @ A) * scale).to(mod.weight.dtype))
    L050_MERGED.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(L050_MERGED), safe_serialization=True, max_shard_size="5GB")
    tok.save_pretrained(str(L050_MERGED))
    del model, st
    gc.collect()
    write_status(f"STEP_A_DONE merged {len(mod_names)} layers -> {L050_MERGED}")


def step_b_build_pool(seed: int = 20261224) -> None:
    if POOL_PATH.exists() and POOL_PATH.stat().st_size > 10000:
        write_status("STEP_B reuse existing rlvr_pool.jsonl")
        return
    write_status("STEP_B building decontaminated RLVR pool")
    from datasets import load_dataset

    rng = random.Random(seed)
    decon = TextDecontaminator(n=13)
    reg = register_repo_eval_suites(decon)
    print(f"[POOL] Registered eval suites: {reg}", flush=True)
    assert sum(reg.values()) > 0, "Eval suites registration returned 0 rows"

    rows: list[dict[str, Any]] = []

    # 1. hard_math (n=1,200 from AI-MO/NuminaMath-CoT streaming)
    allowed_src = {"olympiads", "amc_aime", "math", "orca_math"}
    math_rows: list[dict[str, Any]] = []
    ds_m = load_dataset("AI-MO/NuminaMath-CoT", split="train", streaming=True)
    scanned = 0
    for ex in ds_m:
        scanned += 1
        if str(ex.get("source", "")).lower() not in allowed_src:
            if scanned >= 80000 and len(math_rows) >= 600:
                break
            continue
        prob = str(ex.get("problem") or "").strip()
        sol = str(ex.get("solution") or "").strip()
        gold = extract_boxed(sol)
        if not prob or not gold or len(gold) > 24 or len(prob) > 1600:
            continue
        if decon.is_contaminated(prob):
            continue
        math_rows.append({
            "id": f"numina_{scanned}",
            "domain": "hard_math",
            "problem": prob,
            "gold": gold,
            "extra": {"source": str(ex.get("source", ""))},
        })
        if len(math_rows) >= 1200 or scanned >= 120000:
            break
    rng.shuffle(math_rows)
    rows.extend(math_rows)

    # 2. python_code (n=300 from google-research-datasets/mbpp full train)
    code_rows: list[dict[str, Any]] = []
    ds_c = load_dataset("google-research-datasets/mbpp", "full", split="train")
    for ex in ds_c:
        prob = str(ex.get("text") or "").strip()
        tests = list(ex.get("test_list") or [])
        if not prob or not tests or decon.is_contaminated(prob):
            continue
        code_rows.append({
            "id": f"mbpp_tr_{ex.get('task_id')}",
            "domain": "python_code",
            "problem": prob,
            "gold": "",
            "extra": {"test_list": tests, "setup_code": str(ex.get("test_setup_code") or "")},
        })
    rng.shuffle(code_rows)
    rows.extend(code_rows[:300])

    # 3. gsm8k_hard (n=300 longest from openai/gsm8k main train)
    gsm_candidates: list[dict[str, Any]] = []
    ds_g = load_dataset("openai/gsm8k", "main", split="train")
    for idx, ex in enumerate(ds_g):
        prob = str(ex.get("question") or "").strip()
        ans_raw = str(ex.get("answer") or "")
        if "####" not in ans_raw:
            continue
        gold = ans_raw.rsplit("####", 1)[1].strip().replace(",", "")
        if not prob or not gold or decon.is_contaminated(prob):
            continue
        gsm_candidates.append({
            "id": f"gsm8k_tr_{idx}",
            "domain": "gsm8k_hard",
            "problem": prob,
            "gold": gold,
            "extra": {"ans_len": len(ans_raw)},
        })
    gsm_candidates.sort(key=lambda r: -r["extra"]["ans_len"])
    gsm_top = gsm_candidates[:600]
    rng.shuffle(gsm_top)
    rows.extend(gsm_top[:300])

    # Final hard decontamination audit
    overlap_after = sum(1 for r in rows if decon.is_contaminated(r["problem"]))
    assert overlap_after == 0, f"Decontamination failed: overlap_after={overlap_after}"
    rng.shuffle(rows)
    POOL_PATH.parent.mkdir(parents=True, exist_ok=True)
    POOL_PATH.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    counts = {
        "hard_math": sum(1 for r in rows if r["domain"] == "hard_math"),
        "python_code": sum(1 for r in rows if r["domain"] == "python_code"),
        "gsm8k_hard": sum(1 for r in rows if r["domain"] == "gsm8k_hard"),
        "overlap_after": overlap_after,
    }
    print(f"[POOL DONE] {counts} -> {POOL_PATH}", flush=True)
    write_status(f"STEP_B_DONE pool math={counts['hard_math']} code={counts['python_code']} gsm={counts['gsm8k_hard']} ovlp=0")


def step_c_run_rlvr() -> None:
    if (CATRLVR_MERGED / "config.json").exists() and any(CATRLVR_MERGED.glob("*.safetensors")):
        write_status("STEP_C reuse existing /tmp/axyndra_14b_catrlvr_merged")
        return
    write_status("STEP_C launching 60u DAPO/GRPO Thinking RLVR on A100-80GB")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT)
    env["PYTHONIOENCODING"] = "utf-8"
    cmd = [
        sys.executable, "-u", "-m", "path_b.train.thinking_grpo",
        "--run-id", "PB-R2-CATRLVR-14B",
        "--model", str(L050_MERGED),
        "--pool", str(POOL_PATH),
        "--expected-gpu", "A100",
        "--out-dir", str(RLVR_OUT),
        "--export-dir", str(CATRLVR_MERGED),
        "--target-updates", "60",
        "--max-attempts", "180",
        "--group-size", "6",
        "--rollout-batch-size", "6",
        "--max-new-tokens", "2048",
        "--sweet-spot-tokens", "1200",
        "--lora-r", "16",
        "--lora-alpha", "32.0",
        "--lr", "1.0e-5",
        "--beta-kl", "0.04",
        "--beta-anchor", "0.5",
        "--eval-every", "30",
        "--max-heldout-kl", "0.05",
        "--seed", "20261224",
    ]
    proc = subprocess.run(cmd, env=env, cwd=str(REPO_ROOT))
    if proc.returncode != 0:
        raise RuntimeError(f"thinking_grpo exited with code {proc.returncode}")
    write_status("STEP_C_DONE CatRLVR-14B merged export ready")


def _load_weight_map(model_dir: Path) -> dict[str, Path]:
    idx = model_dir / "model.safetensors.index.json"
    if idx.exists():
        wm = json.loads(idx.read_text(encoding="utf-8"))["weight_map"]
        return {k: model_dir / v for k, v in wm.items()}
    sf = model_dir / "model.safetensors"
    assert sf.exists(), f"No safetensors found in {model_dir}"
    from safetensors import safe_open
    with safe_open(str(sf), framework="pt", device="cpu") as f:
        return {k: sf for k in f.keys()}


def step_d_build_soup() -> None:
    if (SOUP_MERGED / "config.json").exists() and any(SOUP_MERGED.glob("*.safetensors")):
        write_status("STEP_D reuse existing /tmp/axyndra_14b_soup")
        return
    write_status("STEP_D building 0.5/0.5 FP32 linear weight soup")
    from safetensors import safe_open
    from safetensors.torch import save_file

    map_a = _load_weight_map(L050_MERGED)
    map_b = _load_weight_map(CATRLVR_MERGED)
    assert set(map_a.keys()) == set(map_b.keys()), "Weight key mismatch between L050 and CatRLVR!"

    SOUP_MERGED.mkdir(parents=True, exist_ok=True)
    for fp in L050_MERGED.iterdir():
        if fp.is_file() and not fp.name.endswith(".safetensors") and fp.name != "model.safetensors.index.json":
            shutil.copy2(fp, SOUP_MERGED / fp.name)

    # Group by shard file from model B (or A) for low peak RAM
    by_shard_a: dict[Path, list[str]] = {}
    for k, pa in map_a.items():
        by_shard_a.setdefault(pa, []).append(k)

    # Cache open handles for B lazily
    new_weight_map: dict[str, str] = {}
    shard_list = sorted(by_shard_a.keys())
    total_shards = len(shard_list)
    for s_idx, pa in enumerate(shard_list, start=1):
        keys = by_shard_a[pa]
        out_name = f"model-{s_idx:05d}-of-{total_shards:05d}.safetensors" if total_shards > 1 else "model.safetensors"
        out_tensors: dict[str, torch.Tensor] = {}
        b_needed: dict[Path, list[str]] = {}
        for k in keys:
            b_needed.setdefault(map_b[k], []).append(k)
        b_cache: dict[str, torch.Tensor] = {}
        for pb, bkeys in b_needed.items():
            with safe_open(str(pb), framework="pt", device="cpu") as fb:
                for bk in bkeys:
                    b_cache[bk] = fb.get_tensor(bk)
        with safe_open(str(pa), framework="pt", device="cpu") as fa:
            for k in keys:
                ta = fa.get_tensor(k)
                tb = b_cache.pop(k)
                if ta.is_floating_point():
                    out_tensors[k] = (0.5 * ta.float() + 0.5 * tb.float()).to(ta.dtype).contiguous()
                else:
                    out_tensors[k] = ta.contiguous()
                new_weight_map[k] = out_name
        save_file(out_tensors, str(SOUP_MERGED / out_name), metadata={"format": "pt"})
        del out_tensors, b_cache
        gc.collect()
    if total_shards > 1:
        (SOUP_MERGED / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {}, "weight_map": new_weight_map}, indent=2),
            encoding="utf-8",
        )
    write_status(f"STEP_D_DONE soup saved ({total_shards} shards) -> {SOUP_MERGED}")


def step_e_eval_vllm() -> list[Path]:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from scripts.colab_eval_14b_r2 import format_math_prompt, load_suites, score_suite

    suites = load_suites()
    arms = [("confirm_think_4096", 4096), ("confirm_think_8192", 8192)]
    saved: list[Path] = []
    targets = [
        ("PB-R2-CATRLVR-14B", CATRLVR_MERGED),
        ("PB-R2-SOUP-14B", SOUP_MERGED),
    ]
    for run_id, mdir in targets:
        out_p = OUT_ROOT / f"{run_id}-CONFIRM-N600.json"
        if out_p.exists():
            saved.append(out_p)
            continue
        t_m = time.perf_counter()
        write_status(f"STEP_E vLLM loading {run_id}")
        tok = AutoTokenizer.from_pretrained(str(mdir))
        prompts_by_suite = {
            sn: [format_math_prompt(tok, r["problem"]) for r in rows]
            for sn, rows in suites.items()
        }
        llm = LLM(
            model=str(mdir),
            dtype="bfloat16",
            max_model_len=9216,
            gpu_memory_utilization=0.90,
            seed=20261224,
        )
        arm_results: dict[str, Any] = {}
        for arm_name, max_tok in arms:
            sp = SamplingParams(temperature=0.0, max_tokens=max_tok)
            s_out: dict[str, Any] = {}
            for sn, rows in suites.items():
                t0 = time.perf_counter()
                res_list = llm.generate(prompts_by_suite[sn], sp, use_tqdm=False)
                dt = time.perf_counter() - t0
                outs = [r.outputs[0].text for r in res_list]
                lens = [len(r.outputs[0].token_ids) for r in res_list]
                sc = score_suite(rows, outs, lens, tokenizer=tok, max_new_tokens=max_tok, gen_sec=dt)
                s_out[sn] = sc
                write_status(f"{run_id} {max_tok} {sn}={sc['correct']}/{sc['n']} ({dt:.0f}s)")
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
            print(f"[{run_id} {arm_name}] {tot_c}/{tot_n} ({100*tot_c/tot_n:.2f}%)", flush=True)
        comb_c = sum(v["total_correct"] for v in arm_results.values())
        comb_n = sum(v["total_n"] for v in arm_results.values())
        out_p.write_text(
            json.dumps(
                {
                    "run_id": f"{run_id}-CONFIRM-N600",
                    "model": str(mdir),
                    "backend": "vllm",
                    "quant": "bf16",
                    "combined_correct": comb_c,
                    "combined_n": comb_n,
                    "combined_acc": round(comb_c / max(1, comb_n), 5),
                    "elapsed_sec": round(time.perf_counter() - t_m, 2),
                    "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "arms": arm_results,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        saved.append(out_p)
        del llm
        gc.collect()
        torch.cuda.empty_cache()
    return saved


def step_f_bundle(eval_paths: list[Path]) -> None:
    zip_path = Path("/content/axyndra_14b_r2_rlvr_bundle.zip")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        if RLVR_OUT.is_dir():
            for fp in sorted(RLVR_OUT.iterdir()):
                if fp.is_file() and (fp.suffix in (".json", ".jsonl", ".pt")):
                    zf.write(fp, arcname=f"rlvr_out/{fp.name}")
        for ep in eval_paths:
            if ep.exists():
                zf.write(ep, arcname=ep.name)
        lam1 = OUT_ROOT / "adapters" / "lam_1p00"
        if lam1.is_dir():
            for fp in sorted(lam1.iterdir()):
                if fp.is_file():
                    zf.write(fp, arcname=f"adapters/lam_1p00/{fp.name}")
    parts = []
    for ep in eval_paths:
        d = json.loads(ep.read_text(encoding="utf-8"))
        parts.append(f"{d['run_id']}={d['combined_correct']}/{d['combined_n']}")
    write_status(f"RLVR_ALL_DONE {' '.join(parts)} zip={zip_path.stat().st_size/(1024**2):.1f}MB")


def main() -> int:
    write_status("INIT starting PB-R2-CATRLVR-14B + Soup-14B pipeline")
    step_a_merge_l050()
    step_b_build_pool(seed=20261224)
    step_c_run_rlvr()
    step_d_build_soup()
    eval_paths = step_e_eval_vllm()
    step_f_bundle(eval_paths)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        msg = str(exc).strip()
        last = msg.splitlines()[-1][:150] if msg else ""
        write_status(f"RLVR_ERROR: {type(exc).__name__}: {last}")
        raise
