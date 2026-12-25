"""PB-R2-14B-TIER1-8192-PRO6000: Paired 8K Tier 1 OOD Confirmation (n=770) + L050 PEFT Export.

Runs on Colab NVIDIA RTX PRO 6000 Blackwell Server Edition (95.6 GB VRAM, PyTorch 2.14.1+cu130):
  1. Unzips /content/drive/MyDrive/Axyndra_14B_R2/axyndra_14b_r2_release.zip -> /content/r2_release/
  2. Exports standalone pre-scaled lambda=0.50 PEFT adapter to Google Drive:
       /content/drive/MyDrive/Axyndra_14B_R2/Axyndra-14B-R2-LoRA-L050/
  3. Loads Qwen/Qwen3-14B ONCE in BF16 (SDPA, left-padded batched greedy decoding, max_new_tokens=8192)
  4. Evaluates Base Qwen/Qwen3-14B across:
       hmmt_feb_2025 (30), gpqa_diamond (198), humaneval_plus (164), mbpp_plus (378) = 770 items
     saving JSON directly to Google Drive after every completed suite (resumable!).
  5. Merges 0.50 * adapters/lam_1p00 in-place (FP32 -> BF16) into the already-loaded model.
  6. Evaluates Axyndra-14B-R2 (L050) across the exact same 770 items with identical verifiers.
  7. Prints summary table + saves final paired JSON to Drive (STAGE1_TIER1_ALL_DONE).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from path_b.verifiers.code_sandbox import check_python_syntax, extract_python_code  # noqa: E402
from path_b.verifiers.thinking_math import verify_math_thinking  # noqa: E402

RUN_ID = "PB-R2-14B-TIER1-8192-PRO6000"
MODEL_ID = "Qwen/Qwen3-14B"
VAULT_DIR = Path("/content/drive/MyDrive/Axyndra_14B_R2")
RELEASE_ZIP = VAULT_DIR / "axyndra_14b_r2_release.zip"
RELEASE_DIR = Path("/content/r2_release")
LORA_L050_OUT = VAULT_DIR / "Axyndra-14B-R2-LoRA-L050"
OUT_JSON = VAULT_DIR / "PB-R2-14B-TIER1-8192-PRO6000.json"

SEED = 20261224
LAM = 0.50
MAX_NEW_TOKENS = 8192
SUITE_ORDER = ("hmmt_feb_2025", "gpqa_diamond", "humaneval_plus", "mbpp_plus")
SUITE_BS = {
    "hmmt_feb_2025": 30,
    "gpqa_diamond": 24,
    "humaneval_plus": 32,
    "mbpp_plus": 32,
}

# Exact deterministic extractors from path_b/eval/tier1_eval.py
_RE_BOXED = re.compile(r"\\boxed\{\s*([A-Ja-j])(?:\)|\.)?\s*\}")
_RE_ANS_EXPLICIT = re.compile(
    r"(?:final\s+answer|the\s+correct\s+answer|correct\s+answer|the\s+answer|answer)\s*(?:is|:)\s*\**\(?([A-Ja-j])\)?\**(?:[\.\s,]|$)",
    re.IGNORECASE,
)
_RE_STANDALONE = re.compile(r"(?:^|\n)\s*\(?([A-J])\)?[\.\)]?\s*$")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def strip_think_strict(raw: str) -> tuple[str, bool]:
    if "</think>" in raw:
        return raw.rsplit("</think>", 1)[1].strip(), True
    if "<think>" in raw:
        return "", False
    return raw.strip(), True


def extract_mcq_letter(raw: str, valid_letters: str = "ABCD") -> str | None:
    post, ok = strip_think_strict(raw)
    if not ok or not post:
        return None
    vset = set(valid_letters.upper())
    for pat in (_RE_BOXED, _RE_ANS_EXPLICIT):
        ms = list(pat.finditer(post))
        if ms:
            ch = ms[-1].group(1).upper()
            if ch in vset:
                return ch
    ms = list(_RE_STANDALONE.finditer(post))
    if ms and ms[-1].group(1).upper() in vset:
        return ms[-1].group(1).upper()
    tail = post[-40:]
    m = re.findall(r"(?<![A-Za-z])([A-J])(?![A-Za-z])", tail)
    for ch in reversed(m):
        if ch in vset:
            return ch
    return None


def run_evalplus_code(code: str, test_code: str, entry_point: str = "", timeout_s: float = 5.0) -> tuple[bool, str]:
    if not check_python_syntax(code):
        return False, "SyntaxError"
    has_call = bool(re.search(r"(?m)^\s*check\s*\(", test_code))
    suffix = f"\ncheck({entry_point})\n" if entry_point and not has_call else ""
    script = f"{code}\n\n{test_code}\n{suffix}"
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", script],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        return (proc.returncode == 0), (proc.stderr[-200:] if proc.returncode != 0 else "")
    except subprocess.TimeoutExpired:
        return False, "Timeout"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def build_prompt(suite: str, row: dict[str, Any]) -> str:
    if suite == "gpqa_diamond":
        if "choices" in row and row["choices"]:
            opts = row["choices"]
            if isinstance(opts, dict):
                opts_txt = "\n".join(f"{k}. {v}" for k, v in opts.items())
                valid = "".join(opts.keys())
            else:
                letters = "ABCDEFGHIJ"
                opts_txt = "\n".join(f"{letters[i]}. {o}" for i, o in enumerate(opts))
                valid = letters[: len(opts)]
            return f"{row['question']}\n\n{opts_txt}\n\nChoose the single best option ({valid[0]}-{valid[-1]}) and end with \\boxed{{LETTER}}."
        return f"{str(row['question']).strip()}\n\nChoose the single best option (A-D) and end with \\boxed{{LETTER}}."
    if suite == "hmmt_feb_2025":
        return f"{row['problem']}\n\nPut your final answer in \\boxed{{}}."
    if suite == "humaneval_plus":
        return f"Complete the following Python function. Return the complete function including all imports and signature inside a ```python``` block.\n\n```python\n{row['prompt']}\n```"
    if suite == "mbpp_plus":
        example_assert = (row.get("test_list") or [""])[0]
        hint = f"\nYour function must pass this test (use the exact function name):\n{example_assert}\n" if example_assert else ""
        return f"{row['prompt']}\n{hint}\nReturn only valid Python code inside a ```python``` block."
    raise ValueError(f"Unknown suite: {suite}")


def score_item(suite: str, row: dict[str, Any], raw_txt: str) -> bool:
    if suite == "gpqa_diamond":
        return extract_mcq_letter(raw_txt, "ABCD") == row["answer"]
    if suite == "hmmt_feb_2025":
        return bool(verify_math_thinking(raw_txt, row["answer"]).get("correct"))
    if suite in ("humaneval_plus", "mbpp_plus"):
        code = extract_python_code(raw_txt)
        ok, _ = run_evalplus_code(code, row["test"], row.get("entry_point", ""))
        return ok
    raise ValueError(f"Unknown suite: {suite}")


def export_l050_peft(src_dir: Path, dst_dir: Path, lam: float = LAM) -> dict[str, Any]:
    cfg_p = src_dir / "adapter_config.json"
    st_p = src_dir / "adapter_model.safetensors"
    cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    st = load_file(str(st_p), device="cpu")
    scaled: dict[str, torch.Tensor] = {}
    n_b = 0
    for k, v in st.items():
        if ".lora_B." in k:
            scaled[k] = (v.float() * lam).to(v.dtype).contiguous()
            n_b += 1
        else:
            scaled[k] = v.contiguous()
    dst_dir.mkdir(parents=True, exist_ok=True)
    out_st = dst_dir / "adapter_model.safetensors"
    save_file(scaled, str(out_st), metadata={"format": "pt"})
    sha = hashlib.sha256(out_st.read_bytes()).hexdigest()
    (dst_dir / "adapter_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    meta = {
        "run_id": RUN_ID,
        "source_adapter": str(src_dir),
        "lambda_applied_to_lora_B": lam,
        "r": cfg.get("r"),
        "lora_alpha": cfg.get("lora_alpha"),
        "n_lora_B_scaled": n_b,
        "adapter_safetensors_sha256": sha,
    }
    (dst_dir / "axyndra_export_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[EXPORT L050 OK] {dst_dir} | n_B={n_b} | sha256={sha[:16]}...", flush=True)
    return meta


def merge_lora_inplace(model: Any, adapter_dir: Path, lam: float = LAM) -> dict[str, Any]:
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    st = load_file(str(adapter_dir / "adapter_model.safetensors"), device="cpu")
    scale = (float(cfg["lora_alpha"]) / float(cfg["r"])) * float(lam)
    a_keys = sorted(k for k in st if k.endswith(".lora_A.weight"))
    assert len(a_keys) > 0, f"No lora_A keys found in {adapter_dir}"
    prefixes = ("base_model.model.", "base_model.")
    n_merged = 0
    norms: list[float] = []
    for ka in a_keys:
        kb = ka.replace(".lora_A.weight", ".lora_B.weight")
        mod_path = ka[:-len(".lora_A.weight")]
        for pref in prefixes:
            if mod_path.startswith(pref):
                mod_path = mod_path[len(pref):]
                break
        parts = mod_path.split(".")
        parent = model
        for pt in parts[:-1]:
            parent = getattr(parent, pt)
        lin = getattr(parent, parts[-1])
        A = st[ka].to(device=lin.weight.device, dtype=torch.float32)
        B = st[kb].to(device=lin.weight.device, dtype=torch.float32)
        dw = (B @ A) * scale
        norms.append(float(dw.norm().item()))
        with torch.no_grad():
            lin.weight.copy_((lin.weight.float() + dw).to(lin.weight.dtype))
        del A, B, dw
        n_merged += 1
    assert n_merged == len(a_keys), f"Merged {n_merged} != {len(a_keys)}"
    gc.collect()
    torch.cuda.empty_cache()
    info = {
        "n_merged": n_merged,
        "lambda": lam,
        "scale_applied": round(scale, 6),
        "mean_dw_frob_norm": round(sum(norms) / max(1, len(norms)), 6),
    }
    print(f"[MERGE OK] {info}", flush=True)
    return info


@torch.no_grad()
def eval_suite(
    model: Any,
    tok: Any,
    suite: str,
    rows: list[dict[str, Any]],
    init_bs: int,
    label: str,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    # Format and length-sort for minimal left padding
    prepared: list[tuple[int, str, dict[str, Any], list[int]]] = []
    for i, r in enumerate(rows):
        u_msg = build_prompt(suite, r)
        p_txt = tok.apply_chat_template(
            [{"role": "user", "content": u_msg}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
        ids = tok(p_txt, add_special_tokens=False)["input_ids"]
        prepared.append((i, p_txt, r, ids))
    prepared.sort(key=lambda x: len(x[3]))

    eos_id = tok.eos_token_id
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else eos_id
    bs = init_bs
    pos = 0
    done_recs: list[tuple[int, bool, int, bool]] = []
    while pos < len(prepared):
        chunk = prepared[pos : pos + bs]
        max_len = max(len(x[3]) for x in chunk)
        inp_ids = [[pad_id] * (max_len - len(x[3])) + x[3] for x in chunk]
        attn = [[0] * (max_len - len(x[3])) + [1] * len(x[3]) for x in chunk]
        inp_t = torch.tensor(inp_ids, dtype=torch.long, device="cuda:0")
        attn_t = torch.tensor(attn, dtype=torch.long, device="cuda:0")
        try:
            gen = model.generate(
                input_ids=inp_t,
                attention_mask=attn_t,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                use_cache=True,
                eos_token_id=eos_id,
                pad_token_id=pad_id,
            )
        except torch.cuda.OutOfMemoryError:
            del inp_t, attn_t
            gc.collect()
            torch.cuda.empty_cache()
            if bs <= 1:
                raise
            bs = max(1, bs // 2)
            print(f"  [OOM RETRY] {label} {suite} reducing bs -> {bs}", flush=True)
            continue

        gen_slice = gen[:, max_len:].cpu().tolist()
        del inp_t, attn_t, gen
        for (orig_i, p_txt, row, _), g_ids in zip(chunk, gen_slice):
            # Cut cleanly at first EOS token if present
            cut = len(g_ids)
            for j, tid in enumerate(g_ids):
                if tid == eos_id:
                    cut = j + 1
                    break
            kept = g_ids[:cut]
            n_tok = len(kept)
            trunc = (n_tok >= MAX_NEW_TOKENS) and (eos_id not in kept)
            raw = tok.decode(kept, skip_special_tokens=False)
            for sp in ("<|im_end|>", "<|endoftext|>", "<|end_of_text|>"):
                raw = raw.replace(sp, "")
            if p_txt.endswith("<think>\n") and not raw.lstrip().startswith("<think>"):
                raw = "<think>\n" + raw
            ok = score_item(suite, row, raw)
            done_recs.append((orig_i, ok, n_tok, trunc))
        pos += len(chunk)
        print(f"  [{label} {suite}] {pos}/{len(prepared)} | passed={sum(1 for r in done_recs if r[1])} | tok_sum={sum(r[2] for r in done_recs)} | dt={time.perf_counter()-t0:.1f}s", flush=True)

    dt = round(time.perf_counter() - t0, 2)
    passed = sum(1 for r in done_recs if r[1])
    tok_sum = sum(r[2] for r in done_recs)
    truncs = sum(1 for r in done_recs if r[3])
    n = len(rows)
    res = {
        "n": n,
        "passed": passed,
        "acc": round(passed / max(1, n), 4),
        "acc_pct": round(100.0 * passed / max(1, n), 2),
        "tokens_sum": tok_sum,
        "mean_tokens": round(tok_sum / max(1, n), 1),
        "truncated": truncs,
        "elapsed_sec": dt,
        "tok_per_s": round(tok_sum / max(1e-6, dt), 1),
    }
    print(f"[SUITE DONE] {label} {suite}: {passed}/{n} ({res['acc_pct']}%) | mean_tok={res['mean_tokens']} | trunc={truncs} | {dt}s ({res['tok_per_s']} tok/s)", flush=True)
    return res


def load_tier1_suites() -> dict[str, list[dict[str, Any]]]:
    from datasets import load_dataset

    hmmt_ds = load_dataset("MathArena/hmmt_feb_2025", split="train")
    hmmt_items = [
        {"id": str(ex.get("problem_idx", i)), "problem": str(ex["problem"]).strip(), "answer": str(ex["answer"]).strip()}
        for i, ex in enumerate(hmmt_ds)
    ]

    gpqa_ds = load_dataset("fingertap/GPQA-Diamond", split="test")
    gpqa_items = [
        {"id": f"gpqa_d_{i:03d}", "question": str(ex["question"]).strip(), "answer": str(ex["answer"]).strip().upper()}
        for i, ex in enumerate(gpqa_ds)
    ]
    assert len(gpqa_items) == 198, f"Expected 198 gpqa_diamond items, got {len(gpqa_items)}"
    assert all(r["answer"] in ("A", "B", "C", "D") for r in gpqa_items), "Invalid GPQA answer label"

    he_ds = load_dataset("evalplus/humanevalplus", split="test")
    he_items = [
        {"task_id": str(ex["task_id"]), "prompt": str(ex["prompt"]), "test": str(ex["test"]), "entry_point": str(ex["entry_point"])}
        for ex in he_ds
    ]

    mb_ds = load_dataset("evalplus/mbppplus", split="test")
    mb_items = [
        {"task_id": str(ex["task_id"]), "prompt": str(ex["prompt"]), "test_list": list(ex.get("test_list") or []), "test": str(ex["test"])}
        for ex in mb_ds
    ]

    return {
        "hmmt_feb_2025": hmmt_items,
        "gpqa_diamond": gpqa_items,
        "humaneval_plus": he_items,
        "mbpp_plus": mb_items,
    }


@torch.no_grad()
def eval_suite_vllm(
    llm: Any,
    tok: Any,
    suite: str,
    rows: list[dict[str, Any]],
    label: str,
    lora_request: Any = None,
) -> dict[str, Any]:
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    t0 = time.perf_counter()
    prompt_txts: list[str] = []
    token_prompts: list[Any] = []
    for r in rows:
        u_msg = build_prompt(suite, r)
        p_txt = tok.apply_chat_template(
            [{"role": "user", "content": u_msg}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
        ids = tok(p_txt, add_special_tokens=False)["input_ids"]
        prompt_txts.append(p_txt)
        token_prompts.append(TokensPrompt(prompt_token_ids=ids))

    sp = SamplingParams(temperature=0.0, max_tokens=MAX_NEW_TOKENS, seed=SEED, skip_special_tokens=False)
    outs = llm.generate(token_prompts, sp, lora_request=lora_request, use_tqdm=False)

    eos_id = tok.eos_token_id
    passed, tok_sum, truncs = 0, 0, 0
    for p_txt, row, o in zip(prompt_txts, rows, outs):
        out0 = o.outputs[0]
        g_ids = list(out0.token_ids)
        n_tok = len(g_ids)
        trunc = (out0.finish_reason == "length") or (n_tok >= MAX_NEW_TOKENS and eos_id not in g_ids)
        raw = out0.text
        for sp_tok in ("<|im_end|>", "<|endoftext|>", "<|end_of_text|>"):
            raw = raw.replace(sp_tok, "")
        if p_txt.endswith("<think>\n") and not raw.lstrip().startswith("<think>"):
            raw = "<think>\n" + raw
        if score_item(suite, row, raw):
            passed += 1
        tok_sum += n_tok
        truncs += int(trunc)

    dt = round(time.perf_counter() - t0, 2)
    n = len(rows)
    res = {
        "n": n,
        "passed": passed,
        "acc": round(passed / max(1, n), 4),
        "acc_pct": round(100.0 * passed / max(1, n), 2),
        "tokens_sum": tok_sum,
        "mean_tokens": round(tok_sum / max(1, n), 1),
        "truncated": truncs,
        "elapsed_sec": dt,
        "tok_per_s": round(tok_sum / max(1e-6, dt), 1),
    }
    print(f"[SUITE DONE] {label} {suite}: {passed}/{n} ({res['acc_pct']}%) | mean_tok={res['mean_tokens']} | trunc={truncs} | {dt}s ({res['tok_per_s']} tok/s)", flush=True)
    return res


def save_report(report: dict[str, Any]) -> None:
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="vllm", choices=["hf", "vllm"])
    ap.add_argument("--vllm-attn-backend", default="TRITON_ATTN")
    ap.add_argument("--lambdas", default="", help="Comma-separated sub-unit lambdas to sweep (e.g. '0.35,0.25').")
    ap.add_argument("--mbpp-first", action="store_true", help="Run mbpp_plus first for fast over-compression diagnosis.")
    ap.add_argument("--fresh", action="store_true")
    args = ap.parse_args()

    t_all = time.perf_counter()
    seed_everything(SEED)
    torch.backends.cuda.matmul.allow_tf32 = True
    assert torch.cuda.is_available(), "CUDA required"
    gpu_name = torch.cuda.get_device_name(0)
    cc = torch.cuda.get_device_capability(0)
    vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2)
    lam_list = [float(x.strip()) for x in args.lambdas.split(",") if x.strip()] if args.lambdas.strip() else [LAM]
    suite_order = (["mbpp_plus"] + [s for s in SUITE_ORDER if s != "mbpp_plus"]) if args.mbpp_first else list(SUITE_ORDER)
    print(f"[{RUN_ID}] backend={args.backend} | fresh={args.fresh} | lambdas={lam_list} | suites={suite_order} | GPU={gpu_name} | cc={cc} | vram={vram_gb} GiB | max_new={MAX_NEW_TOKENS}", flush=True)

    # 1. Unzip release bundle
    if not RELEASE_DIR.exists() or not (RELEASE_DIR / "adapters" / "lam_1p00" / "adapter_model.safetensors").exists():
        RELEASE_DIR.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(RELEASE_ZIP, "r") as zf:
            zf.extractall(RELEASE_DIR)
        print(f"[UNZIP OK] -> {RELEASE_DIR}", flush=True)

    src_adapter = RELEASE_DIR / "adapters" / "lam_1p00"
    lora_exports: dict[float, tuple[str, Path, dict[str, Any]]] = {}
    for lv in lam_list:
        ltag = f"l{int(round(lv * 100)):03d}"
        mkey = f"axyndra_14b_r2_{ltag}"
        out_dir = DRIVE_ROOT / f"Axyndra-14B-R2-LoRA-L{int(round(lv * 100)):03d}"
        emeta = export_l050_peft(src_adapter, out_dir, lam=lv)
        lora_exports[lv] = (mkey, out_dir, emeta)

    # Load or initialize resumable report
    if OUT_JSON.exists() and not args.fresh:
        report = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        print(f"[RESUME] Loaded existing report from {OUT_JSON}", flush=True)
    else:
        report = {
            "run_id": RUN_ID,
            "backend": args.backend,
            "model": MODEL_ID,
            "lambda": LAM,
            "max_new_tokens": MAX_NEW_TOKENS,
            "seed": SEED,
            "gpu": {"name": gpu_name, "cc": list(cc), "vram_gib": vram_gb},
            "export_l050": lora_exports.get(0.5, next(iter(lora_exports.values())))[2],
            "models": {"base_qwen3_14b": {}},
        }
    report.setdefault("models", {}).setdefault("base_qwen3_14b", {})
    report.setdefault("exports", {})
    for lv, (mkey, _, emeta) in lora_exports.items():
        report["models"].setdefault(mkey, {})
        report["exports"][mkey] = emeta
    save_report(report)

    suites_data = load_tier1_suites()
    print(f"[SUITES LOADED] { {k: len(v) for k, v in suites_data.items()} }", flush=True)

    # 2. Load Qwen/Qwen3-14B ONCE
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    if args.backend == "vllm":
        from vllm import LLM
        from vllm.lora.request import LoRARequest

        llm = LLM(
            model=MODEL_ID,
            dtype="bfloat16",
            max_model_len=10240,
            gpu_memory_utilization=0.88,
            enable_lora=True,
            max_loras=max(1, len(lam_list)),
            max_lora_rank=32,
            attention_config={"backend": args.vllm_attn_backend},
            seed=SEED,
        )
        print(f"[VLLM LOADED] {MODEL_ID} (attn={args.vllm_attn_backend}, enable_lora=True, max_loras={max(1, len(lam_list))}, max_lora_rank=32, max_model_len=10240)", flush=True)

        # 3. Model 1: Base Qwen3-14B (skipped if already present on resume)
        for s in suite_order:
            if s in report["models"]["base_qwen3_14b"]:
                print(f"[SKIP DONE] base_qwen3_14b {s}", flush=True)
                continue
            report["models"]["base_qwen3_14b"][s] = eval_suite_vllm(llm, tok, s, suites_data[s], "base_qwen3_14b", lora_request=None)
            save_report(report)

        # 4. Evaluate each requested lambda via pre-scaled PEFT LoRA
        for idx, lv in enumerate(lam_list, start=1):
            mkey, out_dir, _ = lora_exports[lv]
            lora_req = LoRARequest(mkey, idx, str(out_dir))
            for s in suite_order:
                if s in report["models"][mkey]:
                    print(f"[SKIP DONE] {mkey} {s}", flush=True)
                    continue
                report["models"][mkey][s] = eval_suite_vllm(llm, tok, s, suites_data[s], mkey, lora_request=lora_req)
                save_report(report)
    else:
        from transformers import AutoModelForCausalLM

        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            dtype=torch.bfloat16,
            device_map="cuda:0",
            attn_implementation="sdpa",
        )
        model.eval()
        print(f"[MODEL LOADED] {MODEL_ID} | alloc={torch.cuda.memory_allocated(0)/(1024**3):.2f} GiB", flush=True)

        # 3. Model 1: Base Qwen3-14B
        for s in suite_order:
            if s in report["models"]["base_qwen3_14b"]:
                print(f"[SKIP DONE] base_qwen3_14b {s}", flush=True)
                continue
            report["models"]["base_qwen3_14b"][s] = eval_suite(model, tok, s, suites_data[s], SUITE_BS[s], "base_qwen3_14b")
            save_report(report)

        # 4. In-place FP32 -> BF16 merge of first requested lambda
        lv = lam_list[0]
        mkey = lora_exports[lv][0]
        merge_info = merge_lora_inplace(model, src_adapter, lam=lv)
        report["merge_info"] = merge_info
        save_report(report)

        for s in suite_order:
            if s in report["models"][mkey]:
                print(f"[SKIP DONE] {mkey} {s}", flush=True)
                continue
            report["models"][mkey][s] = eval_suite(model, tok, s, suites_data[s], SUITE_BS[s], mkey)
            save_report(report)

    # 6. Compute aggregate comparison table across all completed models
    print(f"\n=== {RUN_ID} MULTI-LAMBDA SUMMARY ===", flush=True)
    base_d = report["models"]["base_qwen3_14b"]
    if all(s in base_d for s in SUITE_ORDER):
        bp = sum(base_d[s]["passed"] for s in SUITE_ORDER)
        bn = sum(base_d[s]["n"] for s in SUITE_ORDER)
        bt = sum(base_d[s]["tokens_sum"] for s in SUITE_ORDER)
        bs = sum(base_d[s]["elapsed_sec"] for s in SUITE_ORDER)
        print(f"  {'base_qwen3_14b':22s} | {bp:3d}/{bn} ({100*bp/bn:5.2f}%) | tok={bt} | {bs:.1f}s", flush=True)
        for mkey in sorted(k for k in report["models"] if k != "base_qwen3_14b"):
            md = report["models"][mkey]
            if not all(s in md for s in SUITE_ORDER):
                continue
            mp = sum(md[s]["passed"] for s in SUITE_ORDER)
            mn = sum(md[s]["n"] for s in SUITE_ORDER)
            mt = sum(md[s]["tokens_sum"] for s in SUITE_ORDER)
            ms = sum(md[s]["elapsed_sec"] for s in SUITE_ORDER)
            print(f"  {mkey:22s} | {mp:3d}/{mn} ({100*mp/mn:5.2f}%, {mp-bp:+d}) | tok={mt} ({100*(mt-bt)/bt:+.1f}%) | {ms:.1f}s ({bs/max(1e-6,ms):.3f}x)", flush=True)
            for s in SUITE_ORDER:
                b, r = base_d[s], md[s]
                print(f"    {s:16s} | Base {b['passed']:3d}/{b['n']} ({b['mean_tokens']:6.1f}t) | {mkey} {r['passed']:3d}/{r['n']} ({r['mean_tokens']:6.1f}t) | {r['passed']-b['passed']:+d} ({100*(r['mean_tokens']-b['mean_tokens'])/max(1e-6,b['mean_tokens']):+.1f}% tok)", flush=True)
    report["total_sec"] = round(time.perf_counter() - t_all, 2)
    report["completed"] = True
    save_report(report)
    print("STAGE1_SWEEP_ALL_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
