"""PC-E010-OMNI-SWE-3TIER-PRO6000: 3-Way Orthogonality + Rank-48 Omni-SWE Composition + Full 3-Tier Benchmarks.

Self-contained resumable script for Colab RTX PRO 6000 Blackwell (96 GB):
  - Phase 0: Download Axyndra-Research/Axyndra-35B-A3B-Omni-LoRA (r=32, alpha=64; [Math/Code 0:16, GUI 16:32])
    + load PC-E009 SWE-Skill4-L075 (r=16, alpha=32) from Drive.
    Compute exact Gram-trace 3-way pairwise cos(ΔW) across all 100 shared language layers.
    Block-stack into rank-48 Axyndra-35B-A3B-Omni-SWE-LoRA (r=48, alpha=96, 102 layers) -> Drive.
    Single-load 4-mode retention + strictly unseen held-out SWE-rebench NLL (n=50, skipped first 13,000 rows):
      modes = (base, omni_v1, swe_l075, omni_swe).
  - Batched Parity Check: bs=2 vs bs=1 greedy 32t exact match on base (auto-fallback to bs=1 if mismatch).
  - Phase 1 (Tier 2 Core, n=210, reasoning_effort="low", max_new=2048):
      gsm8k_dev (50), math500_dev_l35 (30), amc2023 (40), aime2024 (30), humaneval_dev (35), mbpp_dev (25).
  - Phase 2 (Tier 3 GUI Grounding, ScreenSpot-Pro n=200 stratified seed=20261223, max_pixels=921600,
      reasoning_effort="off", max_new=64): hit rate, icon/text breakdown, mean_center_l2, parse_rate.
  - Phase 3 (Tier 1 OOD, n=770, reasoning_effort="low", max_new=4096):
      humaneval_plus (164), mbpp_plus (378), hmmt_feb_2025 (30), gpqa_diamond (198).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import random
import re
import subprocess
import sys
import time
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from huggingface_hub import snapshot_download
from safetensors.torch import load_file, save_file
from transformers import AutoModelForImageTextToText, AutoProcessor, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from path_b.verifiers.code_sandbox import check_python_syntax, extract_python_code  # noqa: E402
from path_b.verifiers.thinking_math import verify_math_thinking  # noqa: E402

RUN_ID = "PC-E010-OMNI-SWE-3TIER-PRO6000"
MODEL_ID = "Qwen/Qwen4-35B-A3B-FP8"
OMNI_V1_REPO = "Axyndra-Research/Axyndra-35B-A3B-Omni-LoRA"
OMNI_V1_LOCAL = Path("/content/omni_v1_lora")
SWE_DIR = Path("/content/drive/MyDrive/Axyndra_35B_SWE_Skill4/Axyndra-35B-A3B-SWE-Skill4-L075")
VAULT_DIR = Path("/content/drive/MyDrive/Axyndra_35B_Omni_SWE")
OMNI_SWE_DIR = VAULT_DIR / "Axyndra-35B-A3B-Omni-SWE-LoRA"
OUT_JSON = VAULT_DIR / f"{RUN_ID}.json"
SWE_HELDOUT_CACHE = VAULT_DIR / "swe_heldout50_tokenized.pt"
R2_RELEASE_ZIP = Path("/content/drive/MyDrive/Axyndra_14B_R2/axyndra_14b_r2_release.zip")
R2_RELEASE_DIR = Path("/content/r2_release")

SEED = 20261225
SSP_SEED = 20261223
SSP_N = 200
SSP_MAX_PIXELS = 921600
SWE_SKIP_ROWS = 13000
SWE_HELDOUT_N = 50
SWE_MAX_LEN = 2048

CHAT_PROBES = [
    ("Explain why the sky appears blue in two clear sentences.", "The sky appears blue because molecules in Earth's atmosphere scatter shorter blue wavelengths of sunlight much more strongly than longer red wavelengths, a phenomenon called Rayleigh scattering. When you look up away from the sun, that scattered blue light reaches your eyes from all directions."),
    ("What is the derivative of f(x) = x^3 * sin(x)?", "Using the product rule, f'(x) = 3x^2 * sin(x) + x^3 * cos(x)."),
    ("Write a concise Python function to check if a string is a palindrome.", "def is_palindrome(s: str) -> bool:\n    clean = ''.join(ch.lower() for ch in s if ch.isalnum())\n    return clean == clean[::-1]"),
    ("Summarize the difference between TCP and UDP.", "TCP is connection-oriented and guarantees reliable, ordered delivery through acknowledgments and retransmissions. UDP is connectionless with lower overhead and latency, making it ideal for real-time audio, video, and gaming where occasional packet loss is acceptable."),
    ("Give three practical tips for debugging a flaky unit test.", "First, run the test repeatedly in isolation and under parallel load to distinguish state leakage from timing races. Second, freeze clocks, seeds, and external I/O dependencies. Third, log exact inputs and intermediate states on failure so nondeterministic bugs become reproducible."),
    ("What causes ocean tides on Earth?", "Ocean tides are primarily caused by the gravitational pull of the Moon and, to a lesser extent, the Sun, combined with Earth's rotation. This creates differential gravitational forces that produce tidal bulges on opposite sides of the planet."),
    ("Convert 72 degrees Fahrenheit to Celsius and show the formula.", "Using C = (F - 32) * 5/9, C = (72 - 32) * 5/9 = 40 * 5/9 ≈ 22.22°C."),
    ("Briefly explain what idempotency means in HTTP APIs.", "An HTTP operation is idempotent if making the same request multiple times produces the same server state as making it once. GET, PUT, and DELETE are defined as idempotent, while POST is generally not."),
]

GROUNDING_PROMPT_TEMPLATE = (
    "You are a precise desktop GUI grounding assistant.\n"
    "Find the UI element described below on the screenshot.\n"
    "Instruction: {instruction}\n\n"
    "Return ONLY the click location in normalized coordinates [0, 1] using the exact format:\n"
    "click(x=0.XXX, y=0.YYY)"
)

_RE_CLICK_KV = re.compile(r"click\s*\(\s*x\s*=\s*([0-9]*\.?[0-9]+)\s*,\s*y\s*=\s*([0-9]*\.?[0-9]+)\s*\)", re.IGNORECASE)
_RE_JSON_PT = re.compile(r"[\"']?(?:point|coordinate|coords|click)[\"']?\s*[:=]\s*[\[\(]\s*([0-9]*\.?[0-9]+)\s*,\s*([0-9]*\.?[0-9]+)\s*[\]\)]", re.IGNORECASE)
_RE_CLICK_POS = re.compile(r"click\s*\(\s*([0-9]*\.?[0-9]+)\s*,\s*([0-9]*\.?[0-9]+)\s*\)", re.IGNORECASE)
_RE_PAIR = re.compile(r"[\[\(]\s*([0-9]*\.?[0-9]+)\s*,\s*([0-9]*\.?[0-9]+)\s*[\]\)]")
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


def save_report(report: dict[str, Any]) -> None:
    VAULT_DIR.mkdir(parents=True, exist_ok=True)
    tmp = OUT_JSON.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    tmp.replace(OUT_JSON)


def enable_qwen4_safe_fp8_backward() -> bool:
    try:
        from transformers.models.qwen4_moe import modeling_qwen4_moe as q4_mod

        if getattr(q4_mod.Qwen4MoeTextQSAIndexer, "_axyndra_bmm_patched", False):
            return True

        def _safe_indexer_forward(self, hidden_states, position_embeddings, attention_mask=None, cache=None, **kwargs):
            if cache is None and "past_key_values" in kwargs:
                cache = kwargs.pop("past_key_values")
            with torch.no_grad():
                batch_size, seq_length, _ = hidden_states.shape
                hidden_shape = (batch_size, seq_length, -1, self.index_head_dim)
                group_size = self.compress_ratio
                tail = cache.get_compression_tail(self.layer_idx) if cache is not None else None
                cos, sin = position_embeddings
                qk = self.index_qk_proj(hidden_states)
                q, k = torch.split(
                    qk, [self.index_n_heads * self.index_head_dim, self.index_kv_heads * self.index_head_dim], dim=-1
                )
                q = q4_mod.apply_rotary_pos_emb(
                    self.q_layernorm(q.reshape(*hidden_shape)), cos=cos, sin=sin, unsqueeze_dim=2
                )
                k = k.reshape(*hidden_shape).squeeze(2)
                rope_dim = cos.shape[-1]
                states = torch.cat((k, cos.expand(batch_size, -1, -1), sin.expand(batch_size, -1, -1)), dim=-1)
                groups, tail = q4_mod.prepare_compression_groups(
                    states, attention_mask, group_size=group_size, tail=tail, **kwargs
                )
                keys, cos_groups, sin_groups = groups.split([self.index_head_dim, rope_dim, rope_dim], dim=-1)
                k = self.k_layernorm(keys.float().mean(dim=2).to(k.dtype))
                k = q4_mod.apply_rotary_pos_emb(
                    k.unsqueeze(2), cos=cos_groups[:, :, 0], sin=sin_groups[:, :, 0], unsqueeze_dim=2
                ).squeeze(2)
                if cache is not None:
                    k = cache.update_compressed_states(
                        k, self.layer_idx, attention_mask, seq_length, group_size=group_size, tail=tail, groups=groups
                    )
                q_2d = q.float().reshape(batch_size, seq_length * self.index_n_heads, self.index_head_dim).contiguous()
                k_t = k.float().transpose(-1, -2).contiguous()
                scores = torch.bmm(q_2d, k_t).reshape(batch_size, seq_length, self.index_n_heads, -1)
                scores = scores.relu().sum(dim=-2) / math.sqrt(self.index_head_dim)
                return q4_mod.select_compression_indices(
                    scores, attention_mask, self.token_budget, group_size=group_size, **kwargs
                )

        q4_mod.Qwen4MoeTextQSAIndexer.forward = _safe_indexer_forward
        q4_mod.Qwen4MoeTextQSAIndexer._axyndra_bmm_patched = True
        return True
    except Exception as e:
        print(f"[WARN] safe_fp8_backward patch skipped: {e}", flush=True)
        return False


class MultiModeLoRALinear(nn.Module):
    """Holds rank-48 stacked [Math/Code 0:16 | GUI 16:32 | SWE 32:48] with instant mode toggling."""

    def __init__(self, base_layer: nn.Module, A48: torch.Tensor, B48: torch.Tensor, scale: float = 2.0) -> None:
        super().__init__()
        self.base_layer = base_layer
        for p in self.base_layer.parameters():
            p.requires_grad_(False)
        self.scale = float(scale)
        self.mode = "omni_swe"
        dev = getattr(base_layer, "weight", None)
        dev = dev.device if dev is not None else torch.device("cuda:0")
        self.register_buffer("lora_A", A48.to(device=dev, dtype=torch.bfloat16).contiguous(), persistent=False)
        self.register_buffer("lora_B", B48.to(device=dev, dtype=torch.bfloat16).contiguous(), persistent=False)

    def set_mode(self, mode: str) -> None:
        assert mode in ("base", "omni_v1", "swe_l075", "omni_swe"), f"Invalid mode: {mode}"
        self.mode = mode

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base_layer(x)
        if self.mode == "base":
            return y
        if self.mode == "omni_v1":
            a, b = self.lora_A[:32], self.lora_B[:, :32]
        elif self.mode == "swe_l075":
            a, b = self.lora_A[32:48], self.lora_B[:, 32:48]
        else:
            a, b = self.lora_A, self.lora_B
        dx = F.linear(F.linear(x.to(a.dtype), a), b) * self.scale
        return y + dx.to(y.dtype)


def gram_cos_and_norm(A1: torch.Tensor, B1: torch.Tensor, A2: torch.Tensor, B2: torch.Tensor) -> float:
    """Exact cosine similarity between B1@A1 and B2@A2 without materializing full (out x in) matrix."""
    # ||B A||_F^2 = Tr((B^T B)(A A^T))
    n1_sq = float(((B1.T @ B1) * (A1 @ A1.T)).sum().item())
    n2_sq = float(((B2.T @ B2) * (A2 @ A2.T)).sum().item())
    if n1_sq <= 1e-24 or n2_sq <= 1e-24:
        return 0.0
    ip = float(((B1.T @ B2) * (A1 @ A2.T)).sum().item())
    return ip / math.sqrt(n1_sq * n2_sq)


def compose_omni_swe() -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    if not (OMNI_V1_LOCAL / "adapter_model.safetensors").exists():
        print(f"[COMPOSE] Downloading {OMNI_V1_REPO} -> {OMNI_V1_LOCAL}...", flush=True)
        snapshot_download(repo_id=OMNI_V1_REPO, local_dir=str(OMNI_V1_LOCAL))
    assert (SWE_DIR / "adapter_model.safetensors").exists(), f"Missing SWE adapter: {SWE_DIR}"

    cfg_o = json.loads((OMNI_V1_LOCAL / "adapter_config.json").read_text(encoding="utf-8"))
    cfg_s = json.loads((SWE_DIR / "adapter_config.json").read_text(encoding="utf-8"))
    s_o = float(cfg_o["lora_alpha"]) / float(cfg_o["r"])
    s_s = float(cfg_s["lora_alpha"]) / float(cfg_s["r"])
    assert int(cfg_o["r"]) == 32 and int(cfg_s["r"]) == 16
    assert abs(s_o - 2.0) < 1e-6 and abs(s_s - 2.0) < 1e-6, f"Scale mismatch: {s_o} vs {s_s}"

    st_o = load_file(str(OMNI_V1_LOCAL / "adapter_model.safetensors"), device="cpu")
    st_s = load_file(str(SWE_DIR / "adapter_model.safetensors"), device="cpu")
    pref = "base_model.model."
    mods_o = sorted({k[len(pref) : -len(".lora_A.weight")] for k in st_o if k.startswith(pref) and k.endswith(".lora_A.weight")})
    mods_s = sorted({k[len(pref) : -len(".lora_A.weight")] for k in st_s if k.startswith(pref) and k.endswith(".lora_A.weight")})
    all_mods = sorted(set(mods_o) | set(mods_s))
    shared_mods = sorted(set(mods_o) & set(mods_s))
    print(f"[COMPOSE] omni_v1={len(mods_o)}, swe_l075={len(mods_s)}, union={len(all_mods)}, shared={len(shared_mods)}", flush=True)

    cos_mg, cos_ms, cos_gs = [], [], []
    out_st: dict[str, torch.Tensor] = {}
    max_err = 0.0
    for m in all_mods:
        ka, kb = f"{pref}{m}.lora_A.weight", f"{pref}{m}.lora_B.weight"
        Ao, Bo = st_o[ka].float(), st_o[kb].float()
        if ka in st_s:
            As, Bs = st_s[ka].float(), st_s[kb].float()
            A_math, B_math = Ao[:16], Bo[:, :16]
            A_gui, B_gui = Ao[16:32], Bo[:, 16:32]
            cos_mg.append(gram_cos_and_norm(A_math, B_math, A_gui, B_gui))
            cos_ms.append(gram_cos_and_norm(A_math, B_math, As, Bs))
            cos_gs.append(gram_cos_and_norm(A_gui, B_gui, As, Bs))
            A_new = torch.cat([Ao, As], dim=0)
            B_new = torch.cat([Bo, Bs], dim=1)
            dw_ref = s_o * (Bo @ Ao) + s_s * (Bs @ As)
        else:
            A_new = torch.cat([Ao, torch.zeros((16, Ao.shape[1]), dtype=torch.float32)], dim=0)
            B_new = torch.cat([Bo, torch.zeros((Bo.shape[0], 16), dtype=torch.float32)], dim=1)
            dw_ref = s_o * (Bo @ Ao)
        dw_got = 2.0 * (B_new @ A_new)
        max_err = max(max_err, float((dw_got - dw_ref).abs().max().item()))
        out_st[ka] = A_new.contiguous()
        out_st[kb] = B_new.contiguous()

    assert max_err < 1e-4, f"Rank-48 reconstruction err too high: {max_err}"

    def _stats(vs: list[float]) -> dict[str, float]:
        mean_v = sum(vs) / max(1, len(vs))
        abs_mean = sum(abs(v) for v in vs) / max(1, len(vs))
        deg = math.degrees(math.acos(max(-1.0, min(1.0, mean_v))))
        return {
            "n_layers": len(vs),
            "mean_cos": round(mean_v, 6),
            "mean_abs_cos": round(abs_mean, 6),
            "angle_deg": round(deg, 2),
            "min_cos": round(min(vs), 6),
            "max_cos": round(max(vs), 6),
        }

    ortho = {
        "Math_Code_vs_GUI": _stats(cos_mg),
        "Math_Code_vs_SWE": _stats(cos_ms),
        "GUI_vs_SWE": _stats(cos_gs),
    }

    OMNI_SWE_DIR.mkdir(parents=True, exist_ok=True)
    sf_path = OMNI_SWE_DIR / "adapter_model.safetensors"
    save_file(out_st, str(sf_path), metadata={"format": "pt"})
    sha = hashlib.sha256(sf_path.read_bytes()).hexdigest()
    out_cfg = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "base_model_name_or_path": MODEL_ID,
        "r": 48,
        "lora_alpha": 96.0,
        "lora_dropout": 0.0,
        "bias": "none",
        "target_modules": sorted(set(cfg_o["target_modules"]) | set(cfg_s["target_modules"])),
        "inference_mode": True,
    }
    (OMNI_SWE_DIR / "adapter_config.json").write_text(json.dumps(out_cfg, indent=2), encoding="utf-8")
    meta = {
        "n_layers": len(all_mods),
        "n_shared_lang_layers": len(shared_mods),
        "r_new": 48,
        "alpha_new": 96.0,
        "max_abs_reconstruction_err": max_err,
        "adapter_safetensors_sha256": sha,
        "size_mb": round(sf_path.stat().st_size / 1e6, 2),
        "orthogonality": ortho,
    }
    (OMNI_SWE_DIR / "axyndra_compose_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[COMPOSE OK] max_err={max_err:.2e} | size={meta['size_mb']} MB | ortho={json.dumps(ortho)}", flush=True)
    return out_st, meta


def wrap_multimode(model: Any, st48: dict[str, torch.Tensor]) -> list[MultiModeLoRALinear]:
    pref = "base_model.model."
    mods = sorted({k[len(pref) : -len(".lora_A.weight")] for k in st48 if k.startswith(pref) and k.endswith(".lora_A.weight")})
    wrapped: list[MultiModeLoRALinear] = []
    for full_name in mods:
        parent_name = full_name.rsplit(".", 1)[0] if "." in full_name else ""
        leaf = full_name.rsplit(".", 1)[-1]
        parent = model.get_submodule(parent_name) if parent_name else model
        mm = MultiModeLoRALinear(
            getattr(parent, leaf),
            st48[f"{pref}{full_name}.lora_A.weight"],
            st48[f"{pref}{full_name}.lora_B.weight"],
            scale=2.0,
        )
        setattr(parent, leaf, mm)
        wrapped.append(mm)
    assert len(wrapped) == 102, f"Expected 102 wrapped modules, got {len(wrapped)}"
    return wrapped


def set_all_modes(wrapped: list[MultiModeLoRALinear], mode: str) -> None:
    for m in wrapped:
        m.set_mode(mode)


# ---------------------------------------------------------------------------
# Phase 0: WT2 4K, 8-Probe Chat KL, Strictly Unseen Held-Out SWE-rebench NLL
# ---------------------------------------------------------------------------

def render_swe_example(row: dict[str, Any]) -> tuple[str, str] | None:
    if int(row.get("resolved", 0) or 0) != 1:
        return None
    if str(row.get("exit_status", "")) != "completed":
        return None
    patch = str(row.get("model_patch") or "").strip()
    if not patch or len(patch) > 12000:
        return None
    raw_traj = row.get("trajectory")
    if not raw_traj:
        return None
    try:
        traj = json.loads(raw_traj) if isinstance(raw_traj, str) else raw_traj
    except Exception:
        return None
    events = traj.get("events") or []
    issue_text = ""
    actions: list[str] = []
    for ev in events:
        et = ev.get("type")
        if et == "prompt" and not issue_text:
            for msg in ev.get("messages") or []:
                if msg.get("role") == "user":
                    issue_text = str(msg.get("content") or "").strip()
                    break
        elif et == "tool_call":
            tool = str(ev.get("tool") or "tool")
            inp = ev.get("input") or {}
            if tool in ("Edit", "Write", "MultiEdit", "Bash", "StrReplace"):
                compact = json.dumps(inp, ensure_ascii=False)
                if len(compact) <= 600:
                    actions.append(f"[{tool}] {compact}")
        elif et in ("assistant", "message") and ev.get("role") == "assistant":
            c = str(ev.get("content") or "").strip()
            if c:
                actions.append(c[:400])
    if not issue_text or len(issue_text) > 5000:
        return None
    repo = str(row.get("repo") or "")
    prompt = (
        f"You are an expert autonomous software engineering agent fixing an issue in repository `{repo}`.\n"
        "Plan your edits concisely, list key tool calls, and output the final unified git diff patch.\n\n"
        f"## Issue\n{issue_text}"
    )
    steps_txt = "\n".join(actions[:12]) if actions else "Locate the relevant module, apply a minimal targeted fix, and verify tests pass."
    target = f"</think>\n### Agent Actions\n{steps_txt}\n\n### Final Patch\n```diff\n{patch}\n```"
    return prompt, target


def load_swe_heldout50(tok: Any) -> list[tuple[list[int], int]]:
    if SWE_HELDOUT_CACHE.exists():
        data = torch.load(str(SWE_HELDOUT_CACHE), weights_only=False)
        print(f"[SWE HELDOUT] Loaded {len(data)} cached unseen trajectories from {SWE_HELDOUT_CACHE}", flush=True)
        return data
    print(f"[SWE HELDOUT] Skipping first {SWE_SKIP_ROWS} rows, collecting {SWE_HELDOUT_N} strictly unseen resolved trajectories...", flush=True)
    ds = load_dataset("nebius/SWE-rebench-leaderboard-trajectories", "python_spring2026", split="train", streaming=True)
    out: list[tuple[list[int], int]] = []
    seen = 0
    for row in ds:
        seen += 1
        if seen <= SWE_SKIP_ROWS:
            continue
        pair = render_swe_example(row)
        if pair is None:
            continue
        p_txt, t_txt = pair
        try:
            p_str = tok.apply_chat_template([{"role": "user", "content": p_txt}], tokenize=False, add_generation_prompt=True)
        except Exception:
            p_str = f"<|im_start|>user\n{p_txt}<|im_end|>\n<|im_start|>assistant\n<think>\n"
        p_ids = tok(p_str, add_special_tokens=False)["input_ids"]
        t_ids = tok(t_txt, add_special_tokens=False)["input_ids"]
        if tok.eos_token_id is not None:
            t_ids.append(int(tok.eos_token_id))
        if len(t_ids) < 32:
            continue
        full = p_ids + t_ids
        if len(full) > SWE_MAX_LEN:
            if len(p_ids) >= SWE_MAX_LEN - 256:
                continue
            full = full[:SWE_MAX_LEN]
        out.append((full, len(p_ids)))
        if len(out) >= SWE_HELDOUT_N:
            break
    print(f"[SWE HELDOUT OK] got={len(out)} (scanned up to row {seen})", flush=True)
    assert len(out) >= 20, f"Too few held-out SWE examples: {len(out)}"
    VAULT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(out, str(SWE_HELDOUT_CACHE))
    return out


def build_wt2_blocks(tok: Any, n_blocks: int = 4, seq_len: int = 1024) -> list[torch.Tensor]:
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    txt = "\n\n".join(x["text"] for x in ds if x["text"].strip())
    ids = tok(txt, return_tensors="pt", add_special_tokens=False).input_ids[0]
    return [ids[i * seq_len : (i + 1) * seq_len] for i in range(n_blocks)]


@torch.no_grad()
def eval_phase0_mode(
    model: nn.Module,
    tok: Any,
    wt2_blocks: list[torch.Tensor],
    swe_heldout: list[tuple[list[int], int]],
    base_logits: list[torch.Tensor] | None,
    dev: torch.device,
) -> tuple[dict[str, Any], list[torch.Tensor]]:
    model.eval()
    vsz = model.config.text_config.vocab_size
    tot_nll, tot_tok = 0.0, 0
    for b in wt2_blocks:
        ids = b.unsqueeze(0).to(dev)
        logits = model(input_ids=ids, use_cache=False).logits[:, :-1, :].reshape(-1, vsz)
        tgt = ids[:, 1:].reshape(-1)
        for s in range(0, tgt.numel(), 256):
            tot_nll += F.cross_entropy(logits[s : s + 256].float(), tgt[s : s + 256], reduction="sum").item()
            tot_tok += tgt[s : s + 256].numel()
    wt2_nll = tot_nll / max(1, tot_tok)

    c_nll_sum, c_tok, kl_vals = 0.0, 0, []
    saved_logits: list[torch.Tensor] = []
    for idx, (u_msg, a_msg) in enumerate(CHAT_PROBES):
        p_str = tok.apply_chat_template([{"role": "user", "content": u_msg}], tokenize=False, add_generation_prompt=True)
        p_ids = tok(p_str, add_special_tokens=False)["input_ids"]
        a_ids = tok(f"</think>\n{a_msg}", add_special_tokens=False)["input_ids"]
        full = torch.tensor([p_ids + a_ids], dtype=torch.long, device=dev)
        logits = model(input_ids=full, use_cache=False).logits[0, len(p_ids) - 1 : -1, :].float()
        tgt = full[0, len(p_ids) :]
        c_nll_sum += F.cross_entropy(logits, tgt, reduction="sum").item()
        c_tok += tgt.numel()
        if base_logits is None:
            saved_logits.append(logits.cpu())
        else:
            p0 = F.log_softmax(base_logits[idx].to(dev), dim=-1)
            q = F.log_softmax(logits, dim=-1)
            kl_vals.append(float((p0.exp() * (p0 - q)).sum(dim=-1).mean().item()))

    s_nll_sum, s_tok = 0.0, 0
    for full_ids, p_len in swe_heldout:
        ft = torch.tensor([full_ids], dtype=torch.long, device=dev)
        logits = model(input_ids=ft, use_cache=False).logits[0, p_len - 1 : -1, :]
        tgt = ft[0, p_len:]
        for s in range(0, tgt.numel(), 256):
            s_nll_sum += F.cross_entropy(logits[s : s + 256].float(), tgt[s : s + 256], reduction="sum").item()
            s_tok += tgt[s : s + 256].numel()

    return {
        "wt2_4k_nll": round(wt2_nll, 5),
        "wt2_4k_ppl": round(math.exp(min(20.0, wt2_nll)), 4),
        "chat_nll": round(c_nll_sum / max(1, c_tok), 5),
        "mean_kl": round(sum(kl_vals) / max(1, len(kl_vals)), 6) if kl_vals else 0.0,
        "max_kl": round(max(kl_vals), 6) if kl_vals else 0.0,
        "swe_heldout50_nll": round(s_nll_sum / max(1, s_tok), 5),
        "swe_heldout50_tokens": int(s_tok),
    }, saved_logits


# ---------------------------------------------------------------------------
# Decoding & Scoring Helpers (Tier 1, Tier 2, Tier 3)
# ---------------------------------------------------------------------------

def decode_qwen4_safe(tok: Any, ids: list[int], prompt_txt: str = "") -> str:
    eos_id, pad_id = tok.eos_token_id, tok.pad_token_id
    cut = len(ids)
    for i, tid in enumerate(ids):
        if (eos_id is not None and tid == eos_id) or (pad_id is not None and tid == pad_id):
            cut = i
            break
    raw = tok.decode(ids[:cut], skip_special_tokens=False)
    for s in ("<|im_end|>", "<|endoftext|>", "<|end_of_text|>"):
        raw = raw.replace(s, "")
    if prompt_txt.endswith("<think>\n") and not raw.lstrip().startswith("<think>"):
        raw = "<think>\n" + raw
    return raw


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
        if ms and ms[-1].group(1).upper() in vset:
            return ms[-1].group(1).upper()
    ms = list(_RE_STANDALONE.finditer(post))
    if ms and ms[-1].group(1).upper() in vset:
        return ms[-1].group(1).upper()
    for ch in reversed(re.findall(r"(?<![A-Za-z])([A-J])(?![A-Za-z])", post[-40:])):
        if ch in vset:
            return ch
    return None


def run_python_tests(code: str, test_code: str, entry_point: str = "", timeout_s: float = 5.0) -> bool:
    if not check_python_syntax(code):
        return False
    has_call = bool(re.search(r"(?m)^\s*check\s*\(", test_code))
    suffix = f"\ncheck({entry_point})\n" if entry_point and not has_call else ""
    script = f"{code}\n\n{test_code}\n{suffix}"
    try:
        proc = subprocess.run([sys.executable, "-I", "-c", script], capture_output=True, text=True, timeout=timeout_s)
        return proc.returncode == 0
    except Exception:
        return False


def build_prompt_text_suite(suite: str, row: dict[str, Any]) -> str:
    if suite in ("gsm8k_dev", "math500_dev_l35", "amc2023", "aime2024", "hmmt_feb_2025"):
        return f"{row['problem']}\n\nPut your final answer in \\boxed{{}}."
    if suite == "gpqa_diamond":
        opts = row.get("choices")
        if opts:
            if isinstance(opts, dict):
                opts_txt = "\n".join(f"{k}. {v}" for k, v in opts.items())
                valid = "".join(opts.keys())
            else:
                letters = "ABCDEFGHIJ"
                opts_txt = "\n".join(f"{letters[i]}. {o}" for i, o in enumerate(opts))
                valid = letters[: len(opts)]
            return f"{row['question']}\n\n{opts_txt}\n\nChoose the single best option ({valid[0]}-{valid[-1]}) and end with \\boxed{{LETTER}}."
        return f"{str(row['question']).strip()}\n\nChoose the single best option (A-D) and end with \\boxed{{LETTER}}."
    if suite in ("humaneval_dev", "humaneval_plus"):
        return f"Complete the following Python function. Return the complete function including all imports and signature inside a ```python``` block.\n\n```python\n{row['prompt']}\n```"
    if suite in ("mbpp_dev", "mbpp_plus"):
        ex = (row.get("test_list") or [""])[0]
        hint = f"\nYour function must pass this test (use the exact function name):\n{ex}\n" if ex else ""
        return f"{row['prompt']}\n{hint}\nReturn only valid Python code inside a ```python``` block."
    raise ValueError(f"Unknown suite: {suite}")


def score_text_item(suite: str, row: dict[str, Any], raw_txt: str) -> bool:
    if suite in ("gsm8k_dev", "math500_dev_l35", "amc2023", "aime2024", "hmmt_feb_2025"):
        return bool(verify_math_thinking(raw_txt, row["answer"]).get("correct"))
    if suite == "gpqa_diamond":
        return extract_mcq_letter(raw_txt, "ABCD") == row["answer"]
    if suite in ("humaneval_dev", "humaneval_plus"):
        return run_python_tests(extract_python_code(raw_txt), row["test"], row.get("entry_point", ""))
    if suite == "mbpp_dev":
        code = extract_python_code(raw_txt)
        t_code = (row.get("setup_code") or "") + "\n" + "\n".join(row.get("test_list") or [])
        return run_python_tests(code, t_code)
    if suite == "mbpp_plus":
        return run_python_tests(extract_python_code(raw_txt), row["test"], row.get("entry_point", ""))
    raise ValueError(f"Unknown suite: {suite}")


@torch.no_grad()
def check_batched_parity(model: Any, tok: Any, rows: list[dict[str, Any]]) -> bool:
    tok.padding_side = "left"
    eos_id = tok.eos_token_id
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else eos_id
    prompts = [
        tok.apply_chat_template(
            [{"role": "user", "content": build_prompt_text_suite("gsm8k_dev", r)}],
            tokenize=False, add_generation_prompt=True, reasoning_effort="low",
        )
        for r in rows[:2]
    ]
    ids_list = [tok(p, add_special_tokens=False)["input_ids"] for p in prompts]
    singles = []
    for ids in ids_list:
        it = torch.tensor([ids], dtype=torch.long, device="cuda:0")
        g = model.generate(input_ids=it, max_new_tokens=32, do_sample=False, use_cache=True, eos_token_id=eos_id, pad_token_id=pad_id)
        singles.append(g[0, len(ids) :].cpu().tolist())
    max_len = max(len(x) for x in ids_list)
    inp = torch.tensor([[pad_id] * (max_len - len(x)) + x for x in ids_list], dtype=torch.long, device="cuda:0")
    attn = torch.tensor([[0] * (max_len - len(x)) + [1] * len(x) for x in ids_list], dtype=torch.long, device="cuda:0")
    gb = model.generate(input_ids=inp, attention_mask=attn, max_new_tokens=32, do_sample=False, use_cache=True, eos_token_id=eos_id, pad_token_id=pad_id)
    batched = gb[:, max_len:].cpu().tolist()
    ok = (singles[0] == batched[0]) and (singles[1] == batched[1])
    print(f"[BATCH PARITY] bs=2 vs bs=1 exact_match={ok} (len0={len(ids_list[0])}, len1={len(ids_list[1])})", flush=True)
    return ok


@torch.no_grad()
def eval_text_suite(
    model: Any,
    tok: Any,
    suite: str,
    rows: list[dict[str, Any]],
    reasoning_effort: str,
    max_new_tokens: int,
    init_bs: int,
    label: str,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    tok.padding_side = "left"
    eos_id = tok.eos_token_id
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else eos_id
    prepared = []
    for i, r in enumerate(rows):
        p_txt = tok.apply_chat_template(
            [{"role": "user", "content": build_prompt_text_suite(suite, r)}],
            tokenize=False, add_generation_prompt=True, reasoning_effort=reasoning_effort,
        )
        prepared.append((i, p_txt, r, tok(p_txt, add_special_tokens=False)["input_ids"]))
    prepared.sort(key=lambda x: len(x[3]))

    bs = init_bs
    pos = 0
    recs = []
    while pos < len(prepared):
        chunk = prepared[pos : pos + bs]
        max_len = max(len(x[3]) for x in chunk)
        inp = torch.tensor([[pad_id] * (max_len - len(x[3])) + x[3] for x in chunk], dtype=torch.long, device="cuda:0")
        attn = torch.tensor([[0] * (max_len - len(x[3])) + [1] * len(x[3]) for x in chunk], dtype=torch.long, device="cuda:0")
        try:
            gen = model.generate(
                input_ids=inp, attention_mask=attn, max_new_tokens=max_new_tokens,
                do_sample=False, use_cache=True, eos_token_id=eos_id, pad_token_id=pad_id,
            )
        except torch.cuda.OutOfMemoryError:
            del inp, attn
            gc.collect()
            torch.cuda.empty_cache()
            if bs <= 1:
                raise
            bs = max(1, bs // 2)
            print(f"  [OOM RETRY] {label} {suite} bs->{bs}", flush=True)
            continue
        g_slice = gen[:, max_len:].cpu().tolist()
        del inp, attn, gen
        for (orig_i, p_txt, row, _), g_ids in zip(chunk, g_slice):
            cut = len(g_ids)
            for j, tid in enumerate(g_ids):
                if tid == eos_id:
                    cut = j + 1
                    break
            kept = g_ids[:cut]
            trunc = (len(kept) >= max_new_tokens) and (eos_id not in kept)
            raw = decode_qwen4_safe(tok, kept, p_txt)
            ok = score_text_item(suite, row, raw)
            recs.append((orig_i, ok, len(kept), trunc))
        pos += len(chunk)
        if pos % max(1, min(64, bs * 4)) == 0 or pos == len(prepared):
            print(f"  [{label} {suite}] {pos}/{len(prepared)} | pass={sum(1 for r in recs if r[1])} | tok={sum(r[2] for r in recs)} | {time.perf_counter()-t0:.1f}s", flush=True)

    dt = round(time.perf_counter() - t0, 2)
    passed = sum(1 for r in recs if r[1])
    tok_sum = sum(r[2] for r in recs)
    truncs = sum(1 for r in recs if r[3])
    n = len(rows)
    res = {
        "n": n,
        "passed": passed,
        "acc_pct": round(100.0 * passed / max(1, n), 2),
        "tokens_sum": tok_sum,
        "mean_tokens": round(tok_sum / max(1, n), 1),
        "truncated": truncs,
        "elapsed_sec": dt,
        "tok_per_s": round(tok_sum / max(1e-6, dt), 1),
        "bs_used": bs,
    }
    print(f"[SUITE DONE] {label} {suite}: {passed}/{n} ({res['acc_pct']}%) | mean_tok={res['mean_tokens']} | trunc={truncs} | {dt}s ({res['tok_per_s']} tok/s)", flush=True)
    return res


def _resize_cap(img, max_pixels: int):
    w, h = img.size
    if w * h <= max_pixels:
        return img
    scale = math.sqrt(max_pixels / float(w * h))
    return img.resize((max(32, int(w * scale)), max(32, int(h * scale))))


def _parse_click_point(raw_text: str, img_w: int, img_h: int) -> tuple[float, float] | None:
    post, ok = strip_think_strict(raw_text)
    if not ok or not post:
        return None
    for pat in (_RE_CLICK_KV, _RE_JSON_PT, _RE_CLICK_POS, _RE_PAIR):
        ms = list(pat.finditer(post))
        if ms:
            x, y = float(ms[-1].group(1)), float(ms[-1].group(2))
            if x <= 1.0 and y <= 1.0:
                return (max(0.0, min(1.0, x)), max(0.0, min(1.0, y)))
            if img_w > 0 and img_h > 0 and (x > 1000.0 or y > 1000.0):
                return (max(0.0, min(1.0, x / img_w)), max(0.0, min(1.0, y / img_h)))
            if x <= 1000.0 and y <= 1000.0:
                return (max(0.0, min(1.0, x / 1000.0)), max(0.0, min(1.0, y / 1000.0)))
            return (max(0.0, min(1.0, x / max(1.0, img_w))), max(0.0, min(1.0, y / max(1.0, img_h))))
    return None


@torch.no_grad()
def eval_screenspot_pro(model: Any, processor: Any, items: list[dict[str, Any]], label: str) -> dict[str, Any]:
    t0 = time.perf_counter()
    tok = processor.tokenizer
    hits, parsed = 0, 0
    dists: list[float] = []
    by_ui: dict[str, list[bool]] = defaultdict(list)
    by_group: dict[str, list[bool]] = defaultdict(list)
    for idx, row in enumerate(items, start=1):
        img = row["image"].convert("RGB")
        orig_w, orig_h = img.size
        if "img_size" in row and isinstance(row["img_size"], (list, tuple)) and len(row["img_size"]) == 2:
            orig_w, orig_h = int(row["img_size"][0]), int(row["img_size"][1])
        bb = [float(v) for v in row["bbox"]]
        if max(bb) > 1.0:
            x1, y1, x2, y2 = bb[0] / orig_w, bb[1] / orig_h, bb[2] / orig_w, bb[3] / orig_h
        else:
            x1, y1, x2, y2 = bb
        img_in = _resize_cap(img, SSP_MAX_PIXELS)
        msgs = [{"role": "user", "content": [
            {"type": "image", "image": img_in},
            {"type": "text", "text": GROUNDING_PROMPT_TEMPLATE.format(instruction=row["instruction"])},
        ]}]
        p_txt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, reasoning_effort="off")
        inputs = processor(text=[p_txt], images=[img_in], return_tensors="pt").to("cuda:0")
        in_len = int(inputs["input_ids"].shape[1])
        gen = model.generate(
            **inputs, max_new_tokens=64, do_sample=False,
            pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id,
            eos_token_id=tok.eos_token_id,
        )
        raw = decode_qwen4_safe(tok, gen[0, in_len:].cpu().tolist(), p_txt)
        pt = _parse_click_point(raw, orig_w, orig_h)
        if pt is not None:
            parsed += 1
            px, py = pt
            hit = (x1 <= px <= x2) and (y1 <= py <= y2)
            dists.append(math.sqrt((px - 0.5 * (x1 + x2)) ** 2 + (py - 0.5 * (y1 + y2)) ** 2))
        else:
            hit = False
        hits += int(hit)
        by_ui[str(row.get("ui_type", "unknown"))].append(hit)
        by_group[str(row.get("group", "unknown"))].append(hit)
        if idx % 50 == 0 or idx == len(items):
            print(f"  [{label} SSP-{len(items)}] {idx}/{len(items)} | hits={hits} ({100*hits/idx:.1f}%) | parsed={parsed} | {time.perf_counter()-t0:.1f}s", flush=True)

    return {
        "n": len(items),
        "hits": hits,
        "acc_pct": round(100.0 * hits / max(1, len(items)), 2),
        "parse_rate_pct": round(100.0 * parsed / max(1, len(items)), 2),
        "mean_center_l2": round(sum(dists) / max(1, len(dists)), 5) if dists else 1.5,
        "by_ui_type": {k: {"n": len(v), "hits": sum(v), "acc_pct": round(100 * sum(v) / len(v), 2)} for k, v in sorted(by_ui.items())},
        "by_group": {k: {"n": len(v), "hits": sum(v), "acc_pct": round(100 * sum(v) / len(v), 2)} for k, v in sorted(by_group.items())},
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def sample_screenspot_pro_stratified(n: int = SSP_N, seed: int = SSP_SEED) -> list[dict[str, Any]]:
    ds = load_dataset("TIGER-Lab/ScreenSpot-Pro", split="validation")
    buckets: dict[tuple[str, str], list[int]] = defaultdict(list)
    for i in range(len(ds)):
        r = ds[i]
        buckets[(str(r.get("group", "g")), str(r.get("ui_type", "u")))].append(i)
    rng = random.Random(seed)
    total = len(ds)
    chosen: list[int] = []
    fracs = []
    for k in sorted(buckets):
        rng.shuffle(buckets[k])
        quota = n * len(buckets[k]) / total
        take = int(math.floor(quota))
        chosen.extend(buckets[k][:take])
        fracs.append((quota - take, k, take))
    fracs.sort(reverse=True)
    rem = n - len(chosen)
    for _, k, take in fracs:
        if rem <= 0:
            break
        if take < len(buckets[k]):
            chosen.append(buckets[k][take])
            rem -= 1
    chosen.sort()
    print(f"[SSP] Sampled {len(chosen)}/{total} stratified items (seed={seed})", flush=True)
    return [ds[i] for i in chosen]


def load_tier1_suites() -> dict[str, list[dict[str, Any]]]:
    if not (R2_RELEASE_DIR / "eval_suites" / "gpqa_diamond.json").exists():
        R2_RELEASE_DIR.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(R2_RELEASE_ZIP, "r") as zf:
            zf.extractall(R2_RELEASE_DIR)
        print(f"[UNZIP OK] -> {R2_RELEASE_DIR}", flush=True)
    es = R2_RELEASE_DIR / "eval_suites"
    return {
        s: json.loads((es / f"{s}.json").read_text(encoding="utf-8"))
        for s in ("humaneval_plus", "mbpp_plus", "hmmt_feb_2025", "gpqa_diamond")
    }


def load_tier2_suites() -> dict[str, list[dict[str, Any]]]:
    es = REPO_ROOT / "data" / "eval_suites"
    return {
        s: json.loads((es / f"{s}.json").read_text(encoding="utf-8"))
        for s in ("gsm8k_dev", "math500_dev_l35", "amc2023", "aime2024", "humaneval_dev", "mbpp_dev")
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--skip-tier1", action="store_true")
    ap.add_argument("--skip-ssp", action="store_true")
    args = ap.parse_args()

    t_all = time.perf_counter()
    seed_everything(SEED)
    gpu_name = torch.cuda.get_device_name(0)
    dev = torch.device("cuda:0")
    print(f"[{RUN_ID}] GPU={gpu_name} | fresh={args.fresh}", flush=True)

    # Load or init resumable report
    if OUT_JSON.exists() and not args.fresh:
        report = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        print(f"[RESUME] Loaded {OUT_JSON}", flush=True)
    else:
        report = {
            "run_id": RUN_ID,
            "model": MODEL_ID,
            "gpu": gpu_name,
            "seed": SEED,
            "phase0_retention": {},
            "tier2_2048": {"base": {}, "omni_swe": {}},
            "tier3_ssp200": {},
            "tier1_4096": {"base": {}, "omni_swe": {}},
            "completed": False,
        }

    # Compose rank-48 Omni-SWE + compute exact 3-way orthogonality
    st48, compose_meta = compose_omni_swe()
    report["compose_meta"] = compose_meta
    save_report(report)

    # Load Qwen4-35B-A3B-FP8 ONCE
    t_load = time.perf_counter()
    processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)
    tok = processor.tokenizer
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if hasattr(processor, "image_processor") and isinstance(getattr(processor.image_processor, "size", None), dict):
        processor.image_processor.size["longest_edge"] = SSP_MAX_PIXELS
        processor.image_processor.size["shortest_edge"] = 65536
    patched = enable_qwen4_safe_fp8_backward()
    model = AutoModelForImageTextToText.from_pretrained(MODEL_ID, trust_remote_code=True, device_map="cuda:0")
    wrapped = wrap_multimode(model, st48)
    del st48
    gc.collect()
    model.eval()
    print(f"[MODEL READY] {time.perf_counter()-t_load:.1f}s | fp8_patched={patched} | wrapped={len(wrapped)}", flush=True)

    # Phase 0: 4-mode retention + strictly unseen held-out SWE-rebench NLL
    if len(report["phase0_retention"]) < 4:
        wt2_blocks = build_wt2_blocks(tok, n_blocks=4, seq_len=1024)
        swe_heldout = load_swe_heldout50(tok)
        base_logits = None
        for mode in ("base", "omni_v1", "swe_l075", "omni_swe"):
            set_all_modes(wrapped, mode)
            res, saved = eval_phase0_mode(model, tok, wt2_blocks, swe_heldout, base_logits, dev)
            if base_logits is None:
                base_logits = saved
            report["phase0_retention"][mode] = res
            print(f"[PHASE 0] {mode:10s} | WT2={res['wt2_4k_ppl']:.4f} | chat={res['chat_nll']:.5f} | KL={res['mean_kl']:.6f} | SWE_held50={res['swe_heldout50_nll']:.5f}", flush=True)
            save_report(report)

    # Batched parity check (auto-fallback to bs=1 if mismatch)
    t2_data = load_tier2_suites()
    set_all_modes(wrapped, "base")
    batch_ok = check_batched_parity(model, tok, t2_data["gsm8k_dev"])
    report["batched_parity_ok"] = batch_ok
    save_report(report)

    bs_t2 = 12 if batch_ok else 1
    bs_t1_code = 16 if batch_ok else 1
    bs_t1_long = 8 if batch_ok else 1

    # Phase 1: Tier 2 Core (n=210, reasoning_effort="low", max_new=2048)
    for suite in ("gsm8k_dev", "math500_dev_l35", "amc2023", "aime2024", "humaneval_dev", "mbpp_dev"):
        for mode in ("base", "omni_swe"):
            if suite in report["tier2_2048"][mode]:
                print(f"[SKIP T2] {mode} {suite} already done", flush=True)
                continue
            set_all_modes(wrapped, mode)
            report["tier2_2048"][mode][suite] = eval_text_suite(
                model, tok, suite, t2_data[suite], "low", 2048, bs_t2, f"T2-{mode}"
            )
            save_report(report)

    # Phase 2: Tier 3 ScreenSpot-Pro (n=200 stratified, max_pixels=921600, off, 64t)
    if not args.skip_ssp and len(report["tier3_ssp200"]) < 2:
        ssp_items = sample_screenspot_pro_stratified(SSP_N, SSP_SEED)
        for mode in ("base", "omni_swe"):
            if mode in report["tier3_ssp200"]:
                continue
            set_all_modes(wrapped, mode)
            report["tier3_ssp200"][mode] = eval_screenspot_pro(model, processor, ssp_items, f"SSP-{mode}")
            print(f"[PHASE 2] {mode}: {report['tier3_ssp200'][mode]['acc_pct']}% (L2={report['tier3_ssp200'][mode]['mean_center_l2']})", flush=True)
            save_report(report)

    # Phase 3: Tier 1 OOD (n=770, reasoning_effort="low", max_new=4096)
    if not args.skip_tier1:
        t1_data = load_tier1_suites()
        for suite, bs_use in (
            ("humaneval_plus", bs_t1_code),
            ("mbpp_plus", bs_t1_code),
            ("hmmt_feb_2025", bs_t1_long),
            ("gpqa_diamond", bs_t1_long),
        ):
            for mode in ("base", "omni_swe"):
                if suite in report["tier1_4096"][mode]:
                    print(f"[SKIP T1] {mode} {suite} already done", flush=True)
                    continue
                set_all_modes(wrapped, mode)
                report["tier1_4096"][mode][suite] = eval_text_suite(
                    model, tok, suite, t1_data[suite], "low", 4096, bs_use, f"T1-{mode}"
                )
                save_report(report)

    report["total_sec"] = round(time.perf_counter() - t_all, 1)
    report["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
    report["completed"] = True
    save_report(report)
    print(f"\n=== PC_E010_ALL_DONE ({report['total_sec']}s, peak={report['peak_vram_gb']} GiB) -> {OUT_JSON} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
