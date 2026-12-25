"""PC-E009-CAT-35B-SWE-SKILL4-PRO6000: 4th Orthogonal Skill (Curated SWE-rebench Agentic Coding).

Self-contained Dual-LoRA Catalyzed Finetuning script for Colab RTX PRO 6000 Blackwell (96 GB):
  - Base: Qwen/Qwen4-35B-A3B-FP8 (frozen; patches Qwen4MoeTextQSAIndexer.forward for safe FP8 bwd)
  - Wrapped layers: exact same 100 language attention/GDN projections as PC-E008
    (q_proj, k_proj, v_proj, o_proj, in_proj_qkv, out_proj; excludes experts, lm_head, visual/vision)
  - Phase A (Catalyst, 100 steps x 4 x 1024t, lr=5e-5): streamed HuggingFaceFW/fineweb-edu sample-10BT
    Asserts task_grads_nonzero == 0.
  - Phase B (SWE Skill #4, 150 steps x 4 = 600 examples, max_seq_len=2048, lr=2e-5):
    Curated resolved==1 & exit_status=="completed" Python trajectories streamed from
    nebius/SWE-rebench-leaderboard-trajectories (config="python_spring2026").
    Trains ONLY on assistant tool calls / edits / final model_patch (user/tool results masked -100).
    Asserts cat_grads_nonzero_max == 0.
  - Phase C (Single-Load Retention Sweep, lambda in {0.00, 0.50, 0.75, 1.00}):
    WT2 4K (Salesforce/wikitext wikitext-2-raw-v1 test, 4x1024) + 8-probe chat NLL & exact KL.
  - Exports standalone catalyst-free PEFT adapters (L050, L075, L100) + JSON directly to Drive vault.
"""
from __future__ import annotations

import gc
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from safetensors.torch import save_file
from transformers import AutoModelForImageTextToText, AutoTokenizer

RUN_ID = "PC-E009-CAT-35B-SWE-SKILL4-PRO6000"
MODEL_ID = "Qwen/Qwen4-35B-A3B-FP8"
SEED = 20261225
VAULT_DIR = Path("/content/drive/MyDrive/Axyndra_35B_SWE_Skill4")
OUT_JSON = VAULT_DIR / f"{RUN_ID}.json"

CAT_STEPS = 100
CAT_ACCUM = 4
CAT_SEQ_LEN = 1024
CAT_LR = 5e-5

TASK_STEPS = 150
TASK_ACCUM = 4
TASK_MAX_LEN = 2048
TASK_LR = 2e-5
WD = 0.01

CAT_R, CAT_ALPHA = 16, 32.0
TASK_R, TASK_ALPHA = 16, 32.0
TARGET_SUFFIXES = ("q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "out_proj")
EXCLUDE_SUBS = ("experts", "lm_head", "visual", "vision")
LAM_SWEEP = (0.0, 0.5, 0.75, 1.0)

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


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def enable_qwen4_safe_fp8_backward() -> bool:
    """Patch Qwen4MoeTextQSAIndexer.forward to avoid Blackwell strideb=0 cuBLAS fault."""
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


class DualLoRALinear(nn.Module):
    def __init__(self, base_layer: nn.Module, cat_r: int, cat_alpha: float, task_r: int, task_alpha: float) -> None:
        super().__init__()
        self.base_layer = base_layer
        for p in self.base_layer.parameters():
            p.requires_grad_(False)
        self.in_features = int(base_layer.in_features)
        self.out_features = int(base_layer.out_features)
        ref_w = getattr(base_layer, "weight", None)
        dev = ref_w.device if ref_w is not None else torch.device("cuda:0")
        dt = torch.bfloat16
        self.cat_r, self.cat_scale = cat_r, cat_alpha / max(1, cat_r)
        self.task_r, self.task_scale = task_r, task_alpha / max(1, task_r)
        self.cat_active = False
        self.task_active = False
        self.transplant_lambda = 1.0
        self.cat_A = nn.Parameter(torch.empty((cat_r, self.in_features), device=dev, dtype=dt))
        self.cat_B = nn.Parameter(torch.zeros((self.out_features, cat_r), device=dev, dtype=dt))
        nn.init.kaiming_uniform_(self.cat_A, a=math.sqrt(5))
        self.task_A = nn.Parameter(torch.empty((task_r, self.in_features), device=dev, dtype=dt))
        self.task_B = nn.Parameter(torch.zeros((self.out_features, task_r), device=dev, dtype=dt))
        nn.init.kaiming_uniform_(self.task_A, a=math.sqrt(5))

    def set_phase(self, phase: str, transplant_lambda: float = 1.0) -> None:
        self.transplant_lambda = float(transplant_lambda)
        if phase == "base":
            self.cat_active = self.task_active = False
            for p in (self.cat_A, self.cat_B, self.task_A, self.task_B):
                p.requires_grad_(False)
        elif phase == "catalyst":
            self.cat_active, self.task_active = True, False
            self.cat_A.requires_grad_(True)
            self.cat_B.requires_grad_(True)
            self.task_A.requires_grad_(False)
            self.task_B.requires_grad_(False)
        elif phase == "task_with_catalyst":
            self.cat_active, self.task_active = True, True
            self.cat_A.requires_grad_(False)
            self.cat_B.requires_grad_(False)
            self.cat_A.grad = None
            self.cat_B.grad = None
            self.task_A.requires_grad_(True)
            self.task_B.requires_grad_(True)
        elif phase == "transplant":
            self.cat_active, self.task_active = False, True
            for p in (self.cat_A, self.cat_B, self.task_A, self.task_B):
                p.requires_grad_(False)
        else:
            raise ValueError(phase)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base_layer(x)
        if self.cat_active:
            xc = x.to(self.cat_A.dtype)
            out = out + (F.linear(F.linear(xc, self.cat_A), self.cat_B) * self.cat_scale).to(out.dtype)
        if self.task_active:
            xt = x.to(self.task_A.dtype)
            sc = self.task_scale * self.transplant_lambda
            out = out + (F.linear(F.linear(xt, self.task_A), self.task_B) * sc).to(out.dtype)
        return out


def inject_dual_lora(model: nn.Module) -> tuple[list[DualLoRALinear], list[str]]:
    suffix_set = set(TARGET_SUFFIXES)
    to_wrap = []
    for full_name, mod in list(model.named_modules()):
        if not (hasattr(mod, "in_features") and hasattr(mod, "out_features") and getattr(mod, "weight", None) is not None):
            continue
        if "model.language_model.layers." not in full_name:
            continue
        if any(ex in full_name for ex in EXCLUDE_SUBS):
            continue
        leaf = full_name.rsplit(".", 1)[-1]
        if leaf not in suffix_set:
            continue
        parent_name = full_name.rsplit(".", 1)[0]
        parent = model.get_submodule(parent_name)
        to_wrap.append((full_name, parent, leaf, mod))
    mods, names = [], []
    for full_name, parent, leaf, mod in to_wrap:
        dl = DualLoRALinear(mod, CAT_R, CAT_ALPHA, TASK_R, TASK_ALPHA)
        setattr(parent, leaf, dl)
        mods.append(dl)
        names.append(full_name)
    return mods, names


def grad_nonzero_count(mods: list[DualLoRALinear], branch: str) -> int:
    cnt = 0
    for m in mods:
        ps = (m.cat_A, m.cat_B) if branch == "cat" else (m.task_A, m.task_B)
        for p in ps:
            if p.grad is not None and float(p.grad.detach().abs().max().item()) > 0.0:
                cnt += 1
    return cnt


def load_catalyst_chunks(tok: Any, need_chunks: int, seq_len: int) -> list[list[int]]:
    print(f"[CAT DATA] Streaming {need_chunks} x {seq_len}t chunks from HuggingFaceFW/fineweb-edu...", flush=True)
    ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    buf: list[int] = []
    chunks: list[list[int]] = []
    eos = tok.eos_token_id
    for row in ds:
        txt = row.get("text", "")
        if len(txt) < 200:
            continue
        ids = tok(txt, add_special_tokens=False)["input_ids"]
        buf.extend(ids)
        if eos is not None:
            buf.append(eos)
        while len(buf) >= seq_len and len(chunks) < need_chunks:
            chunks.append(buf[:seq_len])
            buf = buf[seq_len:]
        if len(chunks) >= need_chunks:
            break
    assert len(chunks) == need_chunks, f"Only got {len(chunks)} catalyst chunks"
    return chunks


def render_swe_example(row: dict[str, Any]) -> tuple[str, str] | None:
    """Convert one resolved SWE-rebench trajectory into a clean (prompt, assistant_target) pair."""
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


def load_swe_examples(tok: Any, need: int, max_len: int) -> list[tuple[list[int], int]]:
    """Returns list of (input_ids, prompt_len) with non-empty supervised assistant target."""
    print(f"[SWE DATA] Streaming {need} curated resolved Python trajectories from nebius/SWE-rebench-leaderboard-trajectories...", flush=True)
    ds = load_dataset("nebius/SWE-rebench-leaderboard-trajectories", "python_spring2026", split="train", streaming=True)
    out: list[tuple[list[int], int]] = []
    seen = 0
    for row in ds:
        seen += 1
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
        if len(full) > max_len:
            # Keep full prompt + tail of patch only if >= 256 target tokens fit; else skip
            if len(p_ids) >= max_len - 256:
                continue
            full = full[:max_len]
        out.append((full, len(p_ids)))
        if len(out) % 100 == 0:
            print(f"  [SWE CURATED] {len(out)}/{need} (scanned={seen})", flush=True)
        if len(out) >= need:
            break
    print(f"[SWE CURATED OK] got={len(out)} from scanned={seen}", flush=True)
    assert len(out) >= max(80, need // 2), f"Too few curated SWE examples: {len(out)}"
    return out


def build_wt2_blocks(tok: Any, n_blocks: int = 4, seq_len: int = 1024) -> list[torch.Tensor]:
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    txt = "\n\n".join(x["text"] for x in ds if x["text"].strip())
    ids = tok(txt, return_tensors="pt", add_special_tokens=False).input_ids[0]
    return [ids[i * seq_len : (i + 1) * seq_len] for i in range(n_blocks)]


@torch.no_grad()
def eval_retention(model: nn.Module, tok: Any, wt2_blocks: list[torch.Tensor], base_logits: list[torch.Tensor] | None, dev: torch.device) -> tuple[dict[str, Any], list[torch.Tensor]]:
    model.eval()
    tot_nll, tot_tok = 0.0, 0
    for b in wt2_blocks:
        ids = b.unsqueeze(0).to(dev)
        logits = model(input_ids=ids, use_cache=False).logits[:, :-1, :].reshape(-1, model.config.text_config.vocab_size)
        tgt = ids[:, 1:].reshape(-1)
        for s in range(0, tgt.numel(), 256):
            tot_nll += F.cross_entropy(logits[s : s + 256].float(), tgt[s : s + 256], reduction="sum").item()
            tot_tok += tgt[s : s + 256].numel()
    wt2_nll = tot_nll / max(1, tot_tok)
    wt2_ppl = math.exp(min(20.0, wt2_nll))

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
            kl = (p0.exp() * (p0 - q)).sum(dim=-1).mean().item()
            kl_vals.append(float(kl))
    chat_nll = c_nll_sum / max(1, c_tok)
    res = {
        "wt2_4k_nll": round(wt2_nll, 5),
        "wt2_4k_ppl": round(wt2_ppl, 4),
        "chat_nll": round(chat_nll, 5),
        "mean_kl": round(sum(kl_vals) / max(1, len(kl_vals)), 6) if kl_vals else 0.0,
        "max_kl": round(max(kl_vals), 6) if kl_vals else 0.0,
    }
    return res, saved_logits


def export_task_peft(mods: list[DualLoRALinear], names: list[str], out_dir: Path, lam: float) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, torch.Tensor] = {}
    for m, full_name in zip(mods, names):
        pref = f"base_model.model.{full_name}"
        tensors[f"{pref}.lora_A.weight"] = m.task_A.detach().cpu().contiguous()
        tensors[f"{pref}.lora_B.weight"] = (m.task_B.detach().float() * float(lam)).to(m.task_B.dtype).cpu().contiguous()
    sf = out_dir / "adapter_model.safetensors"
    save_file(tensors, str(sf), metadata={"format": "pt"})
    cfg = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "base_model_name_or_path": MODEL_ID,
        "r": TASK_R,
        "lora_alpha": TASK_ALPHA,
        "lora_dropout": 0.0,
        "bias": "none",
        "target_modules": sorted(TARGET_SUFFIXES),
        "inference_mode": True,
    }
    (out_dir / "adapter_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return {"dir": str(out_dir), "lambda": lam, "n_layers": len(mods), "size_mb": round(sf.stat().st_size / 1e6, 2)}


def cosine_lr(step: int, total: int, peak_lr: float, warmup: int = 8) -> float:
    if step < warmup:
        return peak_lr * float(step + 1) / float(max(1, warmup))
    prog = float(step - warmup) / float(max(1, total - warmup))
    return peak_lr * 0.1 + 0.9 * peak_lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))


def main() -> int:
    t0 = time.perf_counter()
    seed_everything(SEED)
    VAULT_DIR.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    fp8_patched = enable_qwen4_safe_fp8_backward()
    print(f"[{RUN_ID}] GPU={gpu_name} | fp8_patched={fp8_patched} | vault={VAULT_DIR}", flush=True)

    tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(MODEL_ID, trust_remote_code=True, device_map="cuda:0")
    model.config.use_cache = False
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    mods, names = inject_dual_lora(model)
    print(f"[DUAL LORA] Wrapped {len(mods)} language modules", flush=True)
    assert len(mods) == 100, f"Expected 100 wrapped language modules (PC-E008 parity), got {len(mods)}"

    # Load datasets (cache curated SWE examples to Drive for instant reuse)
    swe_cache = VAULT_DIR / "swe_600_tokenized.pt"
    cat_cache = VAULT_DIR / "cat_fineweb_r16_s100.pt"
    if swe_cache.exists():
        swe_examples = torch.load(swe_cache, weights_only=False)
        print(f"[SWE CACHE HIT] Loaded {len(swe_examples)} curated examples from {swe_cache}", flush=True)
    else:
        swe_examples = load_swe_examples(tok, TASK_STEPS * TASK_ACCUM, TASK_MAX_LEN)
        torch.save(swe_examples, swe_cache)
    wt2_blocks = build_wt2_blocks(tok, n_blocks=4, seq_len=1024)

    # Phase A: FineWeb-Edu Catalyst (cached to Drive for instant reuse)
    t_a = time.perf_counter()
    if cat_cache.exists():
        ck = torch.load(cat_cache, map_location=dev, weights_only=False)
        with torch.no_grad():
            for m, fn in zip(mods, names):
                m.cat_A.copy_(ck["state"][fn]["cat_A"].to(dev))
                m.cat_B.copy_(ck["state"][fn]["cat_B"].to(dev))
        cat_losses = ck.get("losses", [0.0])
        print(f"[PHASE A CACHE HIT] Loaded catalyst from {cat_cache}", flush=True)
    else:
        cat_chunks = load_catalyst_chunks(tok, CAT_STEPS * CAT_ACCUM, CAT_SEQ_LEN)
        for m in mods:
            m.set_phase("catalyst")
        cat_params = [p for m in mods for p in (m.cat_A, m.cat_B)]
        opt_a = torch.optim.AdamW(cat_params, lr=CAT_LR, weight_decay=WD)
        model.train()
        cat_losses: list[float] = []
        for step in range(CAT_STEPS):
            lr = cosine_lr(step, CAT_STEPS, CAT_LR, warmup=8)
            for pg in opt_a.param_groups:
                pg["lr"] = lr
            opt_a.zero_grad(set_to_none=True)
            sl = 0.0
            for acc in range(CAT_ACCUM):
                ids = torch.tensor([cat_chunks[step * CAT_ACCUM + acc]], dtype=torch.long, device=dev)
                loss = model(input_ids=ids, labels=ids, use_cache=False).loss / CAT_ACCUM
                loss.backward()
                sl += float(loss.item())
            if step == 0:
                t_nz = grad_nonzero_count(mods, "task")
                c_nz = grad_nonzero_count(mods, "cat")
                print(f"  [PHASE A ISOLATION] cat_grads_nz={c_nz} task_grads_nz={t_nz}", flush=True)
                assert t_nz == 0, f"Task leaked grad in Phase A: {t_nz}"
            torch.nn.utils.clip_grad_norm_(cat_params, 1.0)
            opt_a.step()
            cat_losses.append(round(sl, 5))
            if (step + 1) % 25 == 0:
                print(f"  [PHASE A] {step+1}/{CAT_STEPS} | loss={sl:.4f} | peak={torch.cuda.max_memory_allocated(0)/1e9:.1f}G", flush=True)
        opt_a.zero_grad(set_to_none=True)
        del opt_a
        torch.save(
            {
                "state": {fn: {"cat_A": m.cat_A.detach().cpu(), "cat_B": m.cat_B.detach().cpu()} for m, fn in zip(mods, names)},
                "losses": cat_losses,
            },
            cat_cache,
        )
        print(f"  [PHASE A SAVED] -> {cat_cache}", flush=True)
    # Explicitly clear all grads across both branches before Phase B
    model.zero_grad(set_to_none=True)
    gc.collect()
    torch.cuda.empty_cache()
    phase_a_sec = round(time.perf_counter() - t_a, 1)

    # Phase B: SWE-rebench Skill #4 (Catalyst FROZEN & active!)
    t_b = time.perf_counter()
    random.Random(SEED).shuffle(swe_examples)
    for m in mods:
        m.set_phase("task_with_catalyst")
    task_params = [p for m in mods for p in (m.task_A, m.task_B)]
    opt_b = torch.optim.AdamW(task_params, lr=TASK_LR, weight_decay=WD)
    task_losses: list[float] = []
    n_eff_steps = min(TASK_STEPS, len(swe_examples) // TASK_ACCUM)
    for step in range(n_eff_steps):
        lr = cosine_lr(step, n_eff_steps, TASK_LR, warmup=10)
        for pg in opt_b.param_groups:
            pg["lr"] = lr
        opt_b.zero_grad(set_to_none=True)
        sl = 0.0
        for acc in range(TASK_ACCUM):
            seq, p_len = swe_examples[step * TASK_ACCUM + acc]
            ids = torch.tensor([seq], dtype=torch.long, device=dev)
            labels = ids.clone()
            labels[:, :p_len] = -100
            loss = model(input_ids=ids, labels=labels, use_cache=False).loss / TASK_ACCUM
            loss.backward()
            sl += float(loss.item())
        if step == 0:
            c_nz = grad_nonzero_count(mods, "cat")
            t_nz = grad_nonzero_count(mods, "task")
            print(f"  [PHASE B ISOLATION] cat_grads_nz={c_nz} task_grads_nz={t_nz}", flush=True)
            assert c_nz == 0, f"Catalyst leaked grad in Phase B: {c_nz}"
        torch.nn.utils.clip_grad_norm_(task_params, 1.0)
        opt_b.step()
        task_losses.append(round(sl, 5))
        if (step + 1) % 25 == 0:
            print(f"  [PHASE B] {step+1}/{n_eff_steps} | loss={sl:.4f} | lr={lr:.2e} | peak={torch.cuda.max_memory_allocated(0)/1e9:.1f}G", flush=True)
    del opt_b
    gc.collect()
    torch.cuda.empty_cache()
    phase_b_sec = round(time.perf_counter() - t_b, 1)

    # Phase C: Single-load retention sweep (Catalyst dropped!)
    retention: dict[str, Any] = {}
    base_logits = None
    for lam in LAM_SWEEP:
        for m in mods:
            m.set_phase("base" if lam == 0.0 else "transplant", transplant_lambda=lam)
        res, saved = eval_retention(model, tok, wt2_blocks, base_logits, dev)
        if base_logits is None:
            base_logits = saved
        retention[f"lam_{lam:.2f}"] = res
        print(f"  [PHASE C] λ={lam:.2f} | WT2={res['wt2_4k_ppl']:.4f} | chat={res['chat_nll']:.5f} | mean_kl={res['mean_kl']:.6f}", flush=True)

    # Exports (catalyst completely excluded!)
    exports = {}
    for lam, tag in ((0.5, "L050"), (0.75, "L075"), (1.0, "L100")):
        exports[tag] = export_task_peft(mods, names, VAULT_DIR / f"Axyndra-35B-A3B-SWE-Skill4-{tag}", lam)
        print(f"  [EXPORT] {tag} -> {exports[tag]}", flush=True)

    out = {
        "run_id": RUN_ID,
        "model": MODEL_ID,
        "gpu": gpu_name,
        "fp8_patched": fp8_patched,
        "n_lang_wrapped": len(mods),
        "phase_a": {"steps": CAT_STEPS, "loss_first": cat_losses[0], "loss_last": cat_losses[-1], "sec": phase_a_sec},
        "phase_b": {"steps": n_eff_steps, "n_examples": len(swe_examples), "loss_first": task_losses[0], "loss_last": task_losses[-1], "last20_mean": round(sum(task_losses[-20:]) / min(20, len(task_losses)), 5), "sec": phase_b_sec, "loss_curve": task_losses},
        "retention": retention,
        "exports": exports,
        "peak_vram_gb": round(torch.cuda.max_memory_allocated(0) / 1e9, 2),
        "total_sec": round(time.perf_counter() - t0, 1),
        "completed": True,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n=== {RUN_ID} ALL DONE ({out['total_sec']}s) -> {OUT_JSON} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
