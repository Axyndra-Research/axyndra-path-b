"""PB-E010: 3-Phase Dual-LoRA Catalyzed Finetuning (`arXiv:2612.34081`) for `Qwen4-35B-A3B-FP8`.

Self-contained trainer for text/reasoning post-training (`OpenFrontier-10K`) on Spark GB10:
  - Phase A (Catalyst): Reuses precomputed `FineWeb-Edu` Catalyst LoRA (`--load-catalyst-pt`,
    compatible with `cat_fineweb_r16_s100.pt`) or trains a fresh `cat_A/cat_B` branch.
  - Phase B (Task): Keeps Catalyst FROZEN & ACTIVE in forward passes, trains `task_A/task_B`
    across language attention + GDN projections (skipping `experts, visual, vision, lm_head`)
    using decoupled per-chunk FP32 CE backward (`chunk_size=256`) and `<think>` deduplication.
    Verifies `cat_grads_nonzero == 0` at EVERY optimizer step.
  - Phase C (Transplant & Export): Drops Catalyst (`cat_active=False`), exports ONLY Task LoRA
    PEFT adapters scaled by `λ` (`--transplant-lambda` + `--extra-lambdas`), and measures
    single-load `WT2 PPL` (`4K` + `16K`) + 8-probe chat retention NLL/KL vs untouched base!
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F

from path_b.models.guards import (
    assert_gpu_name,
    enable_qwen4_safe_fp8_backward,
    reset_peak_vram,
    seed_everything,
    sha256_file,
    vram_snapshot,
)
from path_b.train.qwen4_sft_eval import (
    QWEN4_SKIP_SUBSTRINGS,
    QWEN4_TARGET_SUFFIXES,
    eval_qwen4_chat_retention,
    eval_qwen4_wikitext_ppl,
    qwen4_chunked_lm_loss_backward,
    tokenize_qwen4_sft,
)


def cosine_lr(step: int, total_steps: int, base_lr: float, warmup_steps: int, min_ratio: float = 0.05) -> float:
    if total_steps <= 1:
        return base_lr
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(1, warmup_steps))
    prog = max(0.0, min(1.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))))
    cos_val = 0.5 * (1.0 + math.cos(math.pi * prog))
    return base_lr * (min_ratio + (1.0 - min_ratio) * cos_val)


class DualLoRALinear(nn.Module):
    """Frozen-base (including FP8) linear wrapper with independent Catalyst & Task LoRA branches."""

    def __init__(
        self,
        base_layer: nn.Module,
        *,
        cat_r: int = 0,
        cat_alpha: float = 0.0,
        task_r: int = 0,
        task_alpha: float = 0.0,
    ) -> None:
        super().__init__()
        self.base_layer = base_layer
        for p in self.base_layer.parameters():
            p.requires_grad_(False)

        in_features = int(base_layer.in_features)
        out_features = int(base_layer.out_features)
        ref_w = getattr(base_layer, "weight", None)
        device = ref_w.device if ref_w is not None else torch.device("cpu")
        self.lora_dtype = torch.bfloat16 if (ref_w is not None and ref_w.is_cuda) else torch.float32
        self.in_features = in_features
        self.out_features = out_features

        self.cat_r = int(cat_r)
        self.cat_alpha = float(cat_alpha) if self.cat_r > 0 else 0.0
        self.cat_scale = (self.cat_alpha / float(self.cat_r)) if self.cat_r > 0 else 0.0
        self.cat_active = False
        if self.cat_r > 0:
            self.cat_A = nn.Parameter(torch.empty((self.cat_r, in_features), device=device, dtype=self.lora_dtype))
            self.cat_B = nn.Parameter(torch.zeros((out_features, self.cat_r), device=device, dtype=self.lora_dtype))
            nn.init.kaiming_uniform_(self.cat_A, a=math.sqrt(5))
        else:
            self.register_parameter("cat_A", None)
            self.register_parameter("cat_B", None)

        self.task_r = int(task_r)
        self.task_alpha = float(task_alpha) if self.task_r > 0 else 0.0
        self.task_scale = (self.task_alpha / float(self.task_r)) if self.task_r > 0 else 0.0
        self.task_active = False
        self.transplant_lambda = 1.0
        if self.task_r > 0:
            self.task_A = nn.Parameter(torch.empty((self.task_r, in_features), device=device, dtype=self.lora_dtype))
            self.task_B = nn.Parameter(torch.zeros((out_features, self.task_r), device=device, dtype=self.lora_dtype))
            nn.init.kaiming_uniform_(self.task_A, a=math.sqrt(5))
        else:
            self.register_parameter("task_A", None)
            self.register_parameter("task_B", None)

    def set_phase(self, phase: str, *, transplant_lambda: float = 1.0) -> None:
        self.transplant_lambda = float(transplant_lambda)
        if phase == "base":
            self.cat_active = False
            self.task_active = False
            for p in (self.cat_A, self.cat_B, self.task_A, self.task_B):
                if p is not None:
                    p.requires_grad_(False)
        elif phase == "catalyst":
            self.cat_active = self.cat_r > 0
            self.task_active = False
            for p in (self.cat_A, self.cat_B):
                if p is not None:
                    p.requires_grad_(True)
            for p in (self.task_A, self.task_B):
                if p is not None:
                    p.requires_grad_(False)
        elif phase == "task_with_catalyst":
            self.cat_active = self.cat_r > 0
            self.task_active = self.task_r > 0
            for p in (self.cat_A, self.cat_B):
                if p is not None:
                    p.requires_grad_(False)
            for p in (self.task_A, self.task_B):
                if p is not None:
                    p.requires_grad_(True)
        elif phase == "transplant":
            self.cat_active = False
            self.task_active = self.task_r > 0
            for p in (self.cat_A, self.cat_B, self.task_A, self.task_B):
                if p is not None:
                    p.requires_grad_(False)
        else:
            raise ValueError(f"Unknown DualLoRA phase: {phase!r}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base_layer(x)
        if self.cat_active and self.cat_r > 0:
            xc = x.to(self.cat_A.dtype)
            out = out + (F.linear(F.linear(xc, self.cat_A), self.cat_B) * self.cat_scale).to(out.dtype)
        if self.task_active and self.task_r > 0:
            xt = x.to(self.task_A.dtype)
            out = out + (
                F.linear(F.linear(xt, self.task_A), self.task_B) * (self.task_scale * self.transplant_lambda)
            ).to(out.dtype)
        return out


def _is_linear_like(mod: nn.Module) -> bool:
    return (
        not isinstance(mod, DualLoRALinear)
        and hasattr(mod, "in_features")
        and hasattr(mod, "out_features")
        and hasattr(mod, "weight")
        and getattr(mod, "weight") is not None
    )


def inject_dual_lora(
    model: nn.Module,
    *,
    target_suffixes: Iterable[str] = QWEN4_TARGET_SUFFIXES,
    exclude_substrings: tuple[str, ...] = (*QWEN4_SKIP_SUBSTRINGS, "lm_head"),
    cat_r: int = 0,
    cat_alpha: float = 0.0,
    task_r: int = 0,
    task_alpha: float = 0.0,
) -> tuple[list[DualLoRALinear], list[str]]:
    suffix_set = set(target_suffixes)
    to_wrap: list[tuple[str, nn.Module, str, nn.Module]] = []
    for full_name, mod in list(model.named_modules()):
        if not _is_linear_like(mod):
            continue
        if any(ex in full_name for ex in exclude_substrings):
            continue
        leaf = full_name.rsplit(".", 1)[-1]
        if leaf not in suffix_set:
            continue
        parent_name = full_name.rsplit(".", 1)[0] if "." in full_name else ""
        parent = model.get_submodule(parent_name) if parent_name else model
        to_wrap.append((full_name, parent, leaf, mod))

    wrapped: list[DualLoRALinear] = []
    names: list[str] = []
    for full_name, parent, leaf, mod in to_wrap:
        dl = DualLoRALinear(mod, cat_r=cat_r, cat_alpha=cat_alpha, task_r=task_r, task_alpha=task_alpha)
        setattr(parent, leaf, dl)
        wrapped.append(dl)
        names.append(full_name)
    return wrapped, names


def set_phase(mods: list[DualLoRALinear], phase: str, *, transplant_lambda: float = 1.0) -> None:
    for m in mods:
        m.set_phase(phase, transplant_lambda=transplant_lambda)


def count_nonzero_grads(mods: list[DualLoRALinear], branch: str) -> int:
    cnt = 0
    for m in mods:
        p = m.cat_B if branch == "catalyst" else m.task_B
        if p is not None and p.grad is not None and p.grad.abs().sum().item() > 0:
            cnt += 1
    return cnt


@torch.no_grad()
def branch_frobenius(mods: list[DualLoRALinear], branch: str) -> float:
    total_sq = 0.0
    for m in mods:
        if branch == "catalyst" and m.cat_r > 0:
            dw = (m.cat_B.float() @ m.cat_A.float()) * m.cat_scale
            total_sq += float((dw * dw).sum().item())
        elif branch == "task" and m.task_r > 0:
            dw = (m.task_B.float() @ m.task_A.float()) * (m.task_scale * m.transplant_lambda)
            total_sq += float((dw * dw).sum().item())
    return math.sqrt(total_sq)


def _norm_qwen4_name(name: str) -> str:
    return name.replace("model.language_model.", "model.")


def load_catalyst_state(mods: list[DualLoRALinear], names: list[str], path: Path) -> dict[str, Any]:
    state = torch.load(path, map_location="cpu", weights_only=True)
    ck_map = {
        _norm_qwen4_name(n): (a, b)
        for n, a, b in zip(state["names"], state["cat_A"], state["cat_B"])
    }
    cur_keys = [_norm_qwen4_name(n) for n in names]
    assert set(ck_map.keys()) == set(cur_keys), (
        f"Catalyst checkpoint module set mismatch! ckpt={len(ck_map)} vs model={len(cur_keys)}"
    )
    with torch.no_grad():
        for m, k in zip(mods, cur_keys):
            a, b = ck_map[k]
            m.cat_A.copy_(a.to(device=m.cat_A.device, dtype=m.cat_A.dtype))
            m.cat_B.copy_(b.to(device=m.cat_B.device, dtype=m.cat_B.dtype))
    return dict(state.get("meta", {}))


def save_catalyst_state(mods: list[DualLoRALinear], names: list[str], path: Path, meta: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "names": names,
            "cat_A": [m.cat_A.detach().cpu() for m in mods],
            "cat_B": [m.cat_B.detach().cpu() for m in mods],
            "meta": meta,
        },
        path,
    )


def export_task_peft_adapter(
    mods: list[DualLoRALinear],
    names: list[str],
    *,
    out_dir: str | Path,
    base_model: str,
    transplant_lambda: float = 1.0,
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Export ONLY Task LoRA weights in standard PEFT safetensors format (`λ` folded into `lora_B`)."""
    from safetensors.torch import save_file

    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, torch.Tensor] = {}
    target_leaves: set[str] = set()
    task_r = 0
    task_alpha = 0.0
    exported = 0
    for mod, full_name in zip(mods, names):
        if mod.task_r <= 0:
            continue
        task_r = mod.task_r
        task_alpha = mod.task_alpha
        target_leaves.add(full_name.rsplit(".", 1)[-1])
        prefix = f"base_model.model.{full_name}"
        tensors[f"{prefix}.lora_A.weight"] = mod.task_A.detach().cpu().contiguous()
        tensors[f"{prefix}.lora_B.weight"] = (
            (mod.task_B.detach().float() * float(transplant_lambda)).to(mod.task_B.dtype).cpu().contiguous()
        )
        exported += 1
    assert exported > 0, "No task LoRA layers available to export!"
    sf_path = out_p / "adapter_model.safetensors"
    save_file(tensors, str(sf_path), metadata={"format": "pt"})
    cfg = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "base_model_name_or_path": base_model,
        "r": int(task_r),
        "lora_alpha": float(task_alpha),
        "lora_dropout": 0.0,
        "bias": "none",
        "target_modules": sorted(target_leaves),
        "inference_mode": True,
    }
    (out_p / "adapter_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    info = {
        "export_dir": str(out_p),
        "base_model": base_model,
        "n_task_layers": exported,
        "r": int(task_r),
        "lora_alpha": float(task_alpha),
        "transplant_lambda": float(transplant_lambda),
        "target_modules": sorted(target_leaves),
        "adapter_safetensors_sha256": sha256_file(sf_path),
        "meta": meta or {},
    }
    (out_p / "axyndra_export_meta.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


def load_text_rows(jsonl_path: Path, *, seed: int, max_chars: int = 8000) -> list[str]:
    rows: list[str] = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            txt = str(json.loads(line).get("text", "")).strip()
            if len(txt) >= 200:
                rows.append(txt[:max_chars])
    assert rows, f"No usable text rows in {jsonl_path}"
    rng = random.Random(seed)
    rng.shuffle(rows)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description="Dual-LoRA Catalyzed Reasoning SFT for Qwen4-35B-A3B-FP8")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--mode", default="catalyzed", choices=["catalyzed", "standard"])
    ap.add_argument("--model", default="Qwen/Qwen4-35B-A3B-FP8")
    ap.add_argument("--expected-gpu", default="GB10")
    ap.add_argument("--catalyst-jsonl", default="/fineweb/train.jsonl")
    ap.add_argument("--load-catalyst-pt", default="")
    ap.add_argument("--save-catalyst-pt", default="")
    ap.add_argument("--cat-r", type=int, default=16)
    ap.add_argument("--cat-alpha", type=float, default=32.0)
    ap.add_argument("--cat-steps", type=int, default=100)
    ap.add_argument("--cat-grad-accum", type=int, default=4)
    ap.add_argument("--cat-seq-len", type=int, default=1024)
    ap.add_argument("--cat-lr", type=float, default=5e-5)
    ap.add_argument("--task-jsonl", default="/work/data/openfrontier10k_train_clean.jsonl")
    ap.add_argument("--task-r", type=int, default=16)
    ap.add_argument("--task-alpha", type=float, default=32.0)
    ap.add_argument("--max-task-steps", type=int, default=300)
    ap.add_argument("--task-grad-accum", type=int, default=8)
    ap.add_argument("--max-seq-len", type=int, default=2304)
    ap.add_argument("--chunk-size", type=int, default=256)
    ap.add_argument("--task-lr", type=float, default=2e-5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--transplant-lambda", type=float, default=1.0)
    ap.add_argument("--extra-lambdas", default="0.25,0.35,0.5,0.75")
    ap.add_argument("--eval-lambdas", default="0.5,0.75,1.0")
    ap.add_argument("--wt-json", default="/work/data/wikitext2_test_paragraphs.json")
    ap.add_argument("--ckpt-every", type=int, default=150)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--export-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=20261224)
    args = ap.parse_args()

    t0 = time.perf_counter()
    seed_everything(args.seed)
    gpu_info = assert_gpu_name(args.expected_gpu, 0)
    reset_peak_vram(0)
    fp8_patched = enable_qwen4_safe_fp8_backward()
    print(f"[{args.run_id}] GPU={gpu_info['name']} | mode={args.mode} | fp8_patched={fp8_patched}", flush=True)

    from transformers import AutoModelForImageTextToText, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForImageTextToText.from_pretrained(args.model, trust_remote_code=True, device_map="cuda:0")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    eff_cat_r = args.cat_r if args.mode == "catalyzed" else 0
    eff_cat_alpha = args.cat_alpha if args.mode == "catalyzed" else 0.0
    mods, names = inject_dual_lora(
        model,
        cat_r=eff_cat_r,
        cat_alpha=eff_cat_alpha,
        task_r=args.task_r,
        task_alpha=args.task_alpha,
    )
    print(f"[{args.run_id}] Wrapped {len(mods)} language attention/GDN layers (cat_r={eff_cat_r}, task_r={args.task_r})", flush=True)

    # Base retention snapshot BEFORE Phase A/B
    wt_p = Path(args.wt_json) if args.wt_json else None
    set_phase(mods, "base")
    base_ret, ref_logits = eval_qwen4_chat_retention(model, tok, None)
    base_wt4 = eval_qwen4_wikitext_ppl(model, tok, wt_p, seq_len=256, n_chunks=16)
    base_wt16 = eval_qwen4_wikitext_ppl(model, tok, wt_p, seq_len=256, n_chunks=64)
    print(f"[{args.run_id}] Base retention: {base_ret} | wt2_4k={base_wt4} | wt2_16k={base_wt16}", flush=True)

    # ── Phase A: Catalyst LoRA ─────────────────────────────────────────────────
    phase_a_info: dict[str, Any] = {"skipped": args.mode != "catalyzed"}
    if args.mode == "catalyzed":
        if args.load_catalyst_pt and Path(args.load_catalyst_pt).exists():
            meta_loaded = load_catalyst_state(mods, names, Path(args.load_catalyst_pt))
            cat_dw = branch_frobenius(mods, "catalyst")
            phase_a_info = {
                "loaded_from": args.load_catalyst_pt,
                "cat_dw_frobenius": round(cat_dw, 6),
                "loaded_meta": meta_loaded,
            }
            print(f"[{args.run_id}] Phase A loaded {args.load_catalyst_pt} | cat_dw={cat_dw:.5f}", flush=True)
        else:
            t_a = time.perf_counter()
            set_phase(mods, "catalyst")
            cat_params = [p for m in mods for p in (m.cat_A, m.cat_B) if p is not None and p.requires_grad]
            cat_texts = load_text_rows(Path(args.catalyst_jsonl), seed=args.seed)
            opt_cat = torch.optim.AdamW(cat_params, lr=args.cat_lr, weight_decay=args.weight_decay)
            warm_a = max(1, int(round(0.1 * args.cat_steps)))
            cat_losses: list[float] = []
            model.train()
            cursor = 0
            for step in range(args.cat_steps):
                lr_now = cosine_lr(step, args.cat_steps, args.cat_lr, warm_a)
                for g in opt_cat.param_groups:
                    g["lr"] = lr_now
                opt_cat.zero_grad(set_to_none=True)
                sl = 0.0
                for _ in range(args.cat_grad_accum):
                    txt = cat_texts[cursor % len(cat_texts)]
                    cursor += 1
                    ids = tok(txt, add_special_tokens=False)["input_ids"][: args.cat_seq_len]
                    inp = torch.tensor([ids], dtype=torch.long, device="cuda:0")
                    sl += qwen4_chunked_lm_loss_backward(
                        model, inp, inp, chunk_size=args.chunk_size, loss_scale=1.0 / float(args.cat_grad_accum)
                    )
                torch.nn.utils.clip_grad_norm_(cat_params, 1.0)
                opt_cat.step()
                cat_losses.append(sl)
                if (step + 1) % max(1, args.log_every) == 0 or step == 0 or (step + 1) == args.cat_steps:
                    print(f"[{args.run_id}][Phase A] step {step+1:3d}/{args.cat_steps} | loss={sl:.4f} | lr={lr_now:.2e}", flush=True)
            cat_dw = branch_frobenius(mods, "catalyst")
            phase_a_info = {
                "cat_steps": args.cat_steps,
                "cat_dw_frobenius": round(cat_dw, 6),
                "loss_first": round(cat_losses[0], 5),
                "loss_last": round(cat_losses[-1], 5),
                "elapsed_sec": round(time.perf_counter() - t_a, 2),
            }
            if args.save_catalyst_pt:
                save_catalyst_state(mods, names, Path(args.save_catalyst_pt), phase_a_info)
            del opt_cat

    # ── Phase B: Task LoRA (Catalyst FROZEN & ACTIVE) ──────────────────────────
    t_b = time.perf_counter()
    set_phase(mods, "task_with_catalyst")
    task_params = [p for m in mods for p in (m.task_A, m.task_B) if p is not None and p.requires_grad]
    n_task_params = sum(p.numel() for p in task_params)
    task_p = Path(args.task_jsonl)
    raw_rows = [json.loads(l) for l in task_p.read_text(encoding="utf-8").splitlines() if l.strip()]
    rng = random.Random(args.seed)
    rng.shuffle(raw_rows)
    tokenized: list[tuple[list[int], list[int]]] = []
    skipped_rows = 0
    for r in raw_rows:
        pair = tokenize_qwen4_sft(tok, str(r["user"]), str(r["assistant"]), max_seq_len=args.max_seq_len)
        if pair is None:
            skipped_rows += 1
        else:
            tokenized.append(pair)
    print(
        f"[{args.run_id}] Phase B START | fit={len(tokenized)}/{len(raw_rows)} (skipped={skipped_rows}) "
        f"| steps={args.max_task_steps} accum={args.task_grad_accum} task_params={n_task_params:,}",
        flush=True,
    )
    assert len(tokenized) >= args.task_grad_accum, "Too few fitting traces for Phase B!"

    opt_task = torch.optim.AdamW(task_params, lr=args.task_lr, weight_decay=args.weight_decay)
    warm_b = max(1, int(round(0.08 * args.max_task_steps)))
    task_losses: list[float] = []
    cat_grads_max = 0
    first_step_task_grads = 0
    cursor = 0
    model.train()

    for step in range(args.max_task_steps):
        lr_now = cosine_lr(step, args.max_task_steps, args.task_lr, warm_b)
        for g in opt_task.param_groups:
            g["lr"] = lr_now
        opt_task.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(args.task_grad_accum):
            ids, lbls = tokenized[cursor % len(tokenized)]
            cursor += 1
            inp_t = torch.tensor([ids], dtype=torch.long, device="cuda:0")
            lbl_t = torch.tensor([lbls], dtype=torch.long, device="cuda:0")
            step_loss += qwen4_chunked_lm_loss_backward(
                model, inp_t, lbl_t, chunk_size=args.chunk_size, loss_scale=1.0 / float(args.task_grad_accum)
            )
        cg = count_nonzero_grads(mods, "catalyst")
        cat_grads_max = max(cat_grads_max, cg)
        assert cg == 0, f"Catalyst gradient leak at step {step+1}! count={cg}"
        if step == 0:
            first_step_task_grads = count_nonzero_grads(mods, "task")
            assert first_step_task_grads == len(mods), (
                f"Expected grads on all {len(mods)} task layers, got {first_step_task_grads}"
            )
        torch.nn.utils.clip_grad_norm_(task_params, 1.0)
        opt_task.step()
        task_losses.append(step_loss)
        if (step + 1) % max(1, args.log_every) == 0 or step == 0 or (step + 1) == args.max_task_steps:
            avg20 = sum(task_losses[-20:]) / float(len(task_losses[-20:]))
            print(
                f"[{args.run_id}][Phase B] step {step+1:4d}/{args.max_task_steps} | "
                f"loss={step_loss:.4f} (avg20={avg20:.4f}) | lr={lr_now:.2e} | "
                f"elapsed={time.perf_counter()-t_b:.1f}s | peak={vram_snapshot(0)['peak_alloc_gib']:.2f}G",
                flush=True,
            )
        if args.ckpt_every > 0 and (step + 1) % args.ckpt_every == 0 and (step + 1) < args.max_task_steps:
            ck_dir = Path(args.export_dir).parent / f"{Path(args.export_dir).name}_step{step+1}"
            export_task_peft_adapter(
                mods,
                names,
                out_dir=ck_dir,
                base_model=args.model,
                transplant_lambda=args.transplant_lambda,
                meta={"run_id": args.run_id, "step": step + 1, "mode": args.mode},
            )
            print(f"[{args.run_id}] Saved intermediate ckpt -> {ck_dir}", flush=True)

    # ── Phase C: Drop Catalyst, Export `λ` Sweep & Measure Single-Load Retention ──
    set_phase(mods, "transplant", transplant_lambda=args.transplant_lambda)
    task_dw = branch_frobenius(mods, "task")
    export_meta = {
        "run_id": args.run_id,
        "mode": args.mode,
        "task_jsonl": str(task_p),
        "task_jsonl_sha256": sha256_file(task_p),
        "task_steps": len(task_losses),
        "transplant_lambda": args.transplant_lambda,
        "cat_grads_nonzero_max": cat_grads_max,
    }
    main_export = export_task_peft_adapter(
        mods, names, out_dir=args.export_dir, base_model=args.model,
        transplant_lambda=args.transplant_lambda, meta=export_meta,
    )
    extra_exports: list[dict[str, Any]] = []
    if args.extra_lambdas.strip():
        for raw_lam in args.extra_lambdas.split(","):
            lam = float(raw_lam.strip())
            tag = str(lam).replace(".", "p")
            extra_exports.append(
                export_task_peft_adapter(
                    mods, names, out_dir=f"{args.export_dir}_lam{tag}", base_model=args.model,
                    transplant_lambda=lam, meta={**export_meta, "transplant_lambda": lam},
                )
            )

    ret_by_lambda: dict[str, Any] = {}
    if args.eval_lambdas.strip():
        for raw_lam in args.eval_lambdas.split(","):
            lam = float(raw_lam.strip())
            set_phase(mods, "transplant", transplant_lambda=lam)
            r_s, _ = eval_qwen4_chat_retention(model, tok, ref_logits)
            p4 = eval_qwen4_wikitext_ppl(model, tok, wt_p, seq_len=256, n_chunks=16)
            p16 = eval_qwen4_wikitext_ppl(model, tok, wt_p, seq_len=256, n_chunks=64)
            ret_by_lambda[str(lam)] = {"chat": r_s, "wt2_ppl_4096": p4, "wt2_ppl_16384": p16}
            print(f"[{args.run_id}][RET lam={lam}] {ret_by_lambda[str(lam)]}", flush=True)

    res = {
        "run_id": args.run_id,
        "mode": args.mode,
        "model": args.model,
        "gpu": gpu_info,
        "fp8_patched": fp8_patched,
        "seed": args.seed,
        "n_lang_wrapped": len(mods),
        "base_retention": {"chat": base_ret, "wt2_ppl_4096": base_wt4, "wt2_ppl_16384": base_wt16},
        "phase_a": phase_a_info,
        "phase_b": {
            "task_jsonl": str(task_p),
            "task_jsonl_sha256": sha256_file(task_p),
            "n_raw_rows": len(raw_rows),
            "n_fit_rows": len(tokenized),
            "skipped_rows": skipped_rows,
            "task_steps_completed": len(task_losses),
            "task_grad_accum": args.task_grad_accum,
            "task_lr": args.task_lr,
            "task_params": n_task_params,
            "first_step_task_grads_nonzero": first_step_task_grads,
            "cat_grads_nonzero_max": cat_grads_max,
            "loss_first": round(task_losses[0], 5),
            "loss_last": round(task_losses[-1], 5),
            "loss_last20_mean": round(sum(task_losses[-20:]) / max(1, len(task_losses[-20:])), 5),
            "loss_curve": [round(x, 5) for x in task_losses],
            "task_dw_frobenius": round(task_dw, 6),
            "elapsed_sec": round(time.perf_counter() - t_b, 2),
        },
        "retention_by_lambda": ret_by_lambda,
        "phase_c_export": main_export,
        "extra_lambda_exports": extra_exports,
        "peak_vram": vram_snapshot(0),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "status": "PASS",
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[{args.run_id} DONE] loss={res['phase_b']['loss_first']}->{res['phase_b']['loss_last20_mean']} cat_grads_max={cat_grads_max} -> {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
