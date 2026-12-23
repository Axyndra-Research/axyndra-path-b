"""Anchor-Regularized Long-CoT LoRA SFT Trainer (`path_b/train/anchor_sft.py`).

Trains concise `<think>...</think> + answer` reasoning directly into `Qwen3-4B` or `Qwen3-14B`
BF16 weights while anchoring general non-thinking chat behavior via entropy-normalized
Anchor Top-64 KL every optimizer step. Supports automatic zero-wrapper BF16 safetensors export.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from path_b.eval.frontier_eval import HELDOUT_CHAT_PROBES, format_prompt
from path_b.models.guards import assert_gpu_name, reset_peak_vram, seed_everything, sha256_file, vram_snapshot
from path_b.train.anchor_kl import compute_anchor_topk_kl, precompute_anchor_topk
from path_b.train.lora import (
    LoRALinear,
    inject_lora,
    lora_disabled,
    lora_frobenius_norm,
    merge_lora_weights,
    save_lora_checkpoint,
    trainable_lora_params,
    unwrap_merged_lora,
)


def chunked_causal_lm_loss_backward(
    model: Any,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    *,
    chunk_size: int = 256,
    loss_scale: float = 1.0,
) -> float:
    """True decoupled per-chunk CE backward keeping ONLY 1 chunk (`<150 MiB`) of FP32 logits alive.

    Computes exact gradients for BOTH `lm_head` AND the checkpointed transformer backbone
    without ever materializing the full `[B, L, V]` FP32 logits tensor.
    Returns the scaled scalar loss value (matching `loss / loss_scale`).
    """
    backbone = getattr(model, "model", None)
    lm_head = getattr(model, "lm_head", None)
    if backbone is None or lm_head is None:
        loss = model(input_ids=input_ids, labels=labels, use_cache=False).loss * loss_scale
        loss.backward()
        return float(loss.detach().item())

    base_out = backbone(input_ids=input_ids, use_cache=False)
    hidden = base_out.last_hidden_state[:, :-1, :]  # [B, T, D]
    shift_labels = labels[:, 1:]                    # [B, T]
    valid_count = int((shift_labels != -100).sum().item())
    if valid_count == 0:
        return 0.0

    hidden_det = hidden.detach().requires_grad_(True)
    denom = float(valid_count)
    seq_len = int(hidden_det.shape[1])
    total_val = 0.0

    for s in range(0, seq_len, chunk_size):
        e = min(seq_len, s + chunk_size)
        y_c = shift_labels[:, s:e]
        if int((y_c != -100).sum().item()) == 0:
            continue
        logits_c = lm_head(hidden_det[:, s:e, :]).float()
        c_loss = (
            F.cross_entropy(
                logits_c.reshape(-1, logits_c.shape[-1]),
                y_c.reshape(-1),
                ignore_index=-100,
                reduction="sum",
            )
            / denom
        ) * float(loss_scale)
        c_loss.backward()
        total_val += float(c_loss.detach().item())
        del logits_c, c_loss

    if hidden_det.grad is not None:
        hidden.backward(hidden_det.grad)
    del hidden_det, hidden, base_out
    return total_val


def tokenize_sft_example(
    tokenizer: Any,
    user_msg: str,
    assistant_msg: str,
    max_seq_len: int = 2304,
) -> tuple[list[int], list[int]] | None:
    """Build assistant-only masked `(input_ids, labels)` with `enable_thinking=True` prompt."""
    prompt_txt = format_prompt(tokenizer, user_msg, enable_thinking=True)
    p_ids = tokenizer(prompt_txt, add_special_tokens=False)["input_ids"]
    eos_id = tokenizer.eos_token_id
    a_ids = tokenizer(assistant_msg, add_special_tokens=False)["input_ids"]
    if eos_id is not None and (not a_ids or a_ids[-1] != eos_id):
        a_ids = a_ids + [eos_id]
    if len(p_ids) + len(a_ids) > max_seq_len:
        return None
    if len(a_ids) < 8:
        return None
    input_ids = p_ids + a_ids
    labels = [-100] * len(p_ids) + a_ids
    return input_ids, labels


@torch.no_grad()
def eval_chat_retention(
    model: Any,
    tokenizer: Any,
    base_logits_cache: list[torch.Tensor] | None = None,
    probes: list[tuple[str, str]] = HELDOUT_CHAT_PROBES,
) -> tuple[dict[str, Any], list[torch.Tensor]]:
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    nlls: list[float] = []
    kls: list[float] = []
    captured: list[torch.Tensor] = []
    for idx, (u_msg, a_msg) in enumerate(probes):
        p_txt = format_prompt(tokenizer, u_msg, enable_thinking=False)
        p_ids = tokenizer(p_txt, add_special_tokens=False)["input_ids"]
        a_ids = tokenizer(a_msg, add_special_tokens=False)["input_ids"]
        full = torch.tensor([p_ids + a_ids], dtype=torch.long, device=device)
        start = len(p_ids) - 1
        end = start + len(a_ids)
        out = model(input_ids=full, use_cache=False)
        logits = out.logits[0, start:end, :].float()
        targets = torch.tensor(a_ids, dtype=torch.long, device=device)
        nlls.append(float(F.cross_entropy(logits, targets).item()))
        if base_logits_cache is None:
            captured.append(logits.detach().cpu())
        else:
            p_base = F.softmax(base_logits_cache[idx].to(device=device, dtype=torch.float32), dim=-1)
            log_p_base = F.log_softmax(base_logits_cache[idx].to(device=device, dtype=torch.float32), dim=-1)
            log_p_cand = F.log_softmax(logits, dim=-1)
            kl = (p_base * (log_p_base - log_p_cand)).sum(dim=-1).mean()
            kls.append(float(kl.clamp_min(0.0).item()))
    if was_training:
        model.train()
    stats = {
        "nll": round(sum(nlls) / max(1, len(nlls)), 5),
        "mean_kl": round(sum(kls) / max(1, len(kls)), 6) if kls else 0.0,
        "max_kl": round(max(kls), 6) if kls else 0.0,
    }
    return stats, (captured if base_logits_cache is None else base_logits_cache)


def main() -> int:
    ap = argparse.ArgumentParser(description="Path B Anchor-KL Long-CoT LoRA SFT Trainer")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--corpus", default="data/path_b_concise_r1_sft_v1.jsonl")
    ap.add_argument("--expected-gpu", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--export-dir", default="")
    ap.add_argument("--n-samples", type=int, default=8000)
    ap.add_argument("--skip-samples", type=int, default=0)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--max-seq-len", type=int, default=2304)
    ap.add_argument("--lora-r", type=int, default=64)
    ap.add_argument("--lora-alpha", type=float, default=128.0)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--beta-anchor", type=float, default=0.5)
    ap.add_argument("--n-anchors", type=int, default=2)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--max-heldout-kl", type=float, default=0.20)
    ap.add_argument("--use-kernels", action="store_true")
    ap.add_argument("--seed", type=int, default=20261222)
    args = ap.parse_args()

    t0 = time.perf_counter()
    seed_everything(args.seed)
    rng = random.Random(args.seed)
    gpu_info = assert_gpu_name(args.expected_gpu, 0)
    reset_peak_vram(0)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train_log.jsonl"

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    rows: list[dict[str, Any]] = []
    with Path(args.corpus).open("r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    rng.shuffle(rows)

    encoded: list[tuple[list[int], list[int]]] = []
    for r in rows[args.skip_samples :]:
        tok_pair = tokenize_sft_example(tokenizer, r["user"], r["assistant"], max_seq_len=args.max_seq_len)
        if tok_pair is not None:
            encoded.append(tok_pair)
        if len(encoded) >= args.n_samples:
            break
    assert len(encoded) >= args.grad_accum * 4, f"Too few encoded SFT examples: {len(encoded)}"
    total_steps = len(encoded) // args.grad_accum
    warmup_steps = max(5, int(total_steps * 0.05))
    print(
        f"[{args.run_id}] Encoded {len(encoded)}/{len(rows) - args.skip_samples} SFT examples "
        f"(skip={args.skip_samples}, total_steps={total_steps}, grad_accum={args.grad_accum}, warmup={warmup_steps})",
        flush=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map="cuda:0",
        attn_implementation="sdpa",
        use_kernels=bool(args.use_kernels),
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    lora_mods, lora_names = inject_lora(
        model,
        r=args.lora_r,
        alpha=args.lora_alpha,
    )
    params = trainable_lora_params(lora_mods)
    n_trainable = sum(p.numel() for p in params)
    print(f"[{args.run_id}] Injected {len(lora_mods)} LoRA adapters (r={args.lora_r}, trainable={n_trainable:,})", flush=True)

    # Precompute frozen base anchor Top-64 logits & held-out retention baseline at step 0
    with lora_disabled(lora_mods):
        cached_anchors = precompute_anchor_topk(model, tokenizer, k=64)
        base_ret, base_logits_cache = eval_chat_retention(model, tokenizer, None)
    print(f"[{args.run_id}] Step-0 base retention: {base_ret}", flush=True)

    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)

    def lr_at(step_idx: int) -> float:
        if step_idx < warmup_steps:
            return args.lr * float(step_idx + 1) / float(warmup_steps)
        prog = float(step_idx - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    model.train()
    device = next(model.parameters()).device
    retention_hist = [{"step": 0, **base_ret}]
    sft_losses: list[float] = []
    anc_losses: list[float] = []

    with log_path.open("w", encoding="utf-8") as log_f:
        for step in range(total_steps):
            t_st = time.perf_counter()
            cur_lr = lr_at(step)
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr
            optimizer.zero_grad(set_to_none=True)

            step_sft = 0.0
            for micro in range(args.grad_accum):
                idx = step * args.grad_accum + micro
                inp_ids, lbls = encoded[idx]
                inp_t = torch.tensor([inp_ids], dtype=torch.long, device=device)
                lbl_t = torch.tensor([lbls], dtype=torch.long, device=device)
                step_sft += chunked_causal_lm_loss_backward(
                    model,
                    inp_t,
                    lbl_t,
                    chunk_size=256,
                    loss_scale=1.0 / float(args.grad_accum),
                )
                del inp_t, lbl_t
                if torch.cuda.is_available() and (torch.cuda.memory_reserved(0) > 16 * (1024 ** 3)):
                    torch.cuda.empty_cache()

            # Anchor Top-64 KL step (averaged across `n_anchors` disjoint probes)
            step_anc = 0.0
            if args.beta_anchor > 0.0 and args.n_anchors > 0:
                n_anc = max(1, int(args.n_anchors))
                anc_idx = [(step * n_anc + k) % len(cached_anchors) for k in range(n_anc)]
                anc_kl = compute_anchor_topk_kl(
                    model, cached_anchors, anc_idx, entropy_normalize=True, reference_entropy=3.8
                )
                (args.beta_anchor * anc_kl).backward()
                step_anc = float(anc_kl.detach().item())
                del anc_kl

            grad_norm = float(torch.nn.utils.clip_grad_norm_(params, 1.0).item())
            optimizer.step()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            sft_losses.append(step_sft)
            anc_losses.append(step_anc)
            dt_st = time.perf_counter() - t_st

            rec = {
                "step": step + 1,
                "sft_loss": round(step_sft, 5),
                "anchor_kl": round(step_anc, 6),
                "grad_norm": round(grad_norm, 4),
                "lr": round(cur_lr, 8),
                "sec": round(dt_st, 2),
            }
            log_f.write(json.dumps(rec) + "\n")
            log_f.flush()

            if (step + 1) <= 3 or (step + 1) % 10 == 0 or (step + 1) == total_steps:
                print(
                    f"[{args.run_id}] step {step+1:4d}/{total_steps} | sft={step_sft:.4f} | "
                    f"anc_kl={step_anc:.5f} | gn={grad_norm:.3f} | lr={cur_lr:.2e} | {dt_st:.2f}s/st | "
                    f"peak={vram_snapshot(0)['peak_alloc_gib']:.2f}G",
                    flush=True,
                )

            if (step + 1) % args.eval_every == 0 and (step + 1) < total_steps:
                ret_s, _ = eval_chat_retention(model, tokenizer, base_logits_cache)
                retention_hist.append({"step": step + 1, **ret_s})
                ck_p = out_dir / f"lora_step{step+1}.pt"
                save_lora_checkpoint(ck_p, lora_mods, lora_names, meta={"run_id": args.run_id, "step": step + 1})
                print(f"  [RETENTION @ {step+1}] {ret_s} | dw={lora_frobenius_norm(lora_mods):.4f}", flush=True)
                if args.max_heldout_kl > 0 and ret_s["mean_kl"] > args.max_heldout_kl:
                    print(
                        f"  [EARLY STOP KL GUARD] mean_kl={ret_s['mean_kl']:.5f} > {args.max_heldout_kl:.5f} at step {step+1}",
                        flush=True,
                    )
                    break

    final_ret, _ = eval_chat_retention(model, tokenizer, base_logits_cache)
    retention_hist.append({"step": total_steps, **final_ret})
    final_dw = lora_frobenius_norm(lora_mods)
    final_ck = out_dir / "lora_final.pt"
    save_lora_checkpoint(
        final_ck,
        lora_mods,
        lora_names,
        meta={"run_id": args.run_id, "model": args.model, "total_steps": total_steps, "delta_w_frob": final_dw},
    )

    export_info: dict[str, Any] = {}
    if args.export_dir:
        exp_p = Path(args.export_dir)
        exp_p.mkdir(parents=True, exist_ok=True)
        n_merged = merge_lora_weights(model, lora_mods, strict=True)
        n_unwrapped = unwrap_merged_lora(model)
        rem = sum(1 for m in model.modules() if isinstance(m, LoRALinear))
        assert rem == 0, f"Expected 0 wrappers after unwrap, got {rem}"
        model.config.use_cache = True
        model.save_pretrained(exp_p, safe_serialization=True)
        tokenizer.save_pretrained(exp_p)
        export_info = {
            "export_dir": str(exp_p),
            "n_merged": n_merged,
            "n_unwrapped": n_unwrapped,
            "remaining_wrappers": rem,
            "safetensors_sha256": {sf.name: sha256_file(sf) for sf in sorted(exp_p.glob("*.safetensors"))},
        }
        (exp_p / "axyndra_export_meta.json").write_text(json.dumps(export_info, indent=2), encoding="utf-8")
        print(f"[{args.run_id}] EXPORTED standalone BF16 -> {exp_p} ({n_merged} layers, 0 wrappers)", flush=True)

    summary = {
        "run_id": args.run_id,
        "model": args.model,
        "gpu": gpu_info,
        "peak_vram": vram_snapshot(0),
        "n_samples": len(encoded),
        "total_steps": total_steps,
        "grad_accum": args.grad_accum,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lr": args.lr,
        "beta_anchor": args.beta_anchor,
        "final_sft_loss": round(sum(sft_losses[-20:]) / max(1, len(sft_losses[-20:])), 5),
        "mean_anchor_kl": round(sum(anc_losses) / max(1, len(anc_losses)), 6),
        "final_delta_w_frob": round(final_dw, 5),
        "retention_history": retention_hist,
        "export_info": export_info,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[{args.run_id} DONE] {json.dumps({k: v for k, v in summary.items() if k != 'retention_history'}, indent=2)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
