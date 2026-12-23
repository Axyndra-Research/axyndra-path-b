"""Catalyzed Finetuning Trainer (`path_b/train/catalyzed_sft.py`) — `arXiv:2612.34081`.

Implements the exact three-phase Catalyzed Finetuning protocol on consumer GPUs:
  Phase A (Catalyst Pretraining):
      Briefly train a catalyst LoRA (`Delta_cat`) on clean general pretraining text
      (e.g. FineWeb-Edu) via next-token prediction, then merge + unwrap into `theta_sim`.
  Phase B (New-Task Concise-R1 SFT):
      Inject a fresh task LoRA (`Delta_task`) on `theta_sim` and train on the exact same
      concise-R1 `<think>` corpus (`4,800` traces, `300` steps) as `PB-E001-SFT-4B`.
  Phase C (Exact Catalyst Subtraction & Transplant):
      Discard `theta_sim` and `Delta_cat` completely. Reload untouched `theta_post` and
      merge ONLY `lambda * Delta_task`:
          theta = theta_post + lambda * (theta_sim_ft - theta_sim)
      Export standalone zero-wrapper BF16 safetensors + retention & WT2 PPL metrics.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from path_b.models.guards import assert_gpu_name, reset_peak_vram, seed_everything, sha256_file, vram_snapshot
from path_b.train.anchor_kl import compute_anchor_topk_kl, precompute_anchor_topk
from path_b.train.anchor_sft import (
    chunked_causal_lm_loss_backward,
    eval_chat_retention,
    tokenize_sft_example,
)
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


def _load_causal_lm(model_name: str) -> Any:
    from transformers import AutoModelForCausalLM

    kw: dict[str, Any] = {
        "dtype": torch.bfloat16,
        "device_map": "cuda:0",
        "attn_implementation": "sdpa",
    }
    try:
        import triton  # noqa: F401
    except ImportError:
        kw["use_kernels"] = False
    return AutoModelForCausalLM.from_pretrained(model_name, **kw)


def _cosine_lr(base_lr: float, step_idx: int, total_steps: int, warmup_steps: int) -> float:
    if step_idx < warmup_steps:
        return base_lr * float(step_idx + 1) / float(max(1, warmup_steps))
    prog = float(step_idx - warmup_steps) / float(max(1, total_steps - warmup_steps))
    return base_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))


def pack_catalyst_chunks(
    tokenizer: Any,
    corpus_path: Path,
    *,
    seq_len: int = 1024,
    n_chunks: int = 1600,
    seed: int = 20261222,
) -> list[list[int]]:
    """Tokenize general pretraining docs into fixed `seq_len` NTP chunks."""
    rng = random.Random(seed)
    docs: list[str] = []
    with corpus_path.open("r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            txt = str(obj.get("text", "")).strip()
            if txt:
                docs.append(txt)
    rng.shuffle(docs)

    eos_id = getattr(tokenizer, "eos_token_id", None)
    buf: list[int] = []
    chunks: list[list[int]] = []
    for txt in docs:
        ids = tokenizer(txt, add_special_tokens=False)["input_ids"]
        if not ids:
            continue
        buf.extend(ids)
        if eos_id is not None:
            buf.append(int(eos_id))
        while len(buf) >= seq_len:
            chunks.append(buf[:seq_len])
            buf = buf[seq_len:]
            if len(chunks) >= n_chunks:
                return chunks
    return chunks


@torch.no_grad()
def eval_wt2_ppl_fast(
    model: Any,
    tokenizer: Any,
    wt_json_path: Path | None = None,
    *,
    seq_len: int = 256,
    n_chunks: int = 16,
) -> float | None:
    paras: list[str] = []
    if wt_json_path is not None and wt_json_path.exists():
        paras = json.loads(wt_json_path.read_text(encoding="utf-8"))
    else:
        try:
            from datasets import load_dataset

            ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
            paras = [x["text"] for x in ds if x.get("text", "").strip()]
        except Exception:
            return None
    if not paras:
        return None
    ids = tokenizer("\n\n".join(paras[:400]), add_special_tokens=False)["input_ids"]
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    nll_sum = 0.0
    tok_sum = 0
    for i in range(n_chunks):
        s = i * seq_len
        if s + seq_len + 1 > len(ids):
            break
        ch = torch.tensor([ids[s : s + seq_len + 1]], dtype=torch.long, device=device)
        out = model(input_ids=ch[:, :-1], use_cache=False)
        nll_sum += float(F.cross_entropy(out.logits[0].float(), ch[0, 1:], reduction="sum").item())
        tok_sum += seq_len
    if was_training:
        model.train()
    if tok_sum == 0:
        return None
    return round(math.exp(min(20.0, nll_sum / float(tok_sum))), 4)


def main() -> int:
    ap = argparse.ArgumentParser(description="Path B Catalyzed Finetuning Trainer (arXiv:2612.34081)")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--catalyst-corpus", default="data/catalyst_pretrain_chunks.jsonl")
    ap.add_argument("--corpus", default="data/path_b_concise_r1_sft_v2.jsonl")
    ap.add_argument("--expected-gpu", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--export-dir", default="")
    # Phase A: Catalyst pretraining hyperparams
    ap.add_argument("--cat-steps", type=int, default=100)
    ap.add_argument("--cat-grad-accum", type=int, default=16)
    ap.add_argument("--cat-seq-len", type=int, default=1024)
    ap.add_argument("--cat-lora-r", type=int, default=64)
    ap.add_argument("--cat-lora-alpha", type=float, default=128.0)
    ap.add_argument("--cat-lr", type=float, default=3e-5)
    # Phase B: New-task Concise-R1 SFT hyperparams (matched to PB-E001-SFT-4B)
    ap.add_argument("--n-samples", type=int, default=4800)
    ap.add_argument("--skip-samples", type=int, default=0)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--max-seq-len", type=int, default=2304)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=float, default=64.0)
    ap.add_argument("--lr", type=float, default=1.5e-5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--beta-anchor", type=float, default=0.0)
    ap.add_argument("--n-anchors", type=int, default=2)
    ap.add_argument("--eval-every", type=int, default=100)
    # Phase C: Transplant scaling lambda in (0, 1]
    ap.add_argument("--transplant-lambda", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=20261222)
    args = ap.parse_args()

    t_all = time.perf_counter()
    seed_everything(args.seed)
    rng = random.Random(args.seed)
    gpu_info = assert_gpu_name(args.expected_gpu, 0)
    reset_peak_vram(0)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    wt_json = Path("data/wikitext2_test_paragraphs.json")

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    cat_needed = args.cat_steps * args.cat_grad_accum
    cat_chunks = pack_catalyst_chunks(
        tokenizer,
        Path(args.catalyst_corpus),
        seq_len=args.cat_seq_len,
        n_chunks=cat_needed,
        seed=args.seed,
    )
    assert len(cat_chunks) >= cat_needed, f"Need {cat_needed} catalyst chunks, got {len(cat_chunks)}"

    rows: list[dict[str, Any]] = []
    with Path(args.corpus).open("r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    rng.shuffle(rows)
    encoded: list[tuple[list[int], list[int]]] = []
    for r in rows[args.skip_samples :]:
        tp = tokenize_sft_example(tokenizer, r["user"], r["assistant"], max_seq_len=args.max_seq_len)
        if tp is not None:
            encoded.append(tp)
        if len(encoded) >= args.n_samples:
            break
    total_steps = len(encoded) // args.grad_accum
    assert total_steps >= 4, f"Too few SFT steps: {total_steps}"
    print(
        f"[{args.run_id}] Data ready: catalyst={len(cat_chunks)}x{args.cat_seq_len} tok "
        f"({args.cat_steps} steps) | task={len(encoded)} SFT traces ({total_steps} steps, beta_anchor={args.beta_anchor})",
        flush=True,
    )

    # ── Phase A: Catalyst Pretraining (theta_post -> theta_sim) ──────────────
    t_a = time.perf_counter()
    model = _load_causal_lm(args.model)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    base_ret, base_logits_cache = eval_chat_retention(model, tokenizer, None)
    base_wt2_ppl = eval_wt2_ppl_fast(model, tokenizer, wt_json if wt_json.exists() else None)
    print(f"[{args.run_id}] Phase 0 base (theta_post): ret={base_ret} | wt2_ppl={base_wt2_ppl}", flush=True)

    cat_mods, cat_names = inject_lora(model, r=args.cat_lora_r, alpha=args.cat_lora_alpha)
    cat_params = trainable_lora_params(cat_mods)
    cat_opt = torch.optim.AdamW(cat_params, lr=args.cat_lr, weight_decay=args.weight_decay)
    cat_warmup = max(5, int(args.cat_steps * 0.08))
    device = next(model.parameters()).device
    model.train()
    cat_losses: list[float] = []

    with (out_dir / "catalyst_log.jsonl").open("w", encoding="utf-8") as cf:
        for step in range(args.cat_steps):
            t_st = time.perf_counter()
            cur_lr = _cosine_lr(args.cat_lr, step, args.cat_steps, cat_warmup)
            for pg in cat_opt.param_groups:
                pg["lr"] = cur_lr
            cat_opt.zero_grad(set_to_none=True)
            st_loss = 0.0
            for micro in range(args.cat_grad_accum):
                ids = cat_chunks[step * args.cat_grad_accum + micro]
                inp_t = torch.tensor([ids], dtype=torch.long, device=device)
                st_loss += chunked_causal_lm_loss_backward(
                    model, inp_t, inp_t, chunk_size=256, loss_scale=1.0 / float(args.cat_grad_accum)
                )
                del inp_t
                if torch.cuda.is_available() and (torch.cuda.memory_reserved(0) > 16 * (1024 ** 3)):
                    torch.cuda.empty_cache()
            gn = float(torch.nn.utils.clip_grad_norm_(cat_params, 1.0).item())
            cat_opt.step()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            cat_losses.append(st_loss)
            dt_st = time.perf_counter() - t_st
            cf.write(json.dumps({"step": step + 1, "cat_loss": round(st_loss, 5), "gn": round(gn, 4), "lr": round(cur_lr, 8), "sec": round(dt_st, 2)}) + "\n")
            cf.flush()
            if (step + 1) <= 3 or (step + 1) % 10 == 0 or (step + 1) == args.cat_steps:
                print(
                    f"[{args.run_id} CAT] step {step+1:3d}/{args.cat_steps} | loss={st_loss:.4f} | "
                    f"gn={gn:.3f} | lr={cur_lr:.2e} | {dt_st:.2f}s/st | peak={vram_snapshot(0)['peak_alloc_gib']:.2f}G",
                    flush=True,
                )

    cat_dw = lora_frobenius_norm(cat_mods)
    cat_ret, _ = eval_chat_retention(model, tokenizer, base_logits_cache)
    cat_wt2_ppl = eval_wt2_ppl_fast(model, tokenizer, wt_json if wt_json.exists() else None)
    save_lora_checkpoint(
        out_dir / "catalyst_lora.pt",
        cat_mods,
        cat_names,
        meta={"run_id": args.run_id, "phase": "catalyst", "cat_steps": args.cat_steps, "cat_dw_frob": cat_dw},
    )
    n_cat_merged = merge_lora_weights(model, cat_mods, strict=True, scale=1.0)
    n_cat_unwrapped = unwrap_merged_lora(model)
    assert sum(1 for m in model.modules() if isinstance(m, LoRALinear)) == 0
    del cat_opt, cat_params, cat_mods, cat_names
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(
        f"[{args.run_id}] Phase A DONE ({time.perf_counter()-t_a:.1f}s): merged={n_cat_merged}, unwrapped={n_cat_unwrapped}, "
        f"cat_dw={cat_dw:.4f}, cat_ret={cat_ret}, cat_wt2_ppl={cat_wt2_ppl}",
        flush=True,
    )

    # ── Phase B: New-Task Concise-R1 SFT on theta_sim (theta_sim -> theta_sim_ft) ──
    t_b = time.perf_counter()
    task_mods, task_names = inject_lora(model, r=args.lora_r, alpha=args.lora_alpha)
    task_params = trainable_lora_params(task_mods)
    cached_anchors = None
    if args.beta_anchor > 0.0 and args.n_anchors > 0:
        with lora_disabled(task_mods):
            cached_anchors = precompute_anchor_topk(model, tokenizer, k=64)

    task_opt = torch.optim.AdamW(task_params, lr=args.lr, weight_decay=args.weight_decay)
    task_warmup = max(5, int(total_steps * 0.05))
    model.train()
    sft_losses: list[float] = []
    anc_losses: list[float] = []
    sim_ret_hist: list[dict[str, Any]] = []

    with (out_dir / "task_log.jsonl").open("w", encoding="utf-8") as tf:
        for step in range(total_steps):
            t_st = time.perf_counter()
            cur_lr = _cosine_lr(args.lr, step, total_steps, task_warmup)
            for pg in task_opt.param_groups:
                pg["lr"] = cur_lr
            task_opt.zero_grad(set_to_none=True)
            step_sft = 0.0
            for micro in range(args.grad_accum):
                inp_ids, lbls = encoded[step * args.grad_accum + micro]
                inp_t = torch.tensor([inp_ids], dtype=torch.long, device=device)
                lbl_t = torch.tensor([lbls], dtype=torch.long, device=device)
                step_sft += chunked_causal_lm_loss_backward(
                    model, inp_t, lbl_t, chunk_size=256, loss_scale=1.0 / float(args.grad_accum)
                )
                del inp_t, lbl_t
                if torch.cuda.is_available() and (torch.cuda.memory_reserved(0) > 16 * (1024 ** 3)):
                    torch.cuda.empty_cache()

            step_anc = 0.0
            if cached_anchors is not None and args.beta_anchor > 0.0:
                n_anc = max(1, int(args.n_anchors))
                anc_idx = [(step * n_anc + k) % len(cached_anchors) for k in range(n_anc)]
                anc_kl = compute_anchor_topk_kl(
                    model, cached_anchors, anc_idx, entropy_normalize=True, reference_entropy=3.8
                )
                (args.beta_anchor * anc_kl).backward()
                step_anc = float(anc_kl.detach().item())
                del anc_kl

            gn = float(torch.nn.utils.clip_grad_norm_(task_params, 1.0).item())
            task_opt.step()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            sft_losses.append(step_sft)
            anc_losses.append(step_anc)
            dt_st = time.perf_counter() - t_st
            tf.write(json.dumps({"step": step + 1, "sft_loss": round(step_sft, 5), "anchor_kl": round(step_anc, 6), "gn": round(gn, 4), "lr": round(cur_lr, 8), "sec": round(dt_st, 2)}) + "\n")
            tf.flush()
            if (step + 1) <= 3 or (step + 1) % 10 == 0 or (step + 1) == total_steps:
                print(
                    f"[{args.run_id} TASK] step {step+1:3d}/{total_steps} | sft={step_sft:.4f} | "
                    f"anc={step_anc:.5f} | gn={gn:.3f} | lr={cur_lr:.2e} | {dt_st:.2f}s/st | peak={vram_snapshot(0)['peak_alloc_gib']:.2f}G",
                    flush=True,
                )
            if (step + 1) % args.eval_every == 0 and (step + 1) < total_steps:
                rs, _ = eval_chat_retention(model, tokenizer, base_logits_cache)
                sim_ret_hist.append({"step": step + 1, **rs})
                save_lora_checkpoint(
                    out_dir / f"task_lora_step{step+1}.pt",
                    task_mods,
                    task_names,
                    meta={"run_id": args.run_id, "step": step + 1},
                )
                print(f"  [SIM RETENTION @ {step+1}] {rs} | task_dw={lora_frobenius_norm(task_mods):.4f}", flush=True)

    task_dw = lora_frobenius_norm(task_mods)
    task_meta = {
        "run_id": args.run_id,
        "model": args.model,
        "phase": "catalyzed_task",
        "catalyst_steps": args.cat_steps,
        "cat_dw_frob": round(cat_dw, 5),
        "task_dw_frob": round(task_dw, 5),
        "transplant_lambda": float(args.transplant_lambda),
        "n_samples": len(encoded),
        "total_steps": total_steps,
        "beta_anchor": float(args.beta_anchor),
        "seed": args.seed,
    }
    task_ck = out_dir / "task_lora_final.pt"
    save_lora_checkpoint(task_ck, task_mods, task_names, meta=task_meta)
    print(f"[{args.run_id}] Phase B DONE ({time.perf_counter()-t_b:.1f}s): task_dw={task_dw:.4f} -> {task_ck}", flush=True)

    # ── Phase C: Exact Catalyst Subtraction & Transplant onto Untouched theta_post ──
    t_c = time.perf_counter()
    del model, task_opt, task_params, task_mods, task_names, cached_anchors
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    base_model = _load_causal_lm(args.model)
    base_model.eval()
    t_mods, t_names = inject_lora(base_model, r=args.lora_r, alpha=args.lora_alpha)
    ck = torch.load(task_ck, map_location="cpu", weights_only=False)
    for name, m in zip(t_names, t_mods):
        entry = ck["adapters"][name]
        with torch.no_grad():
            m.lora_A.copy_(entry["lora_A"].to(device=m.lora_A.device, dtype=m.lora_A.dtype))
            m.lora_B.copy_(entry["lora_B"].to(device=m.lora_B.device, dtype=m.lora_B.dtype))
    n_merged = merge_lora_weights(base_model, t_mods, strict=True, scale=args.transplant_lambda)
    n_unwrapped = unwrap_merged_lora(base_model)
    rem = sum(1 for m in base_model.modules() if isinstance(m, LoRALinear))
    assert rem == 0, f"Expected 0 remaining wrappers, got {rem}"

    final_ret, _ = eval_chat_retention(base_model, tokenizer, base_logits_cache)
    final_wt2_ppl = eval_wt2_ppl_fast(base_model, tokenizer, wt_json if wt_json.exists() else None)
    print(
        f"[{args.run_id}] Phase C TRANSPLANT (lambda={args.transplant_lambda}): "
        f"ret={final_ret} | wt2_ppl={final_wt2_ppl} (base={base_wt2_ppl}, cat={cat_wt2_ppl})",
        flush=True,
    )

    export_info: dict[str, Any] = {}
    if args.export_dir:
        exp_p = Path(args.export_dir)
        exp_p.mkdir(parents=True, exist_ok=True)
        base_model.config.use_cache = True
        base_model.save_pretrained(exp_p, safe_serialization=True)
        tokenizer.save_pretrained(exp_p)
        export_info = {
            "export_dir": str(exp_p),
            "n_merged": n_merged,
            "n_unwrapped": n_unwrapped,
            "transplant_lambda": float(args.transplant_lambda),
            "remaining_wrappers": rem,
            "safetensors_sha256": {sf.name: sha256_file(sf) for sf in sorted(exp_p.glob("*.safetensors"))},
        }
        (exp_p / "axyndra_export_meta.json").write_text(json.dumps(export_info, indent=2), encoding="utf-8")
        print(f"[{args.run_id}] EXPORTED standalone Catalyzed BF16 -> {exp_p} ({n_merged} layers, 0 wrappers)", flush=True)

    summary = {
        "run_id": args.run_id,
        "model": args.model,
        "gpu": gpu_info,
        "peak_vram": vram_snapshot(0),
        "catalyst": {
            "corpus": args.catalyst_corpus,
            "steps": args.cat_steps,
            "grad_accum": args.cat_grad_accum,
            "seq_len": args.cat_seq_len,
            "lora_r": args.cat_lora_r,
            "lora_alpha": args.cat_lora_alpha,
            "lr": args.cat_lr,
            "loss_start": round(sum(cat_losses[:5]) / max(1, len(cat_losses[:5])), 5),
            "loss_end": round(sum(cat_losses[-5:]) / max(1, len(cat_losses[-5:])), 5),
            "delta_w_frob": round(cat_dw, 5),
            "post_cat_retention": cat_ret,
            "post_cat_wt2_ppl": cat_wt2_ppl,
        },
        "task": {
            "corpus": args.corpus,
            "n_samples": len(encoded),
            "total_steps": total_steps,
            "lora_r": args.lora_r,
            "lora_alpha": args.lora_alpha,
            "lr": args.lr,
            "beta_anchor": args.beta_anchor,
            "final_sft_loss": round(sum(sft_losses[-20:]) / max(1, len(sft_losses[-20:])), 5),
            "mean_anchor_kl": round(sum(anc_losses) / max(1, len(anc_losses)), 6),
            "delta_w_frob": round(task_dw, 5),
            "sim_retention_history": sim_ret_hist,
        },
        "transplant": {
            "lambda": float(args.transplant_lambda),
            "base_retention": base_ret,
            "base_wt2_ppl": base_wt2_ppl,
            "final_retention": final_ret,
            "final_wt2_ppl": final_wt2_ppl,
            "phase_c_sec": round(time.perf_counter() - t_c, 2),
        },
        "export_info": export_info,
        "elapsed_sec": round(time.perf_counter() - t_all, 2),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[{args.run_id} DONE] elapsed={summary['elapsed_sec']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
