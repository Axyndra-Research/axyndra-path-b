"""Single-Load `Qwen4-35B-A3B-FP8` Path B Anchor-Regularized Long-CoT LoRA Pipeline.

Designed for Spark GB10 (121.7 GiB unified memory) with ZERO external dependency on `path_a`:
  Phase 1 (`lora_disabled`): Frozen base frontier eval (`nothink_512,think_2048,think_4096`)
      + held-out chat retention baseline + WikiText-2 PPL -> `--base-out`
  Phase 2: Anchor-Regularized Concise-R1 LoRA SFT (`r=32, alpha=64`, attention + GDN projections,
      skipping `experts, visual, vision`), true decoupled per-chunk CE backward -> saves `lora_final.pt`
      AND standard HuggingFace PEFT adapter (`--peft-export-dir`).
  Phase 3: Adapted frontier eval on the exact same model load + chat retention KL + WT2 PPL
      -> `--eval-out`.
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
import torch.nn.functional as F

from path_b.eval.frontier_eval import (
    HELDOUT_CHAT_PROBES,
    decode_generated_ids,
    encode_chat_prompt_ids,
    make_user_prompt,
    score_suite_item,
    summarize_suite,
)
from path_b.models.guards import (
    assert_gpu_name,
    enable_qwen4_safe_fp8_backward,
    reset_peak_vram,
    seed_everything,
    vram_snapshot,
)
from path_b.train.anchor_kl import compute_anchor_topk_kl, precompute_anchor_topk
from path_b.train.lora import (
    export_peft_lora_adapter,
    inject_lora,
    lora_disabled,
    lora_frobenius_norm,
    save_lora_checkpoint,
    trainable_lora_params,
)

QWEN4_TARGET_SUFFIXES = ("q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "out_proj")
QWEN4_SKIP_SUBSTRINGS = ("experts", "visual", "vision")


def tokenize_qwen4_sft(
    tokenizer: Any,
    user_msg: str,
    assistant_msg: str,
    max_seq_len: int = 2304,
) -> tuple[list[int], list[int]] | None:
    """Assistant-only masked tokenization with `<think>` deduplication for Qwen4."""
    p_ids = encode_chat_prompt_ids(tokenizer, user_msg, enable_thinking=True, reasoning_effort="high")
    a_ids = [int(t) for t in tokenizer(assistant_msg, add_special_tokens=False)["input_ids"]]
    think_id = tokenizer.convert_tokens_to_ids("<think>")
    # Qwen4 chat prompt already ends with `<think>` (248068) — strip leading duplicate from R1 trace!
    if think_id is not None and think_id >= 0 and p_ids and p_ids[-1] == think_id and a_ids and a_ids[0] == think_id:
        a_ids = a_ids[1:]
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if eos_id is not None and (not a_ids or a_ids[-1] != eos_id):
        a_ids = a_ids + [int(eos_id)]
    if len(p_ids) + len(a_ids) > max_seq_len or len(a_ids) < 8:
        return None
    return p_ids + a_ids, [-100] * len(p_ids) + a_ids


def qwen4_chunked_lm_loss_backward(
    model: Any,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    *,
    chunk_size: int = 256,
    loss_scale: float = 1.0,
) -> float:
    """Decoupled per-chunk FP32 CE backward supporting `Qwen4MoeForConditionalGeneration`."""
    outer = getattr(model, "model", None)
    backbone = getattr(outer, "language_model", None) if outer is not None else None
    if backbone is None:
        backbone = outer
    lm_head = getattr(model, "lm_head", None)
    if backbone is None or lm_head is None:
        loss = model(input_ids=input_ids, labels=labels, use_cache=False).loss * loss_scale
        loss.backward()
        return float(loss.detach().item())

    base_out = backbone(input_ids=input_ids, use_cache=False)
    hidden = base_out.last_hidden_state[:, :-1, :]
    shift_labels = labels[:, 1:]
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


@torch.no_grad()
def eval_qwen4_chat_retention(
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
        p_ids = encode_chat_prompt_ids(tokenizer, u_msg, enable_thinking=False)
        a_ids = [int(t) for t in tokenizer(a_msg, add_special_tokens=False)["input_ids"]]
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
            bl = base_logits_cache[idx].to(device=device, dtype=torch.float32)
            p_base = F.softmax(bl, dim=-1)
            log_p_base = F.log_softmax(bl, dim=-1)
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


@torch.no_grad()
def eval_qwen4_wikitext_ppl(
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
    toks = tokenizer("\n\n".join(paras[:400]), add_special_tokens=False)["input_ids"]
    if len(toks) < seq_len + 1:
        return None
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    nll_sum = 0.0
    tok_sum = 0
    for i in range(n_chunks):
        s = i * seq_len
        if s + seq_len + 1 > len(toks):
            break
        chunk = torch.tensor([toks[s : s + seq_len + 1]], dtype=torch.long, device=device)
        out = model(input_ids=chunk[:, :-1], use_cache=False)
        loss = F.cross_entropy(
            out.logits[0].float(),
            chunk[0, 1:],
            reduction="sum",
        )
        nll_sum += float(loss.item())
        tok_sum += seq_len
    if was_training:
        model.train()
    if tok_sum == 0:
        return None
    return round(math.exp(min(20.0, nll_sum / float(tok_sum))), 4)


@torch.no_grad()
def generate_batch_qwen4(
    model: Any,
    tokenizer: Any,
    user_msgs: list[str],
    *,
    enable_thinking: bool,
    max_new_tokens: int,
    batch_size: int = 4,
    reasoning_effort: str = "high",
) -> tuple[list[str], list[int], float]:
    """Manual left-padded token-ID batching so `Qwen4Tokenizer` never re-tokenizes strings."""
    device = next(model.parameters()).device
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id)
    eos_id = int(tokenizer.eos_token_id)
    encoded_prompts = [
        encode_chat_prompt_ids(tokenizer, u, enable_thinking=enable_thinking, reasoning_effort=reasoning_effort)
        for u in user_msgs
    ]
    outs: list[str] = []
    lens: list[int] = []
    t0 = time.perf_counter()
    for s in range(0, len(encoded_prompts), batch_size):
        chunk = encoded_prompts[s : s + batch_size]
        max_len = max(len(x) for x in chunk)
        inp_rows = [[pad_id] * (max_len - len(x)) + x for x in chunk]
        msk_rows = [[0] * (max_len - len(x)) + [1] * len(x) for x in chunk]
        inp_t = torch.tensor(inp_rows, dtype=torch.long, device=device)
        msk_t = torch.tensor(msk_rows, dtype=torch.long, device=device)
        gen = model.generate(
            input_ids=inp_t,
            attention_mask=msk_t,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            pad_token_id=pad_id,
            eos_token_id=eos_id,
        )
        for i in range(len(chunk)):
            raw_ids = [int(t) for t in gen[i, max_len:].tolist()]
            # Trim length consistently with decode_generated_ids
            cut = len(raw_ids)
            for k, tid in enumerate(raw_ids):
                if tid == eos_id or tid == pad_id:
                    cut = k
                    break
            kept = raw_ids[:cut]
            lens.append(len(kept))
            outs.append(decode_generated_ids(tokenizer, kept, prepend_open_think=enable_thinking))
        del inp_t, msk_t, gen
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return outs, lens, time.perf_counter() - t0


def run_frontier_eval_phase(
    model: Any,
    tokenizer: Any,
    suites_data: dict[str, list[dict[str, Any]]],
    selected_arms: list[str],
    base_logits_cache: list[torch.Tensor],
    *,
    run_id: str,
    model_name: str,
    gpu_info: dict[str, Any],
    dw: float,
    wt_json_path: Path | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    model.eval()
    arm_specs: dict[str, tuple[bool, int, list[str], int]] = {
        "nothink_512": (False, 512, ["math500_dev_l35", "aime2024", "amc2023", "gsm8k_dev", "mbpp_dev", "humaneval_dev"], 8),
        "think_2048": (True, 2048, ["math500_dev_l35", "aime2024", "amc2023", "gsm8k_dev", "mbpp_dev", "humaneval_dev"], 4),
        "think_4096": (True, 4096, ["math500_dev_l35", "aime2024", "amc2023"], 4),
    }
    ret_stats, _ = eval_qwen4_chat_retention(model, tokenizer, base_logits_cache)
    wt_ppl = eval_qwen4_wikitext_ppl(model, tokenizer, wt_json_path)
    print(f"[{run_id}] retention={ret_stats} | wt2_ppl={wt_ppl}", flush=True)

    arms_out: dict[str, Any] = {}
    for arm_name in selected_arms:
        en_think, max_tok, sn_list, bs = arm_specs[arm_name]
        print(f"=== [{run_id}] ARM {arm_name} (think={en_think}, max_tok={max_tok}, bs={bs}) ===", flush=True)
        arm_res: dict[str, Any] = {"enable_thinking": en_think, "max_new_tokens": max_tok, "suites": {}}
        for sn in sn_list:
            rows = suites_data.get(sn, [])
            if not rows:
                continue
            prompts = [make_user_prompt(sn, r) for r in rows]
            outs, lens, dt = generate_batch_qwen4(
                model,
                tokenizer,
                prompts,
                enable_thinking=en_think,
                max_new_tokens=max_tok,
                batch_size=bs,
            )
            items = [
                score_suite_item(
                    sn,
                    r,
                    o,
                    tokenizer=tokenizer,
                    enable_thinking=en_think,
                    max_new_tokens=max_tok,
                    n_gen_tokens=ln,
                )
                for r, o, ln in zip(rows, outs, lens)
            ]
            summ = summarize_suite(items, dt)
            arm_res["suites"][sn] = summ
            print(
                f"  [{arm_name}] {sn:16s}: {summ['correct']:2d}/{summ['n']:2d} ({summ['acc']*100:5.1f}%) "
                f"| trunc={summ['truncated']:2d} | mean_tok={summ['mean_tokens']:6.1f} "
                f"| think={summ['mean_think_tokens']:6.1f} | {summ['tok_per_s']:6.1f} tok/s",
                flush=True,
            )
        arms_out[arm_name] = arm_res

    return {
        "run_id": run_id,
        "model": model_name,
        "backend": "hf_qwen4_single_load",
        "gpu": gpu_info,
        "delta_w_frob": round(dw, 5),
        "retention": ret_stats,
        "wikitext2_ppl": wt_ppl,
        "peak_vram": vram_snapshot(0),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "arms": arms_out,
        "extra": dict(extra or {}),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Path B Single-Load Qwen4-35B-A3B-FP8 SFT + Eval Pipeline")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--model", default="Qwen/Qwen4-35B-A3B-FP8")
    ap.add_argument("--corpus", default="data/path_b_concise_r1_sft_v2.jsonl")
    ap.add_argument("--eval-dir", default="data/eval_suites")
    ap.add_argument("--expected-gpu", default="GB10")
    ap.add_argument("--cuda-mem-frac", type=float, default=0.75)
    ap.add_argument("--out-dir", default="checkpoints/pb_e005_sft_35b")
    ap.add_argument("--peft-export-dir", default="exports/Axyndra-35B-A3B-R1-LoRA")
    ap.add_argument("--base-out", default="results/PB-E005-BASE-35B-GB10.json")
    ap.add_argument("--eval-out", default="results/PB-E005-SFT-35B-EVAL.json")
    ap.add_argument("--n-samples", type=int, default=3200)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--max-seq-len", type=int, default=2304)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=float, default=64.0)
    ap.add_argument("--lr", type=float, default=1.5e-5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--beta-anchor", type=float, default=0.35)
    ap.add_argument("--n-anchors", type=int, default=2)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--max-heldout-kl", type=float, default=0.20)
    ap.add_argument("--eval-arms", default="nothink_512,think_2048,think_4096")
    ap.add_argument("--skip-base-eval", action="store_true")
    ap.add_argument("--seed", type=int, default=20261222)
    args = ap.parse_args()

    t_all = time.perf_counter()
    seed_everything(args.seed)
    rng = random.Random(args.seed)
    gpu_info = assert_gpu_name(args.expected_gpu, 0)
    torch.cuda.set_per_process_memory_fraction(args.cuda_mem_frac, 0)
    patched = enable_qwen4_safe_fp8_backward()
    print(
        f"[{args.run_id}] GPU={gpu_info['name']} ({gpu_info['total_gib']} GiB) "
        f"mem_frac={args.cuda_mem_frac} safe_bmm_patch={patched}",
        flush=True,
    )

    from transformers import AutoModelForMultimodalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    rows: list[dict[str, Any]] = []
    with Path(args.corpus).open("r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    rng.shuffle(rows)
    encoded: list[tuple[list[int], list[int]]] = []
    for r in rows:
        tp = tokenize_qwen4_sft(tokenizer, r["user"], r["assistant"], max_seq_len=args.max_seq_len)
        if tp is not None:
            encoded.append(tp)
        if len(encoded) >= args.n_samples:
            break
    assert len(encoded) >= args.grad_accum * 4, f"Too few encoded SFT examples: {len(encoded)}"
    total_steps = len(encoded) // args.grad_accum
    warmup_steps = max(5, int(total_steps * 0.05))
    print(
        f"[{args.run_id}] Encoded {len(encoded)}/{len(rows)} Qwen4 SFT examples "
        f"(total_steps={total_steps}, grad_accum={args.grad_accum}, warmup={warmup_steps})",
        flush=True,
    )

    eval_dir = Path(args.eval_dir)
    suites_data: dict[str, list[dict[str, Any]]] = {}
    for sn in ("math500_dev_l35", "aime2024", "amc2023", "gsm8k_dev", "mbpp_dev", "humaneval_dev"):
        fp = eval_dir / f"{sn}.json"
        if fp.exists():
            suites_data[sn] = json.loads(fp.read_text(encoding="utf-8"))
    selected_arms = [a.strip() for a in args.eval_arms.split(",") if a.strip()]
    wt_json = Path("data/wikitext2_test_paragraphs.json")
    if not wt_json.exists():
        wt_json = Path("/qgenesis/data/wikitext2_test_paragraphs.json")

    model = AutoModelForMultimodalLM.from_pretrained(
        args.model,
        dtype="auto",
        device_map={"": "cuda:0"},
        trust_remote_code=True,
        use_kernels=False,
    )
    lora_mods, lora_names = inject_lora(
        model,
        target_suffixes=QWEN4_TARGET_SUFFIXES,
        r=args.lora_r,
        alpha=args.lora_alpha,
        skip_substrings=QWEN4_SKIP_SUBSTRINGS,
    )
    params = trainable_lora_params(lora_mods)
    n_trainable = sum(p.numel() for p in params)
    print(
        f"[{args.run_id}] Injected {len(lora_mods)} LoRA adapters (r={args.lora_r}, alpha={args.lora_alpha}, "
        f"trainable={n_trainable:,}) | sample={lora_names[:4] + lora_names[-2:]}",
        flush=True,
    )
    if not lora_mods:
        raise RuntimeError("No LoRA modules matched Qwen4-35B-A3B-FP8 target suffixes!")

    reset_peak_vram(0)
    with lora_disabled(lora_mods):
        base_ret, base_logits_cache = eval_qwen4_chat_retention(model, tokenizer, None)
        print(f"[{args.run_id}] Step-0 base retention: {base_ret}", flush=True)

        # Phase 1: Frozen base frontier evaluation
        if not args.skip_base_eval:
            base_res = run_frontier_eval_phase(
                model,
                tokenizer,
                suites_data,
                selected_arms,
                base_logits_cache,
                run_id="PB-E005-BASE-35B-GB10",
                model_name=args.model,
                gpu_info=gpu_info,
                dw=0.0,
                wt_json_path=wt_json,
                extra={"mode": "frozen_base_lora_disabled", "safe_bmm_patch": patched},
            )
            bp = Path(args.base_out)
            bp.parent.mkdir(parents=True, exist_ok=True)
            bp.write_text(json.dumps(base_res, indent=2), encoding="utf-8")
            print(f"[PB-E005-BASE DONE] -> {bp}", flush=True)

        # Precompute frozen Anchor Top-64 logits before enabling gradient checkpointing
        cached_anchors = precompute_anchor_topk(model, tokenizer, k=64)

    # Phase 2: Anchor-Regularized Long-CoT LoRA SFT
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train_log.jsonl"

    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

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
    stopped_early = False
    stop_reason = ""

    with log_path.open("w", encoding="utf-8") as log_f:
        for step in range(total_steps):
            t_st = time.perf_counter()
            cur_lr = lr_at(step)
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr
            optimizer.zero_grad(set_to_none=True)

            step_sft = 0.0
            for micro in range(args.grad_accum):
                inp_ids, lbls = encoded[step * args.grad_accum + micro]
                inp_t = torch.tensor([inp_ids], dtype=torch.long, device=device)
                lbl_t = torch.tensor([lbls], dtype=torch.long, device=device)
                step_sft += qwen4_chunked_lm_loss_backward(
                    model,
                    inp_t,
                    lbl_t,
                    chunk_size=256,
                    loss_scale=1.0 / float(args.grad_accum),
                )
                del inp_t, lbl_t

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
                ret_s, _ = eval_qwen4_chat_retention(model, tokenizer, base_logits_cache)
                retention_hist.append({"step": step + 1, **ret_s})
                ck_p = out_dir / f"lora_step{step+1}.pt"
                save_lora_checkpoint(ck_p, lora_mods, lora_names, meta={"run_id": args.run_id, "step": step + 1})
                print(f"  [RETENTION @ {step+1}] {ret_s} | dw={lora_frobenius_norm(lora_mods):.4f}", flush=True)
                if args.max_heldout_kl > 0 and ret_s["mean_kl"] > args.max_heldout_kl:
                    stopped_early = True
                    stop_reason = f"mean_kl={ret_s['mean_kl']:.5f} > {args.max_heldout_kl:.5f} at step {step+1}"
                    print(f"  [EARLY STOP KL GUARD] {stop_reason}", flush=True)
                    break

    final_dw = lora_frobenius_norm(lora_mods)
    final_ck = out_dir / "lora_final.pt"
    ckpt_meta = {
        "run_id": args.run_id,
        "model": args.model,
        "total_steps": len(sft_losses),
        "delta_w_frob": final_dw,
        "stopped_early": stopped_early,
        "stop_reason": stop_reason,
    }
    save_lora_checkpoint(final_ck, lora_mods, lora_names, meta=ckpt_meta)

    peft_export_info: dict[str, Any] = {}
    if args.peft_export_dir:
        peft_export_info = export_peft_lora_adapter(
            args.peft_export_dir,
            lora_mods,
            lora_names,
            base_model_name=args.model,
            target_modules=list(QWEN4_TARGET_SUFFIXES),
            meta=ckpt_meta,
        )
        print(f"[{args.run_id}] EXPORTED PEFT LoRA adapter -> {args.peft_export_dir} ({len(lora_mods)} layers)", flush=True)

    summary = {
        "run_id": args.run_id,
        "model": args.model,
        "gpu": gpu_info,
        "safe_bmm_patch": patched,
        "n_samples": len(encoded),
        "total_steps": len(sft_losses),
        "planned_steps": total_steps,
        "grad_accum": args.grad_accum,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lr": args.lr,
        "beta_anchor": args.beta_anchor,
        "final_sft_loss": round(sum(sft_losses[-20:]) / max(1, len(sft_losses[-20:])), 5),
        "mean_anchor_kl": round(sum(anc_losses) / max(1, len(anc_losses)), 6),
        "final_delta_w_frob": round(final_dw, 5),
        "stopped_early": stopped_early,
        "stop_reason": stop_reason,
        "retention_history": retention_hist,
        "peft_export": peft_export_info,
        "peak_vram": vram_snapshot(0),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Phase 3: Adapted frontier eval (same model load!)
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    model.config.use_cache = True
    eval_res = run_frontier_eval_phase(
        model,
        tokenizer,
        suites_data,
        selected_arms,
        base_logits_cache,
        run_id="PB-E005-SFT-35B-EVAL",
        model_name=args.model,
        gpu_info=gpu_info,
        dw=final_dw,
        wt_json_path=wt_json,
        extra={
            "train_summary": {
                k: summary[k]
                for k in (
                    "total_steps",
                    "final_sft_loss",
                    "mean_anchor_kl",
                    "final_delta_w_frob",
                    "stopped_early",
                    "stop_reason",
                )
            },
            "peft_export_dir": args.peft_export_dir,
            "total_pipeline_elapsed_sec": round(time.perf_counter() - t_all, 2),
        },
    )
    ep = Path(args.eval_out)
    ep.parent.mkdir(parents=True, exist_ok=True)
    ep.write_text(json.dumps(eval_res, indent=2), encoding="utf-8")
    print(f"[{args.run_id} DONE] total={round(time.perf_counter() - t_all, 2)}s -> {ep}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
