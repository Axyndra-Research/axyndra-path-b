"""Memory-Lean Adaptive-Budget Thinking DAPO/GRPO Trainer (`path_b/train/thinking_grpo.py`).

Uses decoupled per-chunk token log-prob backward (`chunk_size=256`, `<150 MiB` logits peak)
so on-policy Thinking RLVR (`max_new_tokens=2048`, `G=6`) runs comfortably inside `24 GiB`
VRAM on RTX 3090 / RTX 4090 with zero WDDM/OOM risk.

Features:
  - Dynamic sampling (DAPO): skips zero-variance groups (`std(rewards) < 1e-4`).
  - Adaptive token-efficiency reward: rewards concise verified `<think>...</think>` answers
    (`<= 1200` tok -> `+1.25`; `<= 2048` -> `+1.00..+1.25`; wrong concise `0.00`; truncated/unclosed `-0.30`).
  - Exact K3 KL penalty vs frozen starting policy (`lora_disabled`) + Anchor Top-64 KL trust region.
  - Automatic zero-wrapper standalone BF16 safetensors export (`--export-dir`).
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

from path_b.eval.frontier_eval import format_prompt
from path_b.models.guards import assert_gpu_name, reset_peak_vram, seed_everything, sha256_file, vram_snapshot
from path_b.train.anchor_kl import compute_anchor_topk_kl, precompute_anchor_topk
from path_b.train.anchor_sft import eval_chat_retention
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
from path_b.verifiers.code_sandbox import evaluate_python_tests, extract_python_code
from path_b.verifiers.thinking_math import verify_math_thinking


@torch.no_grad()
def chunked_token_logprobs_nograd(
    model: Any,
    full_ids: torch.Tensor,
    prompt_len: int,
    gen_len: int,
    *,
    chunk_size: int = 256,
) -> torch.Tensor:
    """Compute exact per-token log p(y_t | x, y_<t) without storing full `[1, L, V]` logits."""
    backbone = model.model
    lm_head = model.lm_head
    h = backbone(input_ids=full_ids, use_cache=False).last_hidden_state[0]  # [L, D]
    start = prompt_len - 1
    h_gen = h[start : start + gen_len, :]                                    # [gen_len, D]
    targets = full_ids[0, prompt_len : prompt_len + gen_len]                 # [gen_len]
    out_chunks: list[torch.Tensor] = []
    for s in range(0, gen_len, chunk_size):
        e = min(gen_len, s + chunk_size)
        logits_c = lm_head(h_gen[s:e, :]).float()
        logp_c = F.log_softmax(logits_c, dim=-1)
        tok_lp = logp_c.gather(-1, targets[s:e].unsqueeze(-1)).squeeze(-1)
        out_chunks.append(tok_lp)
        del logits_c, logp_c
    return torch.cat(out_chunks, dim=0)  # [gen_len] float32


def chunked_grpo_rollout_backward(
    model: Any,
    full_ids: torch.Tensor,
    prompt_len: int,
    gen_len: int,
    ref_logprobs: torch.Tensor,
    advantage: float,
    *,
    beta_kl: float = 0.04,
    group_size: int = 6,
    chunk_size: int = 256,
) -> tuple[float, float]:
    """True decoupled per-chunk GRPO + K3 KL backward for 1 rollout.

    Returns `(rollout_loss_val, rollout_mean_k3_kl)`.
    """
    backbone = model.model
    lm_head = model.lm_head
    h_full = backbone(input_ids=full_ids, use_cache=False).last_hidden_state
    start = prompt_len - 1
    h_gen = h_full[0, start : start + gen_len, :]                 # [gen_len, D]
    h_det = h_gen.detach().requires_grad_(True)
    targets = full_ids[0, prompt_len : prompt_len + gen_len]      # [gen_len]
    denom = float(max(1, gen_len * group_size))

    loss_acc = 0.0
    kl_acc = 0.0
    for s in range(0, gen_len, chunk_size):
        e = min(gen_len, s + chunk_size)
        logits_c = lm_head(h_det[s:e, :]).float()
        logp_c = F.log_softmax(logits_c, dim=-1)
        pol_lp = logp_c.gather(-1, targets[s:e].unsqueeze(-1)).squeeze(-1)
        ref_lp = ref_logprobs[s:e].to(device=pol_lp.device, dtype=torch.float32)
        diff = (ref_lp - pol_lp).clamp(-10.0, 10.0)
        k3 = (torch.exp(diff) - diff - 1.0).clamp_min(0.0)
        c_loss = (-float(advantage) * pol_lp + float(beta_kl) * k3).sum() / denom
        c_loss.backward()
        loss_acc += float(c_loss.detach().item())
        kl_acc += float(k3.detach().sum().item())
        del logits_c, logp_c, pol_lp, k3, c_loss

    if h_det.grad is not None:
        h_gen.backward(h_det.grad)
    del h_det, h_gen, h_full
    return loss_acc, kl_acc / float(max(1, gen_len))


def load_hard_pool_buckets(pool_path: Path, seed: int = 20261222) -> dict[str, list[dict[str, Any]]]:
    rng = random.Random(seed)
    buckets: dict[str, list[dict[str, Any]]] = {"math": [], "code": [], "gsm8k": []}
    with pool_path.open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            d = str(r.get("domain", ""))
            if d in ("hard_math", "math_l35") and r.get("gold"):
                buckets["math"].append(r)
            elif d == "python_code" and r.get("extra", {}).get("test_list"):
                buckets["code"].append(r)
            elif d == "gsm8k_hard" and r.get("gold"):
                buckets["gsm8k"].append(r)
    for k in buckets:
        rng.shuffle(buckets[k])
    return buckets


def format_task_user(task: dict[str, Any]) -> str:
    d = str(task["domain"])
    if d in ("hard_math", "math_l35"):
        return f"Solve step by step and put your final answer inside \\boxed{{...}}.\n\n{task['problem']}"
    if d == "gsm8k_hard":
        return f"Solve step by step and finish with '#### <number>'.\n\n{task['problem']}"
    if d == "python_code":
        t0 = task["extra"]["test_list"][0]
        return f"Write only valid Python code inside a ```python``` block solving:\n{task['problem']}\n\nMust pass:\n{t0}"
    raise ValueError(f"Unsupported RLVR domain: {d}")


def score_rollout(
    task: dict[str, Any],
    raw_text: str,
    n_gen_tokens: int,
    *,
    tokenizer: Any,
    max_new_tokens: int,
    sweet_spot_tokens: int,
) -> tuple[float, bool]:
    truncated = n_gen_tokens >= max_new_tokens
    d = str(task["domain"])
    if d in ("hard_math", "math_l35", "gsm8k_hard"):
        style = "gsm8k" if d == "gsm8k_hard" else "boxed"
        res = verify_math_thinking(
            raw_text,
            str(task["gold"]),
            style=style,
            tokenizer=tokenizer,
            expect_thinking=True,
            max_tokens_budget=max_new_tokens,
            sweet_spot_tokens=sweet_spot_tokens,
            truncated=truncated,
        )
        return float(res["reward"]), bool(res["correct"])
    if d == "python_code":
        if "<think>" in raw_text and "</think>" not in raw_text:
            return -0.30, False
        code = extract_python_code(raw_text)
        if not code:
            return (-0.30 if truncated else 0.0), False
        er = evaluate_python_tests(
            code,
            list(task["extra"]["test_list"]),
            setup_code=str(task["extra"].get("setup_code", "")),
            timeout_s=2.5,
        )
        if er.get("passed_all"):
            if truncated:
                return 0.60, True
            return (1.25 if n_gen_tokens <= sweet_spot_tokens else 1.00), True
        n_pass = int(er.get("n_passed", 0))
        n_tot = max(1, int(er.get("n_total", 1)))
        return (0.40 * (n_pass / n_tot) if n_pass > 0 else (-0.30 if truncated else 0.0)), False
    raise ValueError(f"Unsupported domain: {d}")


@torch.no_grad()
def generate_group_rollouts(
    model: Any,
    tokenizer: Any,
    prompt_text: str,
    *,
    group_size: int = 6,
    rollout_batch_size: int | None = None,
    max_new_tokens: int = 2048,
    temperature: float = 0.8,
    top_p: float = 0.95,
) -> tuple[list[torch.Tensor], list[int], list[str], int]:
    """Generate `G` sampled `<think>` rollouts for one prompt in VRAM-safe chunks."""
    device = next(model.parameters()).device
    enc = tokenizer(prompt_text, return_tensors="pt").to(device)
    prompt_len = int(enc["input_ids"].shape[1])
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id
    eff_bs = int(rollout_batch_size) if (rollout_batch_size and rollout_batch_size > 0) else group_size

    was_cache = model.config.use_cache
    model.config.use_cache = True
    model.eval()
    full_seqs: list[torch.Tensor] = []
    gen_lens: list[int] = []
    texts: list[str] = []
    remaining = group_size
    while remaining > 0:
        chunk_g = min(eff_bs, remaining)
        inp_ids = enc["input_ids"].repeat(chunk_g, 1)
        attn_mask = enc["attention_mask"].repeat(chunk_g, 1)
        gen = model.generate(
            input_ids=inp_ids,
            attention_mask=attn_mask,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            pad_token_id=pad_id,
            eos_token_id=eos_id,
        )
        for i in range(chunk_g):
            g_list = gen[i, prompt_len:].tolist()
            cut = len(g_list)
            for k, tid in enumerate(g_list):
                if tid == eos_id:
                    cut = k + 1  # include EOS token so model learns to stop cleanly!
                    break
            cut = max(1, cut)
            kept = gen[i, : prompt_len + cut].unsqueeze(0).clone()
            full_seqs.append(kept)
            gen_lens.append(cut)
            texts.append(tokenizer.decode(g_list[:cut], skip_special_tokens=True))
        del gen, inp_ids, attn_mask
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        remaining -= chunk_g
    model.config.use_cache = was_cache
    return full_seqs, gen_lens, texts, prompt_len


def main() -> int:
    ap = argparse.ArgumentParser(description="Path B Adaptive-Budget Thinking DAPO/GRPO Trainer")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--pool", default="data/path_b_hard_pool_v1.jsonl")
    ap.add_argument("--expected-gpu", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--export-dir", default="")
    ap.add_argument("--target-updates", type=int, default=120)
    ap.add_argument("--max-attempts", type=int, default=400)
    ap.add_argument("--group-size", type=int, default=6)
    ap.add_argument("--rollout-batch-size", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=2048)
    ap.add_argument("--sweet-spot-tokens", type=int, default=1200)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=float, default=32.0)
    ap.add_argument("--lr", type=float, default=1.5e-5)
    ap.add_argument("--beta-kl", type=float, default=0.04)
    ap.add_argument("--beta-anchor", type=float, default=0.5)
    ap.add_argument("--n-anchors", type=int, default=2)
    ap.add_argument("--eval-every", type=int, default=40)
    ap.add_argument("--max-heldout-kl", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=20261223)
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
    buckets = load_hard_pool_buckets(Path(args.pool), seed=args.seed)
    cursors = {"math": 0, "code": 0, "gsm8k": 0}
    print(f"[{args.run_id}] Pool counts: {{k: len(v) for k, v in buckets.items()}} -> "
          f"{ {k: len(v) for k, v in buckets.items()} }", flush=True)

    load_kw: dict[str, Any] = {
        "dtype": torch.bfloat16,
        "device_map": "cuda:0",
        "attn_implementation": "sdpa",
    }
    try:
        import triton  # noqa: F401
    except ImportError:
        load_kw["use_kernels"] = False
    model = AutoModelForCausalLM.from_pretrained(args.model, **load_kw)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    lora_mods, lora_names = inject_lora(model, r=args.lora_r, alpha=args.lora_alpha)
    params = trainable_lora_params(lora_mods)
    print(f"[{args.run_id}] Injected {len(lora_mods)} LoRA adapters (r={args.lora_r}, trainable={sum(p.numel() for p in params):,})", flush=True)

    with lora_disabled(lora_mods):
        cached_anchors = precompute_anchor_topk(model, tokenizer, k=64)
        base_ret, base_logits_cache = eval_chat_retention(model, tokenizer, None)
    print(f"[{args.run_id}] Step-0 SFT-base retention: {base_ret}", flush=True)

    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)

    def pick_task() -> dict[str, Any]:
        u = rng.random()
        b = "math" if u < 0.70 else ("code" if u < 0.90 else "gsm8k")
        if not buckets[b]:
            b = "math"
        idx = cursors[b] % len(buckets[b])
        cursors[b] += 1
        return buckets[b][idx]

    n_upd = 0
    n_skip = 0
    n_att = 0
    rewards_all: list[float] = []
    acc_all: list[float] = []
    k3_all: list[float] = []
    anc_all: list[float] = []
    retention_hist = [{"upd": 0, **base_ret}]
    stopped_early = False
    stop_reason = ""

    with log_path.open("w", encoding="utf-8") as log_f:
        while n_upd < args.target_updates and n_att < args.max_attempts:
            t_it = time.perf_counter()
            n_att += 1
            task = pick_task()
            p_txt = format_prompt(tokenizer, format_task_user(task), enable_thinking=True)
            full_seqs, gen_lens, texts, prompt_len = generate_group_rollouts(
                model,
                tokenizer,
                p_txt,
                group_size=args.group_size,
                rollout_batch_size=args.rollout_batch_size,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
            )

            rewards: list[float] = []
            corrects: list[bool] = []
            for txt, gl in zip(texts, gen_lens):
                rw, ok = score_rollout(
                    task,
                    txt,
                    gl,
                    tokenizer=tokenizer,
                    max_new_tokens=args.max_new_tokens,
                    sweet_spot_tokens=args.sweet_spot_tokens,
                )
                rewards.append(rw)
                corrects.append(ok)

            mean_r = sum(rewards) / len(rewards)
            var_r = sum((r - mean_r) ** 2 for r in rewards) / len(rewards)
            std_r = math.sqrt(var_r)
            acc_g = sum(1.0 for c in corrects if c) / len(corrects)
            rewards_all.append(mean_r)
            acc_all.append(acc_g)

            if std_r < 1e-4:
                n_skip += 1
                log_f.write(json.dumps({
                    "attempt": n_att,
                    "upd": n_upd,
                    "skipped": True,
                    "domain": task["domain"],
                    "mean_r": round(mean_r, 4),
                    "acc": round(acc_g, 3),
                    "mean_len": round(sum(gen_lens) / len(gen_lens), 1),
                    "sec": round(time.perf_counter() - t_it, 2),
                }) + "\n")
                log_f.flush()
                if n_att % 10 == 0:
                    print(
                        f"[{args.run_id}] att {n_att:3d} (SKIP, active={n_upd}/{n_att}={100*n_upd/n_att:.1f}%) "
                        f"| {task['domain']:10s} | acc={acc_g:.2f} | len={sum(gen_lens)/len(gen_lens):.0f}",
                        flush=True,
                    )
                continue

            advs = [(r - mean_r) / (std_r + 1e-6) for r in rewards]

            # Compute frozen ref log-probs under lora_disabled (0 extra VRAM)
            ref_lps: list[torch.Tensor] = []
            with lora_disabled(lora_mods):
                model.eval()
                for seq, gl in zip(full_seqs, gen_lens):
                    ref_lps.append(chunked_token_logprobs_nograd(model, seq, prompt_len, gl, chunk_size=256).cpu())

            # Decoupled per-chunk GRPO backward
            model.train()
            optimizer.zero_grad(set_to_none=True)
            grpo_loss_val = 0.0
            k3_vals: list[float] = []
            for seq, gl, r_lp, adv in zip(full_seqs, gen_lens, ref_lps, advs):
                lv, kv = chunked_grpo_rollout_backward(
                    model,
                    seq,
                    prompt_len,
                    gl,
                    r_lp,
                    adv,
                    beta_kl=args.beta_kl,
                    group_size=args.group_size,
                    chunk_size=256,
                )
                grpo_loss_val += lv
                k3_vals.append(kv)

            # Anchor Top-64 KL trust region
            anc_val = 0.0
            if args.beta_anchor > 0.0:
                n_anc = max(1, args.n_anchors)
                anc_idx = [(n_upd * n_anc + k) % len(cached_anchors) for k in range(n_anc)]
                anc_kl = compute_anchor_topk_kl(
                    model, cached_anchors, anc_idx, entropy_normalize=True, reference_entropy=3.8
                )
                (args.beta_anchor * anc_kl).backward()
                anc_val = float(anc_kl.detach().item())
                del anc_kl

            gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0).item())
            optimizer.step()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            n_upd += 1
            mean_k3 = sum(k3_vals) / len(k3_vals)
            k3_all.append(mean_k3)
            anc_all.append(anc_val)
            dt_it = time.perf_counter() - t_it

            log_f.write(json.dumps({
                "attempt": n_att,
                "upd": n_upd,
                "skipped": False,
                "domain": task["domain"],
                "mean_r": round(mean_r, 4),
                "acc": round(acc_g, 3),
                "mean_len": round(sum(gen_lens) / len(gen_lens), 1),
                "grpo_loss": round(grpo_loss_val, 5),
                "k3_kl": round(mean_k3, 6),
                "anc_kl": round(anc_val, 6),
                "gn": round(gn, 4),
                "sec": round(dt_it, 2),
            }) + "\n")
            log_f.flush()

            if n_upd <= 5 or n_upd % 5 == 0 or n_upd == args.target_updates:
                print(
                    f"[{args.run_id}] upd {n_upd:3d}/{args.target_updates} (att {n_att:3d}, {100*n_upd/n_att:4.1f}%) | "
                    f"{task['domain']:10s} | acc={acc_g:.2f} | len={sum(gen_lens)/len(gen_lens):6.0f} | "
                    f"k3={mean_k3:.5f} | anc={anc_val:.5f} | gn={gn:.3f} | {dt_it:.1f}s | peak={vram_snapshot(0)['peak_alloc_gib']:.2f}G",
                    flush=True,
                )

            if n_upd % args.eval_every == 0 and n_upd < args.target_updates:
                ret_s, _ = eval_chat_retention(model, tokenizer, base_logits_cache)
                retention_hist.append({"upd": n_upd, **ret_s})
                save_lora_checkpoint(
                    out_dir / f"lora_upd{n_upd}.pt", lora_mods, lora_names, meta={"run_id": args.run_id, "upd": n_upd}
                )
                print(f"  [RETENTION @ upd {n_upd}] {ret_s} | dw={lora_frobenius_norm(lora_mods):.4f}", flush=True)
                if ret_s["mean_kl"] > args.max_heldout_kl:
                    stopped_early = True
                    stop_reason = f"mean_kl={ret_s['mean_kl']:.5f} > {args.max_heldout_kl:.5f} at upd {n_upd}"
                    print(f"  [EARLY STOP KL GUARD] {stop_reason}", flush=True)
                    break

    final_ret, _ = eval_chat_retention(model, tokenizer, base_logits_cache)
    retention_hist.append({"upd": n_upd, **final_ret})
    final_dw = lora_frobenius_norm(lora_mods)
    save_lora_checkpoint(
        out_dir / "lora_final.pt",
        lora_mods,
        lora_names,
        meta={"run_id": args.run_id, "model": args.model, "n_updated": n_upd, "delta_w_frob": final_dw},
    )

    export_info: dict[str, Any] = {}
    if args.export_dir:
        exp_p = Path(args.export_dir)
        exp_p.mkdir(parents=True, exist_ok=True)
        nm = merge_lora_weights(model, lora_mods, strict=True)
        nu = unwrap_merged_lora(model)
        rem = sum(1 for x in model.modules() if isinstance(x, LoRALinear))
        assert rem == 0
        model.config.use_cache = True
        model.save_pretrained(exp_p, safe_serialization=True)
        tokenizer.save_pretrained(exp_p)
        export_info = {
            "export_dir": str(exp_p),
            "n_merged": nm,
            "n_unwrapped": nu,
            "remaining_wrappers": rem,
            "safetensors_sha256": {sf.name: sha256_file(sf) for sf in sorted(exp_p.glob("*.safetensors"))},
        }
        (exp_p / "axyndra_export_meta.json").write_text(json.dumps(export_info, indent=2), encoding="utf-8")

    summary = {
        "run_id": args.run_id,
        "model": args.model,
        "gpu": gpu_info,
        "peak_vram": vram_snapshot(0),
        "n_updated": n_upd,
        "n_skipped": n_skip,
        "n_attempts": n_att,
        "active_rate": round(n_upd / max(1, n_att), 4),
        "mean_reward_all": round(sum(rewards_all) / max(1, len(rewards_all)), 4),
        "mean_acc_all": round(sum(acc_all) / max(1, len(acc_all)), 4),
        "mean_k3_kl": round(sum(k3_all) / max(1, len(k3_all)), 6),
        "mean_anchor_kl": round(sum(anc_all) / max(1, len(anc_all)), 6),
        "final_delta_w_frob": round(final_dw, 5),
        "stopped_early": stopped_early,
        "stop_reason": stop_reason,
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
