"""MOE-E012-E8-CATQ-LORA-KL-PRO6000: Exact Live Online FP8 -> E8_225 (2.250 bpw) CatQ-LoRA Repair.

Combines our two biggest Qwen4-35B-A3B wins:
  - Zero-calib SpinorMind E8_225 (2.250 bpw, WT2=8.8524, KL=0.19113, 23/25=92.0%; MIT attribution)
  - 32.44 MB Dual-LoRA CatQ-LoRA exact full-vocab (248,320) forward-KL distillation (MOE-E004)

Memory trick: Precomputes untouched FP8 teacher `last_hidden_state` for all 400 disjoint Phase B
FineWeb-Edu chunks (~1.05 GB BF16 in CPU RAM) before freeing FP8 experts and packing E8_225 in
exact BF16 (70.11 GB VRAM) — yielding mathematically identical full-vocab KL gradients with zero
FP8 dequant overhead inside ~78 GB VRAM on RTX PRO 6000!
"""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_moe_e004_catq_lora_kl_pro6000 as e4  # noqa: E402
from run_moe_e010_e8_vs_vq4d_pro6000 import (  # noqa: E402
    DualE8Experts,
    attach_fp8_experts,
    e8_225_reconstruct_gpu,
    load_fp8_experts_from_snap,
)

RUN_ID = "MOE-E012-E8-CATQ-LORA-KL-PRO6000"
VAULT_DIR = Path("/content/drive/MyDrive/Axyndra_MOE_E012_E8_CatQ")
OUT_JSON = VAULT_DIR / f"{RUN_ID}.json"


def set_e8_mode(model: nn.Module, mode: str) -> None:
    for layer in model.layers:
        layer.mlp.experts.mode = mode


def chunked_cached_kl_backward(
    model: nn.Module,
    lm_head: nn.Linear,
    ids: torch.Tensor,
    h_t_cpu: torch.Tensor,
    accum_steps: int,
    dev: torch.device,
    chunk: int = e4.KL_CHUNK,
) -> float:
    h_s = model(input_ids=ids, use_cache=False).last_hidden_state[:, :-1, :]
    h_s_flat = h_s.reshape(-1, h_s.shape[-1])
    h_t_flat = h_t_cpu.to(device=dev, dtype=torch.bfloat16)
    T = h_s_flat.shape[0]
    h_s_leaf = h_s_flat.detach().requires_grad_(True)
    tot_kl = 0.0
    for s in range(0, T, chunk):
        e = min(s + chunk, T)
        with torch.no_grad():
            p_t = F.softmax(lm_head(h_t_flat[s:e]).float(), dim=-1)
        log_p_s = F.log_softmax(lm_head(h_s_leaf[s:e]).float(), dim=-1)
        kl_c = F.kl_div(log_p_s, p_t, reduction="sum", log_target=False) / float(T * accum_steps)
        kl_c.backward()
        tot_kl += float(kl_c.detach().item()) * accum_steps
    h_s_flat.backward(h_s_leaf.grad)
    return tot_kl


def main() -> int:
    t0 = time.perf_counter()
    e4.seed_everything(e4.SEED)
    e4.enable_qwen4_safe_fp8_backward()
    dev = torch.device("cuda:0")
    gpu = torch.cuda.get_device_name(0)
    print(f"=== {RUN_ID} | GPU={gpu} ===", flush=True)
    VAULT_DIR.mkdir(parents=True, exist_ok=True)

    snap = Path(snapshot_download(e4.MODEL_ID))
    wm = json.loads((snap / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    tok = AutoTokenizer.from_pretrained(str(snap), trust_remote_code=True)
    eval_dir = e4.find_eval_dir()
    gsm_rows = json.loads((eval_dir / "gsm8k_dev.json").read_text(encoding="utf-8"))[: e4.N_GSM]
    he_rows = json.loads((eval_dir / "humaneval_dev.json").read_text(encoding="utf-8"))[: e4.N_HE]
    wt2_blocks = e4.build_wt2_blocks(tok)
    phase_a_chunks, phase_b_chunks = e4.load_disjoint_fineweb_chunks(tok)

    model, lm_head, n_loaded = e4.load_text_skeleton(snap, dev, wm)
    attach_fp8_experts(snap, model, wm, dev)
    mods, names, lora_counts = e4.inject_dual_lora(model)
    n_lora_params = sum(p.numel() for m in mods for p in (m.task_A, m.task_B))
    print(f"[READY] skeleton={n_loaded} | lora_params={n_lora_params:,} ({n_lora_params*2/1e6:.2f} MB) | alloc={torch.cuda.memory_allocated(0)/1e9:.2f} GB", flush=True)

    # 1. Exact FP8 teacher anchor + chat logprobs + 400 Phase B hidden states -> CPU RAM (~1.05 GB)
    set_e8_mode(model, "fp8")
    e4.set_lora_phase(mods, "base")
    fp8_anchor, fp8_chat_lp = e4.eval_wt2_and_chat(model, lm_head, tok, wt2_blocks, dev, fp8_chat_lp=None)
    print(f"[CONTROL 0 FP8] WT2={fp8_anchor['wt2_ppl']:.4f} (NLL={fp8_anchor['wt2_nll']:.5f}) | chat={fp8_anchor['chat_nll']:.5f}", flush=True)

    t_cache = time.perf_counter()
    teacher_h_cpu: list[torch.Tensor] = []
    with torch.no_grad():
        for ch in phase_b_chunks:
            ids = torch.tensor([ch], dtype=torch.long, device=dev)
            h = model(input_ids=ids, use_cache=False).last_hidden_state[0, :-1, :].cpu().contiguous()
            teacher_h_cpu.append(h)
    mb_cache = sum(t.numel() * t.element_size() for t in teacher_h_cpu) / 1e6
    print(f"[TEACHER CACHE OK] {len(teacher_h_cpu)} chunks ({mb_cache:.1f} MB CPU RAM) in {time.perf_counter()-t_cache:.1f}s", flush=True)

    # 2. Free FP8 experts & pack exact zero-calib E8_225 in BF16 (70.11 GB VRAM)
    for L in range(len(model.layers)):
        exp: DualE8Experts = model.layers[L].mlp.experts
        exp.gu_fp8 = exp.gu_sc = exp.dn_fp8 = exp.dn_sc = None
    gc.collect()
    torch.cuda.empty_cache()

    t_pk = time.perf_counter()
    H128 = e4.hadamard_matrix(128, dev, dtype=torch.float32)
    sig_tot = err_tot = 0.0
    for L in range(len(model.layers)):
        exp = model.layers[L].mlp.experts
        gu_fp8, gu_sc, dn_fp8, dn_sc = load_fp8_experts_from_snap(snap, wm, L, exp.num_experts, dev)
        w_gu = e4.dequant_block_fp8(gu_fp8, gu_sc, block=128, out_dtype=torch.bfloat16)
        del gu_fp8, gu_sc
        exp.gu_bf16, sg, eg = e8_225_reconstruct_gpu(w_gu, None, H128, batch_e=32)
        del w_gu
        sig_tot += sg
        err_tot += eg

        w_dn = e4.dequant_block_fp8(dn_fp8, dn_sc, block=128, out_dtype=torch.bfloat16)
        del dn_fp8, dn_sc
        exp.dn_bf16, sd, ed = e8_225_reconstruct_gpu(w_dn, None, H128, batch_e=32)
        del w_dn
        sig_tot += sd
        err_tot += ed
        exp.mode = "e8_bf16"
        if (L + 1) % 10 == 0:
            print(f"  [E8 PACK] {L+1}/40 | alloc={torch.cuda.memory_allocated(0)/1e9:.2f} GB", flush=True)
    torch.cuda.empty_cache()
    import math
    snr_db = 10.0 * math.log10(sig_tot / max(err_tot, 1e-12))
    print(f"[E8 PACK OK] SNR={snr_db:.3f} dB in {time.perf_counter()-t_pk:.1f}s | alloc={torch.cuda.memory_allocated(0)/1e9:.2f} GB", flush=True)

    # 3. Zero-shot baseline check
    e4.set_lora_phase(mods, "base")
    use_cache = e4.verify_kv_cache_equiv(model, lm_head, tok, dev)
    zs_wc, _ = e4.eval_wt2_and_chat(model, lm_head, tok, wt2_blocks, dev, fp8_chat_lp=fp8_chat_lp)
    print(f"[E8_225 ZERO-SHOT] WT2={zs_wc['wt2_ppl']:.4f} | chat={zs_wc['chat_nll']:.5f} | KL={zs_wc['chat_kl_vs_fp8']:.5f}", flush=True)
    report: dict[str, Any] = {
        "run_id": RUN_ID,
        "model": e4.MODEL_ID,
        "gpu": gpu,
        "bpw": 2.250,
        "snr_db": round(snr_db, 3),
        "attribution": "E8_225 adapted from MIT-licensed SachekDenis/SpinorMind; CatQ-LoRA from MOE-E004",
        "fp8_anchor": fp8_anchor,
        "zero_shot": zs_wc,
        "wrapped_layers": lora_counts,
        "task_lora_params": n_lora_params,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    e4.save_json_atomic(OUT_JSON, report)

    # 4. Phase A: Catalyst CE (50 steps, task_grads_nonzero == 0)
    t_a = time.perf_counter()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    e4.set_lora_phase(mods, "catalyst")
    cat_params = [p for m in mods for p in (m.cat_A, m.cat_B)]
    opt_a = torch.optim.AdamW(cat_params, lr=e4.PHASE_A_LR, weight_decay=e4.WD)
    a_losses = []
    for step in range(e4.PHASE_A_STEPS):
        lr = e4.cosine_lr(step, e4.PHASE_A_STEPS, e4.PHASE_A_LR)
        for pg in opt_a.param_groups:
            pg["lr"] = lr
        opt_a.zero_grad(set_to_none=True)
        step_loss = 0.0
        for ai in range(e4.PHASE_A_ACCUM):
            ch = phase_a_chunks[step * e4.PHASE_A_ACCUM + ai]
            ids = torch.tensor([ch], dtype=torch.long, device=dev)
            step_loss += e4.chunked_ce_backward(model, lm_head, ids, e4.PHASE_A_ACCUM)
        t_nz = e4.grad_nonzero_count(mods, "task")
        c_nz = e4.grad_nonzero_count(mods, "cat")
        assert t_nz == 0, f"Phase A leak: task_nz={t_nz}"
        torch.nn.utils.clip_grad_norm_(cat_params, e4.GRAD_CLIP)
        opt_a.step()
        a_losses.append(step_loss)
        if step == 0 or (step + 1) % 10 == 0:
            print(f"  [E8 Phase A] {step+1}/{e4.PHASE_A_STEPS} | CE={step_loss:.4f} | lr={lr:.2e} | task_nz={t_nz} cat_nz={c_nz}", flush=True)
    del opt_a
    report["phase_a"] = {"loss_start": round(a_losses[0], 5), "loss_end": round(a_losses[-1], 5), "elapsed_sec": round(time.perf_counter() - t_a, 1)}
    torch.cuda.empty_cache()

    # 5. Phase B: Cached Exact Full-Vocab KL Distillation (100 steps, cat_grads_nonzero == 0)
    t_b = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    e4.set_lora_phase(mods, "task_with_catalyst")
    task_params = [p for m in mods for p in (m.task_A, m.task_B)]
    opt_b = torch.optim.AdamW(task_params, lr=e4.PHASE_B_LR, weight_decay=e4.WD)
    b_kls = []
    for step in range(e4.PHASE_B_STEPS):
        lr = e4.cosine_lr(step, e4.PHASE_B_STEPS, e4.PHASE_B_LR)
        for pg in opt_b.param_groups:
            pg["lr"] = lr
        opt_b.zero_grad(set_to_none=True)
        step_kl = 0.0
        for ai in range(e4.PHASE_B_ACCUM):
            idx = step * e4.PHASE_B_ACCUM + ai
            ids = torch.tensor([phase_b_chunks[idx]], dtype=torch.long, device=dev)
            step_kl += chunked_cached_kl_backward(model, lm_head, ids, teacher_h_cpu[idx], e4.PHASE_B_ACCUM, dev)
        c_nz = e4.grad_nonzero_count(mods, "cat")
        t_nz = e4.grad_nonzero_count(mods, "task")
        assert c_nz == 0, f"Phase B leak: cat_nz={c_nz}"
        torch.nn.utils.clip_grad_norm_(task_params, e4.GRAD_CLIP)
        opt_b.step()
        b_kls.append(step_kl)
        if step == 0 or (step + 1) % 10 == 0:
            pk = torch.cuda.max_memory_allocated(0) / 1e9
            print(f"  [E8 Phase B] {step+1}/{e4.PHASE_B_STEPS} | KL={step_kl:.5f} | lr={lr:.2e} | cat_nz={c_nz} task_nz={t_nz} | peak={pk:.1f}G", flush=True)
    del opt_b, teacher_h_cpu
    model.gradient_checkpointing_disable()
    report["phase_b"] = {
        "kl_start": round(b_kls[0], 5),
        "kl_end": round(b_kls[-1], 5),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated(0) / 1e9, 2),
        "elapsed_sec": round(time.perf_counter() - t_b, 1),
    }
    gc.collect()
    torch.cuda.empty_cache()

    # 6. Phase C: Sweep lambda in {0.00, 0.50, 0.75, 1.00}
    sweep = {}
    best_lam, best_wt2 = 0.0, 1e9
    for lam in e4.LAM_SWEEP:
        e4.set_lora_phase(mods, "transplant", lam=lam)
        wc, _ = e4.eval_wt2_and_chat(model, lm_head, tok, wt2_blocks, dev, fp8_chat_lp=fp8_chat_lp)
        d_wt2 = round(wc["wt2_ppl"] - zs_wc["wt2_ppl"], 4)
        sweep[f"{lam:.2f}"] = {**wc, "wt2_delta_vs_zs": d_wt2}
        print(f"  [E8 SWEEP lam={lam:.2f}] WT2={wc['wt2_ppl']:.4f} ({d_wt2:+.4f}) | chat={wc['chat_nll']:.5f} | KL={wc['chat_kl_vs_fp8']:.5f}", flush=True)
        if lam > 0 and wc["wt2_ppl"] < best_wt2:
            best_wt2, best_lam = wc["wt2_ppl"], lam
    report["sweep"] = sweep
    report["best_lambda"] = best_lam
    e4.save_json_atomic(OUT_JSON, report)

    # 7. Paired Reasoning Eval on best_lam (plus 1.00 if distinct)
    revals = {}
    eval_lams = [best_lam] if abs(best_lam - 1.0) < 1e-6 else [best_lam, 1.0]
    for lam in eval_lams:
        e4.set_lora_phase(mods, "transplant", lam=lam)
        tag = f"e8_225_L{int(round(lam*100)):03d}"
        revals[f"{lam:.2f}"] = e4.eval_reasoning_suite(model, lm_head, tok, gsm_rows, he_rows, dev, use_cache, tag)
    report["reasoning_evals"] = revals

    # 8. Export standalone catalyst-free PEFT adapters
    exports = {}
    for lam in (0.5, 0.75, 1.0):
        ename = f"e8_225_L{int(round(lam*100)):03d}"
        nb = e4.export_peft_adapter(mods, names, lam, VAULT_DIR / ename)
        exports[ename] = {"bytes": nb, "path": str(VAULT_DIR / ename)}
        print(f"  [EXPORT] {ename} ({nb/1e6:.2f} MB) -> {VAULT_DIR / ename}", flush=True)
    report["exports"] = exports
    report["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    e4.save_json_atomic(OUT_JSON, report)
    print(f"=== {RUN_ID} ALL DONE ({report['elapsed_sec']}s) -> {OUT_JSON} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
