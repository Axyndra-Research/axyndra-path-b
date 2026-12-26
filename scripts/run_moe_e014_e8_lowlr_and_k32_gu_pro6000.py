"""MOE-E014-E8-LOWLR-KL-AND-K32-GU-PRO6000:
  1. Part A: VQ4D-K32 (1.281 bpw) gate_up-ONLY Mixed Prose+Code MacroFit (+ saved CatQ_L100)
     to complete our MOE-E013 Part B discovery on K32!
  2. Part B: Full n=35 HumanEval-Dev check (zero n=10 variance!) comparing:
       - VQ4D-K64 zero_calib
       - VQ4D-K64 gu_only_mixed
       - hybrid_e8_30pct (12/40 E8_225 + 28/40 VQ4D-K64)
       - E8_225 pure zero_calib
     to settle definitively whether the MOE-E013 HE-10 dip (1-4/10) is real or small-n noise!
  3. Part C: Direct Low-LR Full-Vocab KL Repair on E8_225 (NO Phase A CE Catalyst!,
     lr=8e-6 cosine, 60 opt steps x accum=4, cached exact FP8 teacher last_hidden_state),
     fixing MOE-E012's heavy-Catalyst/lr=3e-5 WT2 overshoot (8.85 -> 9.49) and pushing
     2.250 bpw E8_225 closer to untouched FP8 (7.9058)!

Strict allow_tf32=False for exact bit-for-bit FP8 anchor (7.9058)!
"""
from __future__ import annotations

import gc
import json
import math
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
from run_moe_e009_macrofit_pro6000 import H_DAMP_REL, load_saved_catq_adapter  # noqa: E402
from run_moe_e010_e8_vs_vq4d_pro6000 import e8_225_reconstruct_gpu, load_fp8_experts_from_snap  # noqa: E402
from run_moe_e012_e8_catq_lora_pro6000 import chunked_cached_kl_backward  # noqa: E402
from run_moe_e013_hybrid_and_gu_macrofit_pro6000 import (  # noqa: E402
    HybridE8VQ4DExperts,
    N_CALIB_CHUNKS,
    N_MIX_CODE,
    N_MIX_PROSE,
    N_VAL_CHUNKS,
    SEQ_LEN,
    capture_hgu_only,
    finalize_qsnr,
    load_python_stdlib_chunks,
    macrofit_gu_search,
)

RUN_ID = "MOE-E014-E8-LOWLR-KL-AND-K32-GU-PRO6000"
VAULT_DIR = Path("/content/drive/MyDrive/Axyndra_MOE_E014_E8_LowLR_K32GU")
OUT_JSON = VAULT_DIR / f"{RUN_ID}.json"
FW_CACHE_PT = Path("/content/drive/MyDrive/Axyndra_MOE_E004_CatQ/fineweb_chunks_512.pt")
E004_K32_ADAPTER = Path("/content/drive/MyDrive/Axyndra_MOE_E004_CatQ/vq4d_k32_L100")

E8_KL_STEPS = 60
E8_KL_ACCUM = 4
E8_KL_LR = 8e-6
N_HE_FULL = 35


def eval_he_only(model, lm_head, tok, he_rows, dev, use_cache, tag: str) -> dict[str, Any]:
    model.eval()
    t0 = time.perf_counter()
    he_pass = he_toks = 0
    he_items = []
    for r in he_rows:
        p = e4.format_chat(
            tok,
            f"Complete the following Python function. Output only a single ```python``` code block containing the complete function.\n\n```python\n{r['prompt']}```",
        )
        out, nt = e4.greedy_generate(model, lm_head, tok, p, dev, max_new=e4.MAX_NEW_TOKENS, use_cache=use_cache)
        code = e4.extract_python_code(r["prompt"], out, r["entry_point"])
        ok = e4.run_humaneval_test(code, r["test"], r["entry_point"])
        he_pass += int(ok)
        he_toks += nt
        he_items.append({"id": r["id"], "ok": ok, "tokens": nt})
    dt = round(time.perf_counter() - t0, 1)
    mean_tok = round(he_toks / max(1, len(he_rows)), 1)
    print(f"  [HE35 {tag}] {he_pass}/{len(he_rows)} ({mean_tok:.1f}t) | {dt}s", flush=True)
    return {
        "humaneval_pass": he_pass,
        "humaneval_n": len(he_rows),
        "humaneval_mean_tok": mean_tok,
        "elapsed_sec": dt,
        "humaneval_items": he_items,
    }


def main() -> int:
    t0 = time.perf_counter()
    e4.seed_everything(e4.SEED)
    e4.enable_qwen4_safe_fp8_backward()
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device("cuda:0")
    gpu = torch.cuda.get_device_name(0)
    print(f"=== {RUN_ID} | GPU={gpu} | TF32=False ===", flush=True)
    VAULT_DIR.mkdir(parents=True, exist_ok=True)

    fw = torch.load(str(FW_CACHE_PT), map_location="cpu")
    prose_cal = fw["phase_a"][:N_CALIB_CHUNKS]
    val_chunks = fw["phase_a"][N_CALIB_CHUNKS : N_CALIB_CHUNKS + N_VAL_CHUNKS]
    phase_b_chunks = fw["phase_b"][: E8_KL_STEPS * E8_KL_ACCUM]

    snap = Path(snapshot_download(e4.MODEL_ID))
    wm = json.loads((snap / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    tok = AutoTokenizer.from_pretrained(str(snap), trust_remote_code=True)
    code_chunks = load_python_stdlib_chunks(tok, N_MIX_CODE, SEQ_LEN)
    mixed_cal = prose_cal[:N_MIX_PROSE] + code_chunks

    wt2_blocks = e4.build_wt2_blocks(tok)
    eval_dir = e4.find_eval_dir()
    gsm_rows = json.loads((eval_dir / "gsm8k_dev.json").read_text(encoding="utf-8"))[: e4.N_GSM]
    he_rows_full = json.loads((eval_dir / "humaneval_dev.json").read_text(encoding="utf-8"))[:N_HE_FULL]

    H256_f32 = e4.hadamard_matrix(256, dev, dtype=torch.float32)
    H256_bf16 = H256_f32.to(torch.bfloat16)
    H128_f32 = e4.hadamard_matrix(128, dev, dtype=torch.float32)

    model, lm_head, _ = e4.load_text_skeleton(snap, dev, wm)
    n_layers = len(model.layers)
    for L in range(n_layers):
        old = model.layers[L].mlp.experts
        exp = HybridE8VQ4DExperts(old.num_experts, old.hidden_dim, old.intermediate_dim, old.act_fn, H256_bf16, L)
        exp.gu_fp8, exp.gu_fp8_sc, exp.dn_fp8, exp.dn_fp8_sc = load_fp8_experts_from_snap(snap, wm, L, old.num_experts, dev)
        model.layers[L].mlp.experts = exp
        del old
    mods, names, _ = e4.inject_dual_lora(model)
    e4.set_lora_phase(mods, "base")

    # Control 0 FP8 + cache 240 exact teacher hidden states for Part C
    fp8_anchor, fp8_chat_lp = e4.eval_wt2_and_chat(model, lm_head, tok, wt2_blocks, dev, fp8_chat_lp=None)
    print(f"[CONTROL 0 FP8] WT2={fp8_anchor['wt2_ppl']:.4f} | chat={fp8_anchor['chat_nll']:.5f}", flush=True)

    t_tc = time.perf_counter()
    teacher_h_cpu: list[torch.Tensor] = []
    with torch.no_grad():
        for ch in phase_b_chunks:
            ids = torch.tensor([ch], dtype=torch.long, device=dev)
            teacher_h_cpu.append(model(input_ids=ids, use_cache=False).last_hidden_state[0, :-1, :].cpu().contiguous())
    print(f"[TEACHER CACHE OK] {len(teacher_h_cpu)} chunks in {time.perf_counter()-t_tc:.1f}s", flush=True)

    H_gu_mixed = capture_hgu_only(model, mixed_cal, H256_f32, dev, "mixed", damp_rel=H_DAMP_REL)
    H_gu_val = capture_hgu_only(model, val_chunks, H256_f32, dev, "val", damp_rel=0.0)
    for layer in model.layers:
        layer.mlp.experts.free_fp8()
    gc.collect()
    torch.cuda.empty_cache()

    report: dict[str, Any] = {
        "run_id": RUN_ID,
        "model": e4.MODEL_ID,
        "gpu": gpu,
        "tf32": False,
        "fp8_anchor": fp8_anchor,
        "part_a_k32_gu_macrofit": {},
        "part_b_he35_check": {},
        "part_c_e8_lowlr_kl": {},
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    e4.save_json_atomic(OUT_JSON, report)

    # ==================== PART A: VQ4D-K32 gate_up-ONLY Mixed MacroFit ====================
    print("\n==================== [PART A: K32 gate_up-ONLY Mixed MacroFit] ====================", flush=True)
    cb32_f32 = e4.train_gaussian_vq(4, 32, dev, n_samples=262144, iters=60, seed=42)
    cb32_bf16 = cb32_f32.to(torch.bfloat16)
    gu_agg32 = {"w_sig": 0.0, "w_err": 0.0, "out_sig": 0.0, "out_err": 0.0, "switched": 0.0, "total_rows": 0.0}
    for L in range(n_layers):
        exp: HybridE8VQ4DExperts = model.layers[L].mlp.experts
        gu_fp8, gu_sc, dn_fp8, dn_sc = load_fp8_experts_from_snap(snap, wm, L, exp.num_experts, dev)
        wgu = e4.dequant_block_fp8(gu_fp8, gu_sc, block=128, out_dtype=torch.float32)
        del gu_fp8, gu_sc
        wgu_rot = (wgu.reshape(-1, 256) @ H256_f32).reshape(wgu.shape)
        del wgu
        _, g_sc, _, _ = e4.compress_tensor_vq4d(wgu_rot, cb32_f32, ls_iters=2)
        g_res, g_st = macrofit_gu_search(wgu_rot, cb32_f32, H_gu_mixed[L], H_gu_mixed[L], H_gu_val[L])
        del wgu_rot
        for ks in gu_agg32:
            gu_agg32[ks] += g_st["mixed"][ks]
        wdn = e4.dequant_block_fp8(dn_fp8, dn_sc, block=128, out_dtype=torch.float32)
        del dn_fp8, dn_sc
        wdn_rot = (wdn.reshape(-1, 256) @ H256_f32).reshape(wdn.shape)
        del wdn
        d_idx, d_sc, _, _ = e4.compress_tensor_vq4d(wdn_rot, cb32_f32, ls_iters=2)
        del wdn_rot
        exp.cb_bf16 = cb32_bf16
        exp.gu_idx = g_res["mixed"][0].to(dev)
        exp.gu_sc = g_sc.to(dev)
        exp.gu_rowc = g_res["mixed"][1].to(dev)
        exp.dn_idx = d_idx.to(dev)
        exp.dn_sc = d_sc.to(dev)
        exp.mode = "vq4d"
    use_cache = e4.verify_kv_cache_equiv(model, lm_head, tok, dev)
    q32 = finalize_qsnr(gu_agg32)
    e4.set_lora_phase(mods, "base")
    wc, _ = e4.eval_wt2_and_chat(model, lm_head, tok, wt2_blocks, dev, fp8_chat_lp=fp8_chat_lp)
    print(f"  [K32 gu_only_mixed] WT2={wc['wt2_ppl']:.4f} | chat={wc['chat_nll']:.5f} | KL={wc['chat_kl_vs_fp8']:.5f} | outQSNR={q32['heldout_output_qsnr_db']:.3f}", flush=True)
    rs = e4.eval_reasoning_suite(model, lm_head, tok, gsm_rows, he_rows_full[:10], dev, use_cache, "k32_gu_mixed")
    report["part_a_k32_gu_macrofit"]["k32_gu_mixed"] = {**q32, **wc, **rs}
    if E004_K32_ADAPTER.exists():
        load_saved_catq_adapter(mods, names, E004_K32_ADAPTER, dev)
        e4.set_lora_phase(mods, "transplant", lam=1.0)
        wc_c, _ = e4.eval_wt2_and_chat(model, lm_head, tok, wt2_blocks, dev, fp8_chat_lp=fp8_chat_lp)
        print(f"  [K32 gu_only_mixed+CatQ_L100] WT2={wc_c['wt2_ppl']:.4f} | chat={wc_c['chat_nll']:.5f} | KL={wc_c['chat_kl_vs_fp8']:.5f}", flush=True)
        rs_c = e4.eval_reasoning_suite(model, lm_head, tok, gsm_rows, he_rows_full[:10], dev, use_cache, "k32_gu_mixed_catq")
        report["part_a_k32_gu_macrofit"]["k32_gu_mixed_plus_catq_l100"] = {**q32, **wc_c, **rs_c}
        e4.set_lora_phase(mods, "base")
    e4.save_json_atomic(OUT_JSON, report)

    # Clear K32
    for layer in model.layers:
        layer.mlp.experts.clear_vq4d()
    gc.collect()
    torch.cuda.empty_cache()

    # ==================== PART B: Full n=35 HumanEval-Dev Settlement ====================
    print("\n==================== [PART B: Full n=35 HumanEval-Dev] ====================", flush=True)
    cb64_f32 = e4.train_gaussian_vq(4, 64, dev, n_samples=262144, iters=60, seed=42)
    cb64_bf16 = cb64_f32.to(torch.bfloat16)
    gu_mixed_packs: list[tuple[torch.Tensor, torch.Tensor]] = []
    gu_zs_packs: list[torch.Tensor] = []
    for L in range(n_layers):
        exp = model.layers[L].mlp.experts
        gu_fp8, gu_sc, dn_fp8, dn_sc = load_fp8_experts_from_snap(snap, wm, L, exp.num_experts, dev)
        wgu = e4.dequant_block_fp8(gu_fp8, gu_sc, block=128, out_dtype=torch.float32)
        del gu_fp8, gu_sc
        wgu_rot = (wgu.reshape(-1, 256) @ H256_f32).reshape(wgu.shape)
        del wgu
        g_idx, g_sc, _, _ = e4.compress_tensor_vq4d(wgu_rot, cb64_f32, ls_iters=2)
        g_res, _ = macrofit_gu_search(wgu_rot, cb64_f32, H_gu_mixed[L], H_gu_mixed[L], H_gu_val[L])
        del wgu_rot
        gu_zs_packs.append(g_idx.cpu())
        gu_mixed_packs.append(g_res["mixed"])
        wdn = e4.dequant_block_fp8(dn_fp8, dn_sc, block=128, out_dtype=torch.float32)
        del dn_fp8, dn_sc
        wdn_rot = (wdn.reshape(-1, 256) @ H256_f32).reshape(wdn.shape)
        del wdn
        d_idx, d_sc, _, _ = e4.compress_tensor_vq4d(wdn_rot, cb64_f32, ls_iters=2)
        del wdn_rot
        exp.cb_bf16 = cb64_bf16
        exp.gu_idx = g_idx.to(dev)
        exp.gu_sc = g_sc.to(dev)
        exp.gu_rowc = None
        exp.dn_idx = d_idx.to(dev)
        exp.dn_sc = d_sc.to(dev)
        exp.mode = "vq4d"
    del H_gu_mixed, H_gu_val
    gc.collect()

    e4.set_lora_phase(mods, "base")
    report["part_b_he35_check"]["vq4d_k64_zs"] = eval_he_only(model, lm_head, tok, he_rows_full, dev, use_cache, "he35_k64_zs")
    e4.save_json_atomic(OUT_JSON, report)

    for L in range(n_layers):
        exp = model.layers[L].mlp.experts
        exp.gu_idx = gu_mixed_packs[L][0].to(dev)
        exp.gu_rowc = gu_mixed_packs[L][1].to(dev)
    report["part_b_he35_check"]["vq4d_k64_gu_mixed"] = eval_he_only(model, lm_head, tok, he_rows_full, dev, use_cache, "he35_k64_gu_mix")
    e4.save_json_atomic(OUT_JSON, report)

    # Switch to hybrid_e8_30pct (restore zs VQ4D on middle layers)
    e8_30 = set(range(6)) | set(range(n_layers - 6, n_layers))
    for L in range(n_layers):
        exp = model.layers[L].mlp.experts
        exp.gu_idx = gu_zs_packs[L].to(dev)
        exp.gu_rowc = None
        if L in e8_30:
            gu_fp8, gu_sc, dn_fp8, dn_sc = load_fp8_experts_from_snap(snap, wm, L, exp.num_experts, dev)
            w_gu = e4.dequant_block_fp8(gu_fp8, gu_sc, block=128, out_dtype=torch.bfloat16)
            del gu_fp8, gu_sc
            exp.gu_bf16, _, _ = e8_225_reconstruct_gpu(w_gu, None, H128_f32, batch_e=32)
            del w_gu
            w_dn = e4.dequant_block_fp8(dn_fp8, dn_sc, block=128, out_dtype=torch.bfloat16)
            del dn_fp8, dn_sc
            exp.dn_bf16, _, _ = e8_225_reconstruct_gpu(w_dn, None, H128_f32, batch_e=32)
            del w_dn
            exp.clear_vq4d()
            exp.mode = "e8_bf16"
    del gu_zs_packs, gu_mixed_packs
    gc.collect()
    torch.cuda.empty_cache()
    report["part_b_he35_check"]["hybrid_e8_30pct"] = eval_he_only(model, lm_head, tok, he_rows_full, dev, use_cache, "he35_hyb30")
    e4.save_json_atomic(OUT_JSON, report)

    # Pack remaining 28 layers into E8_225 for pure E8_225 + Part C
    for L in range(n_layers):
        if L not in e8_30:
            exp = model.layers[L].mlp.experts
            gu_fp8, gu_sc, dn_fp8, dn_sc = load_fp8_experts_from_snap(snap, wm, L, exp.num_experts, dev)
            w_gu = e4.dequant_block_fp8(gu_fp8, gu_sc, block=128, out_dtype=torch.bfloat16)
            del gu_fp8, gu_sc
            exp.gu_bf16, _, _ = e8_225_reconstruct_gpu(w_gu, None, H128_f32, batch_e=32)
            del w_gu
            w_dn = e4.dequant_block_fp8(dn_fp8, dn_sc, block=128, out_dtype=torch.bfloat16)
            del dn_fp8, dn_sc
            exp.dn_bf16, _, _ = e8_225_reconstruct_gpu(w_dn, None, H128_f32, batch_e=32)
            del w_dn
            exp.clear_vq4d()
            exp.mode = "e8_bf16"
    torch.cuda.empty_cache()
    report["part_b_he35_check"]["e8_225_zs"] = eval_he_only(model, lm_head, tok, he_rows_full, dev, use_cache, "he35_e8_zs")
    e4.save_json_atomic(OUT_JSON, report)

    # ==================== PART C: Direct Low-LR KL Repair on E8_225 (NO CE Catalyst!) ====================
    print("\n==================== [PART C: E8_225 Direct Low-LR KL Repair (lr=8e-6, 60 steps)] ====================", flush=True)
    for m in mods:
        m.reset_parameters()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    # Set transplant mode with task trainable and catalyst OFF!
    for m in mods:
        m.cat_active = False
        m.task_active = True
        m.transplant_lambda = 1.0
        m.cat_A.requires_grad_(False)
        m.cat_B.requires_grad_(False)
        m.task_A.requires_grad_(True)
        m.task_B.requires_grad_(True)
    task_params = [p for m in mods for p in (m.task_A, m.task_B)]
    opt = torch.optim.AdamW(task_params, lr=E8_KL_LR, weight_decay=e4.WD)
    kls = []
    t_c = time.perf_counter()
    for step in range(E8_KL_STEPS):
        lr = e4.cosine_lr(step, E8_KL_STEPS, E8_KL_LR)
        for pg in opt.param_groups:
            pg["lr"] = lr
        opt.zero_grad(set_to_none=True)
        # Note: chunked_cached_kl_backward returns kl*accum_steps; divide by accum_steps for TRUE mean KL!
        step_kl = 0.0
        for ai in range(E8_KL_ACCUM):
            idx = step * E8_KL_ACCUM + ai
            ids = torch.tensor([phase_b_chunks[idx]], dtype=torch.long, device=dev)
            step_kl += chunked_cached_kl_backward(model, lm_head, ids, teacher_h_cpu[idx], E8_KL_ACCUM, dev) / E8_KL_ACCUM
        torch.nn.utils.clip_grad_norm_(task_params, e4.GRAD_CLIP)
        opt.step()
        kls.append(step_kl)
        if step == 0 or (step + 1) % 10 == 0:
            print(f"  [E8 LowLR KL] {step+1}/{E8_KL_STEPS} | mean_KL={step_kl:.5f} | lr={lr:.2e} | peak={torch.cuda.max_memory_allocated(0)/1e9:.1f}G", flush=True)
    del opt, teacher_h_cpu
    model.gradient_checkpointing_disable()
    gc.collect()
    torch.cuda.empty_cache()

    report["part_c_e8_lowlr_kl"]["train"] = {
        "steps": E8_KL_STEPS,
        "lr": E8_KL_LR,
        "kl_start": round(kls[0], 5),
        "kl_end": round(kls[-1], 5),
        "elapsed_sec": round(time.perf_counter() - t_c, 1),
    }
    sweep = {}
    best_lam, best_wt2 = 0.0, 1e9
    for lam in (0.0, 0.25, 0.5, 0.75, 1.0):
        e4.set_lora_phase(mods, "transplant", lam=lam)
        wc, _ = e4.eval_wt2_and_chat(model, lm_head, tok, wt2_blocks, dev, fp8_chat_lp=fp8_chat_lp)
        sweep[f"{lam:.2f}"] = wc
        print(f"  [E8 LowLR SWEEP lam={lam:.2f}] WT2={wc['wt2_ppl']:.4f} | chat={wc['chat_nll']:.5f} | KL={wc['chat_kl_vs_fp8']:.5f}", flush=True)
        if lam > 0 and wc["wt2_ppl"] < best_wt2:
            best_wt2, best_lam = wc["wt2_ppl"], lam
    report["part_c_e8_lowlr_kl"]["sweep"] = sweep
    report["part_c_e8_lowlr_kl"]["best_lambda"] = best_lam
    e4.set_lora_phase(mods, "transplant", lam=best_lam)
    report["part_c_e8_lowlr_kl"]["best_reasoning"] = e4.eval_reasoning_suite(model, lm_head, tok, gsm_rows, he_rows_full[:10], dev, use_cache, f"e8_lowlr_L{int(round(best_lam*100)):03d}")
    report["part_c_e8_lowlr_kl"]["best_he35"] = eval_he_only(model, lm_head, tok, he_rows_full, dev, use_cache, "he35_e8_lowlr")
    nb = e4.export_peft_adapter(mods, names, best_lam, VAULT_DIR / f"e8_lowlr_L{int(round(best_lam*100)):03d}")
    report["part_c_e8_lowlr_kl"]["export_bytes"] = nb
    report["total_elapsed_sec"] = round(time.perf_counter() - t0, 1)
    report["completed_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    e4.save_json_atomic(OUT_JSON, report)
    print(f"\n=== [{RUN_ID} ALL DONE] in {report['total_elapsed_sec']}s -> {OUT_JSON} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
