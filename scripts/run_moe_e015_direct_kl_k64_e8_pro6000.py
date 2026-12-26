"""MOE-E015-DIRECT-LOWLR-KL-K64-AND-E8-FULL65-PRO6000:
  Apples-to-apples Direct Low-LR Full-Vocab KL Repair (NO Phase A CE Catalyst,
  100 opt steps x accum=4 = exact 400 FineWeb-Edu Phase B chunks, lr=1.5e-5 cosine,
  cached exact FP8 teacher last_hidden_state) vs MOE-E004 CatQ-LoRA and zero-calib
  on BOTH VQ4D-K64 (1.531 bpw) and SpinorMind E8_225 (2.250 bpw), evaluated on a
  full n=65 benchmark (GSM8K-30 + HumanEval-35) with untouched FP8 ceiling!

Strict allow_tf32=False for exact bit-for-bit FP8 anchor (WT2=7.9058).
"""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_moe_e004_catq_lora_kl_pro6000 as e4  # noqa: E402
from run_moe_e009_macrofit_pro6000 import load_saved_catq_adapter  # noqa: E402
from run_moe_e010_e8_vs_vq4d_pro6000 import e8_225_reconstruct_gpu, load_fp8_experts_from_snap  # noqa: E402
from run_moe_e012_e8_catq_lora_pro6000 import chunked_cached_kl_backward  # noqa: E402
from run_moe_e013_hybrid_and_gu_macrofit_pro6000 import HybridE8VQ4DExperts  # noqa: E402
from run_moe_e014_e8_lowlr_and_k32_gu_pro6000 import eval_he_only  # noqa: E402

RUN_ID = "MOE-E015-DIRECT-LOWLR-KL-K64-AND-E8-FULL65-PRO6000"
VAULT_DIR = Path("/content/drive/MyDrive/Axyndra_MOE_E015_DirectKL_Full65")
OUT_JSON = VAULT_DIR / f"{RUN_ID}.json"
FW_CACHE_PT = Path("/content/drive/MyDrive/Axyndra_MOE_E004_CatQ/fineweb_chunks_512.pt")
E004_K64_ADAPTER = Path("/content/drive/MyDrive/Axyndra_MOE_E004_CatQ/vq4d_k64_L100")

KL_STEPS = 100
KL_ACCUM = 4
KL_LR = 1.5e-5
N_GSM_FULL = 30
N_HE_FULL = 35
LAMBDAS = (0.0, 0.5, 0.75, 1.0)


def eval_gsm_only(model, lm_head, tok, gsm_rows, dev, use_cache, tag: str) -> dict[str, Any]:
    model.eval()
    t0 = time.perf_counter()
    gsm_pass = gsm_toks = 0
    gsm_items = []
    for r in gsm_rows:
        p = e4.format_chat(
            tok,
            f"Solve this math problem concisely step by step and end with `#### <number>`:\n\n{r['problem']}",
        )
        out, nt = e4.greedy_generate(model, lm_head, tok, p, dev, max_new=e4.MAX_NEW_TOKENS, use_cache=use_cache)
        gold = e4.extract_num(str(r["answer"]))
        pred = e4.extract_num(out)
        ok = e4.nums_equal(pred, gold)
        gsm_pass += int(ok)
        gsm_toks += nt
        gsm_items.append({"id": r["id"], "ok": ok, "gold": gold, "pred": pred, "tokens": nt})
    dt = round(time.perf_counter() - t0, 1)
    mean_tok = round(gsm_toks / max(1, len(gsm_rows)), 1)
    print(f"  [GSM30 {tag}] {gsm_pass}/{len(gsm_rows)} ({mean_tok:.1f}t) | {dt}s", flush=True)
    return {
        "gsm8k_pass": gsm_pass,
        "gsm8k_n": len(gsm_rows),
        "gsm8k_mean_tok": mean_tok,
        "elapsed_sec": dt,
        "gsm8k_items": gsm_items,
    }


def eval_full65(model, lm_head, tok, gsm_rows, he_rows, dev, use_cache, tag: str) -> dict[str, Any]:
    g = eval_gsm_only(model, lm_head, tok, gsm_rows, dev, use_cache, tag)
    h = eval_he_only(model, lm_head, tok, he_rows, dev, use_cache, tag)
    comb = g["gsm8k_pass"] + h["humaneval_pass"]
    n_tot = g["gsm8k_n"] + h["humaneval_n"]
    print(f"  [FULL65 {tag}] {comb}/{n_tot} ({100.0*comb/max(1,n_tot):.2f}%)", flush=True)
    return {
        **g,
        "humaneval_pass": h["humaneval_pass"],
        "humaneval_n": h["humaneval_n"],
        "humaneval_mean_tok": h["humaneval_mean_tok"],
        "he_elapsed_sec": h["elapsed_sec"],
        "humaneval_items": h["humaneval_items"],
        "combined_pass": comb,
        "combined_n": n_tot,
        "combined_pct": round(100.0 * comb / max(1, n_tot), 2),
    }


def train_direct_kl(
    model,
    lm_head,
    mods,
    phase_b_chunks: list[list[int]],
    teacher_h_cpu: list[torch.Tensor],
    dev: torch.device,
    tag: str,
) -> dict[str, Any]:
    for m in mods:
        m.reset_parameters()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    for m in mods:
        m.cat_active = False
        m.task_active = True
        m.transplant_lambda = 1.0
        m.cat_A.requires_grad_(False)
        m.cat_B.requires_grad_(False)
        m.task_A.requires_grad_(True)
        m.task_B.requires_grad_(True)
    task_params = [p for m in mods for p in (m.task_A, m.task_B)]
    opt = torch.optim.AdamW(task_params, lr=KL_LR, weight_decay=e4.WD)
    kls: list[float] = []
    t_tr = time.perf_counter()
    torch.cuda.reset_peak_memory_stats(0)
    for step in range(KL_STEPS):
        lr = e4.cosine_lr(step, KL_STEPS, KL_LR)
        for pg in opt.param_groups:
            pg["lr"] = lr
        opt.zero_grad(set_to_none=True)
        step_kl = 0.0
        for ai in range(KL_ACCUM):
            idx = step * KL_ACCUM + ai
            ids = torch.tensor([phase_b_chunks[idx]], dtype=torch.long, device=dev)
            # Divide by KL_ACCUM so logged mean_KL is true per-token KL!
            step_kl += chunked_cached_kl_backward(model, lm_head, ids, teacher_h_cpu[idx], KL_ACCUM, dev) / KL_ACCUM
        torch.nn.utils.clip_grad_norm_(task_params, e4.GRAD_CLIP)
        opt.step()
        kls.append(step_kl)
        if step == 0 or (step + 1) % 20 == 0:
            print(
                f"  [{tag} KL] {step+1}/{KL_STEPS} | mean_KL={step_kl:.5f} | lr={lr:.2e} | peak={torch.cuda.max_memory_allocated(0)/1e9:.1f}G",
                flush=True,
            )
    del opt
    model.gradient_checkpointing_disable()
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "steps": KL_STEPS,
        "accum": KL_ACCUM,
        "lr": KL_LR,
        "kl_start": round(kls[0], 5),
        "kl_mid": round(kls[len(kls) // 2 - 1], 5),
        "kl_end": round(kls[-1], 5),
        "elapsed_sec": round(time.perf_counter() - t_tr, 1),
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
    phase_b_chunks = fw["phase_b"][: KL_STEPS * KL_ACCUM]
    assert len(phase_b_chunks) == KL_STEPS * KL_ACCUM, f"Expected {KL_STEPS*KL_ACCUM} chunks, got {len(phase_b_chunks)}"

    snap = Path(snapshot_download(e4.MODEL_ID))
    wm = json.loads((snap / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    tok = AutoTokenizer.from_pretrained(str(snap), trust_remote_code=True)
    wt2_blocks = e4.build_wt2_blocks(tok)
    eval_dir = e4.find_eval_dir()
    gsm_rows = json.loads((eval_dir / "gsm8k_dev.json").read_text(encoding="utf-8"))[:N_GSM_FULL]
    he_rows = json.loads((eval_dir / "humaneval_dev.json").read_text(encoding="utf-8"))[:N_HE_FULL]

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

    report: dict[str, Any] = {
        "run_id": RUN_ID,
        "model": e4.MODEL_ID,
        "gpu": gpu,
        "tf32": False,
        "fp8_anchor": {},
        "fp8_full65": {},
        "arm1_k64": {},
        "arm2_e8_225": {},
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    # ==================== CONTROL 0: FP8 Anchor + Full n=65 Ceiling + Teacher Cache ====================
    fp8_anchor, fp8_chat_lp = e4.eval_wt2_and_chat(model, lm_head, tok, wt2_blocks, dev, fp8_chat_lp=None)
    print(f"[CONTROL 0 FP8] WT2={fp8_anchor['wt2_ppl']:.4f} | chat={fp8_anchor['chat_nll']:.5f}", flush=True)
    report["fp8_anchor"] = fp8_anchor
    use_cache_fp8 = e4.verify_kv_cache_equiv(model, lm_head, tok, dev)
    report["fp8_full65"] = eval_full65(model, lm_head, tok, gsm_rows, he_rows, dev, use_cache_fp8, "fp8")
    e4.save_json_atomic(OUT_JSON, report)

    t_tc = time.perf_counter()
    teacher_h_cpu: list[torch.Tensor] = []
    with torch.no_grad():
        for ch in phase_b_chunks:
            ids = torch.tensor([ch], dtype=torch.long, device=dev)
            teacher_h_cpu.append(model(input_ids=ids, use_cache=False).last_hidden_state[0, :-1, :].cpu().contiguous())
    print(f"[TEACHER CACHE OK] {len(teacher_h_cpu)} chunks in {time.perf_counter()-t_tc:.1f}s", flush=True)

    for layer in model.layers:
        layer.mlp.experts.free_fp8()
    gc.collect()
    torch.cuda.empty_cache()

    # ==================== ARM 1: VQ4D-K64 (1.531 bpw) ====================
    print("\n==================== [ARM 1: VQ4D-K64 ZS vs CatQ vs DirectKL] ====================", flush=True)
    cb64_f32 = e4.train_gaussian_vq(4, 64, dev, n_samples=262144, iters=60, seed=42)
    cb64_bf16 = cb64_f32.to(torch.bfloat16)
    for L in range(n_layers):
        exp = model.layers[L].mlp.experts
        gu_fp8, gu_sc, dn_fp8, dn_sc = load_fp8_experts_from_snap(snap, wm, L, exp.num_experts, dev)
        wgu = e4.dequant_block_fp8(gu_fp8, gu_sc, block=128, out_dtype=torch.float32)
        del gu_fp8, gu_sc
        wgu_rot = (wgu.reshape(-1, 256) @ H256_f32).reshape(wgu.shape)
        del wgu
        g_idx, g_sc, _, _ = e4.compress_tensor_vq4d(wgu_rot, cb64_f32, ls_iters=2)
        del wgu_rot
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
    use_cache = e4.verify_kv_cache_equiv(model, lm_head, tok, dev)

    e4.set_lora_phase(mods, "base")
    k64_zs_wc, _ = e4.eval_wt2_and_chat(model, lm_head, tok, wt2_blocks, dev, fp8_chat_lp=fp8_chat_lp)
    print(f"  [K64 ZS] WT2={k64_zs_wc['wt2_ppl']:.4f} | chat={k64_zs_wc['chat_nll']:.5f} | KL={k64_zs_wc['chat_kl_vs_fp8']:.5f}", flush=True)
    report["arm1_k64"]["zs"] = {**k64_zs_wc, **eval_gsm_only(model, lm_head, tok, gsm_rows, dev, use_cache, "k64_zs"), "he35_ref_e014": "30/35 (85.71%)"}
    e4.save_json_atomic(OUT_JSON, report)

    if E004_K64_ADAPTER.exists():
        load_saved_catq_adapter(mods, names, E004_K64_ADAPTER, dev)
        e4.set_lora_phase(mods, "transplant", lam=1.0)
        k64_catq_wc, _ = e4.eval_wt2_and_chat(model, lm_head, tok, wt2_blocks, dev, fp8_chat_lp=fp8_chat_lp)
        print(f"  [K64 CatQ_L100] WT2={k64_catq_wc['wt2_ppl']:.4f} | chat={k64_catq_wc['chat_nll']:.5f} | KL={k64_catq_wc['chat_kl_vs_fp8']:.5f}", flush=True)
        report["arm1_k64"]["catq_l100"] = {**k64_catq_wc, **eval_full65(model, lm_head, tok, gsm_rows, he_rows, dev, use_cache, "k64_catq_l100")}
        e4.save_json_atomic(OUT_JSON, report)

    k64_train = train_direct_kl(model, lm_head, mods, phase_b_chunks, teacher_h_cpu, dev, "K64_DirectKL")
    k64_sweep: dict[str, Any] = {}
    best_lam, best_wt2, best_kl = 0.0, 1e9, 1e9
    for lam in LAMBDAS:
        e4.set_lora_phase(mods, "transplant", lam=lam)
        wc, _ = e4.eval_wt2_and_chat(model, lm_head, tok, wt2_blocks, dev, fp8_chat_lp=fp8_chat_lp)
        k64_sweep[f"{lam:.2f}"] = wc
        print(f"  [K64 DirectKL lam={lam:.2f}] WT2={wc['wt2_ppl']:.4f} | chat={wc['chat_nll']:.5f} | KL={wc['chat_kl_vs_fp8']:.5f}", flush=True)
        if lam > 0 and (wc["wt2_ppl"] < best_wt2 or (wc["wt2_ppl"] == best_wt2 and wc["chat_kl_vs_fp8"] < best_kl)):
            best_wt2, best_kl, best_lam = wc["wt2_ppl"], wc["chat_kl_vs_fp8"], lam
    e4.set_lora_phase(mods, "transplant", lam=best_lam)
    k64_best_65 = eval_full65(model, lm_head, tok, gsm_rows, he_rows, dev, use_cache, f"k64_dkl_L{int(round(best_lam*100)):03d}")
    nb_k64 = e4.export_peft_adapter(mods, names, best_lam, VAULT_DIR / f"k64_directkl_L{int(round(best_lam*100)):03d}")
    report["arm1_k64"]["direct_kl"] = {"train": k64_train, "sweep": k64_sweep, "best_lambda": best_lam, "best_full65": k64_best_65, "export_bytes": nb_k64}
    e4.save_json_atomic(OUT_JSON, report)

    for layer in model.layers:
        layer.mlp.experts.clear_vq4d()
    gc.collect()
    torch.cuda.empty_cache()

    # ==================== ARM 2: SpinorMind E8_225 (2.250 bpw) ====================
    print("\n==================== [ARM 2: E8_225 ZS vs DirectKL] ====================", flush=True)
    for L in range(n_layers):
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
        exp.mode = "e8_bf16"
    gc.collect()
    torch.cuda.empty_cache()

    e4.set_lora_phase(mods, "base")
    e8_zs_wc, _ = e4.eval_wt2_and_chat(model, lm_head, tok, wt2_blocks, dev, fp8_chat_lp=fp8_chat_lp)
    print(f"  [E8 ZS] WT2={e8_zs_wc['wt2_ppl']:.4f} | chat={e8_zs_wc['chat_nll']:.5f} | KL={e8_zs_wc['chat_kl_vs_fp8']:.5f}", flush=True)
    report["arm2_e8_225"]["zs"] = {**e8_zs_wc, **eval_gsm_only(model, lm_head, tok, gsm_rows, dev, use_cache, "e8_zs"), "he35_ref_e014": "33/35 (94.29%)"}
    e4.save_json_atomic(OUT_JSON, report)

    e8_train = train_direct_kl(model, lm_head, mods, phase_b_chunks, teacher_h_cpu, dev, "E8_DirectKL")
    del teacher_h_cpu
    e8_sweep: dict[str, Any] = {}
    best_lam, best_wt2, best_kl = 0.0, 1e9, 1e9
    for lam in LAMBDAS:
        e4.set_lora_phase(mods, "transplant", lam=lam)
        wc, _ = e4.eval_wt2_and_chat(model, lm_head, tok, wt2_blocks, dev, fp8_chat_lp=fp8_chat_lp)
        e8_sweep[f"{lam:.2f}"] = wc
        print(f"  [E8 DirectKL lam={lam:.2f}] WT2={wc['wt2_ppl']:.4f} | chat={wc['chat_nll']:.5f} | KL={wc['chat_kl_vs_fp8']:.5f}", flush=True)
        if lam > 0 and (wc["wt2_ppl"] < best_wt2 or (wc["wt2_ppl"] == best_wt2 and wc["chat_kl_vs_fp8"] < best_kl)):
            best_wt2, best_kl, best_lam = wc["wt2_ppl"], wc["chat_kl_vs_fp8"], lam
    e4.set_lora_phase(mods, "transplant", lam=best_lam)
    e8_best_65 = eval_full65(model, lm_head, tok, gsm_rows, he_rows, dev, use_cache, f"e8_dkl_L{int(round(best_lam*100)):03d}")
    nb_e8 = e4.export_peft_adapter(mods, names, best_lam, VAULT_DIR / f"e8_directkl_L{int(round(best_lam*100)):03d}")
    report["arm2_e8_225"]["direct_kl"] = {"train": e8_train, "sweep": e8_sweep, "best_lambda": best_lam, "best_full65": e8_best_65, "export_bytes": nb_e8}

    report["total_elapsed_sec"] = round(time.perf_counter() - t0, 1)
    report["completed_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    e4.save_json_atomic(OUT_JSON, report)
    print(f"\n=== [{RUN_ID} ALL DONE] in {report['total_elapsed_sec']}s -> {OUT_JSON} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
