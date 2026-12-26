"""MOE-E010-E8-VS-VQ4D-QWEN4-35B: First Honest Quality Benchmark of MIT SpinorMind E8_225 (2.250 bpw).

Compares exact SpinorMind Level 6 E8_225 (2.250 bpw, adapted with MIT attribution from
SachekDenis/SpinorMind engine/convert_qwen4_e8.py by Dzianis Sachak):
  - Exact 56,881-point Conway-Sloane 5-shell E8 ball (||x||^2 <= 10.0)
  - Block-128 Walsh-Hadamard rotation (H128)
  - Exact multiplier search (0.86, 0.99, 1.13, 1.30) + FP16 per-64 scale rounding
  - Arm 1: Zero-calibration (e_in = 1)
  - Arm 2: Diagonal Fisher / activation-RMS scaling (16 x 512t disjoint FineWeb-Edu chunks)
against our MOE-E004 VQ4D-K64 (1.531 bpw), VQ4D-K64+CatQ-LoRA (L100), VQ4D-K32 (1.281 bpw),
and VQ4D-K32+CatQ-LoRA (L100) on the EXACT SAME Qwen4-35B-A3B-FP8 harness:
  - WT2 4x1024 PPL, 8-probe chat NLL & exact KL vs FP8, GSM8K-15, HumanEval-10 (384t greedy).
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
from safetensors import safe_open
from transformers import AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from run_moe_e004_catq_lora_kl_pro6000 import (  # noqa: E402
    MODEL_ID,
    N_GSM,
    N_HE,
    SEED,
    build_wt2_blocks,
    dequant_block_fp8,
    enable_qwen4_safe_fp8_backward,
    eval_reasoning_suite,
    eval_wt2_and_chat,
    find_eval_dir,
    hadamard_matrix,
    load_text_skeleton,
    save_json_atomic,
    seed_everything,
    verify_kv_cache_equiv,
)

RUN_ID = "MOE-E010-E8-VS-VQ4D-QWEN4-35B"
OUT_DIR = Path("/content/drive/MyDrive/Axyndra_MOE_E010_E8_Bench")
OUT_JSON = OUT_DIR / f"{RUN_ID}.json"
FW_CACHE_PT = Path("/content/drive/MyDrive/Axyndra_MOE_E004_CatQ/fineweb_chunks_512.pt")
E004_JSON = Path("/content/drive/MyDrive/Axyndra_MOE_E004_CatQ/MOE-E004-CATQ-LORA-KL-PRO6000.json")

_E8_ROOTS: torch.Tensor | None = None


def quant_Dn(y: torch.Tensor) -> torch.Tensor:
    f = torch.round(y)
    diff = y - f
    parity = f.sum(dim=-1).to(torch.int64) & 1
    if not parity.any():
        return f
    idx = diff.abs().argmax(dim=-1, keepdim=True)
    step = torch.where(diff >= 0, torch.ones_like(f), -torch.ones_like(f))
    chosen = torch.gather(step, -1, idx).squeeze(-1)
    delta = torch.zeros_like(f)
    delta.scatter_(-1, idx, (chosen * parity.to(f.dtype)).unsqueeze(-1))
    return f + delta


def quant_E8(y: torch.Tensor) -> torch.Tensor:
    x1 = quant_Dn(y)
    x2 = quant_Dn(y - 0.5) + 0.5
    d1 = ((y - x1) ** 2).sum(dim=-1, keepdim=True)
    d2 = ((y - x2) ** 2).sum(dim=-1, keepdim=True)
    return torch.where(d1 <= d2, x1, x2)


def quant_E8_roots(y: torch.Tensor) -> torch.Tensor:
    global _E8_ROOTS
    if _E8_ROOTS is None or _E8_ROOTS.device != y.device:
        roots = []
        for i in range(8):
            for j in range(i + 1, 8):
                for si in (-1.0, 1.0):
                    for sj in (-1.0, 1.0):
                        v = [0.0] * 8
                        v[i] = si
                        v[j] = sj
                        roots.append(v)
        for mask in range(256):
            if bin(mask).count("1") % 2 == 0:
                roots.append([-0.5 if (mask >> k) & 1 else 0.5 for k in range(8)])
        roots.append([0.0] * 8)
        _E8_ROOTS = torch.tensor(roots, device=y.device, dtype=torch.float32)
    R = _E8_ROOTS
    yf = y.reshape(-1, 8)
    r_n2 = torch.full((1, 241), 2.0, device=y.device)
    r_n2[0, 240] = 0.0
    best = (r_n2 - 2.0 * (yf @ R.T)).argmin(dim=-1)
    return R[best].reshape(y.shape)


def quant_E8_ball_fast(y: torch.Tensor, max_norm2: float = 10.0) -> torch.Tensor:
    x = quant_E8(y)
    over = (x * x).sum(dim=-1) > (max_norm2 + 1e-4)
    if over.any():
        yf, xf = y.reshape(-1, 8), x.reshape(-1, 8)
        ov_flat = over.reshape(-1).nonzero(as_tuple=False).squeeze(-1)
        y_ov = yf[ov_flat]
        yn = (y_ov * y_ov).sum(dim=-1, keepdim=True).clamp_min(1e-12)
        x_ov = xf[ov_flat]
        rem = torch.ones(ov_flat.shape[0], dtype=torch.bool, device=y.device)
        for margin in (0.4, 1.3, 2.5):
            r_idx = rem.nonzero(as_tuple=False).squeeze(-1)
            if r_idx.numel() == 0:
                break
            x_sub = quant_E8(y_ov[r_idx] * torch.sqrt(max(0.5, max_norm2 - margin) / yn[r_idx]))
            x_ov[r_idx] = x_sub
            rem[r_idx] = (x_sub * x_sub).sum(dim=-1) > (max_norm2 + 1e-4)
        r_idx = rem.nonzero(as_tuple=False).squeeze(-1)
        if r_idx.numel() > 0:
            x_ov[r_idx] = quant_E8_roots(y_ov[r_idx])
        xf[ov_flat] = x_ov
        x = xf.reshape(y.shape)
    return x


@torch.no_grad()
def e8_225_reconstruct_gpu(
    W_exp: torch.Tensor,
    e_vb: torch.Tensor | None,
    H128: torch.Tensor,
    batch_e: int = 32,
) -> tuple[torch.Tensor, float, float]:
    """Exact SpinorMind E8_225 reconstruction with FP16 per-64 scale rounding.

    Returns (W_rec_bf16 [E, M, N] on GPU, sig_sum, err_sum).
    """
    E, M, N = W_exp.shape
    assert N % 128 == 0
    W_out = torch.empty((E, M, N), dtype=torch.bfloat16, device=W_exp.device)
    sig_sum, err_sum = 0.0, 0.0
    e_col = e_vb.to(W_exp.device, dtype=torch.float32).clamp_min(1e-6).view(1, 1, N) if e_vb is not None else None

    for e0 in range(0, E, batch_e):
        e1 = min(E, e0 + batch_e)
        B = e1 - e0
        W = W_exp[e0:e1].float()
        if e_col is not None:
            W = W * e_col
        Wg = (W.reshape(-1, 128) @ H128).reshape(B, M, N)
        G = Wg.reshape(-1, 64)
        G8 = G.reshape(-1, 8, 8)
        rms = G.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)

        best_err = torch.full((G.shape[0], 1), float("inf"), device=G.device)
        best_q8 = torch.zeros_like(G8)
        best_s = torch.zeros((G.shape[0], 1), device=G.device)
        for mult in (0.86, 0.99, 1.13, 1.30):
            q8 = quant_E8_ball_fast(G8 / (rms * mult).unsqueeze(-1), max_norm2=10.0)
            q = q8.reshape(-1, 64)
            s_opt = (G * q).sum(dim=-1, keepdim=True) / (q * q).sum(dim=-1, keepdim=True).clamp_min(1e-8)
            err = (G - q * s_opt).pow(2).sum(dim=-1, keepdim=True)
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_q8 = torch.where(better.unsqueeze(-1), q8, best_q8)
            best_s = torch.where(better, s_opt, best_s)

        sig_sum += float(G.pow(2).sum().item())
        err_sum += float(best_err.sum().item())
        # Exact SQ4E FP16 scale rounding (matches convert_qwen4_e8.py)
        s_fp16 = (best_s * 0.5).to(torch.float16).float() * 2.0
        Wq_rot = (best_q8.reshape(-1, 64) * s_fp16).reshape(B, M, N)
        Wq = (Wq_rot.reshape(-1, 128) @ H128).reshape(B, M, N)
        if e_col is not None:
            Wq = Wq / e_col
        W_out[e0:e1] = Wq.to(torch.bfloat16)
    return W_out, sig_sum, err_sum


class DualE8Experts(nn.Module):
    """Holds quantized E8_225 BF16-reconstructed weights on GPU (or FP8 during anchor/calib)."""

    def __init__(self, num_experts: int, hidden_dim: int, intermediate_dim: int, act_fn: Any) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.hidden_dim = hidden_dim
        self.intermediate_dim = intermediate_dim
        self.act_fn = act_fn
        self.gu_bf16: torch.Tensor | None = None
        self.dn_bf16: torch.Tensor | None = None
        self.gu_fp8: torch.Tensor | None = None
        self.gu_sc: torch.Tensor | None = None
        self.dn_fp8: torch.Tensor | None = None
        self.dn_sc: torch.Tensor | None = None
        self.mode = "fp8"
        self.calib_sq_gu: torch.Tensor | None = None
        self.calib_cnt_gu: int = 0
        self.calib_sq_dn: torch.Tensor | None = None
        self.calib_cnt_dn: int = 0
        self.collect_calib = False

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        if self.collect_calib:
            with torch.no_grad():
                xf = hidden_states.float()
                sq = (xf * xf).sum(dim=0).cpu()
                if self.calib_sq_gu is None:
                    self.calib_sq_gu = sq
                else:
                    self.calib_sq_gu += sq
                self.calib_cnt_gu += int(xf.shape[0])

        final = torch.zeros_like(hidden_states)
        is_bf16 = self.mode == "e8_bf16"
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

        for expert_idx in expert_hit:
            e = int(expert_idx[0].item())
            if e == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[e])
            cur = hidden_states[token_idx]
            if is_bf16:
                w_gu = self.gu_bf16[e]
                w_dn = self.dn_bf16[e]
            else:
                w_gu = dequant_block_fp8(self.gu_fp8[e], self.gu_sc[e], block=128, out_dtype=torch.bfloat16)
                w_dn = dequant_block_fp8(self.dn_fp8[e], self.dn_sc[e], block=128, out_dtype=torch.bfloat16)
            gate, up = F.linear(cur, w_gu).chunk(2, dim=-1)
            act = self.act_fn(gate) * up
            if self.collect_calib:
                with torch.no_grad():
                    af = act.float()
                    sqa = (af * af).sum(dim=0).cpu()
                    if self.calib_sq_dn is None:
                        self.calib_sq_dn = sqa
                    else:
                        self.calib_sq_dn += sqa
                    self.calib_cnt_dn += int(af.shape[0])
            out = F.linear(act, w_dn) * top_k_weights[token_idx, top_k_pos, None]
            final = final.index_add(0, token_idx, out.to(final.dtype))
        return final


def load_fp8_experts_from_snap(snap: Path, wm: dict[str, str], L: int, num_e: int, dev: torch.device):
    def load_proj(proj: str):
        shards = sorted(
            {wm[f"model.language_model.layers.{L}.mlp.experts.{e}.{proj}.weight"] for e in range(num_e)}
            | {wm[f"model.language_model.layers.{L}.mlp.experts.{e}.{proj}.weight_scale_inv"] for e in range(num_e)}
        )
        handles = {sh: safe_open(str(snap / sh), framework="pt", device="cpu") for sh in shards}
        ws, ss = [], []
        for e in range(num_e):
            kw = f"model.language_model.layers.{L}.mlp.experts.{e}.{proj}.weight"
            ks = f"model.language_model.layers.{L}.mlp.experts.{e}.{proj}.weight_scale_inv"
            ws.append(handles[wm[kw]].get_tensor(kw).to(dev))
            ss.append(handles[wm[ks]].get_tensor(ks).to(dev))
        return torch.stack(ws, dim=0), torch.stack(ss, dim=0)

    wg, sg = load_proj("gate_proj")
    wu, su = load_proj("up_proj")
    gu_fp8 = torch.cat([wg, wu], dim=1).contiguous()
    gu_sc = torch.cat([sg, su], dim=1).contiguous()
    del wg, wu, sg, su
    dn_fp8, dn_sc = load_proj("down_proj")
    return gu_fp8, gu_sc, dn_fp8.contiguous(), dn_sc.contiguous()


def attach_fp8_experts(snap: Path, model: nn.Module, wm: dict[str, str], dev: torch.device) -> None:
    t0 = time.perf_counter()
    n_layers = len(model.layers)
    for L in range(n_layers):
        layer = model.layers[L]
        old_exp = layer.mlp.experts
        num_e = old_exp.num_experts
        exp = DualE8Experts(num_e, old_exp.hidden_dim, old_exp.intermediate_dim, old_exp.act_fn)
        exp.gu_fp8, exp.gu_sc, exp.dn_fp8, exp.dn_sc = load_fp8_experts_from_snap(snap, wm, L, num_e, dev)
        layer.mlp.experts = exp
        del old_exp
        if (L + 1) % 10 == 0:
            print(f"  [FP8 LOAD] {L+1}/{n_layers} | alloc={torch.cuda.memory_allocated(0)/1e9:.2f} GB", flush=True)
    print(f"[FP8 LOAD OK] {n_layers}L in {time.perf_counter()-t0:.1f}s ({torch.cuda.memory_allocated(0)/1e9:.2f} GB)", flush=True)


def run_e8_arm(
    arm_name: str,
    use_fisher: bool,
    model: nn.Module,
    lm_head: nn.Linear,
    tok: Any,
    snap: Path,
    wm: dict[str, str],
    dev: torch.device,
    H128: torch.Tensor,
    wt2_blocks: list[torch.Tensor],
    fp8_chat_lp: list[torch.Tensor],
    gsm_rows: list[dict[str, Any]],
    he_rows: list[dict[str, Any]],
    e_in_gu: list[torch.Tensor] | None,
    e_in_dn: list[torch.Tensor] | None,
) -> dict[str, Any]:
    print(f"\n==================== [{arm_name} | fisher={use_fisher}] ====================", flush=True)
    t0 = time.perf_counter()
    n_layers = len(model.layers)
    sig_gu = err_gu = sig_dn = err_dn = 0.0
    for L in range(n_layers):
        exp: DualE8Experts = model.layers[L].mlp.experts
        # Reload layer FP8 straight from local HF cache (fast NVMe!) to free previous E8 BF16 peak VRAM
        exp.gu_bf16 = exp.dn_bf16 = exp.gu_fp8 = exp.gu_sc = exp.dn_fp8 = exp.dn_sc = None
        gu_fp8, gu_sc, dn_fp8, dn_sc = load_fp8_experts_from_snap(snap, wm, L, exp.num_experts, dev)
        w_gu = dequant_block_fp8(gu_fp8, gu_sc, block=128, out_dtype=torch.bfloat16)
        del gu_fp8, gu_sc
        e_gu = e_in_gu[L] if (use_fisher and e_in_gu is not None) else None
        exp.gu_bf16, sg, eg = e8_225_reconstruct_gpu(w_gu, e_gu, H128, batch_e=32)
        del w_gu
        sig_gu += sg
        err_gu += eg

        w_dn = dequant_block_fp8(dn_fp8, dn_sc, block=128, out_dtype=torch.bfloat16)
        del dn_fp8, dn_sc
        e_dn = e_in_dn[L] if (use_fisher and e_in_dn is not None) else None
        exp.dn_bf16, sd, ed = e8_225_reconstruct_gpu(w_dn, e_dn, H128, batch_e=32)
        del w_dn
        sig_dn += sd
        err_dn += ed
        exp.mode = "e8_bf16"
        if (L + 1) % 10 == 0:
            print(f"  [E8 PACK] {L+1}/{n_layers} | alloc={torch.cuda.memory_allocated(0)/1e9:.2f} GB | {time.perf_counter()-t0:.1f}s", flush=True)

    torch.cuda.empty_cache()
    snr_gu = 10.0 * math.log10(sig_gu / max(err_gu, 1e-12))
    snr_dn = 10.0 * math.log10(sig_dn / max(err_dn, 1e-12))
    snr_tot = 10.0 * math.log10((sig_gu + sig_dn) / max(err_gu + err_dn, 1e-12))
    print(f"[{arm_name}] Packed 40L E8_225 in {time.perf_counter()-t0:.1f}s | SNR tot={snr_tot:.3f} dB (gu={snr_gu:.3f}, dn={snr_dn:.3f}) | alloc={torch.cuda.memory_allocated(0)/1e9:.2f} GB", flush=True)

    wc, _ = eval_wt2_and_chat(model, lm_head, tok, wt2_blocks, dev, fp8_chat_lp=fp8_chat_lp)
    print(f"[{arm_name}] WT2={wc['wt2_ppl']:.4f} (NLL={wc['wt2_nll']:.5f}) | chat={wc['chat_nll']:.5f} | KL={wc['chat_kl_vs_fp8']:.5f}", flush=True)
    use_cache = verify_kv_cache_equiv(model, lm_head, tok, dev)
    rs = eval_reasoning_suite(model, lm_head, tok, gsm_rows, he_rows, dev, use_cache, arm_name)
    return {
        "arm": arm_name,
        "bpw": 2.250,
        "use_fisher": use_fisher,
        "snr_total_db": round(snr_tot, 3),
        "snr_gu_db": round(snr_gu, 3),
        "snr_dn_db": round(snr_dn, 3),
        **wc,
        **rs,
        "total_elapsed_sec": round(time.perf_counter() - t0, 1),
    }


def main() -> int:
    seed_everything(SEED)
    enable_qwen4_safe_fp8_backward()
    dev = torch.device("cuda:0")
    print(f"=== {RUN_ID} | GPU={torch.cuda.get_device_name(0)} ===", flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    snap = Path(snapshot_download(MODEL_ID))
    wm = json.loads((snap / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    tok = AutoTokenizer.from_pretrained(str(snap), trust_remote_code=True)
    wt2_blocks = build_wt2_blocks(tok)
    eval_dir = find_eval_dir()
    gsm_rows = json.loads((eval_dir / "gsm8k_dev.json").read_text(encoding="utf-8"))[:N_GSM]
    he_rows = json.loads((eval_dir / "humaneval_dev.json").read_text(encoding="utf-8"))[:N_HE]

    report: dict[str, Any] = {
        "run_id": RUN_ID,
        "model": MODEL_ID,
        "gpu": torch.cuda.get_device_name(0),
        "attribution": "E8_225 quantizer adapted from MIT-licensed SachekDenis/SpinorMind (Dzianis Sachak)",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "arms": {},
    }
    if E004_JSON.exists():
        e4 = json.loads(E004_JSON.read_text(encoding="utf-8"))
        report["moe_e004_ref"] = {
            "fp8_anchor": e4.get("fp8_anchor"),
            "vq4d_k64_zs": {k: v for k, v in e4["configs"]["vq4d_k64"]["zero_shot"].items() if not k.endswith("_items")},
            "vq4d_k64_L100": {
                **e4["configs"]["vq4d_k64"]["sweep"]["1.00"],
                **{k: v for k, v in e4["configs"]["vq4d_k64"]["reasoning_evals"]["1.00"].items() if not k.endswith("_items")},
            },
            "vq4d_k32_zs": {k: v for k, v in e4["configs"]["vq4d_k32"]["zero_shot"].items() if not k.endswith("_items")},
            "vq4d_k32_L100": {
                **e4["configs"]["vq4d_k32"]["sweep"]["1.00"],
                **{k: v for k, v in e4["configs"]["vq4d_k32"]["reasoning_evals"]["1.00"].items() if not k.endswith("_items")},
            },
        }

    model, lm_head, _ = load_text_skeleton(snap, dev, wm)
    attach_fp8_experts(snap, model, wm, dev)

    # 1. FP8 anchor + cache exact chat logprobs
    fp8_wc, fp8_chat_lp = eval_wt2_and_chat(model, lm_head, tok, wt2_blocks, dev, fp8_chat_lp=None)
    report["fp8_anchor"] = fp8_wc
    print(f"[FP8 ANCHOR] WT2={fp8_wc['wt2_ppl']:.4f} (NLL={fp8_wc['wt2_nll']:.5f}) | chat={fp8_wc['chat_nll']:.5f}", flush=True)
    save_json_atomic(OUT_JSON, report)

    # 2. Collect Diagonal Fisher / activation RMS on 16 x 512t disjoint FineWeb-Edu chunks
    fw = torch.load(str(FW_CACHE_PT), map_location="cpu")
    calib_chunks = fw["phase_a"][:16]
    print(f"[CALIB] Collecting diag-Fisher activation RMS on {len(calib_chunks)} x 512t FineWeb-Edu chunks...", flush=True)
    for L in range(len(model.layers)):
        model.layers[L].mlp.experts.collect_calib = True
    with torch.no_grad():
        for ch in calib_chunks:
            ids = torch.tensor([ch], dtype=torch.long, device=dev)
            _ = model(input_ids=ids, use_cache=False)
    e_in_gu: list[torch.Tensor] = []
    e_in_dn: list[torch.Tensor] = []
    for L in range(len(model.layers)):
        exp: DualE8Experts = model.layers[L].mlp.experts
        exp.collect_calib = False
        r_gu = (exp.calib_sq_gu / max(1, exp.calib_cnt_gu)).sqrt().clamp_min(1e-5)
        r_dn = (exp.calib_sq_dn / max(1, exp.calib_cnt_dn)).sqrt().clamp_min(1e-5)
        # Normalize median to 1.0 to preserve global scale range
        r_gu = r_gu / r_gu.median().clamp_min(1e-5)
        r_dn = r_dn / r_dn.median().clamp_min(1e-5)
        e_in_gu.append(r_gu)
        e_in_dn.append(r_dn)
        exp.calib_sq_gu = exp.calib_sq_dn = None
        # Free FP8 experts before allocating E8 BF16 weights on GPU (keeps peak < 75 GB)
        exp.gu_fp8 = exp.gu_sc = exp.dn_fp8 = exp.dn_sc = None
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[CALIB OK] Freed FP8 experts -> alloc={torch.cuda.memory_allocated(0)/1e9:.2f} GB", flush=True)

    H128 = hadamard_matrix(128, dev, dtype=torch.float32)

    # 3. Arm 1: Zero-calib E8_225 (Block-128 WH, e_in=1)
    r1 = run_e8_arm(
        "e8_225_zero_calib", False, model, lm_head, tok, snap, wm, dev, H128,
        wt2_blocks, fp8_chat_lp, gsm_rows, he_rows, None, None,
    )
    report["arms"]["e8_225_zero_calib"] = r1
    save_json_atomic(OUT_JSON, report)

    # 4. Arm 2: Diag-Fisher E8_225 (activation-RMS scaling + Block-128 WH)
    r2 = run_e8_arm(
        "e8_225_diag_fisher", True, model, lm_head, tok, snap, wm, dev, H128,
        wt2_blocks, fp8_chat_lp, gsm_rows, he_rows, e_in_gu, e_in_dn,
    )
    report["arms"]["e8_225_diag_fisher"] = r2
    save_json_atomic(OUT_JSON, report)

    print(f"\n=== {RUN_ID} ALL DONE -> {OUT_JSON} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
