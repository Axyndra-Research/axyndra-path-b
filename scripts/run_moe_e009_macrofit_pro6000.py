"""MOE-E009-MACROFIT-HESSIAN-VQ4D: 16-Candidate Dense-Hessian MacroFit Scaling for VQ4D-K64/K32.

Adapts MacroFit (arXiv:2612.40738) to our H256-rotated VQ4D-K64 (1.531 bpw) and VQ4D-K32 (1.281 bpw)
quantizers on Qwen4-35B-A3B-FP8 (Colab RTX PRO 6000 Blackwell):
  - Collects exact FP32 H256-rotated activation Gram matrices from disjoint FineWeb-Edu chunks:
      * H_calib: 32 x 512t = 16,384 tokens (damped with 1e-3 * mean(diag(H)) ONLY for search)
      * H_val:   16 x 512t =  8,192 tokens (undamped held-out output QSNR evaluation)
  - Searches 16-candidate per-row macro scale grid:
      C_GRID = [0.85, 0.87, 0.89, 0.91, 0.93, 0.95, 0.97, 0.99,
                1.00, 1.02, 1.04, 1.06, 1.08, 1.10, 1.12, 1.15]
    CRITICAL: multiplies `sc_base.float() * c_k` without re-rounding into FP8 E4M3 (which has
    12.5% steps that would collapse a 2%-spaced grid), storing exact `row_c` in BF16 (+0.015 bpw).
  - Simultaneous 4-arm ablation per codebook (K64, K32):
      1. zero_calib    (c = 1.00 exact baseline)
      2. weight_mse    (H = I)
      3. diag_hessian  (diag(H_calib))
      4. dense_hessian (full dense H_calib)
    Plus Control 5 (zero-cost transfer test):
      5. dense_hessian + saved MOE-E004 CatQ-LoRA L100 PEFT adapter
  - Logs layer-level weight QSNR (dB), held-out output QSNR (dB via H_val), row switch rate,
    WT2 4x1024 PPL, 8-probe chat NLL & exact KL vs FP8, and GSM8K-15 / HumanEval-10 (384t greedy).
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

import run_moe_e004_catq_lora_kl_pro6000 as e4  # noqa: E402
from run_moe_e010_e8_vs_vq4d_pro6000 import load_fp8_experts_from_snap  # noqa: E402

RUN_ID = "MOE-E009-MACROFIT-HESSIAN-VQ4D"
OUT_DIR = Path("/content/drive/MyDrive/Axyndra_MOE_E009_MacroFit")
OUT_JSON = OUT_DIR / f"{RUN_ID}.json"
FW_CACHE_PT = Path("/content/drive/MyDrive/Axyndra_MOE_E004_CatQ/fineweb_chunks_512.pt")
E004_VAULT = Path("/content/drive/MyDrive/Axyndra_MOE_E004_CatQ")

N_CALIB_CHUNKS = 32
N_VAL_CHUNKS = 16
H_DAMP_REL = 1e-3
ROW_CHUNK = 4096

C_GRID: list[float] = [
    0.85, 0.87, 0.89, 0.91, 0.93, 0.95, 0.97, 0.99,
    1.00, 1.02, 1.04, 1.06, 1.08, 1.10, 1.12, 1.15,
]
C_ONE_IDX = C_GRID.index(1.00)
ARMS = ("zero_calib", "weight_mse", "diag_hessian", "dense_hessian")
CONFIGS: list[tuple[str, int, str]] = [
    ("vq4d_k64", 64, "vq4d_k64_L100"),
    ("vq4d_k32", 32, "vq4d_k32_L100"),
]


class MacroFitVQ4DExperts(nn.Module):
    """Holds either FP8 teacher experts (for anchor/Hessian capture) or MacroFit VQ4D experts."""

    def __init__(
        self,
        num_experts: int,
        hidden_dim: int,
        intermediate_dim: int,
        act_fn: Any,
        h256_bf16: torch.Tensor,
        layer_idx: int,
    ) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.hidden_dim = hidden_dim
        self.intermediate_dim = intermediate_dim
        self.act_fn = act_fn
        self.layer_idx = layer_idx
        self.mode = "fp8"
        self.register_buffer("h256", h256_bf16, persistent=False)

        # FP8 teacher storage (freed right after Control 0 + Hessian capture)
        self.gu_fp8: torch.Tensor | None = None
        self.gu_fp8_sc: torch.Tensor | None = None
        self.dn_fp8: torch.Tensor | None = None
        self.dn_fp8_sc: torch.Tensor | None = None

        # Active MacroFit VQ4D storage
        self.cb_bf16: torch.Tensor | None = None
        self.gu_idx: torch.Tensor | None = None
        self.gu_sc: torch.Tensor | None = None
        self.gu_rowc: torch.Tensor | None = None
        self.dn_idx: torch.Tensor | None = None
        self.dn_sc: torch.Tensor | None = None
        self.dn_rowc: torch.Tensor | None = None

        # Hessian accumulator hooks (CPU FP32)
        self.capture_target: str | None = None  # "calib" | "val" | None
        self.h256_f32: torch.Tensor | None = None
        self.H_gu_cpu: torch.Tensor | None = None
        self.H_dn_cpu: torch.Tensor | None = None
        self.cnt_gu: int = 0
        self.cnt_dn: int = 0

    def free_fp8(self) -> None:
        self.gu_fp8 = self.gu_fp8_sc = self.dn_fp8 = self.dn_fp8_sc = None

    def clear_vq4d(self) -> None:
        self.gu_idx = self.gu_sc = self.gu_rowc = None
        self.dn_idx = self.dn_sc = self.dn_rowc = None
        self.cb_bf16 = None

    def set_pack_gpu(self, pack: dict[str, torch.Tensor], cb_bf16: torch.Tensor, dev: torch.device) -> None:
        self.cb_bf16 = cb_bf16
        self.gu_idx = pack["gu_idx"].to(dev, non_blocking=True)
        self.gu_sc = pack["gu_sc"].to(dev, non_blocking=True)
        self.gu_rowc = pack["gu_rowc"].to(dev, non_blocking=True)
        self.dn_idx = pack["dn_idx"].to(dev, non_blocking=True)
        self.dn_sc = pack["dn_sc"].to(dev, non_blocking=True)
        self.dn_rowc = pack["dn_rowc"].to(dev, non_blocking=True)
        self.mode = "vq4d"

    def _accum_gram(self, x: torch.Tensor, is_gu: bool) -> None:
        with torch.no_grad():
            n_tok = int(x.shape[0])
            if n_tok == 0:
                return
            xr = (x.float().reshape(-1, 256) @ self.h256_f32).reshape(n_tok, -1)
            gram = (xr.T @ xr).cpu()
            if is_gu:
                if self.H_gu_cpu is None:
                    self.H_gu_cpu = gram
                else:
                    self.H_gu_cpu += gram
                self.cnt_gu += n_tok
            else:
                if self.H_dn_cpu is None:
                    self.H_dn_cpu = gram
                else:
                    self.H_dn_cpu += gram
                self.cnt_dn += n_tok

    def _dequant_vq(self, idx_e: torch.Tensor, sc_e: torch.Tensor, rowc_e: torch.Tensor) -> torch.Tensor:
        out_d = idx_e.shape[0]
        w = self.cb_bf16[idx_e.long()].reshape(out_d, -1)
        sc = sc_e.to(w.dtype).repeat_interleave(256, dim=-1)
        return (w * sc) * rowc_e.to(w.dtype).unsqueeze(-1)

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        if self.capture_target is not None:
            self._accum_gram(hidden_states, is_gu=True)

        final = torch.zeros_like(hidden_states)
        is_vq = self.mode == "vq4d"
        if is_vq:
            h_in = (hidden_states.reshape(-1, 256) @ self.h256).reshape(hidden_states.shape)
        else:
            h_in = hidden_states

        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

        for expert_idx in expert_hit:
            e = int(expert_idx[0].item())
            if e == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[e])
            cur = h_in[token_idx]
            if is_vq:
                w_gu = self._dequant_vq(self.gu_idx[e], self.gu_sc[e], self.gu_rowc[e])
                gate, up = F.linear(cur, w_gu).chunk(2, dim=-1)
                act = self.act_fn(gate) * up
                act_in = (act.reshape(-1, 256) @ self.h256).reshape(act.shape)
                w_dn = self._dequant_vq(self.dn_idx[e], self.dn_sc[e], self.dn_rowc[e])
                out = F.linear(act_in, w_dn)
            else:
                w_gu = e4.dequant_block_fp8(self.gu_fp8[e], self.gu_fp8_sc[e], block=128, out_dtype=torch.bfloat16)
                gate, up = F.linear(cur, w_gu).chunk(2, dim=-1)
                act = self.act_fn(gate) * up
                if self.capture_target is not None:
                    self._accum_gram(act, is_gu=False)
                w_dn = e4.dequant_block_fp8(self.dn_fp8[e], self.dn_fp8_sc[e], block=128, out_dtype=torch.bfloat16)
                out = F.linear(act, w_dn)
            out = out * top_k_weights[token_idx, top_k_pos, None]
            final = final.index_add(0, token_idx, out.to(final.dtype))
        return final


def attach_fp8_macrofit_experts(
    snap: Path,
    model: nn.Module,
    wm: dict[str, str],
    dev: torch.device,
    h256_bf16: torch.Tensor,
) -> None:
    t0 = time.perf_counter()
    n_layers = len(model.layers)
    for L in range(n_layers):
        layer = model.layers[L]
        old = layer.mlp.experts
        exp = MacroFitVQ4DExperts(old.num_experts, old.hidden_dim, old.intermediate_dim, old.act_fn, h256_bf16, L)
        exp.gu_fp8, exp.gu_fp8_sc, exp.dn_fp8, exp.dn_fp8_sc = load_fp8_experts_from_snap(snap, wm, L, old.num_experts, dev)
        layer.mlp.experts = exp
        del old
        if (L + 1) % 10 == 0:
            print(f"  [FP8 LOAD] {L+1}/{n_layers} | alloc={torch.cuda.memory_allocated(0)/1e9:.2f} GB", flush=True)
    print(f"[FP8 LOAD OK] {n_layers}L in {time.perf_counter()-t0:.1f}s ({torch.cuda.memory_allocated(0)/1e9:.2f} GB)", flush=True)


@torch.no_grad()
def capture_hessians(
    model: nn.Module,
    chunks: list[list[int]],
    h256_f32: torch.Tensor,
    dev: torch.device,
    label: str,
    damp_rel: float = 0.0,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    t0 = time.perf_counter()
    for layer in model.layers:
        exp: MacroFitVQ4DExperts = layer.mlp.experts
        exp.capture_target = label
        exp.h256_f32 = h256_f32
        exp.H_gu_cpu = None
        exp.H_dn_cpu = None
        exp.cnt_gu = 0
        exp.cnt_dn = 0

    for i, ch in enumerate(chunks):
        ids = torch.tensor([ch], dtype=torch.long, device=dev)
        _ = model(input_ids=ids, use_cache=False)
        if (i + 1) % 8 == 0:
            print(f"  [HESS {label}] {i+1}/{len(chunks)} chunks | {time.perf_counter()-t0:.1f}s", flush=True)

    H_gu_list: list[torch.Tensor] = []
    H_dn_list: list[torch.Tensor] = []
    for L, layer in enumerate(model.layers):
        exp = layer.mlp.experts
        hg = exp.H_gu_cpu / float(max(1, exp.cnt_gu))
        hd = exp.H_dn_cpu / float(max(1, exp.cnt_dn))
        assert torch.isfinite(hg).all() and torch.isfinite(hd).all(), f"NaN/Inf Hessian at layer {L} ({label})"
        # Enforce exact symmetry
        hg = 0.5 * (hg + hg.T)
        hd = 0.5 * (hd + hd.T)
        if damp_rel > 0.0:
            hg.diagonal().add_(damp_rel * float(hg.diagonal().mean().item()))
            hd.diagonal().add_(damp_rel * float(hd.diagonal().mean().item()))
        H_gu_list.append(hg.contiguous())
        H_dn_list.append(hd.contiguous())
        exp.capture_target = None
        exp.h256_f32 = None
        exp.H_gu_cpu = None
        exp.H_dn_cpu = None

    mb = sum(t.numel() * t.element_size() for t in H_gu_list + H_dn_list) / 1e6
    print(f"[HESS {label} OK] {len(chunks)} chunks -> {mb:.1f} MB CPU FP32 in {time.perf_counter()-t0:.1f}s (damp_rel={damp_rel})", flush=True)
    return H_gu_list, H_dn_list


@torch.no_grad()
def macrofit_search_tensor(
    w_rot: torch.Tensor,
    cb_f32: torch.Tensor,
    H_cal: torch.Tensor,
    H_val: torch.Tensor,
) -> tuple[dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]], dict[str, dict[str, float]]]:
    """Runs 16-candidate per-row MacroFit search for ONE rotated tensor [E, M, N].

    Returns:
      packs[arm] = (idx_u8 [E, M, N//4], sc_base_fp8 [E, M, N//256], row_c_bf16 [E, M]) on CPU
      stats[arm] = {w_sig, w_err, out_sig, out_err, switched, total_rows}
    """
    dev = w_rot.device
    E, M, N = w_rot.shape
    n_groups = N // 256
    total_rows = E * M

    # Baseline VQ4D FP8 scales (ls_iters=2)
    _, sc_base_fp8, _, _ = e4.compress_tensor_vq4d(w_rot, cb_f32, ls_iters=2)
    sc_base_cpu = sc_base_fp8.cpu()

    w_flat = w_rot.reshape(total_rows, N)
    sc_flat = sc_base_fp8.reshape(total_rows, n_groups).float()
    cb_sq = (cb_f32 * cb_f32).sum(dim=1).unsqueeze(0)  # [1, K]
    H_cal_g = H_cal.to(dev, dtype=torch.float32)
    H_val_g = H_val.to(dev, dtype=torch.float32)
    diag_H = H_cal_g.diagonal().unsqueeze(0)  # [1, N]

    out_idx = {a: torch.empty((total_rows, N // 4), dtype=torch.uint8, device="cpu") for a in ARMS}
    out_rowc = {a: torch.ones((total_rows,), dtype=torch.bfloat16, device="cpu") for a in ARMS}
    stats = {
        a: {"w_sig": 0.0, "w_err": 0.0, "out_sig": 0.0, "out_err": 0.0, "switched": 0.0, "total_rows": float(total_rows)}
        for a in ARMS
    }

    for r0 in range(0, total_rows, ROW_CHUNK):
        r1 = min(total_rows, r0 + ROW_CHUNK)
        B = r1 - r0
        wr = w_flat[r0:r1]  # [B, N]
        sb = sc_flat[r0:r1].repeat_interleave(256, dim=-1)  # [B, N]

        w_sig_b = float(wr.pow(2).sum().item())
        out_sig_b = float(((wr @ H_val_g) * wr).sum().item())
        for a in ARMS:
            stats[a]["w_sig"] += w_sig_b
            stats[a]["out_sig"] += out_sig_b

        best_loss = {
            "weight_mse": torch.full((B,), float("inf"), device=dev),
            "diag_hessian": torch.full((B,), float("inf"), device=dev),
            "dense_hessian": torch.full((B,), float("inf"), device=dev),
        }
        best_idx = {a: torch.empty((B, N // 4), dtype=torch.uint8, device=dev) for a in ARMS}
        best_c = {a: torch.ones((B,), dtype=torch.float32, device=dev) for a in ARMS}
        best_werr = {a: torch.zeros((B,), dtype=torch.float32, device=dev) for a in ARMS}
        best_oerr = {a: torch.zeros((B,), dtype=torch.float32, device=dev) for a in ARMS}

        for ck_i, ck in enumerate(C_GRID):
            s_eff = (sb * ck).clamp_min(1e-12)  # NEVER re-round to FP8 E4M3!
            wv = (wr / s_eff).reshape(B * (N // 4), 4)
            scores = cb_sq - 2.0 * (wv @ cb_f32.T)
            idx_k = scores.argmin(dim=1)  # [B * N/4]
            w_hat = cb_f32[idx_k].reshape(B, N) * s_eff
            delta = w_hat - wr
            d2 = delta * delta
            loss_mse = d2.sum(dim=-1)
            loss_diag = (d2 * diag_H).sum(dim=-1)
            loss_dense = ((delta @ H_cal_g) * delta).sum(dim=-1)
            oerr_val = ((delta @ H_val_g) * delta).sum(dim=-1)
            idx_k_2d = idx_k.to(torch.uint8).reshape(B, N // 4)

            if ck_i == C_ONE_IDX:
                best_idx["zero_calib"].copy_(idx_k_2d)
                best_werr["zero_calib"].copy_(loss_mse)
                best_oerr["zero_calib"].copy_(oerr_val)

            for a, loss_a in (
                ("weight_mse", loss_mse),
                ("diag_hessian", loss_diag),
                ("dense_hessian", loss_dense),
            ):
                better = loss_a < best_loss[a]
                if better.any():
                    best_loss[a] = torch.where(better, loss_a, best_loss[a])
                    best_idx[a] = torch.where(better.unsqueeze(-1), idx_k_2d, best_idx[a])
                    best_c[a] = torch.where(better, torch.full_like(best_c[a], ck), best_c[a])
                    best_werr[a] = torch.where(better, loss_mse, best_werr[a])
                    best_oerr[a] = torch.where(better, oerr_val, best_oerr[a])

        for a in ARMS:
            out_idx[a][r0:r1] = best_idx[a].cpu()
            out_rowc[a][r0:r1] = best_c[a].to(torch.bfloat16).cpu()
            stats[a]["w_err"] += float(best_werr[a].sum().item())
            stats[a]["out_err"] += float(best_oerr[a].sum().item())
            stats[a]["switched"] += float((best_c[a] != 1.0).sum().item())

    packs = {
        a: (out_idx[a].reshape(E, M, N // 4), sc_base_cpu, out_rowc[a].reshape(E, M))
        for a in ARMS
    }
    return packs, stats


def load_saved_catq_adapter(mods: list[e4.DualLoRALinear], names: list[str], adapter_dir: Path, dev: torch.device) -> int:
    st_path = adapter_dir / "adapter_model.safetensors"
    assert st_path.exists(), f"Missing adapter: {st_path}"
    loaded = 0
    with safe_open(str(st_path), framework="pt", device="cpu") as f:
        keys = set(f.keys())
        for name, m in zip(names, mods):
            pa = f"base_model.model.model.language_model.{name}.lora_A.weight"
            pb = f"base_model.model.model.language_model.{name}.lora_B.weight"
            assert pa in keys and pb in keys, f"Missing LoRA keys for {name}"
            m.task_A.data.copy_(f.get_tensor(pa).to(dev, dtype=torch.bfloat16))
            m.task_B.data.copy_(f.get_tensor(pb).to(dev, dtype=torch.bfloat16))
            loaded += 1
    return loaded


def finalize_qsnr(agg: dict[str, float]) -> dict[str, float]:
    w_qsnr = 10.0 * math.log10(agg["w_sig"] / max(agg["w_err"], 1e-12))
    out_qsnr = 10.0 * math.log10(agg["out_sig"] / max(agg["out_err"], 1e-12))
    sw_rate = agg["switched"] / max(1.0, agg["total_rows"])
    return {
        "weight_qsnr_db": round(w_qsnr, 4),
        "heldout_output_qsnr_db": round(out_qsnr, 4),
        "row_switch_rate": round(sw_rate, 4),
    }


def main() -> int:
    t_start = time.perf_counter()
    e4.seed_everything(e4.SEED)
    e4.enable_qwen4_safe_fp8_backward()
    torch.backends.cuda.matmul.allow_tf32 = True
    dev = torch.device("cuda:0")
    gpu = torch.cuda.get_device_name(0)
    print(f"=== {RUN_ID} | GPU={gpu} ===", flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    assert FW_CACHE_PT.exists(), f"Missing FineWeb cache: {FW_CACHE_PT}"
    fw_data = torch.load(str(FW_CACHE_PT), map_location="cpu")
    calib_chunks = fw_data["phase_a"][:N_CALIB_CHUNKS]
    val_chunks = fw_data["phase_a"][N_CALIB_CHUNKS : N_CALIB_CHUNKS + N_VAL_CHUNKS]
    print(f"[DATA] calib={len(calib_chunks)}x512t ({len(calib_chunks)*512}t), val={len(val_chunks)}x512t ({len(val_chunks)*512}t) from phase_a (disjoint from phase_b/WT2/GSM/HE)", flush=True)

    snap = Path(snapshot_download(e4.MODEL_ID))
    wm = json.loads((snap / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    tok = AutoTokenizer.from_pretrained(str(snap), trust_remote_code=True)
    wt2_blocks = e4.build_wt2_blocks(tok)
    eval_dir = e4.find_eval_dir()
    gsm_rows = json.loads((eval_dir / "gsm8k_dev.json").read_text(encoding="utf-8"))[: e4.N_GSM]
    he_rows = json.loads((eval_dir / "humaneval_dev.json").read_text(encoding="utf-8"))[: e4.N_HE]

    H256_f32 = e4.hadamard_matrix(256, dev, dtype=torch.float32)
    H256_bf16 = H256_f32.to(torch.bfloat16)

    model, lm_head, n_loaded = e4.load_text_skeleton(snap, dev, wm)
    attach_fp8_macrofit_experts(snap, model, wm, dev, H256_bf16)
    mods, names, lora_counts = e4.inject_dual_lora(model)
    e4.set_lora_phase(mods, "base")

    # 1. Exact Control 0 FP8 anchor
    fp8_anchor, fp8_chat_lp = e4.eval_wt2_and_chat(model, lm_head, tok, wt2_blocks, dev, fp8_chat_lp=None)
    print(f"[CONTROL 0 FP8] WT2={fp8_anchor['wt2_ppl']:.4f} (NLL={fp8_anchor['wt2_nll']:.5f}) | chat={fp8_anchor['chat_nll']:.5f}", flush=True)

    # 2. Capture H_calib (damped) and H_val (undamped) in rotated domain
    H_gu_cal, H_dn_cal = capture_hessians(model, calib_chunks, H256_f32, dev, "calib", damp_rel=H_DAMP_REL)
    H_gu_val, H_dn_val = capture_hessians(model, val_chunks, H256_f32, dev, "val", damp_rel=0.0)

    # 3. Free FP8 experts (will stream layers from fast local NVMe during packing)
    for layer in model.layers:
        layer.mlp.experts.free_fp8()
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[FP8 FREED] alloc={torch.cuda.memory_allocated(0)/1e9:.2f} GB", flush=True)

    report: dict[str, Any] = {
        "run_id": RUN_ID,
        "model": e4.MODEL_ID,
        "gpu": gpu,
        "c_grid": C_GRID,
        "n_calib_chunks": N_CALIB_CHUNKS,
        "n_val_chunks": N_VAL_CHUNKS,
        "h_damp_rel": H_DAMP_REL,
        "fp8_anchor": fp8_anchor,
        "wrapped_layers": lora_counts,
        "configs": {},
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    e4.save_json_atomic(OUT_JSON, report)

    for cfg_name, k_val, adapter_name in CONFIGS:
        t_cfg = time.perf_counter()
        print(f"\n==================== [{cfg_name} (K={k_val})] ====================", flush=True)
        cb_f32 = e4.train_gaussian_vq(4, k_val, dev, n_samples=262144, iters=60, seed=42)
        cb_bf16 = cb_f32.to(torch.bfloat16)

        # Pack all 4 arms in CPU RAM in ONE pass over 40 NVMe layers
        arm_packs: dict[str, list[dict[str, torch.Tensor]]] = {a: [] for a in ARMS}
        agg_stats = {
            a: {"w_sig": 0.0, "w_err": 0.0, "out_sig": 0.0, "out_err": 0.0, "switched": 0.0, "total_rows": 0.0}
            for a in ARMS
        }
        t_pk = time.perf_counter()
        n_layers = len(model.layers)
        for L in range(n_layers):
            exp: MacroFitVQ4DExperts = model.layers[L].mlp.experts
            gu_fp8, gu_sc, dn_fp8, dn_sc = load_fp8_experts_from_snap(snap, wm, L, exp.num_experts, dev)

            wgu = e4.dequant_block_fp8(gu_fp8, gu_sc, block=128, out_dtype=torch.float32)
            del gu_fp8, gu_sc
            wgu_rot = (wgu.reshape(-1, 256) @ H256_f32).reshape(wgu.shape)
            del wgu
            pk_gu, st_gu = macrofit_search_tensor(wgu_rot, cb_f32, H_gu_cal[L], H_gu_val[L])
            del wgu_rot

            wdn = e4.dequant_block_fp8(dn_fp8, dn_sc, block=128, out_dtype=torch.float32)
            del dn_fp8, dn_sc
            wdn_rot = (wdn.reshape(-1, 256) @ H256_f32).reshape(wdn.shape)
            del wdn
            pk_dn, st_dn = macrofit_search_tensor(wdn_rot, cb_f32, H_dn_cal[L], H_dn_val[L])
            del wdn_rot

            for a in ARMS:
                arm_packs[a].append({
                    "gu_idx": pk_gu[a][0],
                    "gu_sc": pk_gu[a][1],
                    "gu_rowc": pk_gu[a][2],
                    "dn_idx": pk_dn[a][0],
                    "dn_sc": pk_dn[a][1],
                    "dn_rowc": pk_dn[a][2],
                })
                for k_st in agg_stats[a]:
                    agg_stats[a][k_st] += st_gu[a][k_st] + st_dn[a][k_st]

            if (L + 1) % 10 == 0:
                print(f"  [SEARCH {cfg_name}] {L+1}/{n_layers} | {time.perf_counter()-t_pk:.1f}s | peak={torch.cuda.max_memory_allocated(0)/1e9:.2f} GB", flush=True)

        print(f"[SEARCH {cfg_name} OK] 40L in {time.perf_counter()-t_pk:.1f}s", flush=True)
        for a in ARMS:
            q = finalize_qsnr(agg_stats[a])
            print(f"  [{cfg_name} | {a:14s}] wQSNR={q['weight_qsnr_db']:.3f} dB | outQSNR_val={q['heldout_output_qsnr_db']:.3f} dB | switch={q['row_switch_rate']*100:.1f}%", flush=True)

        cfg_res: dict[str, Any] = {"k": k_val, "arms": {}, "search_sec": round(time.perf_counter() - t_pk, 1)}
        use_cache = None
        for a in ARMS:
            for L in range(n_layers):
                model.layers[L].mlp.experts.set_pack_gpu(arm_packs[a][L], cb_bf16, dev)
            torch.cuda.synchronize()
            e4.set_lora_phase(mods, "base")
            wc, _ = e4.eval_wt2_and_chat(model, lm_head, tok, wt2_blocks, dev, fp8_chat_lp=fp8_chat_lp)
            q = finalize_qsnr(agg_stats[a])
            res_a: dict[str, Any] = {**q, **wc}
            print(f"  [EVAL {cfg_name} | {a:14s}] WT2={wc['wt2_ppl']:.4f} | chat={wc['chat_nll']:.5f} | KL={wc['chat_kl_vs_fp8']:.5f}", flush=True)
            if a in ("zero_calib", "dense_hessian"):
                if use_cache is None:
                    use_cache = e4.verify_kv_cache_equiv(model, lm_head, tok, dev)
                rs = e4.eval_reasoning_suite(model, lm_head, tok, gsm_rows, he_rows, dev, use_cache, f"{cfg_name}_{a}")
                res_a.update(rs)
            cfg_res["arms"][a] = res_a
            report["configs"][cfg_name] = cfg_res
            e4.save_json_atomic(OUT_JSON, report)

        # Control 5: dense_hessian + saved MOE-E004 CatQ-LoRA L100 transfer test
        adapter_dir = E004_VAULT / adapter_name
        if adapter_dir.exists():
            n_ad = load_saved_catq_adapter(mods, names, adapter_dir, dev)
            e4.set_lora_phase(mods, "transplant", lam=1.0)
            wc_cat, _ = e4.eval_wt2_and_chat(model, lm_head, tok, wt2_blocks, dev, fp8_chat_lp=fp8_chat_lp)
            print(f"  [EVAL {cfg_name} | dense+CatQ_L100] ({n_ad} layers) WT2={wc_cat['wt2_ppl']:.4f} | chat={wc_cat['chat_nll']:.5f} | KL={wc_cat['chat_kl_vs_fp8']:.5f}", flush=True)
            rs_cat = e4.eval_reasoning_suite(model, lm_head, tok, gsm_rows, he_rows, dev, use_cache, f"{cfg_name}_dense_catq")
            cfg_res["arms"]["dense_hessian_plus_catq_l100"] = {**finalize_qsnr(agg_stats["dense_hessian"]), **wc_cat, **rs_cat}
            e4.set_lora_phase(mods, "base")
            report["configs"][cfg_name] = cfg_res
            e4.save_json_atomic(OUT_JSON, report)
        else:
            print(f"  [SKIP Control 5] Adapter not found: {adapter_dir}", flush=True)

        # Free CPU packs before next K
        for layer in model.layers:
            layer.mlp.experts.clear_vq4d()
        del arm_packs
        gc.collect()
        torch.cuda.empty_cache()
        cfg_res["elapsed_sec"] = round(time.perf_counter() - t_cfg, 1)
        report["configs"][cfg_name] = cfg_res
        e4.save_json_atomic(OUT_JSON, report)

    report["total_elapsed_sec"] = round(time.perf_counter() - t_start, 1)
    report["completed_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    e4.save_json_atomic(OUT_JSON, report)
    print(f"\n=== [{RUN_ID} ALL DONE] in {report['total_elapsed_sec']}s -> {OUT_JSON} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
