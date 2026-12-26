"""MOE-E013-HYBRID-GU-MACROFIT-PRO6000:
  Part A: U-Shaped Boundary-Layer Hybrid E8_225 (2.250 bpw) + VQ4D-K64 (1.531 bpw)
          at 1.675 / 1.747 / 1.891 bpw (sweet spot for DeepSeek-V4.1 & Hy4.1-flash!)
          plus zero-cost transfer test of saved MOE-E004 vq4d_k64_L100 on 30% hybrid.
  Part B: MOE-E009 Root-Cause Diagnosis — gate_up-ONLY shared residual-stream Hessian
          MacroFit (down_proj stays untouched zero_calib c=1.0 because its 512-dim SwiGLU
          basis is permutation-arbitrary across experts: MOE-E001 showed 0.47% alignment!),
          comparing FineWeb-Edu prose H_gu vs mixed prose+Python-stdlib H_gu (+ CatQ_L100).

Uses strict allow_tf32=False so Control 0 FP8 matches MOE-E004/E010/E012 (7.9058) bit-for-bit!
"""
from __future__ import annotations

import gc
import glob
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
from run_moe_e009_macrofit_pro6000 import (  # noqa: E402
    C_GRID,
    C_ONE_IDX,
    H_DAMP_REL,
    ROW_CHUNK,
    load_saved_catq_adapter,
)
from run_moe_e010_e8_vs_vq4d_pro6000 import (  # noqa: E402
    e8_225_reconstruct_gpu,
    load_fp8_experts_from_snap,
)

RUN_ID = "MOE-E013-HYBRID-GU-MACROFIT-PRO6000"
OUT_DIR = Path("/content/drive/MyDrive/Axyndra_MOE_E013_Hybrid_GUMacroFit")
OUT_JSON = OUT_DIR / f"{RUN_ID}.json"
FW_CACHE_PT = Path("/content/drive/MyDrive/Axyndra_MOE_E004_CatQ/fineweb_chunks_512.pt")
E004_K64_ADAPTER = Path("/content/drive/MyDrive/Axyndra_MOE_E004_CatQ/vq4d_k64_L100")

N_CALIB_CHUNKS = 32
N_VAL_CHUNKS = 16
N_MIX_PROSE = 24
N_MIX_CODE = 8
SEQ_LEN = 512

HYBRID_MIXES: list[tuple[str, int]] = [
    ("hybrid_e8_20pct", 4),   # L in {0..3, 36..39} = 8/40 -> 1.675 bpw
    ("hybrid_e8_30pct", 6),   # L in {0..5, 34..39} = 12/40 -> 1.747 bpw
    ("hybrid_e8_50pct", 10),  # L in {0..9, 30..39} = 20/40 -> 1.891 bpw
]


def load_python_stdlib_chunks(tok: Any, n_chunks: int = N_MIX_CODE, seq_len: int = SEQ_LEN) -> list[list[int]]:
    """Deterministic offline Python stdlib chunks (ZERO HumanEval/MBPP overlap)."""
    py_files: list[str] = []
    for pat in ("/usr/lib/python3.*/*.py", "/usr/lib/python3.*/json/*.py", "/usr/lib/python3.*/collections/*.py"):
        py_files.extend(glob.glob(pat))
    py_files = sorted(set(py_files))
    chunks: list[list[int]] = []
    buf: list[int] = []
    for fp in py_files:
        if len(chunks) >= n_chunks:
            break
        try:
            txt = Path(fp).read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        if len(txt) < 400:
            continue
        ids = tok(txt, add_special_tokens=False)["input_ids"]
        buf.extend(ids)
        while len(buf) >= seq_len and len(chunks) < n_chunks:
            chunks.append(buf[:seq_len])
            buf = buf[seq_len:]
    assert len(chunks) == n_chunks, f"Only collected {len(chunks)}/{n_chunks} stdlib chunks"
    return chunks


class HybridE8VQ4DExperts(nn.Module):
    """Per-layer switchable expert module supporting: fp8 | e8_bf16 | vq4d (with optional gu row_c)."""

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

        self.gu_fp8: torch.Tensor | None = None
        self.gu_fp8_sc: torch.Tensor | None = None
        self.dn_fp8: torch.Tensor | None = None
        self.dn_fp8_sc: torch.Tensor | None = None

        self.gu_bf16: torch.Tensor | None = None
        self.dn_bf16: torch.Tensor | None = None

        self.cb_bf16: torch.Tensor | None = None
        self.gu_idx: torch.Tensor | None = None
        self.gu_sc: torch.Tensor | None = None
        self.gu_rowc: torch.Tensor | None = None
        self.dn_idx: torch.Tensor | None = None
        self.dn_sc: torch.Tensor | None = None

        # H_gu capture ONLY (shared residual stream!)
        self.capture_hgu = False
        self.h256_f32: torch.Tensor | None = None
        self.H_gu_cpu: torch.Tensor | None = None
        self.cnt_gu: int = 0

    def free_fp8(self) -> None:
        self.gu_fp8 = self.gu_fp8_sc = self.dn_fp8 = self.dn_fp8_sc = None

    def clear_e8(self) -> None:
        self.gu_bf16 = self.dn_bf16 = None

    def clear_vq4d(self) -> None:
        self.gu_idx = self.gu_sc = self.gu_rowc = self.dn_idx = self.dn_sc = self.cb_bf16 = None

    def _dequant_gu(self, e: int) -> torch.Tensor:
        idx_e, sc_e = self.gu_idx[e], self.gu_sc[e]
        w = self.cb_bf16[idx_e.long()].reshape(idx_e.shape[0], -1)
        sc = sc_e.to(w.dtype).repeat_interleave(256, dim=-1)
        out = w * sc
        if self.gu_rowc is not None:
            out = out * self.gu_rowc[e].to(w.dtype).unsqueeze(-1)
        return out

    def _dequant_dn(self, e: int) -> torch.Tensor:
        idx_e, sc_e = self.dn_idx[e], self.dn_sc[e]
        w = self.cb_bf16[idx_e.long()].reshape(idx_e.shape[0], -1)
        sc = sc_e.to(w.dtype).repeat_interleave(256, dim=-1)
        return w * sc

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        if self.capture_hgu:
            with torch.no_grad():
                n_tok = int(hidden_states.shape[0])
                if n_tok > 0:
                    xr = (hidden_states.float().reshape(-1, 256) @ self.h256_f32).reshape(n_tok, -1)
                    gram = (xr.T @ xr).cpu()
                    self.H_gu_cpu = gram if self.H_gu_cpu is None else (self.H_gu_cpu + gram)
                    self.cnt_gu += n_tok

        final = torch.zeros_like(hidden_states)
        mode = self.mode
        h_in = (hidden_states.reshape(-1, 256) @ self.h256).reshape(hidden_states.shape) if mode == "vq4d" else hidden_states

        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

        for expert_idx in expert_hit:
            e = int(expert_idx[0].item())
            if e == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[e])
            cur = h_in[token_idx]
            if mode == "vq4d":
                w_gu = self._dequant_gu(e)
                gate, up = F.linear(cur, w_gu).chunk(2, dim=-1)
                act = self.act_fn(gate) * up
                act_in = (act.reshape(-1, 256) @ self.h256).reshape(act.shape)
                w_dn = self._dequant_dn(e)
                out = F.linear(act_in, w_dn)
            elif mode == "e8_bf16":
                w_gu = self.gu_bf16[e]
                gate, up = F.linear(cur, w_gu).chunk(2, dim=-1)
                act = self.act_fn(gate) * up
                w_dn = self.dn_bf16[e]
                out = F.linear(act, w_dn)
            else:
                w_gu = e4.dequant_block_fp8(self.gu_fp8[e], self.gu_fp8_sc[e], block=128, out_dtype=torch.bfloat16)
                gate, up = F.linear(cur, w_gu).chunk(2, dim=-1)
                act = self.act_fn(gate) * up
                w_dn = e4.dequant_block_fp8(self.dn_fp8[e], self.dn_fp8_sc[e], block=128, out_dtype=torch.bfloat16)
                out = F.linear(act, w_dn)
            out = out * top_k_weights[token_idx, top_k_pos, None]
            final = final.index_add(0, token_idx, out.to(final.dtype))
        return final


@torch.no_grad()
def capture_hgu_only(
    model: nn.Module,
    chunks: list[list[int]],
    h256_f32: torch.Tensor,
    dev: torch.device,
    label: str,
    damp_rel: float = 0.0,
) -> list[torch.Tensor]:
    t0 = time.perf_counter()
    for layer in model.layers:
        exp: HybridE8VQ4DExperts = layer.mlp.experts
        exp.capture_hgu = True
        exp.h256_f32 = h256_f32
        exp.H_gu_cpu = None
        exp.cnt_gu = 0
    for i, ch in enumerate(chunks):
        ids = torch.tensor([ch], dtype=torch.long, device=dev)
        _ = model(input_ids=ids, use_cache=False)
        if (i + 1) % 8 == 0:
            print(f"  [H_GU {label}] {i+1}/{len(chunks)} chunks | {time.perf_counter()-t0:.1f}s", flush=True)
    out: list[torch.Tensor] = []
    for L, layer in enumerate(model.layers):
        exp = layer.mlp.experts
        hg = exp.H_gu_cpu / float(max(1, exp.cnt_gu))
        assert torch.isfinite(hg).all(), f"NaN/Inf H_gu at L{L} ({label})"
        hg = 0.5 * (hg + hg.T)
        if damp_rel > 0.0:
            hg.diagonal().add_(damp_rel * float(hg.diagonal().mean().item()))
        out.append(hg.contiguous())
        exp.capture_hgu = False
        exp.h256_f32 = None
        exp.H_gu_cpu = None
    mb = sum(t.numel() * t.element_size() for t in out) / 1e6
    print(f"[H_GU {label} OK] {len(chunks)} chunks -> {mb:.1f} MB CPU FP32 in {time.perf_counter()-t0:.1f}s", flush=True)
    return out


@torch.no_grad()
def macrofit_gu_search(
    w_rot: torch.Tensor,
    cb_f32: torch.Tensor,
    H_prose: torch.Tensor,
    H_mixed: torch.Tensor,
    H_val: torch.Tensor,
) -> tuple[dict[str, tuple[torch.Tensor, torch.Tensor]], dict[str, dict[str, float]]]:
    """Simultaneous 16-candidate MacroFit search for gate_up_proj under H_prose & H_mixed."""
    dev = w_rot.device
    E, M, N = w_rot.shape
    n_groups = N // 256
    total_rows = E * M

    _, sc_base_fp8, _, _ = e4.compress_tensor_vq4d(w_rot, cb_f32, ls_iters=2)
    w_flat = w_rot.reshape(total_rows, N)
    sc_flat = sc_base_fp8.reshape(total_rows, n_groups).float()
    cb_sq = (cb_f32 * cb_f32).sum(dim=1).unsqueeze(0)
    Hp = H_prose.to(dev, dtype=torch.float32)
    Hm = H_mixed.to(dev, dtype=torch.float32)
    Hv = H_val.to(dev, dtype=torch.float32)

    arms = ("prose", "mixed")
    out_idx = {a: torch.empty((total_rows, N // 4), dtype=torch.uint8, device="cpu") for a in arms}
    out_rowc = {a: torch.ones((total_rows,), dtype=torch.bfloat16, device="cpu") for a in arms}
    stats = {
        a: {"w_sig": 0.0, "w_err": 0.0, "out_sig": 0.0, "out_err": 0.0, "switched": 0.0, "total_rows": float(total_rows)}
        for a in arms
    }

    for r0 in range(0, total_rows, ROW_CHUNK):
        r1 = min(total_rows, r0 + ROW_CHUNK)
        B = r1 - r0
        wr = w_flat[r0:r1]
        sb = sc_flat[r0:r1].repeat_interleave(256, dim=-1)
        ws = float(wr.pow(2).sum().item())
        osg = float(((wr @ Hv) * wr).sum().item())
        for a in arms:
            stats[a]["w_sig"] += ws
            stats[a]["out_sig"] += osg

        best_loss = {a: torch.full((B,), float("inf"), device=dev) for a in arms}
        best_idx = {a: torch.empty((B, N // 4), dtype=torch.uint8, device=dev) for a in arms}
        best_c = {a: torch.ones((B,), dtype=torch.float32, device=dev) for a in arms}
        best_werr = {a: torch.zeros((B,), dtype=torch.float32, device=dev) for a in arms}
        best_oerr = {a: torch.zeros((B,), dtype=torch.float32, device=dev) for a in arms}

        for ck in C_GRID:
            s_eff = (sb * ck).clamp_min(1e-12)
            wv = (wr / s_eff).reshape(B * (N // 4), 4)
            idx_k = (cb_sq - 2.0 * (wv @ cb_f32.T)).argmin(dim=1)
            w_hat = cb_f32[idx_k].reshape(B, N) * s_eff
            delta = w_hat - wr
            loss_mse = (delta * delta).sum(dim=-1)
            loss_p = ((delta @ Hp) * delta).sum(dim=-1)
            loss_m = ((delta @ Hm) * delta).sum(dim=-1)
            oerr_v = ((delta @ Hv) * delta).sum(dim=-1)
            idx_2d = idx_k.to(torch.uint8).reshape(B, N // 4)
            for a, la in (("prose", loss_p), ("mixed", loss_m)):
                better = la < best_loss[a]
                if better.any():
                    best_loss[a] = torch.where(better, la, best_loss[a])
                    best_idx[a] = torch.where(better.unsqueeze(-1), idx_2d, best_idx[a])
                    best_c[a] = torch.where(better, torch.full_like(best_c[a], ck), best_c[a])
                    best_werr[a] = torch.where(better, loss_mse, best_werr[a])
                    best_oerr[a] = torch.where(better, oerr_v, best_oerr[a])

        for a in arms:
            out_idx[a][r0:r1] = best_idx[a].cpu()
            out_rowc[a][r0:r1] = best_c[a].to(torch.bfloat16).cpu()
            stats[a]["w_err"] += float(best_werr[a].sum().item())
            stats[a]["out_err"] += float(best_oerr[a].sum().item())
            stats[a]["switched"] += float((best_c[a] != 1.0).sum().item())

    res = {a: (out_idx[a].reshape(E, M, N // 4), out_rowc[a].reshape(E, M)) for a in arms}
    return res, stats


def finalize_qsnr(agg: dict[str, float]) -> dict[str, float]:
    return {
        "weight_qsnr_db": round(10.0 * math.log10(agg["w_sig"] / max(agg["w_err"], 1e-12)), 4),
        "heldout_output_qsnr_db": round(10.0 * math.log10(agg["out_sig"] / max(agg["out_err"], 1e-12)), 4),
        "row_switch_rate": round(agg["switched"] / max(1.0, agg["total_rows"]), 4),
    }


def main() -> int:
    t_start = time.perf_counter()
    e4.seed_everything(e4.SEED)
    e4.enable_qwen4_safe_fp8_backward()
    torch.backends.cuda.matmul.allow_tf32 = False  # Strict parity with MOE-E004/E010/E012 (7.9058)!
    dev = torch.device("cuda:0")
    gpu = torch.cuda.get_device_name(0)
    print(f"=== {RUN_ID} | GPU={gpu} | TF32=False ===", flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    assert FW_CACHE_PT.exists(), f"Missing {FW_CACHE_PT}"
    fw = torch.load(str(FW_CACHE_PT), map_location="cpu")
    prose_cal = fw["phase_a"][:N_CALIB_CHUNKS]
    val_chunks = fw["phase_a"][N_CALIB_CHUNKS : N_CALIB_CHUNKS + N_VAL_CHUNKS]

    snap = Path(snapshot_download(e4.MODEL_ID))
    wm = json.loads((snap / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    tok = AutoTokenizer.from_pretrained(str(snap), trust_remote_code=True)
    code_chunks = load_python_stdlib_chunks(tok, N_MIX_CODE, SEQ_LEN)
    mixed_cal = prose_cal[:N_MIX_PROSE] + code_chunks
    print(f"[DATA] prose={len(prose_cal)} | mixed={N_MIX_PROSE}p+{len(code_chunks)}c | val={len(val_chunks)}", flush=True)

    wt2_blocks = e4.build_wt2_blocks(tok)
    eval_dir = e4.find_eval_dir()
    gsm_rows = json.loads((eval_dir / "gsm8k_dev.json").read_text(encoding="utf-8"))[: e4.N_GSM]
    he_rows = json.loads((eval_dir / "humaneval_dev.json").read_text(encoding="utf-8"))[: e4.N_HE]

    H256_f32 = e4.hadamard_matrix(256, dev, dtype=torch.float32)
    H256_bf16 = H256_f32.to(torch.bfloat16)
    H128_f32 = e4.hadamard_matrix(128, dev, dtype=torch.float32)

    model, lm_head, _ = e4.load_text_skeleton(snap, dev, wm)
    n_layers = len(model.layers)
    t_ld = time.perf_counter()
    for L in range(n_layers):
        old = model.layers[L].mlp.experts
        exp = HybridE8VQ4DExperts(old.num_experts, old.hidden_dim, old.intermediate_dim, old.act_fn, H256_bf16, L)
        exp.gu_fp8, exp.gu_fp8_sc, exp.dn_fp8, exp.dn_fp8_sc = load_fp8_experts_from_snap(snap, wm, L, old.num_experts, dev)
        model.layers[L].mlp.experts = exp
        del old
    print(f"[FP8 LOAD OK] {n_layers}L in {time.perf_counter()-t_ld:.1f}s ({torch.cuda.memory_allocated(0)/1e9:.2f} GB)", flush=True)

    mods, names, lora_counts = e4.inject_dual_lora(model)
    e4.set_lora_phase(mods, "base")

    # Control 0 FP8 (strict allow_tf32=False -> expect 7.9058!)
    fp8_anchor, fp8_chat_lp = e4.eval_wt2_and_chat(model, lm_head, tok, wt2_blocks, dev, fp8_chat_lp=None)
    print(f"[CONTROL 0 FP8] WT2={fp8_anchor['wt2_ppl']:.4f} (NLL={fp8_anchor['wt2_nll']:.5f}) | chat={fp8_anchor['chat_nll']:.5f}", flush=True)

    # Capture H_gu ONLY (prose, mixed, val) while FP8 is hot!
    H_gu_prose = capture_hgu_only(model, prose_cal, H256_f32, dev, "prose", damp_rel=H_DAMP_REL)
    H_gu_mixed = capture_hgu_only(model, mixed_cal, H256_f32, dev, "mixed", damp_rel=H_DAMP_REL)
    H_gu_val = capture_hgu_only(model, val_chunks, H256_f32, dev, "val", damp_rel=0.0)

    # Free FP8 experts (will stream layers from NVMe during packing)
    for layer in model.layers:
        layer.mlp.experts.free_fp8()
    gc.collect()
    torch.cuda.empty_cache()

    report: dict[str, Any] = {
        "run_id": RUN_ID,
        "model": e4.MODEL_ID,
        "gpu": gpu,
        "tf32": False,
        "attribution": "E8_225 adapted from MIT SachekDenis/SpinorMind; VQ4D/CatQ-LoRA from MOE-E004",
        "fp8_anchor": fp8_anchor,
        "part_a_hybrid": {},
        "part_b_gu_macrofit": {},
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    e4.save_json_atomic(OUT_JSON, report)

    # Train universal VQ4D-K64 codebook and pack base VQ4D-K64 for all 40L onto CPU RAM (6.3 GB)
    cb_f32 = e4.train_gaussian_vq(4, 64, dev, n_samples=262144, iters=60, seed=42)
    cb_bf16 = cb_f32.to(torch.bfloat16)

    t_pk = time.perf_counter()
    k64_cpu: list[dict[str, torch.Tensor]] = []
    gu_packs: dict[str, list[tuple[torch.Tensor, torch.Tensor]]] = {"prose": [], "mixed": []}
    gu_agg = {
        a: {"w_sig": 0.0, "w_err": 0.0, "out_sig": 0.0, "out_err": 0.0, "switched": 0.0, "total_rows": 0.0}
        for a in ("prose", "mixed")
    }
    for L in range(n_layers):
        exp: HybridE8VQ4DExperts = model.layers[L].mlp.experts
        gu_fp8, gu_sc, dn_fp8, dn_sc = load_fp8_experts_from_snap(snap, wm, L, exp.num_experts, dev)
        wgu = e4.dequant_block_fp8(gu_fp8, gu_sc, block=128, out_dtype=torch.float32)
        del gu_fp8, gu_sc
        wgu_rot = (wgu.reshape(-1, 256) @ H256_f32).reshape(wgu.shape)
        del wgu
        g_idx, g_sc, _, _ = e4.compress_tensor_vq4d(wgu_rot, cb_f32, ls_iters=2)
        g_res, g_st = macrofit_gu_search(wgu_rot, cb_f32, H_gu_prose[L], H_gu_mixed[L], H_gu_val[L])
        del wgu_rot
        for a in ("prose", "mixed"):
            gu_packs[a].append(g_res[a])
            for ks in gu_agg[a]:
                gu_agg[a][ks] += g_st[a][ks]

        wdn = e4.dequant_block_fp8(dn_fp8, dn_sc, block=128, out_dtype=torch.float32)
        del dn_fp8, dn_sc
        wdn_rot = (wdn.reshape(-1, 256) @ H256_f32).reshape(wdn.shape)
        del wdn
        d_idx, d_sc, _, _ = e4.compress_tensor_vq4d(wdn_rot, cb_f32, ls_iters=2)
        del wdn_rot
        k64_cpu.append({"gu_idx": g_idx.cpu(), "gu_sc": g_sc.cpu(), "dn_idx": d_idx.cpu(), "dn_sc": d_sc.cpu()})
        if (L + 1) % 10 == 0:
            print(f"  [PACK K64+GU_SEARCH] {L+1}/{n_layers} | {time.perf_counter()-t_pk:.1f}s", flush=True)

    # Free Hessians right after search
    del H_gu_prose, H_gu_mixed, H_gu_val
    gc.collect()
    torch.cuda.empty_cache()

    # Load all 40L VQ4D-K64 base onto GPU (~6.3 GB)
    for L in range(n_layers):
        exp = model.layers[L].mlp.experts
        exp.cb_bf16 = cb_bf16
        exp.gu_idx = k64_cpu[L]["gu_idx"].to(dev)
        exp.gu_sc = k64_cpu[L]["gu_sc"].to(dev)
        exp.gu_rowc = None
        exp.dn_idx = k64_cpu[L]["dn_idx"].to(dev)
        exp.dn_sc = k64_cpu[L]["dn_sc"].to(dev)
        exp.mode = "vq4d"
    use_cache = e4.verify_kv_cache_equiv(model, lm_head, tok, dev)

    # ==================== PART B: gate_up-ONLY MacroFit (K64, down_proj zero_calib) ====================
    print("\n==================== [PART B: gate_up-ONLY MacroFit] ====================", flush=True)
    for a in ("prose", "mixed"):
        q = finalize_qsnr(gu_agg[a])
        print(f"  [GU_QSNR {a}] wQSNR={q['weight_qsnr_db']:.3f} dB | outQSNR_val={q['heldout_output_qsnr_db']:.3f} dB | switch={q['row_switch_rate']*100:.1f}%", flush=True)
        for L in range(n_layers):
            exp = model.layers[L].mlp.experts
            exp.gu_idx = gu_packs[a][L][0].to(dev)
            exp.gu_rowc = gu_packs[a][L][1].to(dev)
        e4.set_lora_phase(mods, "base")
        wc, _ = e4.eval_wt2_and_chat(model, lm_head, tok, wt2_blocks, dev, fp8_chat_lp=fp8_chat_lp)
        print(f"  [EVAL gu_only_{a}] WT2={wc['wt2_ppl']:.4f} | chat={wc['chat_nll']:.5f} | KL={wc['chat_kl_vs_fp8']:.5f}", flush=True)
        rs = e4.eval_reasoning_suite(model, lm_head, tok, gsm_rows, he_rows, dev, use_cache, f"gu_only_{a}")
        report["part_b_gu_macrofit"][f"gu_only_{a}_dense"] = {**q, **wc, **rs}
        e4.save_json_atomic(OUT_JSON, report)

    if E004_K64_ADAPTER.exists():
        n_ad = load_saved_catq_adapter(mods, names, E004_K64_ADAPTER, dev)
        e4.set_lora_phase(mods, "transplant", lam=1.0)
        wc, _ = e4.eval_wt2_and_chat(model, lm_head, tok, wt2_blocks, dev, fp8_chat_lp=fp8_chat_lp)
        print(f"  [EVAL gu_only_mixed+CatQ_L100] ({n_ad}L) WT2={wc['wt2_ppl']:.4f} | chat={wc['chat_nll']:.5f} | KL={wc['chat_kl_vs_fp8']:.5f}", flush=True)
        rs = e4.eval_reasoning_suite(model, lm_head, tok, gsm_rows, he_rows, dev, use_cache, "gu_only_mixed_catq")
        report["part_b_gu_macrofit"]["gu_only_mixed_plus_catq_l100"] = {**finalize_qsnr(gu_agg["mixed"]), **wc, **rs}
        e4.set_lora_phase(mods, "base")
        e4.save_json_atomic(OUT_JSON, report)

    # Restore pure zero-calib VQ4D-K64 on all 40 layers before Part A
    for L in range(n_layers):
        exp = model.layers[L].mlp.experts
        exp.gu_idx = k64_cpu[L]["gu_idx"].to(dev)
        exp.gu_rowc = None
        exp.mode = "vq4d"
    del gu_packs
    gc.collect()
    torch.cuda.empty_cache()

    # ==================== PART A: Layer-Hybrid E8_225 + VQ4D-K64 ====================
    print("\n==================== [PART A: U-Shaped E8_225 + VQ4D-K64 Hybrid] ====================", flush=True)
    e8_packed: set[int] = set()
    for mix_name, b_edge in HYBRID_MIXES:
        e8_layers = set(range(b_edge)) | set(range(n_layers - b_edge, n_layers))
        n_e8 = len(e8_layers)
        mean_bpw = (n_e8 * 2.250 + (n_layers - n_e8) * 1.53125) / n_layers
        # Progressively pack only newly added E8 layers (monotonic nested sets!)
        for L in sorted(e8_layers - e8_packed):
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
            e8_packed.add(L)
        torch.cuda.empty_cache()

        e4.set_lora_phase(mods, "base")
        wc, _ = e4.eval_wt2_and_chat(model, lm_head, tok, wt2_blocks, dev, fp8_chat_lp=fp8_chat_lp)
        print(f"  [HYBRID {mix_name} | {n_e8}/40 E8 | {mean_bpw:.3f} bpw] WT2={wc['wt2_ppl']:.4f} | chat={wc['chat_nll']:.5f} | KL={wc['chat_kl_vs_fp8']:.5f} | alloc={torch.cuda.memory_allocated(0)/1e9:.2f}G", flush=True)
        rs = e4.eval_reasoning_suite(model, lm_head, tok, gsm_rows, he_rows, dev, use_cache, mix_name)
        report["part_a_hybrid"][mix_name] = {
            "n_e8_layers": n_e8,
            "mean_bpw": round(mean_bpw, 4),
            "ds_544b_gb": round(543.58 * mean_bpw / 8.0, 2),
            "hy41_155b_gb": round(155.5 * mean_bpw / 8.0, 2),
            **wc,
            **rs,
        }
        e4.save_json_atomic(OUT_JSON, report)

        if mix_name == "hybrid_e8_30pct" and E004_K64_ADAPTER.exists():
            load_saved_catq_adapter(mods, names, E004_K64_ADAPTER, dev)
            e4.set_lora_phase(mods, "transplant", lam=1.0)
            wc_c, _ = e4.eval_wt2_and_chat(model, lm_head, tok, wt2_blocks, dev, fp8_chat_lp=fp8_chat_lp)
            print(f"  [HYBRID {mix_name}+CatQ_L100] WT2={wc_c['wt2_ppl']:.4f} | chat={wc_c['chat_nll']:.5f} | KL={wc_c['chat_kl_vs_fp8']:.5f}", flush=True)
            rs_c = e4.eval_reasoning_suite(model, lm_head, tok, gsm_rows, he_rows, dev, use_cache, f"{mix_name}_catq")
            report["part_a_hybrid"][f"{mix_name}_plus_catq_l100"] = {"n_e8_layers": n_e8, "mean_bpw": round(mean_bpw, 4), **wc_c, **rs_c}
            e4.set_lora_phase(mods, "base")
            e4.save_json_atomic(OUT_JSON, report)

    report["total_elapsed_sec"] = round(time.perf_counter() - t_start, 1)
    report["completed_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    e4.save_json_atomic(OUT_JSON, report)
    print(f"\n=== [{RUN_ID} ALL DONE] in {report['total_elapsed_sec']}s -> {OUT_JSON} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
