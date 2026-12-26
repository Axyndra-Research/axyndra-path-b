"""MOE-E004-CATQ-LORA-KL-PRO6000: Exact Live Online FP8 -> VQ4D CatQ-LoRA Self-Distilled Repair.

Single-load dual-mode Qwen4-35B-A3B-FP8 runner for Colab RTX PRO 6000 Blackwell (95.6 GB):
  - Keeps lossless BF16 dense weights (5.72 GB), CPU-mmap FP8 PLE n-gram table (20.5 GB, 0 GB VRAM),
    untouched FP8 teacher experts (~33.1 GB), and active VQ4D-K64/K32 student experts (~6-7.4 GB)
    simultaneously on GPU for exact online full-vocab (248,320) token-level forward KL distillation.
  - Wraps 220 always-active dense language layers with DualLoRALinear (r=16, alpha=32, ~32.4 MB):
      * 100 attention/GDN projections (q_proj, k_proj, v_proj, o_proj, in_proj_qkv, out_proj)
      * 120 shared_expert projections (gate_proj, up_proj, down_proj)
  - Disjoint FineWeb-Edu (sample-10BT) sequences (zero task-data leakage):
      * Phase A: 50 opt steps x accum=4 x 512t, lr=5e-5, CE on VQ4D (assert task_grads_nonzero == 0)
      * Skip 100 chunks for strict disjointness
      * Phase B: 100 opt steps x accum=4 x 512t, lr=3e-5 cosine, exact online KL(P_FP8 || P_VQ4D+CatQ)
                 (assert cat_grads_nonzero_max == 0)
  - Phase C: single-load sweep lambda in {0.00, 0.50, 0.75, 1.00} on WT2 4x1024 + 8-probe chat NLL & KL vs FP8,
    plus paired GSM8K-15 & HumanEval-10 (max_new=384, enable_thinking=False) on lambda=0.00 vs best lambda*.
  - Exports standalone catalyst-free PEFT adapters (L050, L075, L100) + JSON directly to Drive vault.
"""
from __future__ import annotations

import gc
import json
import math
import random
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoConfig, AutoTokenizer
from transformers.models.qwen4_moe import modeling_qwen4_moe as q4_mod
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextModel

RUN_ID = "MOE-E004-CATQ-LORA-KL-PRO6000"
MODEL_ID = "Qwen/Qwen4-35B-A3B-FP8"
SEED = 20261225
VAULT_DIR = Path("/content/drive/MyDrive/Axyndra_MOE_E004_CatQ")
OUT_JSON = VAULT_DIR / f"{RUN_ID}.json"
FW_CACHE_PT = VAULT_DIR / "fineweb_chunks_512.pt"

EVAL_CANDIDATES = (
    Path("/content/repo/data/eval_suites"),
    Path("/content/axyndra-path-b/data/eval_suites"),
)

CAT_R, CAT_ALPHA = 16, 32.0
TASK_R, TASK_ALPHA = 16, 32.0
ATTN_GDN_SUFFIXES = ("q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "out_proj")
SHARED_EXP_SUFFIXES = ("gate_proj", "up_proj", "down_proj")

TRAIN_SEQ_LEN = 512
PHASE_A_STEPS, PHASE_A_ACCUM, PHASE_A_LR = 50, 4, 5e-5
SKIP_CHUNKS = 100
PHASE_B_STEPS, PHASE_B_ACCUM, PHASE_B_LR = 100, 4, 3e-5
WD = 0.01
GRAD_CLIP = 1.0
KL_CHUNK = 128

WT2_SEQ_LEN, WT2_N_BLOCKS = 1024, 4
LAM_SWEEP = (0.0, 0.5, 0.75, 1.0)
N_GSM, N_HE, MAX_NEW_TOKENS = 15, 10, 384

CONFIGS: list[tuple[str, int, float]] = [
    ("vq4d_k64", 64, 7.0),
    ("vq4d_k32", 32, 5.6),
]

CHAT_PROBES = [
    ("Explain why the sky appears blue in two clear sentences.", "The sky appears blue because molecules in Earth's atmosphere scatter shorter blue wavelengths of sunlight much more strongly than longer red wavelengths, a phenomenon called Rayleigh scattering. When you look up away from the sun, that scattered blue light reaches your eyes from all directions."),
    ("What is the derivative of f(x) = x^3 * sin(x)?", "Using the product rule, f'(x) = 3x^2 * sin(x) + x^3 * cos(x)."),
    ("Write a concise Python function to check if a string is a palindrome.", "def is_palindrome(s: str) -> bool:\n    clean = ''.join(ch.lower() for ch in s if ch.isalnum())\n    return clean == clean[::-1]"),
    ("Summarize the difference between TCP and UDP.", "TCP is connection-oriented and guarantees reliable, ordered delivery through acknowledgments and retransmissions. UDP is connectionless with lower overhead and latency, making it ideal for real-time audio, video, and gaming where occasional packet loss is acceptable."),
    ("Give three practical tips for debugging a flaky unit test.", "First, run the test repeatedly in isolation and under parallel load to distinguish state leakage from timing races. Second, freeze clocks, seeds, and external I/O dependencies. Third, log exact inputs and intermediate states on failure so nondeterministic bugs become reproducible."),
    ("What causes ocean tides on Earth?", "Ocean tides are primarily caused by the gravitational pull of the Moon and, to a lesser extent, the Sun, combined with Earth's rotation. This creates differential gravitational forces that produce tidal bulges on opposite sides of the planet."),
    ("Convert 72 degrees Fahrenheit to Celsius and show the formula.", "Using C = (F - 32) * 5/9, C = (72 - 32) * 5/9 = 40 * 5/9 ≈ 22.22°C."),
    ("Briefly explain what idempotency means in HTTP APIs.", "An HTTP operation is idempotent if making the same request multiple times produces the same server state as making it once. GET, PUT, and DELETE are defined as idempotent, while POST is generally not."),
]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def save_json_atomic(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(path)


def enable_qwen4_safe_fp8_backward() -> bool:
    """Patch Qwen4MoeTextQSAIndexer.forward to avoid Blackwell strideb=0 cuBLAS fault."""
    try:
        if getattr(q4_mod.Qwen4MoeTextQSAIndexer, "_axyndra_bmm_patched", False):
            return True

        def _safe_indexer_forward(self, hidden_states, position_embeddings, attention_mask=None, cache=None, **kwargs):
            if cache is None and "past_key_values" in kwargs:
                cache = kwargs.pop("past_key_values")
            with torch.no_grad():
                batch_size, seq_length, _ = hidden_states.shape
                hidden_shape = (batch_size, seq_length, -1, self.index_head_dim)
                group_size = self.compress_ratio
                tail = cache.get_compression_tail(self.layer_idx) if cache is not None else None
                cos, sin = position_embeddings
                qk = self.index_qk_proj(hidden_states)
                q, k = torch.split(
                    qk, [self.index_n_heads * self.index_head_dim, self.index_kv_heads * self.index_head_dim], dim=-1
                )
                q = q4_mod.apply_rotary_pos_emb(
                    self.q_layernorm(q.reshape(*hidden_shape)), cos=cos, sin=sin, unsqueeze_dim=2
                )
                k = k.reshape(*hidden_shape).squeeze(2)
                rope_dim = cos.shape[-1]
                states = torch.cat((k, cos.expand(batch_size, -1, -1), sin.expand(batch_size, -1, -1)), dim=-1)
                groups, tail = q4_mod.prepare_compression_groups(
                    states, attention_mask, group_size=group_size, tail=tail, **kwargs
                )
                keys, cos_groups, sin_groups = groups.split([self.index_head_dim, rope_dim, rope_dim], dim=-1)
                k = self.k_layernorm(keys.float().mean(dim=2).to(k.dtype))
                k = q4_mod.apply_rotary_pos_emb(
                    k.unsqueeze(2), cos=cos_groups[:, :, 0], sin=sin_groups[:, :, 0], unsqueeze_dim=2
                ).squeeze(2)
                if cache is not None:
                    k = cache.update_compressed_states(
                        k, self.layer_idx, attention_mask, seq_length, group_size=group_size, tail=tail, groups=groups
                    )
                q_2d = q.float().reshape(batch_size, seq_length * self.index_n_heads, self.index_head_dim).contiguous()
                k_t = k.float().transpose(-1, -2).contiguous()
                scores = torch.bmm(q_2d, k_t).reshape(batch_size, seq_length, self.index_n_heads, -1)
                scores = scores.relu().sum(dim=-2) / math.sqrt(self.index_head_dim)
                return q4_mod.select_compression_indices(
                    scores, attention_mask, self.token_budget, group_size=group_size, **kwargs
                )

        q4_mod.Qwen4MoeTextQSAIndexer.forward = _safe_indexer_forward
        q4_mod.Qwen4MoeTextQSAIndexer._axyndra_bmm_patched = True
        return True
    except Exception as e:
        print(f"[WARN] safe_fp8_backward patch skipped: {e}", flush=True)
        return False


def hadamard_matrix(n: int, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    h = torch.tensor([[1.0]], dtype=torch.float32, device=device)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return (h / math.sqrt(float(n))).to(dtype)


def dequant_block_fp8(w_fp8: torch.Tensor, s_inv: torch.Tensor, block: int = 128, out_dtype: torch.dtype = torch.float32) -> torch.Tensor:
    s_exp = s_inv.to(out_dtype).repeat_interleave(block, dim=-2).repeat_interleave(block, dim=-1)
    s_exp = s_exp[..., : w_fp8.shape[-2], : w_fp8.shape[-1]]
    return w_fp8.to(out_dtype) * s_exp


def train_gaussian_vq(dim: int, k: int, dev: torch.device, n_samples: int = 262144, iters: int = 60, seed: int = 42) -> torch.Tensor:
    g = torch.Generator(device=dev)
    g.manual_seed(seed + dim * 1000 + k)
    x = torch.randn((n_samples, dim), generator=g, device=dev, dtype=torch.float32)
    perm = torch.randperm(n_samples, generator=g, device=dev)[:k]
    cb = x[perm].clone()
    x_sq = (x * x).sum(dim=1, keepdim=True)
    for _ in range(iters):
        cb_sq = (cb * cb).sum(dim=1, keepdim=True).T
        d = x_sq + cb_sq - 2.0 * (x @ cb.T)
        idx = d.argmin(dim=1)
        new_cb = torch.zeros_like(cb)
        counts = torch.zeros(k, device=dev, dtype=torch.float32)
        new_cb.index_add_(0, idx, x)
        counts.index_add_(0, idx, torch.ones_like(idx, dtype=torch.float32))
        mask = counts > 0
        new_cb[mask] /= counts[mask].unsqueeze(1)
        if (~mask).any():
            dead = (~mask).nonzero(as_tuple=False).squeeze(-1)
            ridx = torch.randint(0, n_samples, (dead.numel(),), generator=g, device=dev)
            new_cb[dead] = x[ridx]
        cb = new_cb
    cb = cb - cb.mean(dim=0, keepdim=True)
    return cb.contiguous()


def compress_tensor_vq4d(w_rot: torch.Tensor, cb: torch.Tensor, ls_iters: int = 2) -> tuple[torch.Tensor, torch.Tensor, float, float]:
    """Returns (idx_u8 [E, out, in//4], scale_fp8 [E, out, in//256], err_sq, tot_sq)."""
    E, out_d, in_d = w_rot.shape
    assert in_d % 256 == 0
    n_groups = in_d // 256
    flat_g = w_rot.reshape(-1, 256)
    cb_sq = (cb * cb).sum(dim=1).unsqueeze(0)
    all_idx = torch.empty((flat_g.shape[0], 64), dtype=torch.uint8, device=w_rot.device)
    all_sc = torch.empty((flat_g.shape[0],), dtype=torch.float8_e4m3fn, device=w_rot.device)
    err_sq = 0.0
    tot_sq = 0.0
    chunk = 16384
    for s in range(0, flat_g.shape[0], chunk):
        fg = flat_g[s : s + chunk]
        B = fg.shape[0]
        sc = fg.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-12)
        fv = fg.reshape(B * 64, 4)
        idx = None
        qv = None
        for _ in range(ls_iters):
            sc_v = sc.repeat_interleave(64, dim=0)
            scores = cb_sq - 2.0 * ((fv / sc_v) @ cb.T)
            idx = scores.argmin(dim=1)
            qv = cb[idx]
            qg = qv.reshape(B, 256)
            denom = qg.pow(2).sum(dim=-1, keepdim=True).clamp_min(1e-12)
            numer = (fg * qg).sum(dim=-1, keepdim=True)
            sc = (numer / denom).clamp(1e-4, 448.0).to(torch.float8_e4m3fn).float()
        rec = qv.reshape(B, 256) * sc
        err_sq += float((fg - rec).pow(2).sum().item())
        tot_sq += float(fg.pow(2).sum().item())
        all_idx[s : s + chunk] = idx.to(torch.uint8).reshape(B, 64)
        all_sc[s : s + chunk] = sc.squeeze(-1).to(torch.float8_e4m3fn)
    return all_idx.reshape(E, out_d, in_d // 4), all_sc.reshape(E, out_d, n_groups), err_sq, tot_sq


class MmapShardedFP8Embedding(nn.Module):
    """100%-lossless safetensors-mmap CPU FP8 n-gram embedding (0.0 GB GPU VRAM)."""

    def __init__(self, snap: Path, wm: dict[str, str], prefix: str, out_dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        self.out_dtype = out_dtype
        scale_key = f"{prefix}.weight_scale"
        with safe_open(str(snap / wm[scale_key]), framework="pt", device="cpu") as f:
            self.scale = float(f.get_tensor(scale_key).float().item())
        self.shard_offsets: list[int] = [0]
        self.handles: list[Any] = []
        self.slices: list[Any] = []
        self.emb_dim = 0
        shard_idx = 0
        while f"{prefix}.shard_{shard_idx}.weight" in wm:
            k = f"{prefix}.shard_{shard_idx}.weight"
            h = safe_open(str(snap / wm[k]), framework="pt", device="cpu")
            sl = h.get_slice(k)
            shp = sl.get_shape()
            self.handles.append(h)
            self.slices.append(sl)
            self.emb_dim = shp[1]
            self.shard_offsets.append(self.shard_offsets[-1] + shp[0])
            shard_idx += 1
        assert shard_idx > 0
        self.offsets_t = torch.tensor(self.shard_offsets[:-1], dtype=torch.long)
        self.register_buffer("_dummy", torch.empty(1, dtype=out_dtype), persistent=False)

    @property
    def weight(self) -> torch.Tensor:
        return self._dummy

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        orig_dev = ids.device
        orig_shape = ids.shape
        flat = ids.reshape(-1).to("cpu", dtype=torch.long)
        uniq, inv = torch.unique(flat, return_inverse=True)
        out_uniq = torch.empty((uniq.numel(), self.emb_dim), dtype=self.out_dtype, device="cpu")
        s_idx = torch.searchsorted(self.offsets_t, uniq, right=True) - 1
        for si in torch.unique(s_idx).tolist():
            mask = s_idx == si
            local_ids = uniq[mask] - self.shard_offsets[si]
            rows = self.slices[si][local_ids.tolist()]
            out_uniq[mask] = (rows.float() * self.scale).to(self.out_dtype)
        return out_uniq[inv].reshape(*orig_shape, self.emb_dim).to(orig_dev)


class HybridDualModeExperts(nn.Module):
    """Holds untouched FP8 teacher experts (~0.83 GB/L) and active VQ4D student experts simultaneously."""

    def __init__(
        self,
        num_experts: int,
        hidden_dim: int,
        intermediate_dim: int,
        act_fn: Any,
        gu_fp8: torch.Tensor,
        gu_fp8_sc: torch.Tensor,
        dn_fp8: torch.Tensor,
        dn_fp8_sc: torch.Tensor,
        h256_bf16: torch.Tensor,
    ) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.hidden_dim = hidden_dim
        self.intermediate_dim = intermediate_dim
        self.act_fn = act_fn
        self.mode = "fp8"
        self.register_buffer("gu_fp8", gu_fp8, persistent=False)
        self.register_buffer("gu_fp8_sc", gu_fp8_sc, persistent=False)
        self.register_buffer("dn_fp8", dn_fp8, persistent=False)
        self.register_buffer("dn_fp8_sc", dn_fp8_sc, persistent=False)
        self.register_buffer("h256", h256_bf16, persistent=False)
        self.gu_idx: torch.Tensor | None = None
        self.gu_sc: torch.Tensor | None = None
        self.dn_idx: torch.Tensor | None = None
        self.dn_sc: torch.Tensor | None = None
        self.cb_bf16: torch.Tensor | None = None

    def clear_vq4d(self) -> None:
        self.gu_idx = self.gu_sc = self.dn_idx = self.dn_sc = self.cb_bf16 = None

    @torch.no_grad()
    def pack_vq4d(self, cb_f32: torch.Tensor, h256_f32: torch.Tensor, ls_iters: int = 2) -> tuple[float, float]:
        self.clear_vq4d()
        wgu = dequant_block_fp8(self.gu_fp8, self.gu_fp8_sc, block=128, out_dtype=torch.float32)
        wgu_rot = (wgu.reshape(-1, 256) @ h256_f32).reshape(wgu.shape)
        del wgu
        self.gu_idx, self.gu_sc, e1, t1 = compress_tensor_vq4d(wgu_rot, cb_f32, ls_iters=ls_iters)
        del wgu_rot

        wdn = dequant_block_fp8(self.dn_fp8, self.dn_fp8_sc, block=128, out_dtype=torch.float32)
        wdn_rot = (wdn.reshape(-1, 256) @ h256_f32).reshape(wdn.shape)
        del wdn
        self.dn_idx, self.dn_sc, e2, t2 = compress_tensor_vq4d(wdn_rot, cb_f32, ls_iters=ls_iters)
        del wdn_rot

        self.cb_bf16 = cb_f32.to(torch.bfloat16)
        return e1 + e2, t1 + t2

    def _dequant_vq(self, idx_e: torch.Tensor, sc_e: torch.Tensor) -> torch.Tensor:
        out_d = idx_e.shape[0]
        w = self.cb_bf16[idx_e.long()].reshape(out_d, -1)
        sc = sc_e.to(w.dtype).repeat_interleave(256, dim=-1)
        return w * sc

    def _dequant_fp8(self, w_e: torch.Tensor, s_e: torch.Tensor) -> torch.Tensor:
        return dequant_block_fp8(w_e, s_e, block=128, out_dtype=torch.bfloat16)

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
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
                w_gu = self._dequant_vq(self.gu_idx[e], self.gu_sc[e])
                gate, up = F.linear(cur, w_gu).chunk(2, dim=-1)
                act = self.act_fn(gate) * up
                act_in = (act.reshape(-1, 256) @ self.h256).reshape(act.shape)
                w_dn = self._dequant_vq(self.dn_idx[e], self.dn_sc[e])
                out = F.linear(act_in, w_dn)
            else:
                w_gu = self._dequant_fp8(self.gu_fp8[e], self.gu_fp8_sc[e])
                gate, up = F.linear(cur, w_gu).chunk(2, dim=-1)
                act = self.act_fn(gate) * up
                w_dn = self._dequant_fp8(self.dn_fp8[e], self.dn_fp8_sc[e])
                out = F.linear(act, w_dn)
            out = out * top_k_weights[token_idx, top_k_pos, None]
            final = final.index_add(0, token_idx, out.to(final.dtype))
        return final


def set_experts_mode(model: nn.Module, mode: str) -> None:
    for layer in model.layers:
        layer.mlp.experts.mode = mode


class DualLoRALinear(nn.Module):
    def __init__(self, base_layer: nn.Module, cat_r: int, cat_alpha: float, task_r: int, task_alpha: float) -> None:
        super().__init__()
        self.base_layer = base_layer
        for p in self.base_layer.parameters():
            p.requires_grad_(False)
        self.in_features = int(base_layer.in_features)
        self.out_features = int(base_layer.out_features)
        ref_w = getattr(base_layer, "weight", None)
        dev = ref_w.device if ref_w is not None else torch.device("cuda:0")
        dt = torch.bfloat16
        self.cat_r, self.cat_scale = cat_r, cat_alpha / max(1, cat_r)
        self.task_r, self.task_scale = task_r, task_alpha / max(1, task_r)
        self.cat_active = False
        self.task_active = False
        self.transplant_lambda = 1.0
        self.cat_A = nn.Parameter(torch.empty((cat_r, self.in_features), device=dev, dtype=dt))
        self.cat_B = nn.Parameter(torch.zeros((self.out_features, cat_r), device=dev, dtype=dt))
        self.task_A = nn.Parameter(torch.empty((task_r, self.in_features), device=dev, dtype=dt))
        self.task_B = nn.Parameter(torch.zeros((self.out_features, task_r), device=dev, dtype=dt))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.cat_A, a=math.sqrt(5))
        nn.init.zeros_(self.cat_B)
        nn.init.kaiming_uniform_(self.task_A, a=math.sqrt(5))
        nn.init.zeros_(self.task_B)
        for p in (self.cat_A, self.cat_B, self.task_A, self.task_B):
            p.grad = None

    def set_phase(self, phase: str, transplant_lambda: float = 1.0) -> None:
        self.transplant_lambda = float(transplant_lambda)
        if phase == "base":
            self.cat_active = self.task_active = False
            for p in (self.cat_A, self.cat_B, self.task_A, self.task_B):
                p.requires_grad_(False)
        elif phase == "catalyst":
            self.cat_active, self.task_active = True, False
            self.cat_A.requires_grad_(True)
            self.cat_B.requires_grad_(True)
            self.task_A.requires_grad_(False)
            self.task_B.requires_grad_(False)
            self.task_A.grad = None
            self.task_B.grad = None
        elif phase == "task_with_catalyst":
            self.cat_active, self.task_active = True, True
            self.cat_A.requires_grad_(False)
            self.cat_B.requires_grad_(False)
            self.cat_A.grad = None
            self.cat_B.grad = None
            self.task_A.requires_grad_(True)
            self.task_B.requires_grad_(True)
        elif phase == "transplant":
            self.cat_active, self.task_active = False, True
            for p in (self.cat_A, self.cat_B, self.task_A, self.task_B):
                p.requires_grad_(False)
        else:
            raise ValueError(phase)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base_layer(x)
        if self.cat_active:
            xc = x.to(self.cat_A.dtype)
            out = out + (F.linear(F.linear(xc, self.cat_A), self.cat_B) * self.cat_scale).to(out.dtype)
        if self.task_active:
            xt = x.to(self.task_A.dtype)
            sc = self.task_scale * self.transplant_lambda
            out = out + (F.linear(F.linear(xt, self.task_A), self.task_B) * sc).to(out.dtype)
        return out


def inject_dual_lora(model: nn.Module) -> tuple[list[DualLoRALinear], list[str], dict[str, int]]:
    attn_set = set(ATTN_GDN_SUFFIXES)
    se_set = set(SHARED_EXP_SUFFIXES)
    to_wrap: list[tuple[str, nn.Module, str, nn.Module, str]] = []
    for full_name, mod in list(model.named_modules()):
        if not (hasattr(mod, "in_features") and hasattr(mod, "out_features") and getattr(mod, "weight", None) is not None):
            continue
        if not full_name.startswith("layers."):
            continue
        if ".mlp.experts." in full_name:
            continue
        leaf = full_name.rsplit(".", 1)[-1]
        if leaf in attn_set:
            grp = "attn_gdn"
        elif ".mlp.shared_expert." in full_name and leaf in se_set:
            grp = "shared_expert"
        else:
            continue
        parent_name = full_name.rsplit(".", 1)[0]
        parent = model.get_submodule(parent_name)
        to_wrap.append((full_name, parent, leaf, mod, grp))

    mods, names = [], []
    counts = {"attn_gdn": 0, "shared_expert": 0}
    for full_name, parent, leaf, mod, grp in to_wrap:
        dl = DualLoRALinear(mod, CAT_R, CAT_ALPHA, TASK_R, TASK_ALPHA)
        setattr(parent, leaf, dl)
        mods.append(dl)
        names.append(full_name)
        counts[grp] += 1
    print(f"[DUAL-LORA] Wrapped {len(mods)} dense layers: {counts}", flush=True)
    assert len(mods) == 220, f"Expected 220 wrapped dense layers (100 attn/GDN + 120 shared_expert), got {len(mods)} ({counts})"
    return mods, names, counts


def set_lora_phase(mods: list[DualLoRALinear], phase: str, lam: float = 1.0) -> None:
    for m in mods:
        m.set_phase(phase, transplant_lambda=lam)


def grad_nonzero_count(mods: list[DualLoRALinear], branch: str) -> int:
    cnt = 0
    for m in mods:
        ps = (m.cat_A, m.cat_B) if branch == "cat" else (m.task_A, m.task_B)
        for p in ps:
            if p.grad is not None and float(p.grad.detach().abs().max().item()) > 0.0:
                cnt += 1
    return cnt


def export_peft_adapter(mods: list[DualLoRALinear], names: list[str], lam: float, out_dir: Path) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, torch.Tensor] = {}
    sqrt_lam = math.sqrt(max(0.0, lam))
    for name, m in zip(names, mods):
        prefix = f"base_model.model.model.language_model.{name}"
        tensors[f"{prefix}.lora_A.weight"] = (m.task_A.detach().float() * sqrt_lam).to(torch.bfloat16).cpu().contiguous()
        tensors[f"{prefix}.lora_B.weight"] = (m.task_B.detach().float() * sqrt_lam).to(torch.bfloat16).cpu().contiguous()
    save_file(tensors, str(out_dir / "adapter_model.safetensors"))
    cfg = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "base_model_name_or_path": MODEL_ID,
        "r": TASK_R,
        "lora_alpha": TASK_ALPHA,
        "lora_dropout": 0.0,
        "target_modules": sorted(set(ATTN_GDN_SUFFIXES) | set(SHARED_EXP_SUFFIXES)),
        "bias": "none",
        "axyndra_scale_lambda": lam,
        "axyndra_run_id": RUN_ID,
    }
    (out_dir / "adapter_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return sum(t.numel() * t.element_size() for t in tensors.values())


def load_text_skeleton(snap: Path, dev: torch.device, wm: dict[str, str]) -> tuple[nn.Module, nn.Linear, int]:
    cfg = AutoConfig.from_pretrained(str(snap), trust_remote_code=True)
    text_cfg = cfg.text_config
    text_cfg._attn_implementation = "sdpa"
    with torch.device("meta"):
        model = Qwen4MoeTextModel(text_cfg)
        lm_head = nn.Linear(text_cfg.hidden_size, text_cfg.vocab_size, bias=False)

    shards = sorted(set(wm.values()))
    n_loaded = 0
    param_map = dict(model.named_parameters())
    buf_map = dict(model.named_buffers())
    for sh in shards:
        with safe_open(str(snap / sh), framework="pt", device="cpu") as f:
            for k in f.keys():
                if ".mlp.experts." in k or "visual" in k or "vision" in k or "ngram_embedding" in k:
                    continue
                if k == "lm_head.weight":
                    lm_head.weight = nn.Parameter(f.get_tensor(k).to(device=dev, dtype=torch.bfloat16), requires_grad=False)
                    n_loaded += 1
                    continue
                if k.startswith("model.language_model."):
                    rel = k[len("model.language_model.") :]
                    t = f.get_tensor(k)
                    if rel in param_map:
                        parent_n, leaf = rel.rsplit(".", 1) if "." in rel else ("", rel)
                        parent = model.get_submodule(parent_n) if parent_n else model
                        setattr(parent, leaf, nn.Parameter(t.to(device=dev, dtype=torch.bfloat16), requires_grad=False))
                        n_loaded += 1
                    elif rel in buf_map:
                        parent_n, leaf = rel.rsplit(".", 1) if "." in rel else ("", rel)
                        parent = model.get_submodule(parent_n) if parent_n else model
                        parent.register_buffer(leaf, t.to(device=dev))
                        n_loaded += 1

    n_ple = 0
    for m_name, mod in model.named_modules():
        if hasattr(mod, "ngram_embedding") and hasattr(mod, "layer_multipliers"):
            mod.register_buffer(
                "layer_multipliers",
                q4_mod._build_layer_multipliers(mod.unigram_vocab_size, mod.ngram_size, mod.ple_layer_index, mod.seed).to(dev),
            )
            mod.register_buffer("ngram_heads_vocab_sizes", torch.tensor(mod.head_vocab_sizes, dtype=torch.long, device=dev))
            mod.register_buffer("ngram_heads_offsets", torch.tensor(mod.head_offsets, dtype=torch.long, device=dev))
            prefix = f"model.language_model.{m_name}.ngram_embedding"
            mod.ngram_embedding = MmapShardedFP8Embedding(snap, wm, prefix, out_dtype=torch.bfloat16)
            n_ple += 1
            print(f"[MOE-E004] Attached CPU-mmap PLE at {m_name} ({len(mod.ngram_embedding.slices)} shards)", flush=True)
    assert n_ple >= 1
    if hasattr(model, "rotary_emb") and model.rotary_emb.inv_freq.device.type == "meta":
        model.rotary_emb = q4_mod.Qwen4MoeTextRotaryEmbedding(config=text_cfg).to(dev)
    meta_left = [n for n, p in model.named_parameters() if p.device.type == "meta" and ".mlp.experts." not in n]
    if meta_left:
        raise RuntimeError(f"Unpopulated meta params ({len(meta_left)}): {meta_left[:10]}")
    model.eval()
    lm_head.eval()
    return model, lm_head, n_loaded


def attach_hybrid_fp8_experts(snap: Path, model: nn.Module, wm: dict[str, str], dev: torch.device, h256_bf16: torch.Tensor) -> None:
    t0 = time.perf_counter()
    n_layers = len(model.layers)
    for L in range(n_layers):
        layer = model.layers[L]
        old_exp = layer.mlp.experts
        num_e = old_exp.num_experts

        def load_proj_fp8(proj: str) -> tuple[torch.Tensor, torch.Tensor]:
            shards = sorted({
                wm[f"model.language_model.layers.{L}.mlp.experts.{e}.{proj}.weight"] for e in range(num_e)
            } | {
                wm[f"model.language_model.layers.{L}.mlp.experts.{e}.{proj}.weight_scale_inv"] for e in range(num_e)
            })
            handles = {sh: safe_open(str(snap / sh), framework="pt", device="cpu") for sh in shards}
            ws, ss = [], []
            for e in range(num_e):
                kw = f"model.language_model.layers.{L}.mlp.experts.{e}.{proj}.weight"
                ks = f"model.language_model.layers.{L}.mlp.experts.{e}.{proj}.weight_scale_inv"
                ws.append(handles[wm[kw]].get_tensor(kw).to(dev))
                ss.append(handles[wm[ks]].get_tensor(ks).to(dev))
            return torch.stack(ws, dim=0), torch.stack(ss, dim=0)

        wg, sg = load_proj_fp8("gate_proj")
        wu, su = load_proj_fp8("up_proj")
        gu_fp8 = torch.cat([wg, wu], dim=1).contiguous()
        gu_sc = torch.cat([sg, su], dim=1).contiguous()
        del wg, wu, sg, su
        dn_fp8, dn_sc = load_proj_fp8("down_proj")
        layer.mlp.experts = HybridDualModeExperts(
            num_experts=num_e,
            hidden_dim=old_exp.hidden_dim,
            intermediate_dim=old_exp.intermediate_dim,
            act_fn=old_exp.act_fn,
            gu_fp8=gu_fp8,
            gu_fp8_sc=gu_sc,
            dn_fp8=dn_fp8.contiguous(),
            dn_fp8_sc=dn_sc.contiguous(),
            h256_bf16=h256_bf16,
        )
        del old_exp
        if (L + 1) % 10 == 0:
            print(f"  [FP8 LOAD] {L+1}/{n_layers} layers | alloc={torch.cuda.memory_allocated(0)/1e9:.2f} GB", flush=True)
    print(f"[FP8 LOAD OK] All {n_layers} layers resident on GPU in {time.perf_counter()-t0:.1f}s ({torch.cuda.memory_allocated(0)/1e9:.2f} GB)", flush=True)


def load_disjoint_fineweb_chunks(tok: Any) -> tuple[list[list[int]], list[list[int]]]:
    n_a = PHASE_A_STEPS * PHASE_A_ACCUM
    n_b = PHASE_B_STEPS * PHASE_B_ACCUM
    if FW_CACHE_PT.exists():
        data = torch.load(str(FW_CACHE_PT), map_location="cpu")
        if len(data["phase_a"]) == n_a and len(data["phase_b"]) == n_b:
            print(f"[DATA CACHE] Loaded {n_a}+{n_b} FineWeb-Edu chunks from {FW_CACHE_PT}", flush=True)
            return data["phase_a"], data["phase_b"]

    total_need = n_a + SKIP_CHUNKS + n_b
    print(f"[DATA STREAM] Streaming {total_need} x {TRAIN_SEQ_LEN}t chunks from HuggingFaceFW/fineweb-edu...", flush=True)
    ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    buf: list[int] = []
    chunks: list[list[int]] = []
    eos = tok.eos_token_id
    for row in ds:
        txt = row.get("text", "")
        if len(txt) < 200:
            continue
        ids = tok(txt, add_special_tokens=False)["input_ids"]
        buf.extend(ids)
        if eos is not None:
            buf.append(int(eos))
        while len(buf) >= TRAIN_SEQ_LEN and len(chunks) < total_need:
            chunks.append(buf[:TRAIN_SEQ_LEN])
            buf = buf[TRAIN_SEQ_LEN:]
        if len(chunks) >= total_need:
            break
    assert len(chunks) == total_need, f"Got only {len(chunks)}/{total_need} FineWeb chunks"
    phase_a = chunks[:n_a]
    phase_b = chunks[n_a + SKIP_CHUNKS : total_need]
    VAULT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({"phase_a": phase_a, "phase_b": phase_b}, str(FW_CACHE_PT))
    print(f"[DATA STREAM OK] Saved {n_a}+{n_b} disjoint chunks (skipped {SKIP_CHUNKS}) -> {FW_CACHE_PT}", flush=True)
    return phase_a, phase_b


def build_wt2_blocks(tok: Any, n_blocks: int = WT2_N_BLOCKS, seq_len: int = WT2_SEQ_LEN) -> list[torch.Tensor]:
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    txt = "\n\n".join(x["text"] for x in ds if x["text"].strip())
    ids = tok(txt, return_tensors="pt", add_special_tokens=False).input_ids[0]
    return [ids[i * seq_len : (i + 1) * seq_len] for i in range(n_blocks)]


def format_chat(tok: Any, user_msg: str) -> str:
    try:
        return tok.apply_chat_template(
            [{"role": "user", "content": user_msg}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        return tok.apply_chat_template(
            [{"role": "user", "content": user_msg}],
            tokenize=False,
            add_generation_prompt=True,
        )


def chunked_ce_backward(model: nn.Module, lm_head: nn.Linear, ids: torch.Tensor, accum_steps: int, chunk: int = KL_CHUNK) -> float:
    out = model(input_ids=ids, use_cache=False)
    h = out.last_hidden_state[:, :-1, :].reshape(-1, out.last_hidden_state.shape[-1])
    tgt = ids[:, 1:].reshape(-1)
    T = tgt.numel()
    h_leaf = h.detach().requires_grad_(True)
    tot_loss = 0.0
    for s in range(0, T, chunk):
        e = min(s + chunk, T)
        logits = lm_head(h_leaf[s:e]).float()
        loss_c = F.cross_entropy(logits, tgt[s:e], reduction="sum") / float(T * accum_steps)
        loss_c.backward()
        tot_loss += float(loss_c.detach().item()) * accum_steps
    h.backward(h_leaf.grad)
    return tot_loss


def chunked_online_kl_backward(
    model: nn.Module,
    lm_head: nn.Linear,
    mods: list[DualLoRALinear],
    ids: torch.Tensor,
    accum_steps: int,
    chunk: int = KL_CHUNK,
) -> float:
    # 1. Exact untouched FP8 teacher hidden states (no grad, eval mode skips checkpointing)
    model.eval()
    set_experts_mode(model, "fp8")
    set_lora_phase(mods, "base")
    with torch.no_grad():
        h_t = model(input_ids=ids, use_cache=False).last_hidden_state[:, :-1, :].detach()
        h_t_flat = h_t.reshape(-1, h_t.shape[-1])

    # 2. Student forward on VQ4D + frozen Catalyst + trainable Task LoRA
    model.train()
    set_experts_mode(model, "vq4d")
    set_lora_phase(mods, "task_with_catalyst")
    h_s = model(input_ids=ids, use_cache=False).last_hidden_state[:, :-1, :]
    h_s_flat = h_s.reshape(-1, h_s.shape[-1])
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


@torch.no_grad()
def eval_wt2_and_chat(
    model: nn.Module,
    lm_head: nn.Linear,
    tok: Any,
    wt2_blocks: list[torch.Tensor],
    dev: torch.device,
    fp8_chat_lp: list[torch.Tensor] | None = None,
) -> tuple[dict[str, Any], list[torch.Tensor]]:
    model.eval()
    tot_nll, tot_tok = 0.0, 0
    for b in wt2_blocks:
        ids = b.unsqueeze(0).to(dev)
        h = model(input_ids=ids, use_cache=False).last_hidden_state[:, :-1, :]
        hf = h.reshape(-1, h.shape[-1])
        tgt = ids[:, 1:].reshape(-1)
        for s in range(0, tgt.numel(), 256):
            logits = lm_head(hf[s : s + 256]).float()
            tot_nll += F.cross_entropy(logits, tgt[s : s + 256], reduction="sum").item()
            tot_tok += tgt[s : s + 256].numel()
    wt2_nll = tot_nll / max(1, tot_tok)
    wt2_ppl = math.exp(min(20.0, wt2_nll))

    chat_nll_sum, chat_tok_sum = 0.0, 0
    kl_sum, kl_tok_sum = 0.0, 0
    new_lp: list[torch.Tensor] = []
    for i, (u_msg, a_msg) in enumerate(CHAT_PROBES):
        p_txt = format_chat(tok, u_msg)
        p_ids = tok(p_txt, add_special_tokens=False)["input_ids"]
        a_ids = tok(a_msg, add_special_tokens=False)["input_ids"]
        full = torch.tensor([p_ids + a_ids], dtype=torch.long, device=dev)
        h = model(input_ids=full, use_cache=False).last_hidden_state[0, len(p_ids) - 1 : len(p_ids) - 1 + len(a_ids), :]
        logits = lm_head(h).float()
        tgt = torch.tensor(a_ids, dtype=torch.long, device=dev)
        lp = F.log_softmax(logits, dim=-1)
        chat_nll_sum += F.nll_loss(lp, tgt, reduction="sum").item()
        chat_tok_sum += tgt.numel()
        if fp8_chat_lp is None:
            new_lp.append(lp.cpu().to(torch.float16))
        else:
            ref_lp = fp8_chat_lp[i].to(dev, dtype=torch.float32)
            kl_sum += float((ref_lp.exp() * (ref_lp - lp)).sum(dim=-1).sum().item())
            kl_tok_sum += tgt.numel()

    res = {
        "wt2_nll": round(wt2_nll, 5),
        "wt2_ppl": round(wt2_ppl, 4),
        "chat_nll": round(chat_nll_sum / max(1, chat_tok_sum), 5),
        "chat_kl_vs_fp8": round(kl_sum / max(1, kl_tok_sum), 5) if fp8_chat_lp is not None else 0.0,
    }
    return res, new_lp


@torch.no_grad()
def greedy_generate(model: nn.Module, lm_head: nn.Linear, tok: Any, prompt_text: str, dev: torch.device, max_new: int = MAX_NEW_TOKENS, use_cache: bool = True) -> tuple[str, int]:
    ids = tok(prompt_text, return_tensors="pt", add_special_tokens=False).input_ids.to(dev)
    eos_ids = set()
    if tok.eos_token_id is not None:
        eos_ids.add(int(tok.eos_token_id))
    for tok_s in ("<|im_end|>", "<|endoftext|>"):
        tid = tok.convert_tokens_to_ids(tok_s)
        if isinstance(tid, int) and tid >= 0:
            eos_ids.add(tid)
    gen: list[int] = []
    if use_cache:
        out = model(input_ids=ids, use_cache=True)
        cache = out.past_key_values if hasattr(out, "past_key_values") and out.past_key_values is not None else getattr(out, "cache", None)
        nxt = lm_head(out.last_hidden_state[:, -1:, :]).argmax(dim=-1)
        for _ in range(max_new):
            t_val = int(nxt.item())
            if t_val in eos_ids:
                break
            gen.append(t_val)
            out = model(input_ids=nxt, cache=cache, use_cache=True) if cache is not None else model(input_ids=torch.cat([ids, torch.tensor([gen], device=dev)], dim=1), use_cache=False)
            if cache is not None:
                cache = out.past_key_values if hasattr(out, "past_key_values") and out.past_key_values is not None else getattr(out, "cache", cache)
            nxt = lm_head(out.last_hidden_state[:, -1:, :]).argmax(dim=-1)
    else:
        cur = ids
        for _ in range(max_new):
            h = model(input_ids=cur, use_cache=False).last_hidden_state[:, -1:, :]
            nxt = lm_head(h).argmax(dim=-1)
            t_val = int(nxt.item())
            if t_val in eos_ids:
                break
            gen.append(t_val)
            cur = torch.cat([cur, nxt], dim=1)
    return tok.decode(gen, skip_special_tokens=True), len(gen)


@torch.no_grad()
def verify_kv_cache_equiv(model: nn.Module, lm_head: nn.Linear, tok: Any, dev: torch.device) -> bool:
    p = "What is 17 + 25? Answer briefly."
    try:
        t_c, _ = greedy_generate(model, lm_head, tok, p, dev, max_new=12, use_cache=True)
        t_u, _ = greedy_generate(model, lm_head, tok, p, dev, max_new=12, use_cache=False)
        ok = t_c == t_u
        print(f"[CACHE CHECK] match={ok} | cached={t_c!r}", flush=True)
        return ok
    except Exception as e:
        print(f"[CACHE CHECK] fallback uncached ({type(e).__name__}: {e})", flush=True)
        return False


def extract_num(text: str) -> str | None:
    for pat in (
        r"####\s*(-?[\d,]+(?:\.\d+)?)",
        r"\\boxed\{\s*\$?(-?[\d,]+(?:\.\d+)?)\$?\s*\}",
        r"-?\d+(?:,\d{3})*(?:\.\d+)?",
    ):
        ms = re.findall(pat, text)
        if ms:
            return ms[-1].replace(",", "").rstrip(".")
    return None


def nums_equal(pred: str | None, gold: str | None) -> bool:
    if pred is None or gold is None:
        return False
    try:
        return abs(float(pred) - float(gold)) < 1e-4
    except ValueError:
        return pred.strip() == gold.strip()


def extract_python_code(prompt: str, completion: str, entry_point: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*(.*?)```", completion, flags=re.S | re.I)
    code = max(blocks, key=len) if blocks else completion
    if f"def {entry_point}" in code:
        return code
    return prompt + code


def run_humaneval_test(full_code: str, test_src: str, entry_point: str, timeout: float = 5.0) -> bool:
    prog = f"{full_code}\n\n{test_src}\n\ncheck({entry_point})\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(prog)
        tpath = Path(tf.name)
    try:
        res = subprocess.run([sys.executable, str(tpath)], capture_output=True, text=True, timeout=timeout)
        return res.returncode == 0
    except Exception:
        return False
    finally:
        try:
            tpath.unlink(missing_ok=True)
        except Exception:
            pass


def eval_reasoning_suite(
    model: nn.Module,
    lm_head: nn.Linear,
    tok: Any,
    gsm_rows: list[dict[str, Any]],
    he_rows: list[dict[str, Any]],
    dev: torch.device,
    use_cache: bool,
    tag: str,
) -> dict[str, Any]:
    model.eval()
    t0 = time.perf_counter()
    gsm_pass = gsm_toks = 0
    gsm_items = []
    for r in gsm_rows:
        p = format_chat(tok, f"Solve this math problem concisely step by step and end with `#### <number>`:\n\n{r['problem']}")
        out, nt = greedy_generate(model, lm_head, tok, p, dev, max_new=MAX_NEW_TOKENS, use_cache=use_cache)
        gold = extract_num(str(r["answer"]))
        pred = extract_num(out)
        ok = nums_equal(pred, gold)
        gsm_pass += int(ok)
        gsm_toks += nt
        gsm_items.append({"id": r["id"], "ok": ok, "gold": gold, "pred": pred, "tokens": nt})

    he_pass = he_toks = 0
    he_items = []
    for r in he_rows:
        p = format_chat(tok, f"Complete the following Python function. Output only a single ```python``` code block containing the complete function.\n\n```python\n{r['prompt']}```")
        out, nt = greedy_generate(model, lm_head, tok, p, dev, max_new=MAX_NEW_TOKENS, use_cache=use_cache)
        code = extract_python_code(r["prompt"], out, r["entry_point"])
        ok = run_humaneval_test(code, r["test"], r["entry_point"])
        he_pass += int(ok)
        he_toks += nt
        he_items.append({"id": r["id"], "ok": ok, "tokens": nt})

    dt = round(time.perf_counter() - t0, 1)
    print(f"  [REASON {tag}] GSM8K={gsm_pass}/{len(gsm_rows)} ({gsm_toks/len(gsm_rows):.1f}t) | HE={he_pass}/{len(he_rows)} ({he_toks/len(he_rows):.1f}t) | {dt}s", flush=True)
    return {
        "gsm8k_pass": gsm_pass,
        "gsm8k_n": len(gsm_rows),
        "gsm8k_mean_tok": round(gsm_toks / max(1, len(gsm_rows)), 1),
        "humaneval_pass": he_pass,
        "humaneval_n": len(he_rows),
        "humaneval_mean_tok": round(he_toks / max(1, len(he_rows)), 1),
        "elapsed_sec": dt,
        "gsm8k_items": gsm_items,
        "humaneval_items": he_items,
    }


def cosine_lr(step: int, total: int, peak_lr: float, warmup: int = 5) -> float:
    if step < warmup:
        return peak_lr * float(step + 1) / float(max(1, warmup))
    prog = float(step - warmup) / float(max(1, total - warmup))
    return peak_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))


def find_eval_dir() -> Path:
    for cand in EVAL_CANDIDATES:
        if (cand / "gsm8k_dev.json").exists() and (cand / "humaneval_dev.json").exists():
            return cand
    raise FileNotFoundError(f"Could not locate eval_suites in {EVAL_CANDIDATES}")


def main() -> int:
    t0 = time.perf_counter()
    seed_everything(SEED)
    assert torch.cuda.is_available()
    gpu = torch.cuda.get_device_name(0)
    dev = torch.device("cuda:0")
    print(f"=== {RUN_ID} | GPU={gpu} ===", flush=True)
    VAULT_DIR.mkdir(parents=True, exist_ok=True)
    enable_qwen4_safe_fp8_backward()

    snap = Path(snapshot_download(MODEL_ID))
    wm = json.loads((snap / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    tok = AutoTokenizer.from_pretrained(str(snap), trust_remote_code=True)
    eval_dir = find_eval_dir()
    gsm_rows = json.loads((eval_dir / "gsm8k_dev.json").read_text(encoding="utf-8"))[:N_GSM]
    he_rows = json.loads((eval_dir / "humaneval_dev.json").read_text(encoding="utf-8"))[:N_HE]
    wt2_blocks = build_wt2_blocks(tok)
    phase_a_chunks, phase_b_chunks = load_disjoint_fineweb_chunks(tok)

    h256_f32 = hadamard_matrix(256, dev, torch.float32)
    h256_bf16 = h256_f32.to(torch.bfloat16)

    model, lm_head, n_loaded = load_text_skeleton(snap, dev, wm)
    attach_hybrid_fp8_experts(snap, model, wm, dev, h256_bf16)
    mods, names, lora_counts = inject_dual_lora(model)
    n_lora_params = sum(p.numel() for m in mods for p in (m.task_A, m.task_B))
    print(f"[MODEL READY] skeleton={n_loaded} | task_lora_params={n_lora_params:,} ({n_lora_params*2/1e6:.2f} MB BF16) | alloc={torch.cuda.memory_allocated(0)/1e9:.2f} GB", flush=True)

    # Control 0: Exact FP8 Teacher Anchor
    set_experts_mode(model, "fp8")
    set_lora_phase(mods, "base")
    use_cache = verify_kv_cache_equiv(model, lm_head, tok, dev)
    fp8_anchor, fp8_chat_lp = eval_wt2_and_chat(model, lm_head, tok, wt2_blocks, dev, fp8_chat_lp=None)
    print(f"[CONTROL 0 FP8] WT2={fp8_anchor['wt2_ppl']:.4f} (NLL={fp8_anchor['wt2_nll']:.5f}) | chat={fp8_anchor['chat_nll']:.5f}", flush=True)

    report: dict[str, Any] = {
        "run_id": RUN_ID,
        "model": MODEL_ID,
        "gpu": gpu,
        "seed": SEED,
        "wrapped_layers": lora_counts,
        "wrapped_total": len(mods),
        "task_lora_params": n_lora_params,
        "hyperparams": {
            "cat_r": CAT_R, "cat_alpha": CAT_ALPHA,
            "task_r": TASK_R, "task_alpha": TASK_ALPHA,
            "train_seq_len": TRAIN_SEQ_LEN,
            "phase_a_steps": PHASE_A_STEPS, "phase_a_accum": PHASE_A_ACCUM, "phase_a_lr": PHASE_A_LR,
            "skip_chunks": SKIP_CHUNKS,
            "phase_b_steps": PHASE_B_STEPS, "phase_b_accum": PHASE_B_ACCUM, "phase_b_lr": PHASE_B_LR,
            "kl_chunk": KL_CHUNK, "lam_sweep": list(LAM_SWEEP),
        },
        "fp8_anchor": fp8_anchor,
        "use_cache": use_cache,
        "configs": {},
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    save_json_atomic(OUT_JSON, report)

    for cfg_name, k_vq, min_snr in CONFIGS:
        tc = time.perf_counter()
        print(f"\n==================== [{cfg_name.upper()} | K={k_vq}] ====================", flush=True)
        for m in mods:
            m.reset_parameters()
        cb_f32 = train_gaussian_vq(4, k_vq, dev, n_samples=262144, iters=60, seed=42)
        tot_err = tot_sq = 0.0
        for L, layer in enumerate(model.layers):
            e_l, t_l = layer.mlp.experts.pack_vq4d(cb_f32, h256_f32, ls_iters=2)
            tot_err += e_l
            tot_sq += t_l
        torch.cuda.empty_cache()
        snr_db = round(10.0 * math.log10(max(1e-12, tot_sq) / max(1e-12, tot_err)), 3)
        print(f"[{cfg_name}] Packed 40L VQ4D-K{k_vq} | SNR={snr_db:.3f} dB | alloc={torch.cuda.memory_allocated(0)/1e9:.2f} GB", flush=True)
        assert snr_db >= min_snr, f"{cfg_name} SNR {snr_db} < {min_snr}"

        # Zero-shot lambda=0.00 baseline
        set_experts_mode(model, "vq4d")
        set_lora_phase(mods, "base")
        zs_ret, _ = eval_wt2_and_chat(model, lm_head, tok, wt2_blocks, dev, fp8_chat_lp=fp8_chat_lp)
        zs_reason = eval_reasoning_suite(model, lm_head, tok, gsm_rows, he_rows, dev, use_cache, f"{cfg_name}_L000")
        print(f"[{cfg_name} ZERO-SHOT] WT2={zs_ret['wt2_ppl']:.4f} | chat={zs_ret['chat_nll']:.5f} | KL={zs_ret['chat_kl_vs_fp8']:.5f}", flush=True)

        cfg_rec: dict[str, Any] = {
            "k": k_vq,
            "snr_db": snr_db,
            "zero_shot": {**zs_ret, **zs_reason},
            "phase_a": {},
            "phase_b": {},
            "sweep": {},
            "reasoning_evals": {},
            "exports": {},
        }
        report["configs"][cfg_name] = cfg_rec
        save_json_atomic(OUT_JSON, report)

        # Enable grad checkpointing for training
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

        # Phase A: Catalyst CE on VQ4D
        t_a = time.perf_counter()
        model.train()
        set_experts_mode(model, "vq4d")
        set_lora_phase(mods, "catalyst")
        cat_params = [p for m in mods for p in (m.cat_A, m.cat_B)]
        opt_a = torch.optim.AdamW(cat_params, lr=PHASE_A_LR, weight_decay=WD)
        a_losses: list[float] = []
        task_grads_nz_max = 0
        cat_grads_nz_last = 0
        for step in range(PHASE_A_STEPS):
            lr_s = cosine_lr(step, PHASE_A_STEPS, PHASE_A_LR, warmup=5)
            for pg in opt_a.param_groups:
                pg["lr"] = lr_s
            opt_a.zero_grad(set_to_none=True)
            step_loss = 0.0
            for j in range(PHASE_A_ACCUM):
                ids = torch.tensor([phase_a_chunks[step * PHASE_A_ACCUM + j]], dtype=torch.long, device=dev)
                step_loss += chunked_ce_backward(model, lm_head, ids, PHASE_A_ACCUM)
            task_grads_nz_max = max(task_grads_nz_max, grad_nonzero_count(mods, "task"))
            cat_grads_nz_last = grad_nonzero_count(mods, "cat")
            torch.nn.utils.clip_grad_norm_(cat_params, GRAD_CLIP)
            opt_a.step()
            a_losses.append(step_loss / PHASE_A_ACCUM)
            if (step + 1) % 10 == 0 or step == 0:
                print(f"  [{cfg_name} Phase A] {step+1}/{PHASE_A_STEPS} | CE={a_losses[-1]:.4f} | lr={lr_s:.2e} | task_nz={task_grads_nz_max} cat_nz={cat_grads_nz_last}", flush=True)
        assert task_grads_nz_max == 0, f"Phase A leaked grad to task branch: {task_grads_nz_max}"
        assert cat_grads_nz_last > 0, "Phase A had zero catalyst grads!"
        del opt_a
        cfg_rec["phase_a"] = {
            "loss_start": round(a_losses[0], 5),
            "loss_end": round(a_losses[-1], 5),
            "task_grads_nonzero": task_grads_nz_max,
            "cat_grads_nonzero": cat_grads_nz_last,
            "elapsed_sec": round(time.perf_counter() - t_a, 1),
        }

        # Clear stale catalyst grads before Phase B
        for m in mods:
            m.cat_A.grad = None
            m.cat_B.grad = None

        # Phase B: Exact Live Online KL(P_FP8 || P_VQ4D + CatQ-LoRA)
        t_b = time.perf_counter()
        set_lora_phase(mods, "task_with_catalyst")
        task_params = [p for m in mods for p in (m.task_A, m.task_B)]
        opt_b = torch.optim.AdamW(task_params, lr=PHASE_B_LR, weight_decay=WD)
        b_kls: list[float] = []
        cat_grads_nz_max = 0
        task_grads_nz_last = 0
        for step in range(PHASE_B_STEPS):
            lr_s = cosine_lr(step, PHASE_B_STEPS, PHASE_B_LR, warmup=8)
            for pg in opt_b.param_groups:
                pg["lr"] = lr_s
            opt_b.zero_grad(set_to_none=True)
            step_kl = 0.0
            for j in range(PHASE_B_ACCUM):
                ids = torch.tensor([phase_b_chunks[step * PHASE_B_ACCUM + j]], dtype=torch.long, device=dev)
                step_kl += chunked_online_kl_backward(model, lm_head, mods, ids, PHASE_B_ACCUM)
            cat_grads_nz_max = max(cat_grads_nz_max, grad_nonzero_count(mods, "cat"))
            task_grads_nz_last = grad_nonzero_count(mods, "task")
            torch.nn.utils.clip_grad_norm_(task_params, GRAD_CLIP)
            opt_b.step()
            b_kls.append(step_kl / PHASE_B_ACCUM)
            if (step + 1) % 10 == 0 or step == 0:
                print(f"  [{cfg_name} Phase B] {step+1}/{PHASE_B_STEPS} | KL={b_kls[-1]:.5f} | lr={lr_s:.2e} | cat_nz={cat_grads_nz_max} task_nz={task_grads_nz_last} | peak={torch.cuda.max_memory_allocated(0)/1e9:.1f}G", flush=True)
        assert cat_grads_nz_max == 0, f"Phase B leaked grad to catalyst branch: {cat_grads_nz_max}"
        assert task_grads_nz_last > 0, "Phase B had zero task grads!"
        del opt_b
        cfg_rec["phase_b"] = {
            "kl_start": round(b_kls[0], 5),
            "kl_end": round(b_kls[-1], 5),
            "cat_grads_nonzero_max": cat_grads_nz_max,
            "task_grads_nonzero": task_grads_nz_last,
            "peak_vram_gb": round(torch.cuda.max_memory_allocated(0) / 1e9, 2),
            "elapsed_sec": round(time.perf_counter() - t_b, 1),
        }

        # Disable grad checkpointing for Phase C eval + generation
        model.gradient_checkpointing_disable()
        model.eval()
        set_experts_mode(model, "vq4d")

        # Phase C: Single-load lambda sweep
        best_lam, best_ppl = 0.0, float("inf")
        for lam in LAM_SWEEP:
            if lam == 0.0:
                set_lora_phase(mods, "base")
                sw = zs_ret
            else:
                set_lora_phase(mods, "transplant", lam=lam)
                sw, _ = eval_wt2_and_chat(model, lm_head, tok, wt2_blocks, dev, fp8_chat_lp=fp8_chat_lp)
            sw["wt2_delta_vs_zs"] = round(sw["wt2_ppl"] - zs_ret["wt2_ppl"], 4)
            cfg_rec["sweep"][f"{lam:.2f}"] = sw
            print(f"  [{cfg_name} SWEEP lam={lam:.2f}] WT2={sw['wt2_ppl']:.4f} ({sw['wt2_delta_vs_zs']:+.4f}) | chat={sw['chat_nll']:.5f} | KL={sw['chat_kl_vs_fp8']:.5f}", flush=True)
            if lam > 0.0 and sw["wt2_ppl"] < best_ppl:
                best_ppl = sw["wt2_ppl"]
                best_lam = lam
        cfg_rec["best_lambda"] = best_lam

        # Paired GSM8K-15 + HumanEval-10 on best_lam (and 1.00 if distinct)
        eval_lams = [best_lam] + ([1.0] if best_lam != 1.0 else [])
        for lam in eval_lams:
            set_lora_phase(mods, "transplant", lam=lam)
            cfg_rec["reasoning_evals"][f"{lam:.2f}"] = eval_reasoning_suite(
                model, lm_head, tok, gsm_rows, he_rows, dev, use_cache, f"{cfg_name}_L{int(round(lam*100)):03d}"
            )

        # Export standalone catalyst-free PEFT adapters (L050, L075, L100)
        for lam in (0.5, 0.75, 1.0):
            tag = f"{cfg_name}_L{int(round(lam*100)):03d}"
            n_bytes = export_peft_adapter(mods, names, lam, VAULT_DIR / tag)
            cfg_rec["exports"][tag] = {"bytes": n_bytes, "path": str(VAULT_DIR / tag)}
            print(f"  [EXPORT] {tag} ({n_bytes/1e6:.2f} MB) -> {VAULT_DIR / tag}", flush=True)

        cfg_rec["elapsed_sec"] = round(time.perf_counter() - tc, 1)
        save_json_atomic(OUT_JSON, report)
        for layer in model.layers:
            layer.mlp.experts.clear_vq4d()
        gc.collect()
        torch.cuda.empty_cache()

    report["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    report["completed_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    save_json_atomic(OUT_JSON, report)
    print(f"\n=== {RUN_ID} ALL DONE ({report['elapsed_sec']}s) -> {OUT_JSON} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
