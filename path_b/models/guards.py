"""Strict hardware guards, deterministic seeding, and VRAM telemetry for Path B."""
from __future__ import annotations

import hashlib
import math
import os
import random
from typing import Any

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def assert_gpu_name(expected_substr: str, device_index: int = 0) -> dict[str, Any]:
    """Fail closed if CUDA is unavailable or device name does not contain `expected_substr`.

    On the Windows host, `nvidia-smi` index 0 is the laptop RTX 4060 and index 1 is RTX 4090.
    Always pass `CUDA_DEVICE_ORDER=PCI_BUS_ID` and `CUDA_VISIBLE_DEVICES=1` before importing torch
    so `cuda:0` maps exclusively to the RTX 4090.
    """
    if not torch.cuda.is_available():
        raise RuntimeError(f"CUDA unavailable while expecting GPU matching '{expected_substr}'.")
    name = torch.cuda.get_device_name(device_index)
    if expected_substr.lower() not in name.lower():
        raise RuntimeError(
            f"GPU guard tripped! Expected '{expected_substr}', got cuda:{device_index}='{name}' "
            f"(CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r})."
        )
    props = torch.cuda.get_device_properties(device_index)
    return {
        "device_index": device_index,
        "name": name,
        "total_gib": round(props.total_memory / (1024 ** 3), 3),
        "compute_cap": f"{props.major}.{props.minor}",
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }


def reset_peak_vram(device_index: int = 0) -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize(device_index)
        torch.cuda.reset_peak_memory_stats(device_index)


def vram_snapshot(device_index: int = 0) -> dict[str, float]:
    if not torch.cuda.is_available():
        return {"alloc_gib": 0.0, "peak_alloc_gib": 0.0, "reserved_gib": 0.0}
    torch.cuda.synchronize(device_index)
    d = 1024 ** 3
    return {
        "alloc_gib": round(torch.cuda.memory_allocated(device_index) / d, 4),
        "peak_alloc_gib": round(torch.cuda.max_memory_allocated(device_index) / d, 4),
        "reserved_gib": round(torch.cuda.memory_reserved(device_index) / d, 4),
    }


def sha256_file(path: str | os.PathLike[str]) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def enable_qwen4_safe_fp8_backward() -> bool:
    """Patch `Qwen4MoeTextQSAIndexer.forward` to avoid Blackwell `sm_121` strideb=0 cuBLAS fault."""
    try:
        from transformers.models.qwen4_moe import modeling_qwen4_moe as q4_mod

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
    except Exception:
        return False
