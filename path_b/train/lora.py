"""Minimal zero-dependency LoRA adapter supporting BF16, NF4, and FP8 models (`path_b/train/lora.py`)."""
from __future__ import annotations

import hashlib
import json
import math
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable, Iterator

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    def __init__(self, base_layer: nn.Module, r: int = 32, alpha: float = 64.0) -> None:
        super().__init__()
        self.base = base_layer
        for p in self.base.parameters():
            p.requires_grad_(False)
        in_features = int(getattr(base_layer, "in_features"))
        out_features = int(getattr(base_layer, "out_features"))
        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(max(1, self.r))
        self.enabled = True
        w = getattr(base_layer, "weight", None)
        dev = w.device if torch.is_tensor(w) else torch.device("cpu")
        self.lora_A = nn.Parameter(torch.empty((self.r, in_features), device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((out_features, self.r), device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        if not self.enabled:
            return base_out
        a = self.lora_A.to(dtype=x.dtype)
        b = self.lora_B.to(dtype=x.dtype)
        delta = (x @ a.t()) @ b.t()
        return base_out + (delta * self.scaling).to(dtype=base_out.dtype)


def _is_wrappable_linear(mod: nn.Module) -> bool:
    if isinstance(mod, LoRALinear):
        return False
    if isinstance(mod, nn.Linear):
        return True
    cls_name = type(mod).__name__
    return cls_name in ("Linear4bit", "Linear8bitLt", "FP8Linear") and hasattr(mod, "in_features") and hasattr(mod, "out_features")


def inject_lora(
    model: nn.Module,
    target_suffixes: Iterable[str] = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
    *,
    r: int = 32,
    alpha: float = 64.0,
    skip_substrings: Iterable[str] = ("experts",),
) -> tuple[list[LoRALinear], list[str]]:
    for p in model.parameters():
        p.requires_grad_(False)
    suffixes = tuple(target_suffixes)
    skips = tuple(skip_substrings)
    wrapped: list[LoRALinear] = []
    names: list[str] = []

    def _rec(parent: nn.Module, prefix: str = "") -> None:
        for name, child in list(parent.named_children()):
            full_name = f"{prefix}.{name}" if prefix else name
            if any(s in full_name for s in skips):
                continue
            if _is_wrappable_linear(child) and any(name == s or name.endswith("." + s) for s in suffixes):
                mod = LoRALinear(child, r=r, alpha=alpha)
                setattr(parent, name, mod)
                wrapped.append(mod)
                names.append(full_name)
            elif not isinstance(child, LoRALinear):
                _rec(child, full_name)

    _rec(model)
    return wrapped, names


@contextmanager
def lora_disabled(lora_mods: Iterable[LoRALinear]) -> Iterator[None]:
    mods = list(lora_mods)
    prev = [m.enabled for m in mods]
    try:
        for m in mods:
            m.enabled = False
        yield
    finally:
        for m, st in zip(mods, prev):
            m.enabled = st


def trainable_lora_params(lora_mods: Iterable[LoRALinear]) -> list[nn.Parameter]:
    params: list[nn.Parameter] = []
    for m in lora_mods:
        params.append(m.lora_A)
        params.append(m.lora_B)
    return params


@torch.no_grad()
def lora_frobenius_norm(lora_mods: Iterable[LoRALinear]) -> float:
    sq = 0.0
    for m in lora_mods:
        A = m.lora_A.detach().to(dtype=torch.float64)
        B = m.lora_B.detach().to(dtype=torch.float64)
        sq += (m.scaling ** 2) * float(((B.t() @ B) * (A @ A.t())).sum().item())
    return math.sqrt(max(0.0, sq))


def save_lora_checkpoint(
    path: str | Path,
    lora_mods: list[LoRALinear],
    names: list[str],
    meta: dict[str, Any] | None = None,
) -> Path:
    out_p = Path(path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    state: dict[str, dict[str, Any]] = {}
    for name, m in zip(names, lora_mods):
        state[name] = {
            "lora_A": m.lora_A.detach().cpu().contiguous(),
            "lora_B": m.lora_B.detach().cpu().contiguous(),
            "r": m.r,
            "alpha": m.alpha,
        }
    torch.save({"adapters": state, "names": list(names), "meta": dict(meta or {})}, out_p)
    return out_p


def load_lora_checkpoint(path: str | Path, lora_mods: list[LoRALinear], names: list[str]) -> dict[str, Any]:
    ckpt = torch.load(Path(path), map_location="cpu", weights_only=False)
    adapters = ckpt["adapters"]
    for name, m in zip(names, lora_mods):
        entry = adapters[name]
        with torch.no_grad():
            m.lora_A.copy_(entry["lora_A"].to(device=m.lora_A.device, dtype=m.lora_A.dtype))
            m.lora_B.copy_(entry["lora_B"].to(device=m.lora_B.device, dtype=m.lora_B.dtype))
    return dict(ckpt.get("meta", {}))


@torch.no_grad()
def merge_lora_weights(
    model: nn.Module,
    lora_mods: Iterable[LoRALinear],
    *,
    strict: bool = False,
    scale: float = 1.0,
) -> int:
    merged = 0
    for m in lora_mods:
        base = m.base
        if type(base) is not nn.Linear or not hasattr(base, "weight"):
            if strict:
                raise TypeError(f"Cannot merge LoRA into non-dense layer {type(base).__name__}")
            continue
        delta = (m.lora_B.detach().float() @ m.lora_A.detach().float()) * float(m.scaling) * float(scale)
        base.weight.data.add_(delta.to(device=base.weight.device, dtype=base.weight.dtype))
        m.enabled = False
        merged += 1
    _ = model
    return merged


def unwrap_merged_lora(model: nn.Module) -> int:
    replaced = 0

    def _rec(parent: nn.Module) -> None:
        nonlocal replaced
        for name, child in list(parent.named_children()):
            if isinstance(child, LoRALinear) and not child.enabled:
                setattr(parent, name, child.base)
                replaced += 1
            else:
                _rec(child)

    _rec(model)
    return replaced


def export_peft_lora_adapter(
    out_dir: str | Path,
    lora_mods: list[LoRALinear],
    names: list[str],
    *,
    base_model_name: str,
    target_modules: list[str],
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Export LoRA adapters in standard HuggingFace PEFT safetensors format (FP32 for exact parity)."""
    from safetensors.torch import save_file

    if not lora_mods:
        raise ValueError("Cannot export empty LoRA adapter list.")
    exp_p = Path(out_dir)
    exp_p.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, torch.Tensor] = {}
    for name, m in zip(names, lora_mods):
        tensors[f"base_model.model.{name}.lora_A.weight"] = m.lora_A.detach().cpu().to(torch.float32).contiguous()
        tensors[f"base_model.model.{name}.lora_B.weight"] = m.lora_B.detach().cpu().to(torch.float32).contiguous()
    sf_path = exp_p / "adapter_model.safetensors"
    save_file(tensors, str(sf_path))

    r_val = int(lora_mods[0].r)
    alpha_val = float(lora_mods[0].alpha)
    adapter_cfg = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "base_model_name_or_path": base_model_name,
        "r": r_val,
        "lora_alpha": int(alpha_val) if alpha_val.is_integer() else alpha_val,
        "lora_dropout": 0.0,
        "bias": "none",
        "target_modules": list(target_modules),
        "inference_mode": True,
    }
    (exp_p / "adapter_config.json").write_text(json.dumps(adapter_cfg, indent=2), encoding="utf-8")

    h = hashlib.sha256()
    with sf_path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    export_meta = {
        "export_dir": str(exp_p),
        "base_model": base_model_name,
        "n_adapters": len(lora_mods),
        "r": r_val,
        "lora_alpha": alpha_val,
        "target_modules": list(target_modules),
        "safetensors_sha256": {"adapter_model.safetensors": h.hexdigest()},
        "meta": dict(meta or {}),
    }
    (exp_p / "axyndra_export_meta.json").write_text(json.dumps(export_meta, indent=2), encoding="utf-8")
    return export_meta
