"""Anchor Top-K KL Trust Region for Path B (`path_b/train/anchor_kl.py`)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from path_b.eval.frontier_eval import format_prompt

TRAIN_CHAT_ANCHORS: list[tuple[str, str]] = [
    ("Briefly explain how TLS handshakes establish an encrypted session.", "During a TLS handshake, the client and server negotiate cipher suites, verify the server's digital certificate, and exchange ephemeral key shares using Diffie-Hellman to derive shared symmetric session keys."),
    ("What is the difference between TCP and UDP?", "TCP provides reliable, ordered, connection-oriented delivery with congestion control and retransmissions, while UDP is a lightweight, connectionless protocol with lower latency and no delivery guarantees."),
    ("Give a concise overview of photosynthesis.", "Photosynthesis uses chlorophyll to capture sunlight, converting carbon dioxide and water into glucose and releasing oxygen as a byproduct in plant chloroplasts."),
    ("Explain what a database index does and its main trade-off.", "A database index stores a sorted lookup structure such as a B-tree to accelerate read queries. The trade-off is extra storage space and slightly slower writes because indexes must stay updated."),
    ("Why do airplanes experience turbulence?", "Turbulence occurs when smooth airflow becomes irregular due to thermal updrafts, jet stream wind shear, mountain waves, or wake vortices behind other aircraft."),
    ("Write a short Python list comprehension that squares even numbers from 0 to 9.", "```python\nsquares = [x * x for x in range(10) if x % 2 == 0]\n```"),
    ("Summarize the water cycle in three sentences.", "Solar heat evaporates liquid water from oceans and lakes into vapor that rises and cools to form clouds. Condensed droplets fall back to Earth as precipitation such as rain or snow. Runoff and groundwater flow gradually return the water to oceans and rivers."),
    ("What is garbage collection in managed programming languages?", "Garbage collection automatically identifies and frees heap memory occupied by objects that are no longer reachable from program roots, reducing manual memory bugs at the cost of occasional CPU overhead."),
    ("Distinguish between renewable and non-renewable energy sources.", "Renewable sources like solar, wind, and hydro replenish naturally on human timescales, whereas non-renewable sources such as coal, oil, and natural gas exist in finite geological reserves."),
    ("Explain what HTTP status code 404 and 500 mean.", "HTTP 404 Not Found indicates the client requested a resource that does not exist on the server, while HTTP 500 Internal Server Error indicates an unexpected failure inside the server itself."),
    ("What causes tides in Earth's oceans?", "Ocean tides are driven mainly by the gravitational pull of the Moon and, to a lesser extent, the Sun, combined with Earth's rotation creating two high and two low tides roughly each day."),
    ("Describe the principle behind public-key cryptography.", "Public-key cryptography uses a mathematically linked key pair: anyone can encrypt data or verify signatures using the public key, while only the holder of the secret private key can decrypt or sign."),
    ("Why is vitamin D important for human health?", "Vitamin D helps the body absorb calcium and phosphorus to maintain strong bones and teeth, and it also supports normal immune and neuromuscular function."),
    ("What is the purpose of DNS on the Internet?", "The Domain Name System translates human-readable domain names like example.com into numeric IP addresses so computers can route network requests correctly."),
    ("Give two benefits of version control systems like Git.", "1. Complete history tracking lets teams inspect changes, compare diffs, and revert regressions safely.\n2. Branching and merging allow parallel feature development without overwriting each other's work."),
    ("Briefly explain Newton's second law of motion.", "Newton's second law states that the net force acting on an object equals its mass multiplied by its acceleration (F = m a), meaning acceleration increases with force and decreases with mass."),
]


@dataclass
class CachedTopKAnchor:
    input_ids: torch.Tensor
    ans_positions: torch.Tensor
    topk_indices: torch.Tensor
    topk_probs: torch.Tensor
    tail_prob: torch.Tensor
    base_entropy: float = 3.8


@torch.no_grad()
def precompute_anchor_topk(
    model: Any,
    tokenizer: Any,
    anchors: list[tuple[str, str]] = TRAIN_CHAT_ANCHORS,
    k: int = 64,
) -> list[CachedTopKAnchor]:
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    cached: list[CachedTopKAnchor] = []
    for u_msg, a_msg in anchors:
        p_txt = format_prompt(tokenizer, u_msg, enable_thinking=False)
        p_ids = tokenizer(p_txt, add_special_tokens=False)["input_ids"]
        a_ids = tokenizer(a_msg, add_special_tokens=False)["input_ids"]
        full = torch.tensor([p_ids + a_ids], dtype=torch.long, device=device)
        out = model(input_ids=full, use_cache=False)
        start = len(p_ids) - 1
        end = start + len(a_ids)
        ans_logits = out.logits[0, start:end, :].float()
        probs = F.softmax(ans_logits, dim=-1)
        log_probs = F.log_softmax(ans_logits, dim=-1)
        mean_h = float(-(probs * log_probs).sum(dim=-1).mean().item())
        topk_probs, topk_idx = torch.topk(probs, k=min(k, probs.shape[-1]), dim=-1)
        tail = (1.0 - topk_probs.sum(dim=-1)).clamp_min(1e-7)
        cached.append(
            CachedTopKAnchor(
                input_ids=full.detach().cpu(),
                ans_positions=torch.arange(start, end, dtype=torch.long),
                topk_indices=topk_idx.detach().cpu(),
                topk_probs=topk_probs.detach().cpu(),
                tail_prob=tail.detach().cpu(),
                base_entropy=max(1e-4, mean_h),
            )
        )
    if was_training:
        model.train()
    return cached


def compute_anchor_topk_kl(
    model: Any,
    cached_anchors: list[CachedTopKAnchor],
    indices: list[int],
    *,
    eps: float = 1e-7,
    entropy_normalize: bool = True,
    reference_entropy: float = 3.8,
) -> torch.Tensor:
    device = next(model.parameters()).device
    losses: list[torch.Tensor] = []
    entropies: list[float] = []
    for i in indices:
        anc = cached_anchors[i % len(cached_anchors)]
        entropies.append(float(anc.base_entropy))
        inp = anc.input_ids.to(device=device)
        pos = anc.ans_positions.to(device=device)
        tk_idx = anc.topk_indices.to(device=device)
        tk_p_base = anc.topk_probs.to(device=device, dtype=torch.float32)
        tail_base = anc.tail_prob.to(device=device, dtype=torch.float32)
        out = model(input_ids=inp, use_cache=False)
        logits = out.logits[0, pos, :].float()
        log_p_all = F.log_softmax(logits, dim=-1)
        log_p_tk = torch.gather(log_p_all, dim=-1, index=tk_idx)
        p_tk_theta = torch.exp(log_p_tk)
        tail_theta = (1.0 - p_tk_theta.sum(dim=-1)).clamp_min(eps)
        kl_tk = tk_p_base * (torch.log(tk_p_base.clamp_min(eps)) - log_p_tk)
        kl_tail = tail_base * (torch.log(tail_base.clamp_min(eps)) - torch.log(tail_theta))
        losses.append((kl_tk.sum(dim=-1) + kl_tail).clamp_min(0.0).mean())
    kl_mean = torch.stack(losses).mean()
    if entropy_normalize and entropies:
        scale = float(reference_entropy) / max(0.5, sum(entropies) / len(entropies))
        return kl_mean * scale
    return kl_mean
