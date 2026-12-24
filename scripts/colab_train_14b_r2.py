"""Self-contained Colab A100-80GB trainer for PB-R2-CAT-14B (Axyndra-14B-R2).

3-Phase Dual-LoRA Catalyzed Finetuning (arXiv:2612.34081) on native BF16 Qwen/Qwen3-14B:
  - Phase A: Catalyst LoRA (r=64, alpha=128, lr=3e-5) on FineWeb-Edu (100 steps x 16,384 tok)
  - Phase B: Frozen Catalyst + Task LoRA (r=32, alpha=64, lr=1.5e-5) on decontaminated OpenFrontier-10K (<=300 steps x 16 traces)
  - Phase C: Drop Catalyst, single-load retention/held-out sweep (lambda in {0.0, 0.50, 0.75, 1.00}), export PEFT adapters & zip

Zero local-repo imports. Zero secrets/tokens required.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import random
import re
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

STATUS_PATH = Path("/content/status.txt")
MODEL_NAME = "Qwen/Qwen3-14B"
TARGET_PROJS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")

HELDOUT_CHAT_PROBES: list[tuple[str, str]] = [
    ("Explain what a hash collision is and one way hash tables resolve it.", "A hash collision occurs when two distinct keys map to the same hash table bucket. One common resolution method is separate chaining, where each bucket stores a linked list or dynamic array of colliding entries."),
    ("What causes the seasons on Earth?", "Earth's seasons are caused by the 23.5-degree axial tilt of the planet as it orbits the Sun, which changes the angle and duration of sunlight reaching each hemisphere throughout the year."),
    ("Write a concise SQL query to count users per country from a `users` table.", "SELECT country, COUNT(*) AS user_count FROM users GROUP BY country;"),
    ("Compare mitosis and meiosis briefly.", "Mitosis produces two genetically identical diploid daughter cells for growth and repair, whereas meiosis produces four genetically distinct haploid gametes for sexual reproduction."),
    ("Explain Big-O time complexity of binary search on a sorted array of n elements.", "Binary search runs in O(log n) worst-case time because each comparison eliminates half of the remaining search interval."),
    ("Give three tips for writing maintainable software.", "1. Keep functions small and single-purpose.\n2. Write clear automated tests for edge cases.\n3. Use descriptive names and consistent formatting."),
    ("What is the role of an operating system kernel?", "The kernel manages core hardware resources including CPU scheduling, memory allocation, device drivers, and process isolation between user-space programs."),
    ("Translate 'Good morning, how are you?' into Spanish and French.", "Spanish: Buenos días, ¿cómo estás?\nFrench: Bonjour, comment allez-vous ?"),
]

_WS = re.compile(r"\s+")
_NON_ALNUM = re.compile(r"[^a-z0-9 ]+")


def write_status(msg: str) -> None:
    ts = time.strftime("%H:%M:%S", time.gmtime())
    clean = " ".join(str(msg).replace("\r", " ").replace("\n", " ").split())
    line = f"[{ts}Z] {clean}"[:218]
    try:
        STATUS_PATH.parent.mkdir(parents=True, exist_ok=True)
        STATUS_PATH.write_text(line + "\n", encoding="utf-8")
    except Exception:
        pass
    print(f"STATUS: {line}", flush=True)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def norm_text(s: str) -> str:
    return _WS.sub(" ", _NON_ALNUM.sub(" ", s.lower())).strip()


def word_ngrams(s: str, n: int = 13) -> set[str]:
    toks = norm_text(s).split()
    if len(toks) < n:
        return set()
    return {" ".join(toks[i : i + n]) for i in range(len(toks) - n + 1)}


class TextDecontaminator:
    def __init__(self, ngram_n: int = 13) -> None:
        self.ngram_n = ngram_n
        self.exact: set[str] = set()
        self.ngrams: set[str] = set()

    def register(self, text: str) -> None:
        nt = norm_text(text)
        if nt:
            self.exact.add(nt)
            self.ngrams.update(word_ngrams(nt, self.ngram_n))

    def is_contaminated(self, text: str) -> str | None:
        nt = norm_text(text)
        if not nt:
            return None
        if nt in self.exact:
            return "exact"
        if word_ngrams(nt, self.ngram_n) & self.ngrams:
            return "ngram_13"
        return None


def register_public_eval_suites(decon: TextDecontaminator) -> dict[str, int]:
    from datasets import get_dataset_config_names, get_dataset_split_names, load_dataset

    specs = [
        ("HuggingFaceH4/MATH-500", None, "test"),
        ("math-ai/aime24", None, "test"),
        ("math-ai/aime25", None, "test"),
        ("math-ai/amc23", None, "test"),
    ]
    counts: dict[str, int] = {}
    for repo, cfg, pref_split in specs:
        cnt = 0
        try:
            chosen_cfg = cfg
            if chosen_cfg is None:
                try:
                    cfgs = get_dataset_config_names(repo)
                    chosen_cfg = cfgs[0] if cfgs else None
                except Exception:
                    chosen_cfg = None
            try:
                splits = get_dataset_split_names(repo, chosen_cfg) if chosen_cfg else get_dataset_split_names(repo)
                split = pref_split if pref_split in splits else splits[0]
            except Exception:
                split = pref_split
            ds = load_dataset(repo, chosen_cfg, split=split) if chosen_cfg else load_dataset(repo, split=split)
            for row in ds:
                if not isinstance(row, dict):
                    continue
                txt = str(row.get("problem") or row.get("question") or row.get("prompt") or "").strip()
                if txt:
                    decon.register(txt)
                    cnt += 1
        except Exception as exc:
            print(f"[DECON WARN] {repo}: {type(exc).__name__}: {exc}", flush=True)
        counts[repo] = cnt
    return counts


def stratified_split(
    rows: list[dict[str, Any]],
    heldout_n: int,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rng = random.Random(seed)
    by_dom: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_dom[str(r.get("domain", "unknown"))].append(r)

    total = len(rows)
    assert heldout_n < total, f"heldout_n={heldout_n} must be < total={total}"
    heldout: list[dict[str, Any]] = []
    train: list[dict[str, Any]] = []
    allocs: list[tuple[float, str, list[dict[str, Any]], int]] = []
    for dom in sorted(by_dom.keys()):
        grp = list(by_dom[dom])
        rng.shuffle(grp)
        exact = heldout_n * len(grp) / float(total)
        take = int(exact)
        allocs.append((exact - take, dom, grp, take))
    used = sum(t for _, _, _, t in allocs)
    allocs.sort(key=lambda x: (-x[0], x[1]))
    for i, (_, _, grp, take) in enumerate(allocs):
        if i < (heldout_n - used) and take < len(grp):
            take += 1
        heldout.extend(grp[:take])
        train.extend(grp[take:])
    rng.shuffle(train)
    rng.shuffle(heldout)
    return train, heldout


def format_prompt(tokenizer: Any, user_msg: str, enable_thinking: bool) -> str:
    msgs = [{"role": "user", "content": user_msg}]
    try:
        return tokenizer.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
    except TypeError:
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def tokenize_sft_example(
    tokenizer: Any,
    user_msg: str,
    assistant_msg: str,
    max_seq_len: int = 2560,
) -> tuple[list[int], list[int]] | None:
    prompt_txt = format_prompt(tokenizer, user_msg, enable_thinking=True)
    p_ids = tokenizer(prompt_txt, add_special_tokens=False)["input_ids"]
    eos_id = tokenizer.eos_token_id
    a_ids = tokenizer(assistant_msg, add_special_tokens=False)["input_ids"]
    if eos_id is not None and (not a_ids or a_ids[-1] != eos_id):
        a_ids = a_ids + [eos_id]
    if len(p_ids) + len(a_ids) > max_seq_len or len(a_ids) < 8:
        return None
    return p_ids + a_ids, [-100] * len(p_ids) + a_ids


def prepare_catalyst_chunks(
    tokenizer: Any,
    *,
    seq_len: int = 1024,
    n_chunks: int = 1600,
    seed: int = 20261224,
) -> list[list[int]]:
    from datasets import load_dataset

    rng = random.Random(seed)
    ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    docs: list[str] = []
    target_docs = max(2400, int(n_chunks * 1.6))
    for ex in ds:
        txt = str(ex.get("text") or "").strip()
        if len(txt) >= 200:
            docs.append(txt)
        if len(docs) >= target_docs:
            break
    rng.shuffle(docs)

    eos_id = tokenizer.eos_token_id
    buf: list[int] = []
    chunks: list[list[int]] = []
    for txt in docs:
        ids = tokenizer(txt, add_special_tokens=False)["input_ids"]
        if not ids:
            continue
        buf.extend(ids)
        if eos_id is not None:
            buf.append(int(eos_id))
        while len(buf) >= seq_len:
            chunks.append(buf[:seq_len])
            buf = buf[seq_len:]
            if len(chunks) >= n_chunks:
                return chunks
    # If buffer ran short, pull more docs cleanly
    if len(chunks) < n_chunks:
        for ex in ds:
            txt = str(ex.get("text") or "").strip()
            if len(txt) < 200:
                continue
            ids = tokenizer(txt, add_special_tokens=False)["input_ids"]
            if not ids:
                continue
            buf.extend(ids)
            if eos_id is not None:
                buf.append(int(eos_id))
            while len(buf) >= seq_len:
                chunks.append(buf[:seq_len])
                buf = buf[seq_len:]
                if len(chunks) >= n_chunks:
                    return chunks
    return chunks


def prepare_openfrontier_data(
    tokenizer: Any,
    *,
    heldout_n: int = 500,
    max_seq_len: int = 2560,
    n_train_target: int = 4800,
    seed: int = 20261224,
) -> tuple[list[tuple[list[int], list[int]]], list[tuple[list[int], list[int]]], dict[str, Any]]:
    from datasets import load_dataset

    decon = TextDecontaminator(ngram_n=13)
    reg_counts = register_public_eval_suites(decon)
    print(f"[DATA] Registered public eval suites: {reg_counts}", flush=True)
    missing = [k for k, v in reg_counts.items() if v == 0]
    if missing:
        print(f"[DATA WARN] Some eval suites returned 0 rows: {missing}", flush=True)
    assert sum(reg_counts.values()) > 0, f"No public eval prompts registered for decontamination: {reg_counts}"

    ds = load_dataset("aimar00/OpenFrontier-10K", "default", split="train")
    raw_n = len(ds)
    dropped: Counter[str] = Counter()
    clean: list[dict[str, Any]] = []
    for ex in ds:
        if ex.get("verified") is not True:
            dropped["unverified"] += 1
            continue
        prompt = str(ex.get("prompt") or "").strip()
        solution = str(ex.get("solution") or "").strip()
        reasoning = str(ex.get("reasoning") or "").strip()
        if not prompt or not solution:
            dropped["empty_prompt_or_solution"] += 1
            continue
        reason = decon.is_contaminated(prompt)
        if reason is not None:
            dropped[f"contam_{reason}"] += 1
            continue
        asst = f"<think>\n{reasoning}\n</think>\n{solution}" if reasoning else f"<think>\n</think>\n{solution}"
        clean.append({
            "id": str(ex.get("id", "")),
            "domain": str(ex.get("domain", "unknown")),
            "user": prompt,
            "assistant": asst,
        })

    overlap_after = sum(1 for r in clean if decon.is_contaminated(r["user"]) is not None)
    assert overlap_after == 0, f"Decontamination failed: overlap_after={overlap_after}"

    train_rows, heldout_rows = stratified_split(clean, heldout_n=heldout_n, seed=seed)
    assert not ({r["id"] for r in train_rows} & {r["id"] for r in heldout_rows})

    train_enc: list[tuple[list[int], list[int]]] = []
    skipped_len = 0
    for r in train_rows:
        tp = tokenize_sft_example(tokenizer, r["user"], r["assistant"], max_seq_len=max_seq_len)
        if tp is not None:
            train_enc.append(tp)
        else:
            skipped_len += 1
        if len(train_enc) >= n_train_target:
            break

    held_enc: list[tuple[list[int], list[int]]] = []
    for r in heldout_rows:
        tp = tokenize_sft_example(tokenizer, r["user"], r["assistant"], max_seq_len=max_seq_len)
        if tp is not None:
            held_enc.append(tp)
        if len(held_enc) >= 128:
            break

    meta = {
        "raw_n": raw_n,
        "clean_n": len(clean),
        "dropped": dict(sorted(dropped.items())),
        "eval_suites_registered": reg_counts,
        "overlap_count_after_filter": overlap_after,
        "train_pool_n": len(train_rows),
        "train_fit_taken": len(train_enc),
        "train_skipped_before_target": skipped_len,
        "heldout_pool_n": len(heldout_rows),
        "heldout_eval_n": len(held_enc),
        "train_domain_counts": dict(sorted(Counter(r["domain"] for r in train_rows).items())),
        "heldout_domain_counts": dict(sorted(Counter(r["domain"] for r in heldout_rows).items())),
    }
    return train_enc, held_enc, meta


class DualLoRALinear(nn.Module):
    def __init__(
        self,
        base: nn.Linear,
        *,
        cat_r: int = 64,
        cat_alpha: float = 128.0,
        task_r: int = 32,
        task_alpha: float = 64.0,
    ) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        dev = base.weight.device
        in_f = base.in_features
        out_f = base.out_features

        self.cat_r = cat_r
        self.cat_alpha = cat_alpha
        self.cat_scale = float(cat_alpha) / float(cat_r)
        self.cat_A = nn.Parameter(torch.empty((cat_r, in_f), device=dev, dtype=torch.float32))
        self.cat_B = nn.Parameter(torch.zeros((out_f, cat_r), device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.cat_A, a=math.sqrt(5))

        self.task_r = task_r
        self.task_alpha = task_alpha
        self.task_scale = float(task_alpha) / float(task_r)
        self.task_A = nn.Parameter(torch.empty((task_r, in_f), device=dev, dtype=torch.float32))
        self.task_B = nn.Parameter(torch.zeros((out_f, task_r), device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.task_A, a=math.sqrt(5))

        self.cat_active: bool = False
        self.task_active: bool = False
        self.task_lambda: float = 1.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.cat_active or (self.task_active and self.task_lambda != 0.0):
            xf = x.float()
            if self.cat_active:
                out = out + (((xf @ self.cat_A.t()) @ self.cat_B.t()) * self.cat_scale).to(out.dtype)
            if self.task_active and self.task_lambda != 0.0:
                out = out + (((xf @ self.task_A.t()) @ self.task_B.t()) * (self.task_scale * self.task_lambda)).to(out.dtype)
        return out


def inject_dual_lora(
    model: nn.Module,
    *,
    cat_r: int = 64,
    cat_alpha: float = 128.0,
    task_r: int = 32,
    task_alpha: float = 64.0,
) -> tuple[list[DualLoRALinear], list[str]]:
    for p in model.parameters():
        p.requires_grad_(False)
    targets: list[tuple[str, nn.Linear]] = []
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and name.startswith("model.layers."):
            leaf = name.split(".")[-1]
            if leaf in TARGET_PROJS:
                targets.append((name, mod))
    assert len(targets) > 0, "No target linear projections found in model.layers.*"

    wrapped: list[DualLoRALinear] = []
    names: list[str] = []
    for name, mod in targets:
        parts = name.split(".")
        parent = model
        for p in parts[:-1]:
            parent = getattr(parent, p)
        wrapper = DualLoRALinear(
            mod,
            cat_r=cat_r,
            cat_alpha=cat_alpha,
            task_r=task_r,
            task_alpha=task_alpha,
        )
        setattr(parent, parts[-1], wrapper)
        wrapped.append(wrapper)
        names.append(name)
    return wrapped, names


@torch.no_grad()
def lora_dw_frob(mods: list[DualLoRALinear], kind: str) -> float:
    sq = 0.0
    for m in mods:
        if kind == "cat":
            dw = (m.cat_B @ m.cat_A) * m.cat_scale
        else:
            dw = (m.task_B @ m.task_A) * m.task_scale
        sq += float((dw * dw).sum().item())
    return round(math.sqrt(sq), 6)


def cosine_lr(base_lr: float, step_idx: int, total_steps: int, warmup_steps: int) -> float:
    if step_idx < warmup_steps:
        return base_lr * float(step_idx + 1) / float(max(1, warmup_steps))
    prog = float(step_idx - warmup_steps) / float(max(1, total_steps - warmup_steps))
    return base_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))


def chunked_causal_lm_loss_backward(
    model: Any,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    *,
    chunk_size: int = 256,
    loss_scale: float = 1.0,
) -> float:
    backbone = model.model
    lm_head = model.lm_head
    base_out = backbone(input_ids=input_ids, use_cache=False)
    hidden = base_out.last_hidden_state[:, :-1, :]
    shift_labels = labels[:, 1:]
    valid_count = int((shift_labels != -100).sum().item())
    if valid_count == 0:
        return 0.0

    hidden_det = hidden.detach().requires_grad_(True)
    denom = float(valid_count)
    seq_len = int(hidden_det.shape[1])
    total_val = 0.0

    for s in range(0, seq_len, chunk_size):
        e = min(seq_len, s + chunk_size)
        y_c = shift_labels[:, s:e]
        if int((y_c != -100).sum().item()) == 0:
            continue
        logits_c = lm_head(hidden_det[:, s:e, :]).float()
        c_loss = (
            F.cross_entropy(
                logits_c.reshape(-1, logits_c.shape[-1]),
                y_c.reshape(-1),
                ignore_index=-100,
                reduction="sum",
            )
            / denom
        ) * float(loss_scale)
        c_loss.backward()
        total_val += float(c_loss.detach().item())
        del logits_c, c_loss

    if hidden_det.grad is not None:
        hidden.backward(hidden_det.grad)
    del hidden_det, hidden, base_out
    return total_val


@torch.no_grad()
def chunked_causal_lm_nll_sum(
    model: Any,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    *,
    chunk_size: int = 256,
) -> tuple[float, int]:
    backbone = model.model
    lm_head = model.lm_head
    base_out = backbone(input_ids=input_ids, use_cache=False)
    hidden = base_out.last_hidden_state[:, :-1, :]
    shift_labels = labels[:, 1:]
    valid_count = int((shift_labels != -100).sum().item())
    if valid_count == 0:
        return 0.0, 0
    nll_sum = 0.0
    seq_len = int(hidden.shape[1])
    for s in range(0, seq_len, chunk_size):
        e = min(seq_len, s + chunk_size)
        y_c = shift_labels[:, s:e]
        if int((y_c != -100).sum().item()) == 0:
            continue
        logits_c = lm_head(hidden[:, s:e, :]).float()
        nll_sum += float(
            F.cross_entropy(
                logits_c.reshape(-1, logits_c.shape[-1]),
                y_c.reshape(-1),
                ignore_index=-100,
                reduction="sum",
            ).item()
        )
        del logits_c
    del hidden, base_out
    return nll_sum, valid_count


@torch.no_grad()
def eval_wt2_ppl(
    model: Any,
    wt_ids: list[int],
    *,
    seq_len: int,
    n_chunks: int,
) -> float:
    device = next(model.parameters()).device
    nll_sum = 0.0
    tok_sum = 0
    for i in range(n_chunks):
        s = i * seq_len
        if s + seq_len + 1 > len(wt_ids):
            break
        ch = torch.tensor([wt_ids[s : s + seq_len + 1]], dtype=torch.long, device=device)
        c_nll, c_tok = chunked_causal_lm_nll_sum(model, ch, ch, chunk_size=256)
        nll_sum += c_nll
        tok_sum += c_tok
        del ch
    assert tok_sum > 0, "WT2 eval produced 0 tokens"
    return round(math.exp(min(20.0, nll_sum / float(tok_sum))), 4)


@torch.no_grad()
def eval_chat_retention(
    model: Any,
    tokenizer: Any,
    base_logits_cache: list[torch.Tensor] | None = None,
) -> tuple[dict[str, float], list[torch.Tensor]]:
    device = next(model.parameters()).device
    nlls: list[float] = []
    kls: list[float] = []
    captured: list[torch.Tensor] = []
    for idx, (u_msg, a_msg) in enumerate(HELDOUT_CHAT_PROBES):
        p_txt = format_prompt(tokenizer, u_msg, enable_thinking=False)
        p_ids = tokenizer(p_txt, add_special_tokens=False)["input_ids"]
        a_ids = tokenizer(a_msg, add_special_tokens=False)["input_ids"]
        full = torch.tensor([p_ids + a_ids], dtype=torch.long, device=device)
        start = len(p_ids) - 1
        end = start + len(a_ids)
        out = model(input_ids=full, use_cache=False)
        logits = out.logits[0, start:end, :].float()
        targets = torch.tensor(a_ids, dtype=torch.long, device=device)
        nlls.append(float(F.cross_entropy(logits, targets).item()))
        if base_logits_cache is None:
            captured.append(logits.detach().cpu())
        else:
            b_cpu = base_logits_cache[idx].to(device=device, dtype=torch.float32)
            p_base = F.softmax(b_cpu, dim=-1)
            log_p_base = F.log_softmax(b_cpu, dim=-1)
            log_p_cand = F.log_softmax(logits, dim=-1)
            kl = (p_base * (log_p_base - log_p_cand)).sum(dim=-1).mean()
            kls.append(float(kl.clamp_min(0.0).item()))
        del full, out, logits, targets
    stats = {
        "nll": round(sum(nlls) / max(1, len(nlls)), 5),
        "mean_kl": round(sum(kls) / max(1, len(kls)), 6) if kls else 0.0,
        "max_kl": round(max(kls), 6) if kls else 0.0,
    }
    return stats, (captured if base_logits_cache is None else base_logits_cache)


@torch.no_grad()
def eval_heldout_of10k(
    model: Any,
    held_enc: list[tuple[list[int], list[int]]],
) -> dict[str, Any]:
    device = next(model.parameters()).device
    nll_sum = 0.0
    tok_sum = 0
    for inp_ids, lbl_ids in held_enc:
        x = torch.tensor([inp_ids], dtype=torch.long, device=device)
        y = torch.tensor([lbl_ids], dtype=torch.long, device=device)
        c_nll, c_tok = chunked_causal_lm_nll_sum(model, x, y, chunk_size=256)
        nll_sum += c_nll
        tok_sum += c_tok
        del x, y
    mean_nll = nll_sum / float(max(1, tok_sum))
    return {
        "n_items": len(held_enc),
        "n_tokens": tok_sum,
        "nll": round(mean_nll, 5),
        "ppl": round(math.exp(min(20.0, mean_nll)), 4),
    }


def export_peft_adapter(
    dst_dir: Path,
    mods: list[DualLoRALinear],
    names: list[str],
    *,
    lam: float,
    task_r: int,
    task_alpha: float,
) -> dict[str, Any]:
    from safetensors.torch import save_file

    dst_dir.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, torch.Tensor] = {}
    for mod, name in zip(mods, names):
        tensors[f"base_model.model.{name}.lora_A.weight"] = mod.task_A.detach().to(dtype=torch.bfloat16, device="cpu").contiguous()
        tensors[f"base_model.model.{name}.lora_B.weight"] = (mod.task_B.detach().float() * float(lam)).to(dtype=torch.bfloat16, device="cpu").contiguous()

    sf_path = dst_dir / "adapter_model.safetensors"
    save_file(tensors, str(sf_path))

    cfg = {
        "alpha_pattern": {},
        "auto_mapping": None,
        "base_model_name_or_path": MODEL_NAME,
        "bias": "none",
        "fan_in_fan_out": False,
        "inference_mode": True,
        "init_lora_weights": True,
        "layers_pattern": None,
        "layers_to_transform": None,
        "loftq_config": {},
        "lora_alpha": int(task_alpha) if float(task_alpha).is_integer() else float(task_alpha),
        "lora_dropout": 0.0,
        "megatron_config": None,
        "megatron_core": "megatron.core",
        "modules_to_save": None,
        "peft_type": "LORA",
        "r": int(task_r),
        "rank_pattern": {},
        "revision": None,
        "target_modules": list(TARGET_PROJS),
        "task_type": "CAUSAL_LM",
        "use_dora": False,
        "use_rslora": False,
    }
    (dst_dir / "adapter_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    h = hashlib.sha256()
    with sf_path.open("rb") as f:
        for ch in iter(lambda: f.read(1024 * 1024), b""):
            h.update(ch)
    return {
        "dir": str(dst_dir),
        "lambda": float(lam),
        "n_layers": len(mods),
        "size_mb": round(sf_path.stat().st_size / (1024 ** 2), 2),
        "sha256": h.hexdigest(),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="PB-R2-CAT-14B Colab A100-80GB Trainer")
    ap.add_argument("--out-dir", default="/content/axyndra_14b_r2")
    ap.add_argument("--cat-steps", type=int, default=100)
    ap.add_argument("--cat-micro-bs", type=int, default=2)
    ap.add_argument("--cat-grad-accum", type=int, default=8)
    ap.add_argument("--cat-seq-len", type=int, default=1024)
    ap.add_argument("--cat-r", type=int, default=64)
    ap.add_argument("--cat-alpha", type=float, default=128.0)
    ap.add_argument("--cat-lr", type=float, default=3e-5)
    ap.add_argument("--task-steps-max", type=int, default=300)
    ap.add_argument("--task-grad-accum", type=int, default=16)
    ap.add_argument("--max-seq-len", type=int, default=2560)
    ap.add_argument("--task-r", type=int, default=32)
    ap.add_argument("--task-alpha", type=float, default=64.0)
    ap.add_argument("--task-lr", type=float, default=1.5e-5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=20261224)
    args = ap.parse_args()

    t_all = time.perf_counter()
    write_status("INIT starting PB-R2-CAT-14B")
    seed_everything(args.seed)

    assert torch.cuda.is_available(), "CUDA is not available"
    props = torch.cuda.get_device_properties(0)
    total_gib = props.total_memory / (1024 ** 3)
    print(f"[GPU] {props.name} | total={total_gib:.2f} GiB | cc={props.major}.{props.minor}", flush=True)
    assert total_gib >= 70.0, f"Expected >=70 GiB GPU for BF16 14B Catalyzed training, got {total_gib:.2f} GiB"
    torch.cuda.reset_peak_memory_stats(0)
    write_status(f"GPU_OK {props.name} {total_gib:.1f}GiB")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    adapters_dir = out_dir / "adapters"
    adapters_dir.mkdir(parents=True, exist_ok=True)

    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    write_status("DATA loading tokenizer and public datasets")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    cat_seqs_needed = args.cat_steps * args.cat_micro_bs * args.cat_grad_accum
    cat_chunks = prepare_catalyst_chunks(
        tokenizer,
        seq_len=args.cat_seq_len,
        n_chunks=cat_seqs_needed,
        seed=args.seed,
    )
    assert len(cat_chunks) >= cat_seqs_needed, f"Need {cat_seqs_needed} catalyst chunks, got {len(cat_chunks)}"

    n_train_target = args.task_steps_max * args.task_grad_accum
    train_enc, held_enc, data_meta = prepare_openfrontier_data(
        tokenizer,
        heldout_n=500,
        max_seq_len=args.max_seq_len,
        n_train_target=n_train_target,
        seed=args.seed,
    )
    task_steps = min(args.task_steps_max, len(train_enc) // args.task_grad_accum)
    assert task_steps >= 200, f"Too few OpenFrontier-10K steps fitting in {args.max_seq_len}t: {task_steps}"
    train_enc = train_enc[: task_steps * args.task_grad_accum]

    wt_ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    wt_paras = [x["text"] for x in wt_ds if x.get("text", "").strip()]
    wt_ids = tokenizer("\n\n".join(wt_paras[:400]), add_special_tokens=False)["input_ids"]
    assert len(wt_ids) >= 16 * 1024 + 1, f"WT2 test tokens too short: {len(wt_ids)}"

    write_status(f"DATA_OK cat={len(cat_chunks)}x{args.cat_seq_len} task={len(train_enc)}({task_steps}st) held={len(held_enc)}")
    print("[DATA META]", json.dumps(data_meta, indent=2), flush=True)

    # Load Qwen3-14B in native BF16
    write_status("MODEL loading Qwen/Qwen3-14B BF16")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        dtype=torch.bfloat16,
        device_map="cuda:0",
        attn_implementation="sdpa",
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    mods, mod_names = inject_dual_lora(
        model,
        cat_r=args.cat_r,
        cat_alpha=args.cat_alpha,
        task_r=args.task_r,
        task_alpha=args.task_alpha,
    )
    print(f"[MODEL] Wrapped {len(mods)} projections with DualLoRALinear", flush=True)

    # ── Phase A: Catalyst Pretraining (FineWeb-Edu) ──────────────────────────
    t_a = time.perf_counter()
    cat_params: list[torch.nn.Parameter] = []
    for m in mods:
        m.cat_active = True
        m.task_active = False
        m.cat_A.requires_grad_(True)
        m.cat_B.requires_grad_(True)
        m.task_A.requires_grad_(False)
        m.task_B.requires_grad_(False)
        cat_params.extend([m.cat_A, m.cat_B])
    n_cat_params = sum(p.numel() for p in cat_params)
    print(f"[PHASE A] Catalyst params={n_cat_params:,} | {args.cat_steps} steps x {args.cat_grad_accum}x{args.cat_micro_bs}x{args.cat_seq_len} tok", flush=True)

    cat_opt = torch.optim.AdamW(cat_params, lr=args.cat_lr, weight_decay=args.weight_decay)
    cat_warmup = max(5, int(args.cat_steps * 0.08))
    cat_losses: list[float] = []
    model.train()

    with (out_dir / "catalyst_log.jsonl").open("w", encoding="utf-8") as cf:
        for step in range(args.cat_steps):
            t_st = time.perf_counter()
            cur_lr = cosine_lr(args.cat_lr, step, args.cat_steps, cat_warmup)
            for pg in cat_opt.param_groups:
                pg["lr"] = cur_lr
            cat_opt.zero_grad(set_to_none=True)
            st_loss = 0.0
            base_idx = step * args.cat_grad_accum * args.cat_micro_bs
            for micro in range(args.cat_grad_accum):
                b_start = base_idx + micro * args.cat_micro_bs
                batch = cat_chunks[b_start : b_start + args.cat_micro_bs]
                inp_t = torch.tensor(batch, dtype=torch.long, device="cuda:0")
                st_loss += chunked_causal_lm_loss_backward(
                    model, inp_t, inp_t, chunk_size=256, loss_scale=1.0 / float(args.cat_grad_accum)
                )
                del inp_t
                if torch.cuda.memory_reserved(0) > 68 * (1024 ** 3):
                    torch.cuda.empty_cache()
            gn = float(torch.nn.utils.clip_grad_norm_(cat_params, 1.0).item())
            cat_opt.step()
            cat_losses.append(st_loss)
            dt_st = time.perf_counter() - t_st
            cf.write(json.dumps({"step": step + 1, "loss": round(st_loss, 5), "gn": round(gn, 4), "lr": round(cur_lr, 8), "sec": round(dt_st, 2)}) + "\n")
            cf.flush()
            if (step + 1) == 1 or (step + 1) % 10 == 0 or (step + 1) == args.cat_steps:
                peak_g = torch.cuda.max_memory_allocated(0) / (1024 ** 3)
                write_status(f"PHASE_A step {step+1}/{args.cat_steps} loss={st_loss:.4f} gn={gn:.3f} {dt_st:.1f}s/st peak={peak_g:.1f}G")

    cat_dw = lora_dw_frob(mods, "cat")
    cat_sec = round(time.perf_counter() - t_a, 2)
    del cat_opt, cat_params
    gc.collect()
    torch.cuda.empty_cache()
    write_status(f"PHASE_A_DONE {cat_sec:.0f}s loss={cat_losses[0]:.4f}->{cat_losses[-1]:.4f} cat_dw={cat_dw:.4f}")

    # ── Phase B: Frozen Catalyst + Task LoRA on OpenFrontier-10K ─────────────
    t_b = time.perf_counter()
    task_params: list[torch.nn.Parameter] = []
    for m in mods:
        m.cat_active = True
        m.task_active = True
        m.task_lambda = 1.0
        m.cat_A.requires_grad_(False)
        m.cat_B.requires_grad_(False)
        m.cat_A.grad = None
        m.cat_B.grad = None
        m.task_A.requires_grad_(True)
        m.task_B.requires_grad_(True)
        task_params.extend([m.task_A, m.task_B])
    n_task_params = sum(p.numel() for p in task_params)
    print(f"[PHASE B] Task params={n_task_params:,} | {task_steps} steps x {args.task_grad_accum} traces", flush=True)

    task_opt = torch.optim.AdamW(task_params, lr=args.task_lr, weight_decay=args.weight_decay)
    task_warmup = max(5, int(task_steps * 0.05))
    task_losses: list[float] = []
    max_cat_grads_nonzero = 0
    first_task_grads_nonzero = 0
    model.train()

    with (out_dir / "task_log.jsonl").open("w", encoding="utf-8") as tf:
        for step in range(task_steps):
            t_st = time.perf_counter()
            cur_lr = cosine_lr(args.task_lr, step, task_steps, task_warmup)
            for pg in task_opt.param_groups:
                pg["lr"] = cur_lr
            task_opt.zero_grad(set_to_none=True)
            st_loss = 0.0
            base_idx = step * args.task_grad_accum
            for micro in range(args.task_grad_accum):
                inp_ids, lbl_ids = train_enc[base_idx + micro]
                x = torch.tensor([inp_ids], dtype=torch.long, device="cuda:0")
                y = torch.tensor([lbl_ids], dtype=torch.long, device="cuda:0")
                st_loss += chunked_causal_lm_loss_backward(
                    model, x, y, chunk_size=256, loss_scale=1.0 / float(args.task_grad_accum)
                )
                del x, y
                if torch.cuda.memory_reserved(0) > 68 * (1024 ** 3):
                    torch.cuda.empty_cache()

            if step == 0 or (step + 1) % 50 == 0:
                cat_nz = sum(
                    1
                    for m in mods
                    if (m.cat_A.grad is not None and float(m.cat_A.grad.abs().sum().item()) > 0.0)
                    or (m.cat_B.grad is not None and float(m.cat_B.grad.abs().sum().item()) > 0.0)
                )
                task_nz = sum(
                    1
                    for m in mods
                    if (m.task_A.grad is not None and float(m.task_A.grad.abs().sum().item()) > 0.0)
                    or (m.task_B.grad is not None and float(m.task_B.grad.abs().sum().item()) > 0.0)
                )
                max_cat_grads_nonzero = max(max_cat_grads_nonzero, cat_nz)
                if step == 0:
                    first_task_grads_nonzero = task_nz
                assert cat_nz == 0, f"Catalyst grad leak at step {step+1}: {cat_nz}"
                assert task_nz > 0, f"Task grads all zero at step {step+1}"

            gn = float(torch.nn.utils.clip_grad_norm_(task_params, 1.0).item())
            task_opt.step()
            task_losses.append(st_loss)
            dt_st = time.perf_counter() - t_st
            tf.write(json.dumps({"step": step + 1, "loss": round(st_loss, 5), "gn": round(gn, 4), "lr": round(cur_lr, 8), "sec": round(dt_st, 2)}) + "\n")
            tf.flush()

            if (step + 1) == 150:
                export_peft_adapter(
                    adapters_dir / "step150",
                    mods,
                    mod_names,
                    lam=1.0,
                    task_r=args.task_r,
                    task_alpha=args.task_alpha,
                )
                print("[PHASE B] Saved intermediate checkpoint adapters/step150", flush=True)

            if (step + 1) == 1 or (step + 1) % 10 == 0 or (step + 1) == task_steps:
                peak_g = torch.cuda.max_memory_allocated(0) / (1024 ** 3)
                write_status(f"PHASE_B step {step+1}/{task_steps} loss={st_loss:.4f} gn={gn:.3f} {dt_st:.1f}s/st peak={peak_g:.1f}G")

    task_dw = lora_dw_frob(mods, "task")
    task_sec = round(time.perf_counter() - t_b, 2)
    del task_opt, task_params
    gc.collect()
    torch.cuda.empty_cache()

    # ── Phase C: Drop Catalyst, Single-Load Sweep & Export ───────────────────
    t_c = time.perf_counter()
    write_status("PHASE_C evaluating lambda sweep 0.0/0.50/0.75/1.00")
    model.eval()
    for m in mods:
        m.cat_active = False

    base_logits_cache: list[torch.Tensor] | None = None
    sweep_results: dict[str, Any] = {}
    lambdas = [0.0, 0.50, 0.75, 1.00]
    for lam in lambdas:
        for m in mods:
            m.task_active = lam != 0.0
            m.task_lambda = float(lam)
        wt4k = eval_wt2_ppl(model, wt_ids, seq_len=256, n_chunks=16)
        wt16k = eval_wt2_ppl(model, wt_ids, seq_len=1024, n_chunks=16)
        ret, base_logits_cache = eval_chat_retention(model, tokenizer, base_logits_cache)
        held = eval_heldout_of10k(model, held_enc)
        key = f"lam_{lam:.2f}"
        sweep_results[key] = {
            "lambda": lam,
            "wt2_ppl_4k": wt4k,
            "wt2_ppl_16k": wt16k,
            "chat_retention": ret,
            "heldout_of10k": held,
        }
        print(f"[PHASE C] {key}: {json.dumps(sweep_results[key])}", flush=True)

    exported_adapters: dict[str, Any] = {}
    for lam, tag in [(1.00, "lam_1p00"), (0.75, "lam_0p75"), (0.50, "lam_0p50")]:
        exported_adapters[tag] = export_peft_adapter(
            adapters_dir / tag,
            mods,
            mod_names,
            lam=lam,
            task_r=args.task_r,
            task_alpha=args.task_alpha,
        )

    phase_c_sec = round(time.perf_counter() - t_c, 2)
    peak_alloc_gib = round(torch.cuda.max_memory_allocated(0) / (1024 ** 3), 3)
    peak_res_gib = round(torch.cuda.max_memory_reserved(0) / (1024 ** 3), 3)

    report = {
        "run_id": "PB-R2-CAT-14B",
        "model": MODEL_NAME,
        "gpu": {"name": props.name, "total_gib": round(total_gib, 2), "cc": f"{props.major}.{props.minor}"},
        "seed": args.seed,
        "data": data_meta,
        "phase_a": {
            "cat_steps": args.cat_steps,
            "cat_micro_bs": args.cat_micro_bs,
            "cat_grad_accum": args.cat_grad_accum,
            "cat_seq_len": args.cat_seq_len,
            "cat_r": args.cat_r,
            "cat_alpha": args.cat_alpha,
            "cat_lr": args.cat_lr,
            "cat_params": n_cat_params,
            "loss_start": round(cat_losses[0], 5),
            "loss_end": round(cat_losses[-1], 5),
            "last10_mean": round(sum(cat_losses[-10:]) / min(10, len(cat_losses)), 5),
            "cat_dw_frob": cat_dw,
            "elapsed_sec": cat_sec,
        },
        "phase_b": {
            "task_steps": task_steps,
            "task_grad_accum": args.task_grad_accum,
            "max_seq_len": args.max_seq_len,
            "task_r": args.task_r,
            "task_alpha": args.task_alpha,
            "task_lr": args.task_lr,
            "task_params": n_task_params,
            "loss_start": round(task_losses[0], 5),
            "loss_end": round(task_losses[-1], 5),
            "last20_mean": round(sum(task_losses[-20:]) / min(20, len(task_losses)), 5),
            "task_dw_frob": task_dw,
            "first_task_grads_nonzero": first_task_grads_nonzero,
            "cat_grads_nonzero_max": max_cat_grads_nonzero,
            "elapsed_sec": task_sec,
        },
        "phase_c": {
            "sweep": sweep_results,
            "adapters": exported_adapters,
            "elapsed_sec": phase_c_sec,
        },
        "peak_alloc_gib": peak_alloc_gib,
        "peak_reserved_gib": peak_res_gib,
        "total_elapsed_sec": round(time.perf_counter() - t_all, 2),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    report_path = out_dir / "PB-R2-CAT-14B.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    zip_path = Path("/content/axyndra_14b_r2_release.zip")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(report_path, arcname="PB-R2-CAT-14B.json")
        for fp in sorted((adapters_dir / "lam_1p00").iterdir()):
            if fp.is_file():
                zf.write(fp, arcname=f"adapters/lam_1p00/{fp.name}")

    l0 = sweep_results["lam_0.00"]
    l75 = sweep_results["lam_0.75"]
    summary = (
        f"ALL_DONE {report['total_elapsed_sec']:.0f}s "
        f"wt4k={l0['wt2_ppl_4k']}->{l75['wt2_ppl_4k']} "
        f"kl75={l75['chat_retention']['mean_kl']:.4f} "
        f"held={l0['heldout_of10k']['nll']:.3f}->{l75['heldout_of10k']['nll']:.3f} "
        f"peak={peak_alloc_gib:.1f}G"
    )
    write_status(summary)
    print(json.dumps({"status": "ALL_DONE", "report": str(report_path), "zip": str(zip_path)}), flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        last = ""
        msg = str(exc).strip()
        if msg:
            last = msg.splitlines()[-1][:160]
        write_status(f"ERROR: {type(exc).__name__}: {last}")
        raise
