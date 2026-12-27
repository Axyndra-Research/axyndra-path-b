---
license: apache-2.0
base_model: Qwen/Qwen3-4B
base_model_relation: finetune
pipeline_tag: text-generation
library_name: transformers
language:
- en
datasets:
- nvidia/OpenMathReasoning
- open-r1/Mixture-of-Thoughts
- HuggingFaceFW/fineweb-edu
tags:
- reasoning
- math
- code
- catalyzed-finetuning
- rlvr
- grpo
- dapo
- qwen3
- axyndra
- consumer-hardware
model-index:
- name: Axyndra-4B-R1-CatRLVR
  results:
  - task:
      type: text-generation
      name: Mathematical Reasoning (Greedy, Strict Post-</think>)
    dataset:
      name: MATH-500 (8192)
      type: HuggingFaceH4/MATH-500
    metrics:
    - type: accuracy
      value: 85.0
      name: Accuracy (%)
  - task:
      type: text-generation
      name: Mathematical Reasoning (Greedy, Strict Post-</think>)
    dataset:
      name: MATH-500 (4096)
      type: HuggingFaceH4/MATH-500
    metrics:
    - type: accuracy
      value: 77.4
      name: Accuracy (%)
  - task:
      type: text-generation
      name: Olympiad Reasoning (Greedy, Strict Post-</think>)
    dataset:
      name: AIME 2024 (4096)
      type: Maxwell-Jia/AIME_2024
    metrics:
    - type: accuracy
      value: 26.7
      name: Accuracy (%)
  - task:
      type: text-generation
      name: Olympiad Reasoning (Greedy, Strict Post-</think>)
    dataset:
      name: AIME 2024 (8192)
      type: Maxwell-Jia/AIME_2024
    metrics:
    - type: accuracy
      value: 46.7
      name: Accuracy (%)
  - task:
      type: text-generation
      name: Competition Math (Greedy, Strict Post-</think>)
    dataset:
      name: AMC 2023 (8192)
      type: zwhe99/amc23
    metrics:
    - type: accuracy
      value: 85.0
      name: Accuracy (%)
  - task:
      type: text-generation
      name: Language Modeling
    dataset:
      name: WikiText-2 (4096 tok)
      type: Salesforce/wikitext
    metrics:
    - type: perplexity
      value: 22.98
      name: Perplexity (↓)
---

# Axyndra-4B-R1-CatRLVR

> [!NOTE]
> **Standalone BF16 `safetensors` (`0` LoRA wrappers)** — compatible with `transformers`, `vLLM`, and `SGLang`. First open-weight stack of **Catalyzed Finetuning (`arXiv:2612.34081`) + Adaptive-Budget Thinking RLVR**.

> [!TIP]
> **Recommended settings:** Best `4096`-token consumer-budget checkpoint in Path B (`AIME 2024 26.7%`, Olympiad `36/100`), tying `8192` `AMC 2023` (`85.0%`). Preprint: [Paper #8 · DOI 10.5281/zenodo.25585237](https://doi.org/10.5281/zenodo.25585237).

![Catalyzed Finetuning and Path B Champions](./assets/axyndra_catalyzed_breakthrough_card.png)

**`Axyndra-Research/Axyndra-4B-R1-CatRLVR`** stacks **120 updates of Adaptive-Budget Thinking DAPO/GRPO RLVR** directly on top of our **Catalyzed Finetuning (`arXiv:2612.34081`)** `Qwen/Qwen3-4B` checkpoint. It delivers the strongest **consumer-budget `4,096` performance** in the entire Path B lineup while tying the **all-time `8,192` `AMC 2023` record (`85.0%`)** — and monotonically *improving* held-out chat retention throughout RLVR (`NLL 2.374 → 2.358`).

> **Paper #8 (Zenodo DOI):** [10.5281/zenodo.25585237](https://doi.org/10.5281/zenodo.25585237) · **Code & Ledger:** [Axyndra-Research/axyndra-path-b (`v1.0.0`)](https://github.com/Axyndra-Research/axyndra-path-b) · **All Path B Models:** [huggingface.co/Axyndra-Research](https://huggingface.co/Axyndra-Research)

---

## Highlights at a Glance
- **All-Time `4096` AIME 2024 Record (`4B`):** **`8/30 (26.7%)`** (vs `0/30` Base-4B, `1/30` Base-14B)
- **Tied All-Time `4096` Olympiad Record (`4B`):** **`36 / 100`** (vs `13/100` Base-4B, `15/100` Base-14B)
- **Tied All-Time `8192` AMC 2023 Record (`4B`):** **`34/40 (85.0%)`** (`+22.5 pp` vs Base-4B & Base-14B)
- **Beats Base-4B on Non-Thinking Code:** `nothink_512 MBPP` **`19/25 (76.0%)`** vs Base `18/25`
- **Monotonically Improving Retention During RLVR:** Chat `NLL 2.374 → 2.372 → 2.368 → 2.358` (`mean_kl=0.000596`)

![Axyndra 4B Family Benchmark Comparison](./assets/axyndra_4b_family_vs_base.png)

---

## Benchmark Results (`vLLM v0.27.1`, Greedy, Strict Post-`</think>`)

| Model | Budget | MATH-500 (`500`) | Tok / Tr. | AIME 2025 (`30`) | AIME 2024 (`30`) | AMC 2023 (`40`) | Oly. `/100` | WT2 PPL (↓) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Base Qwen3-4B` | 4096 | 276 (55.2%) | 3102 / 209 | 0 (0.0%) | 0 (0.0%) | 13 (32.5%) | 13 | 25.53 |
| **`Axyndra-4B-R1-CatRLVR`** | 4096 | **387 (77.4%)** | **2194 / 86** | **5 (16.7%)** | **8 (26.7%)** | **23 (57.5%)** | **36** | **22.98** |
| *Ref: `Base Qwen3-14B`* | 4096 | *298 (59.6%)* | *3016 / 188* | *0 (0.0%)* | *1 (3.3%)* | *14 (35.0%)* | *15* | *15.70* |
| `Base Qwen3-4B` | 8192 | 395 (79.0%) | 4156 / 83 | 5 (16.7%) | 7 (23.3%) | 25 (62.5%) | 37 | 25.53 |
| **`Axyndra-4B-R1-CatRLVR`** | 8192 | **425 (85.0%)** | **2724 / 42** | **10 (33.3%)** | **14 (46.7%)** | **34 (85.0%)** | **58** | **22.98** |
| *Ref: `Base Qwen3-14B`* | 8192 | *412 (82.4%)* | *3940 / 66* | *7 (23.3%)* | *11 (36.7%)* | *25 (62.5%)* | *43* | *15.70* |

### Dev Retention & Tight-Budget Check
- **`nothink_512`:** `MATH 9/30 | AIME24 0/30 | AMC23 5/40 | GSM8K 48/50 (96%) | MBPP 19/25 (76%) | HumanEval 30/35 (85.7%)`
- **`think_2048`:** `MATH 13/30 | AMC23 9/40 | GSM8K 49/50 (98%, 759t) | MBPP 20/25 (80%) | HumanEval 25/35 (71.4%)`

---

## Training Recipe & Provenance
- **Stage 1 — Catalyzed Finetuning (`PB-E007-CATALYZED-4B`, `arXiv:2612.34081`):**
  - Phase A: `100` `FineWeb-Edu` catalyst steps (`r=64, alpha=128, lr=3e-5`, `cat_dw=3.026`).
  - Phase B: `300` SFT steps (`4,800` concise R1 traces, `r=32, alpha=64, lr=1.5e-5, beta_anchor=0.0`, `task_dw=2.379`).
  - Phase C: Exact subtraction & transplant onto untouched `Qwen3-4B` (`λ=1.0`, `0` Anchor-KL).
- **Stage 2 — Adaptive-Budget Thinking DAPO/GRPO RLVR (`PB-E008-CAT-RLVR-4B`):**
  - `120/120` updates (`343` attempts, `34.99%` active rate, Spark RTX 3090, `peak=10.61 GiB`, `mean_k3_kl=0.000278`, `mean_anchor_kl=0.004669`, `dw=0.411`).
- **Zero-Leakage Audit:** `overlap_count_after_filter=0` (exact + 13-gram check across all eval suites and `1,609` sealed confirmation items).
- **Export Verification:** Standalone BF16 `safetensors` (`252/252` linear layers, `0` LoRA wrappers).
  - `model.safetensors` SHA-256: `7408587b1fbd8d001d22b779ca079af3276781ce4749532c55c96511af150e8d`

---

## Quickstart
```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "Axyndra-Research/Axyndra-4B-R1-CatRLVR"
tok = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id, torch_dtype=torch.bfloat16, device_map="auto"
)

msgs = [{"role": "user", "content": "Prove that there are infinitely many primes congruent to 3 mod 4."}]
prompt = tok.apply_chat_template(
    msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True
)
inputs = tok(prompt, return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=4096, do_sample=False)
print(tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

## Sibling Models
[`Axyndra-4B-R1`](https://huggingface.co/Axyndra-Research/Axyndra-4B-R1) · [`Axyndra-4B-R1-Catalyzed`](https://huggingface.co/Axyndra-Research/Axyndra-4B-R1-Catalyzed) · [`Axyndra-4B-R1-Soup`](https://huggingface.co/Axyndra-Research/Axyndra-4B-R1-Soup) · [`Axyndra-14B-R1`](https://huggingface.co/Axyndra-Research/Axyndra-14B-R1) · [`Axyndra-35B-A3B-R1-LoRA`](https://huggingface.co/Axyndra-Research/Axyndra-35B-A3B-R1-LoRA)

## Intended Use & Limitations
- Single-seed greedy decoding on `n=30–40` Olympiad sets carries ±1–3 item binomial variance.
- Slightly higher `WT2 PPL` (`22.98`) than Anchor-KL sibling `Axyndra-4B-R1` (`19.82`), though still `-10.0%` better than untouched `Base Qwen3-4B` (`25.53`).
- License: Apache 2.0.

## Prior Art & Acknowledgments

Our Dual-LoRA Catalyzed Finetuning (`Cat-LoRA`) workflow builds directly on and credits the following foundational research:

- **Catalyzed Finetuning:** Chen Henry Wu, Arnav Chavan, & Aditi Raghunathan (2026), *"Catalyzed Finetuning: Simulating Pretrained Models Improves Continual Learning for Post-Trained Models"*, [`arXiv:2612.34081`](https://arxiv.org/abs/2612.34081) — foundational catalytic finetuning paradigm (pretraining-simulated catalyst phase + task delta transplant).
- **Low-Rank Adaptation (LoRA):** Edward J. Hu et al. (2021), *"LoRA: Low-Rank Adaptation of Large Language Models"*, [`arXiv:2106.09685`](https://arxiv.org/abs/2106.09685).
- **Weight-Space Merging, Task Arithmetic & Model Soups:** Mitchell Wortsman et al. (2022), *"Robust Fine-Tuning of Zero-Shot Models (WiSE-FT)"*, [`arXiv:2109.01903`](https://arxiv.org/abs/2109.01903), and *"Model Soups: Averaging Weights of Multiple Fine-Tuned Models Improves Accuracy Without Increasing Inference Time"*, [`arXiv:2203.05482`](https://arxiv.org/abs/2203.05482); Gabriel Ilharco et al. (2022), *"Editing Models with Task Arithmetic"*, [`arXiv:2212.04089`](https://arxiv.org/abs/2212.04089).
- **Continual & Multi-Branch LoRA:** Xiao Wang et al. (2023), *"Orthogonal Subspace Learning for Language Model Continual Learning (O-LoRA)"*, [`arXiv:2310.14152`](https://arxiv.org/abs/2310.14152); Yan-Shuo Liang & Wu-Jun Li (2024), *"InfLoRA: Interference-Free Low-Rank Adaptation for Continual Learning"*, [`arXiv:2404.00228`](https://arxiv.org/abs/2404.00228).
- **Verifiable RL Post-Training (GRPO / DAPO):** DeepSeek-AI / Zhihong Shao et al. (2024), *"DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models (GRPO)"*, [`arXiv:2402.03300`](https://arxiv.org/abs/2402.03300); ByteDance Seed & Tsinghua AIR / Qiying Yu et al. (2025), *"DAPO: An Open-Source LLM Reinforcement Learning System at Scale"*, [`arXiv:2503.14476`](https://arxiv.org/abs/2503.14476).

## Citation
```bibtex
@misc{aleman2026pathb,
  title  = {Breaking the Overthinking Cliff on Consumer Hardware: Concise-R1 Distillation, Catalyzed Finetuning, and Adaptive-Budget Thinking RLVR},
  author = {Aleman, Christopher},
  year   = {2026},
  month  = dec,
  publisher = {Zenodo},
  doi    = {10.5281/zenodo.25585237},
  url    = {https://doi.org/10.5281/zenodo.25585237}
}
```
