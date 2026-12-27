---
license: apache-2.0
base_model: Qwen/Qwen3-14B
base_model_relation: finetune
pipeline_tag: text-generation
library_name: transformers
language:
- en
datasets:
- nvidia/OpenMathReasoning
- open-r1/Mixture-of-Thoughts
tags:
- reasoning
- math
- code
- deepseek-r1
- anchor-kl
- sft
- qwen3
- axyndra
- consumer-hardware
model-index:
- name: Axyndra-14B-R1
  results:
  - task:
      type: text-generation
      name: Mathematical Reasoning (Greedy, Strict Post-</think>)
    dataset:
      name: MATH-500 (8192)
      type: HuggingFaceH4/MATH-500
    metrics:
    - type: accuracy
      value: 86.8
      name: Accuracy (%)
  - task:
      type: text-generation
      name: Mathematical Reasoning (Greedy, Strict Post-</think>)
    dataset:
      name: MATH-500 (4096)
      type: HuggingFaceH4/MATH-500
    metrics:
    - type: accuracy
      value: 75.0
      name: Accuracy (%)
  - task:
      type: text-generation
      name: Olympiad Reasoning (Greedy, Strict Post-</think>)
    dataset:
      name: AIME 2025 (8192)
      type: MathArena/aime_2025
    metrics:
    - type: accuracy
      value: 33.3
      name: Accuracy (%)
  - task:
      type: text-generation
      name: Olympiad Reasoning (Greedy, Strict Post-</think>)
    dataset:
      name: AIME 2024 (8192)
      type: Maxwell-Jia/AIME_2024
    metrics:
    - type: accuracy
      value: 40.0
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
      value: 13.74
      name: Perplexity (↓)
---

# Axyndra-14B-R1

> [!NOTE]
> **Standalone BF16 `safetensors` (`0` LoRA wrappers)** — drop-in compatible with `transformers`, `vLLM`, and `SGLang`. Beats untouched `Qwen/Qwen3-14B` across **all 8/8** `n=600` confirmation cells.

> [!TIP]
> **Strongest general fluency + math checkpoint in Path B:** Cuts thinking tokens `19–28%` while lowering WikiText-2 PPL from `15.70 → 13.74 (−12.5%)`. Preprint: [Paper #8 · DOI 10.5281/zenodo.25585237](https://doi.org/10.5281/zenodo.25585237).

**`Axyndra-Research/Axyndra-14B-R1`** (`Axyndra-14B-R1-SFT`) is a standalone merged BF16 checkpoint fine-tuned from `Qwen/Qwen3-14B` using **Anchor Top-64 KL-regularized concise `DeepSeek-R1` distillation** (`4,800` strictly 13-gram decontaminated traces, `300` steps, `beta_anchor=0.5`, Spark GB10, `$0.00` cloud spend).

It **strictly dominates untouched `Qwen/Qwen3-14B` on all 8/8 `n=600` confirmation cells** (`4096` + `8192`), cuts thinking token usage by **19–28%**, preserves non-thinking coding & chat with **zero regression**, and improves WikiText-2 perplexity by **−12.5%**.

> **Paper #8 (Zenodo DOI):** [10.5281/zenodo.25585237](https://doi.org/10.5281/zenodo.25585237) · **Code & Ledger:** [Axyndra-Research/axyndra-path-b (`v1.0.0`)](https://github.com/Axyndra-Research/axyndra-path-b) · **All Path B Models:** [huggingface.co/Axyndra-Research](https://huggingface.co/Axyndra-Research)

![Axyndra 14B vs Base Benchmark Comparison](./assets/axyndra_14b_vs_base.png)

---

## Full Benchmark Results (`vLLM v0.27.1`, Greedy, Strict Post-`</think>`)

### Confirmation Matrix (`n=600` per budget)

| Model | Budget | MATH-500 (`500`) | Tok / Tr. | AIME 2025 (`30`) | AIME 2024 (`30`) | AMC 2023 (`40`) | Oly. `/100` | WT2 PPL (↓) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Base Qwen3-14B` | 4096 | 298 (59.6%) | 3016 / 188 | 0 (0.0%) | 1 (3.3%) | 14 (35.0%) | 15 | 15.70 |
| **`Axyndra-14B-R1`** | 4096 | **375 (75.0%)** | **2311 / 108** | **4 (13.3%)** | **3 (10.0%)** | **19 (47.5%)** | **26** | **13.74** |
| `Base Qwen3-14B` | 8192 | 412 (82.4%) | 3940 / 66 | 7 (23.3%) | 11 (36.7%) | 25 (62.5%) | 43 | 15.70 |
| **`Axyndra-14B-R1`** | 8192 | **434 (86.8%)** | **2844 / 41** | **10 (33.3%)** | **12 (40.0%)** | **34 (85.0%)** | **56** | **13.74** |

### Zero-Regression & Tight-Budget Dev Suites

| Model | Arm | MATH L3–5 (`30`) | AIME24 (`30`) | AMC23 (`40`) | GSM8K (`50`) | MBPP (`25`) | HumanEval (`35`) |
|---|---|---:|---:|---:|---:|---:|---:|
| `Base Qwen3-14B` | `nothink_512` | 9 | 0 | 5 | 49 | 24 | 33 |
| **`Axyndra-14B-R1`** | `nothink_512` | **11** | **1** | 5 | 49 | 24 | 33 |
| `Base Qwen3-14B` | `think_2048` | 5 | 0 | 5 | 44 (1057t) | 17 | 17 |
| **`Axyndra-14B-R1`** | `think_2048` | **10** | 0 | **9** | **49 (657t)** | **20** | **24** |

---

## Training Recipe & Provenance
- **Method (`PB-E001-SFT-14B`):** `300` steps (`4,800` verified concise `DeepSeek-R1` traces, LoRA `r=32, alpha=64`, `beta_anchor=0.5`, Spark GB10 `peak=31.22 GiB`, `final_sft_loss=0.4413`, `mean_anchor_kl=0.0052`, `dw=2.084`).
- **Retention:** Held-out chat NLL `2.9859 → 2.7302 (−0.256)`, `mean_kl=0.00447`; apples-to-apples WT2 PPL `15.70 → 13.74 (−12.5%)`.
- **Zero-Leakage Audit:** `overlap_count_after_filter=0` (exact + 13-gram check against all eval suites and `1,609` sealed confirmation items).
- **Export Verification:** Permanently merged & unwrapped standalone BF16 `safetensors` (`280/280` linear layers, `0` LoRA wrappers).
  - `model.safetensors` SHA-256: `ffea18df19b85ffaaf49856d6b2a10cc8dbb0a5b2b1cdd7357bcfc88d022341a`

---

## Quickstart
```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "Axyndra-Research/Axyndra-14B-R1"
tok = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id, torch_dtype=torch.bfloat16, device_map="auto"
)

msgs = [{"role": "user", "content": "Evaluate the sum from k=1 to infinity of k / 2^k."}]
prompt = tok.apply_chat_template(
    msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True
)
inputs = tok(prompt, return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=4096, do_sample=False)
print(tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

## Sibling Models
[`Axyndra-4B-R1`](https://huggingface.co/Axyndra-Research/Axyndra-4B-R1) · [`Axyndra-4B-R1-CatRLVR`](https://huggingface.co/Axyndra-Research/Axyndra-4B-R1-CatRLVR) · [`Axyndra-4B-R1-Catalyzed`](https://huggingface.co/Axyndra-Research/Axyndra-4B-R1-Catalyzed) · [`Axyndra-4B-R1-Soup`](https://huggingface.co/Axyndra-Research/Axyndra-4B-R1-Soup) · [`Axyndra-35B-A3B-R1-LoRA`](https://huggingface.co/Axyndra-Research/Axyndra-35B-A3B-R1-LoRA)

## Intended Use & Limitations
- Strongest **general-purpose fluency + math** checkpoint in Path B (`WT2 PPL 13.74`, `MATH-500 86.8%`, `AMC 2023 85.0%`).
- Note: RLVR and Catalyzed Finetuning have **not yet been applied** to `14B`, leaving significant headroom for Olympiad gains in future runs.
- Single-seed greedy decoding on `n=30–40` Olympiad sets carries ±1–3 item binomial variance.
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
