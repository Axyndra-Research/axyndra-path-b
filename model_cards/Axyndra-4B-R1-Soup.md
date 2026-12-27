---
license: apache-2.0
base_model: Qwen/Qwen3-4B
base_model_relation: merge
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
- model-soup
- weight-averaging
- catalyzed-finetuning
- rlvr
- qwen3
- axyndra
model-index:
- name: Axyndra-4B-R1-Soup
  results:
  - task:
      type: text-generation
      name: Mathematical Reasoning (Greedy, Strict Post-</think>)
    dataset:
      name: MATH-500 (8192)
      type: HuggingFaceH4/MATH-500
    metrics:
    - type: accuracy
      value: 86.0
      name: Accuracy (%)
  - task:
      type: text-generation
      name: Olympiad Reasoning (Greedy, Strict Post-</think>)
    dataset:
      name: AIME 2024 (8192)
      type: Maxwell-Jia/AIME_2024
    metrics:
    - type: accuracy
      value: 50.0
      name: Accuracy (%)
  - task:
      type: text-generation
      name: Competition Math (Greedy, Strict Post-</think>)
    dataset:
      name: AMC 2023 (8192)
      type: zwhe99/amc23
    metrics:
    - type: accuracy
      value: 82.5
      name: Accuracy (%)
  - task:
      type: text-generation
      name: Code Generation (Greedy, think_2048)
    dataset:
      name: HumanEval Dev (35)
      type: openai/openai_humaneval
    metrics:
    - type: accuracy
      value: 85.7
      name: Pass@1 (%)
  - task:
      type: text-generation
      name: Language Modeling
    dataset:
      name: WikiText-2 (4096 tok)
      type: Salesforce/wikitext
    metrics:
    - type: perplexity
      value: 21.16
      name: Perplexity (↓)
---

# Axyndra-4B-R1-Soup

> [!NOTE]
> **Standalone BF16 `safetensors` (`0` LoRA wrappers)** — exact 50/50 linear weight soup of `Axyndra-4B-R1` (Anchor-KL + RLVR) and `Axyndra-4B-R1-CatRLVR` (Catalyzed + RLVR), demonstrating zero mode barrier.

> [!TIP]
> **Best all-rounder `4B`:** Highest `think_2048` coding (`HumanEval 85.7%`, `30/35`), lowest `8192 MATH-500` truncations (`38/500`), and balanced `WT2 PPL 21.16`. Preprint: [Paper #8 · DOI 10.5281/zenodo.25585237](https://doi.org/10.5281/zenodo.25585237).

**`Axyndra-Research/Axyndra-4B-R1-Soup`** is a zero-cost **50/50 BF16 weight-space model soup** averaging all `398/398` tensors (in FP32, cast back to BF16) of:
- `0.5 ×` [`Axyndra-Research/Axyndra-4B-R1`](https://huggingface.co/Axyndra-Research/Axyndra-4B-R1) (Anchor-KL SFT + Adaptive-Budget RLVR)
- `0.5 ×` [`Axyndra-Research/Axyndra-4B-R1-CatRLVR`](https://huggingface.co/Axyndra-Research/Axyndra-4B-R1-CatRLVR) (Catalyzed Finetuning + Adaptive-Budget RLVR)

Despite descending from two distinct SFT objectives (Anchor-KL vs. Catalyst transplant), linear averaging shows **zero mode barrier** — delivering the **best tight-budget thinking code score (`HumanEval 85.7%` at `2048` tok)**, the **lowest `8192` `MATH-500` truncations (`38/500`)**, tied `4096` `AMC 2023` record (`60.0%`), and balanced `WT2 PPL` (`21.16`).

> **Paper #8 (Zenodo DOI):** [10.5281/zenodo.25585237](https://doi.org/10.5281/zenodo.25585237) · **Code & Ledger:** [Axyndra-Research/axyndra-path-b (`v1.0.0`)](https://github.com/Axyndra-Research/axyndra-path-b) · **All Path B Models:** [huggingface.co/Axyndra-Research](https://huggingface.co/Axyndra-Research)

![Axyndra 4B Family Benchmark Comparison](./assets/axyndra_4b_family_vs_base.png)

---

## Benchmark Results (`vLLM v0.27.1`, Greedy, Strict Post-`</think>`)

| Model | Budget | MATH-500 (`500`) | Tok / Tr. | AIME 2025 (`30`) | AIME 2024 (`30`) | AMC 2023 (`40`) | Oly. `/100` | WT2 PPL (↓) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Base Qwen3-4B` | 4096 | 276 (55.2%) | 3102 / 209 | 0 (0.0%) | 0 (0.0%) | 13 (32.5%) | 13 | 25.53 |
| **`Axyndra-4B-R1-Soup`** | 4096 | **385 (77.0%)** | **2188 / 90** | **5 (16.7%)** | **5 (16.7%)** | **24 (60.0%)** | **34** | **21.16** |
| `Base Qwen3-4B` | 8192 | 395 (79.0%) | 4156 / 83 | 5 (16.7%) | 7 (23.3%) | 25 (62.5%) | 37 | 25.53 |
| **`Axyndra-4B-R1-Soup`** | 8192 | **430 (86.0%)** | **2708 / 38** | **9 (30.0%)** | **15 (50.0%)** | **33 (82.5%)** | **57** | **21.16** |

### Tight-Budget Coding & Zero-Regression Check
- **`think_2048`:** `GSM8K 49/50 (98.0%, 676t)` | `MBPP 19/25 (76.0%)` | **`HumanEval 30/35 (85.7% — all-time 4B record, vs Base 20/35)`**
- **`nothink_512`:** `GSM8K 47/50 (94.0%)` | **`MBPP 19/25 (76.0%, beats Base 18/25)`** | `HumanEval 30/35 (85.7%)`

---

## Merge Verification
- Recipe: `0.5 * Axyndra-4B-R1-RLVR + 0.5 * Axyndra-4B-R1-CatRLVR` (`398/398` tensors averaged in FP32, cast to BF16).
- `model.safetensors` SHA-256: `499ecd9539b5b6cb3fc27b92ae7850c84a2cabea98e75f571c11d10bd10d5d6b`
- Zero LoRA wrappers; exact `Qwen3ForCausalLM` architecture.

---

## Quickstart
```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "Axyndra-Research/Axyndra-4B-R1-Soup"
tok = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id, torch_dtype=torch.bfloat16, device_map="auto"
)

msgs = [{"role": "user", "content": "Write a clean Python function to find the longest palindromic substring in O(n^2) time and O(1) space."}]
prompt = tok.apply_chat_template(
    msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True
)
inputs = tok(prompt, return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=2048, do_sample=False)
print(tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

## Sibling Models
[`Axyndra-4B-R1`](https://huggingface.co/Axyndra-Research/Axyndra-4B-R1) · [`Axyndra-4B-R1-CatRLVR`](https://huggingface.co/Axyndra-Research/Axyndra-4B-R1-CatRLVR) · [`Axyndra-4B-R1-Catalyzed`](https://huggingface.co/Axyndra-Research/Axyndra-4B-R1-Catalyzed) · [`Axyndra-14B-R1`](https://huggingface.co/Axyndra-Research/Axyndra-14B-R1) · [`Axyndra-35B-A3B-R1-LoRA`](https://huggingface.co/Axyndra-Research/Axyndra-35B-A3B-R1-LoRA)

## Intended Use & Limitations
- Recommended as the balanced **all-rounder `4B`** for mixed math + tight-budget Python coding on consumer hardware.
- Single-seed greedy evaluation on `n=30–40` Olympiad sets carries ±1–3 item binomial variance.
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
