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
tags:
- reasoning
- math
- code
- deepseek-r1
- rlvr
- grpo
- dapo
- qwen3
- axyndra
- consumer-hardware
model-index:
- name: Axyndra-4B-R1
  results:
  - task:
      type: text-generation
      name: Mathematical Reasoning (Greedy, Strict Post-</think>)
    dataset:
      name: MATH-500 (8192)
      type: HuggingFaceH4/MATH-500
    metrics:
    - type: accuracy
      value: 86.2
      name: Accuracy (%)
  - task:
      type: text-generation
      name: Mathematical Reasoning (Greedy, Strict Post-</think>)
    dataset:
      name: MATH-500 (4096)
      type: HuggingFaceH4/MATH-500
    metrics:
    - type: accuracy
      value: 77.2
      name: Accuracy (%)
  - task:
      type: text-generation
      name: Olympiad Reasoning (Greedy, Strict Post-</think>)
    dataset:
      name: AIME 2025 (8192)
      type: MathArena/aime_2025
    metrics:
    - type: accuracy
      value: 40.0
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
      value: 77.5
      name: Accuracy (%)
  - task:
      type: text-generation
      name: Language Modeling
    dataset:
      name: WikiText-2 (4096 tok)
      type: Salesforce/wikitext
    metrics:
    - type: perplexity
      value: 19.82
      name: Perplexity (↓)
---

# Axyndra-4B-R1 *(Flagship `4B-RLVR`)*

> [!NOTE]
> **Standalone BF16 `safetensors` (`0` LoRA wrappers)** — drop-in compatible with `transformers`, `vLLM`, `SGLang`, and `llama.cpp` conversion. Trained end-to-end on consumer hardware (`$0.00` cloud spend).

> [!TIP]
> **Recommended settings:** `enable_thinking=True`, `max_new_tokens=4096` (fast daily driver, `+22.0 pp` vs Base MATH-500) or `8192` (deep Olympiad mode, `2.4×` AIME 2025). Preprint: [Paper #8 · DOI 10.5281/zenodo.25585237](https://doi.org/10.5281/zenodo.25585237).

![Axyndra-4B-R1 Hero Launch Card](./assets/axyndra_4b_hero_launch_card.png)

**`Axyndra-Research/Axyndra-4B-R1`** is the flagship reasoning model of **Axyndra Path B v1.0.0**, trained from `Qwen/Qwen3-4B` on consumer hardware (`$0.00` cloud spend) using **4,800 strictly 13-gram decontaminated concise `DeepSeek-R1` traces** followed by **120 updates of memory-lean Adaptive-Budget Thinking DAPO/GRPO RLVR**.

At practical consumer budgets (`4,096` and `8,192` tokens), this **4B** checkpoint **eliminates the overthinking cliff** and **outperforms untouched `Qwen/Qwen3-14B` (3.5× larger) on all 4/4 `n=600` confirmation suites** while generating **35.8% fewer tokens** and improving WikiText-2 perplexity by **−22.4%**.

> **Paper #8 (Zenodo DOI):** [10.5281/zenodo.25585237](https://doi.org/10.5281/zenodo.25585237) · **Code & Ledger:** [Axyndra-Research/axyndra-path-b (`v1.0.0`)](https://github.com/Axyndra-Research/axyndra-path-b) · **All Path B Models:** [huggingface.co/Axyndra-Research](https://huggingface.co/Axyndra-Research)

---

## Highlights at a Glance
- **`2.4×` AIME 2025 (`8192`):** `16.7% → 40.0%` (`5/30 → 12/30`, all-time Path B `4B` record)
- **`2.1×` AIME 2024 (`8192`):** `23.3% → 50.0%` (`7/30 → 15/30`)
- **`+22.0 pp` MATH-500 (`4096`):** `55.2% → 77.2%` (`276/500 → 386/500`, truncations cut `209 → 91`)
- **`−35.8%` tokens (`8192` MATH-500):** `4,156 → 2,670` mean tokens (faster responses on consumer GPUs)
- **`−22.4%` WikiText-2 PPL:** `25.53 → 19.82` (general fluency *improved*, zero catastrophic forgetting)
- **`908 / 1,200` total confirmation solves** across `4096 + 8192` (highest overall score in the `4B` family)

![Axyndra 4B Family Benchmark Comparison](./assets/axyndra_4b_family_vs_base.png)

---

## Full Benchmark Results (`vLLM v0.27.1`, Greedy, Strict Post-`</think>`)

All scores strictly extract answers **after** the closing `</think>` tag; answers trapped inside unclosed `<think>` blocks are scored incorrect.

### Confirmation Matrix (`n=600` per budget)

| Model | Budget | MATH-500 (`500`) | Tok / Tr. | AIME 2025 (`30`) | AIME 2024 (`30`) | AMC 2023 (`40`) | Oly. `/100` | WT2 PPL (↓) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Base Qwen3-4B` | 4096 | 276 (55.2%) | 3102 / 209 | 0 (0.0%) | 0 (0.0%) | 13 (32.5%) | 13 | 25.53 |
| **`Axyndra-4B-R1` (this)** | 4096 | **386 (77.2%)** | **2187 / 91** | **5 (16.7%)** | **5 (16.7%)** | **23 (57.5%)** | **33** | **19.82** |
| *Ref: `Base Qwen3-14B`* | 4096 | *298 (59.6%)* | *3016 / 188* | *0 (0.0%)* | *1 (3.3%)* | *14 (35.0%)* | *15* | *15.70* |
| `Base Qwen3-4B` | 8192 | 395 (79.0%) | 4156 / 83 | 5 (16.7%) | 7 (23.3%) | 25 (62.5%) | 37 | 25.53 |
| **`Axyndra-4B-R1` (this)** | 8192 | **431 (86.2%)** | **2670 / 39** | **12 (40.0%)** | **15 (50.0%)** | **31 (77.5%)** | **58** | **19.82** |
| *Ref: `Base Qwen3-14B`* | 8192 | *412 (82.4%)* | *3940 / 66* | *7 (23.3%)* | *11 (36.7%)* | *25 (62.5%)* | *43* | *15.70* |

### Zero-Regression & Tight-Budget Dev Suites

| Model | Arm | MATH L3–5 (`30`) | AIME24 (`30`) | AMC23 (`40`) | GSM8K (`50`) | MBPP (`25`) | HumanEval (`35`) |
|---|---|---:|---:|---:|---:|---:|---:|
| `Base Qwen3-4B` | `nothink_512` | 11 | 0 | 5 | 49 | 18 | 30 |
| **`Axyndra-4B-R1`** | `nothink_512` | 10 | 1 | 5 | 47 | 17 | 30 |
| `Base Qwen3-4B` | `think_2048` | 3 | 0 | 2 | 42 (1201t) | 15 | 20 |
| **`Axyndra-4B-R1`** | `think_2048` | **13** | 0 | **9** | **48 (670t)** | **20** | **28** |

---

## Sibling Models in Axyndra Path B
| Repository | Method | Best Operating Point |
|---|---|---|
| **[`Axyndra-Research/Axyndra-4B-R1`](https://huggingface.co/Axyndra-Research/Axyndra-4B-R1)** *(this)* | Anchor-KL SFT + RLVR | Flagship overall (`908/1200`), **`40.0%` AIME25**, `WT2 PPL 19.82` |
| [`Axyndra-Research/Axyndra-4B-R1-CatRLVR`](https://huggingface.co/Axyndra-Research/Axyndra-4B-R1-CatRLVR) | Catalyzed SFT + RLVR | Best `4096` cliff breaker (**`26.7%` AIME24**, `36/100` Oly.), **`85.0%` AMC23** |
| [`Axyndra-Research/Axyndra-4B-R1-Catalyzed`](https://huggingface.co/Axyndra-Research/Axyndra-4B-R1-Catalyzed) | Pure Catalyzed SFT (`0` RLVR) | Best `8192` AIME24 (**`53.3%`**) & Olympiad (**`59/100`**) |
| [`Axyndra-Research/Axyndra-4B-R1-Soup`](https://huggingface.co/Axyndra-Research/Axyndra-4B-R1-Soup) | 50/50 BF16 `RLVR + CatRLVR` | Best `think_2048` code (**`85.7%` HE**), lowest `MATH` truncs (`38/500`) |
| [`Axyndra-Research/Axyndra-14B-R1`](https://huggingface.co/Axyndra-Research/Axyndra-14B-R1) | `Qwen3-14B` Anchor-KL SFT | **`86.8%` MATH-500**, **`85.0%` AMC23**, `WT2 PPL 13.74` (`8/8` wins) |
| [`Axyndra-Research/Axyndra-35B-A3B-R1-LoRA`](https://huggingface.co/Axyndra-Research/Axyndra-35B-A3B-R1-LoRA) | `Qwen4-35B` PEFT LoRA | Research artifact documenting off-policy conciseness regime boundary |

---

## Training Recipe & Provenance
- **Stage 1 — Anchor-KL Concise-R1 SFT (`PB-E001-SFT-4B`):**
  - `4,800` verified concise `DeepSeek-R1` `<think>` traces (`p50=1,403` tok, `max_seq_len=2304`, `300` steps @ effective batch `16`, `lr=1.5e-5`, LoRA `r=32, alpha=64`, Anchor Top-64 KL `beta_anchor=0.5`, local RTX 4090 `24 GiB`, peak `11.65 GiB`).
- **Stage 2 — Adaptive-Budget Thinking DAPO/GRPO RLVR (`PB-E003-RLVR-4B`):**
  - `120` active dynamic-sampling updates (`G=6`, `temp=0.8`, `max_new_tokens=2048`, `sweet_spot=1200`, `lr=1.5e-5`, LoRA `r=16, alpha=32`, `beta_kl=0.04`, `beta_anchor=0.5`, Spark RTX 3090 `24 GiB`, peak `10.61 GiB`).
  - Reward: `+1.25` verified correct concise (`≤1,200t`), linearly decayed `+1.00..+1.25` (`≤2,048t`), `0.00` wrong concise, `−0.30` truncated/unclosed.
- **Zero-Leakage Audit:** Both exact normalized text and 13-gram substring checks (`overlap_count_after_filter=0`) against `MATH-500`, `AIME 2024`, `AIME 2025`, `AMC 2023`, `HumanEval`, `MBPP` test, and `1,609` sealed confirmation items.
- **Export Verification:** Permanently merged & unwrapped standalone BF16 `safetensors` (`252/252` linear layers, `0` LoRA wrappers).
  - `model.safetensors` SHA-256: `bb736182e7cb7866bb43a6e4d32d5e46e27b54cceb7357a640e0f38aa631f804`

---

## Quickstart

### `transformers`
```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "Axyndra-Research/Axyndra-4B-R1"
tok = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id, torch_dtype=torch.bfloat16, device_map="auto"
)

msgs = [{"role": "user", "content": "Find all real x such that x^3 - 3x = 2."}]
prompt = tok.apply_chat_template(
    msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True
)
inputs = tok(prompt, return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=4096, do_sample=False)
print(tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

### `vLLM` (Recommended for High Throughput)
```python
from vllm import LLM, SamplingParams

llm = LLM(model="Axyndra-Research/Axyndra-4B-R1", dtype="bfloat16", max_model_len=9216)
sp = SamplingParams(temperature=0.0, max_tokens=4096)
```

---

## Intended Use & Limitations
- **Intended Use:** Local mathematical/STEM reasoning, structured problem solving, and tight-budget Python coding on consumer GPUs (fits in `~8–10 GiB` BF16 or `~3 GiB` 4-bit).
- **Limitations:** Single-seed greedy evaluation on `n=30–40` Olympiad subsets carries ±1–3 item binomial variance. Abstract visual/grid reasoning (`ARC-AGI-1` dev `0/16` exact solves despite `+12.4 pp` cell accuracy) remains constrained by 4B parameter capacity. Standard safety filtering is recommended for user-facing deployments.
- **License:** Apache 2.0 (inherits base `Qwen/Qwen3-4B` terms).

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
