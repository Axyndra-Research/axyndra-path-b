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
- catalyzed-finetuning
- sft
- deepseek-r1
- qwen3
- axyndra
- consumer-hardware
model-index:
- name: Axyndra-4B-R1-Catalyzed
  results:
  - task:
      type: text-generation
      name: Mathematical Reasoning (Greedy, Strict Post-</think>)
    dataset:
      name: MATH-500 (8192)
      type: HuggingFaceH4/MATH-500
    metrics:
    - type: accuracy
      value: 85.6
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
      value: 53.3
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
      name: Language Modeling
    dataset:
      name: WikiText-2 (4096 tok)
      type: Salesforce/wikitext
    metrics:
    - type: perplexity
      value: 23.02
      name: Perplexity (↓)
---

# Axyndra-4B-R1-Catalyzed

> [!NOTE]
> **Standalone BF16 `safetensors` (`0` LoRA wrappers)** — pure SFT (`0` RLVR, `0` Anchor-KL) reproducing exact three-phase Catalyzed Finetuning ([`arXiv:2612.34081`](https://arxiv.org/abs/2612.34081)) on `Qwen/Qwen3-4B`.

> [!TIP]
> **Best operating point:** Use `max_new_tokens=8192` for peak Olympiad performance (**`AIME 2024 53.3%`** and **`59/100`** combined Olympiad — both all-time `4B` records in Path B). Preprint: [Paper #8 · DOI 10.5281/zenodo.25585237](https://doi.org/10.5281/zenodo.25585237).

![Catalyzed Finetuning Breakthrough Card](./assets/axyndra_catalyzed_breakthrough_card.png)

**`Axyndra-Research/Axyndra-4B-R1-Catalyzed`** is a **pure SFT** (`0` RLVR, `0` Anchor-KL) experiment implementing exact three-phase **Catalyzed Finetuning** ([Wu, Chavan & Raghunathan, `arXiv:2612.34081`](https://arxiv.org/abs/2612.34081)) on `Qwen/Qwen3-4B`.

Trained on the **exact same `4,800` traces, seed (`20261222`), and `300`-step schedule** as our Anchor-KL baseline (`4B-SFT1`), Catalyst transplant unlocked **`1.66×` greater weight plasticity**, jumping **`AIME 2024` by `+20.0 pp` (`33.3% → 53.3%`)** and reaching the **#1 combined `8192` Olympiad score (`59/100`)** of any Path B `4B` model — without a single step of RLVR!

> **Paper #8 (Zenodo DOI):** [10.5281/zenodo.25585237](https://doi.org/10.5281/zenodo.25585237) · **Code & Ledger:** [Axyndra-Research/axyndra-path-b (`v1.0.0`)](https://github.com/Axyndra-Research/axyndra-path-b) · **All Path B Models:** [huggingface.co/Axyndra-Research](https://huggingface.co/Axyndra-Research)

---

## Matched 4,800-Trace Ablation (`confirm_think_8192`)

| Model (Same 4,800 Traces, Seed, LR) | Anchor-KL | RLVR | MATH-500 (`500`) | AIME 2025 (`30`) | AIME 2024 (`30`) | AMC 2023 (`40`) | Oly. `/100` | Plasticity (`dw`) | WT2 PPL (↓) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Base Qwen3-4B` | — | — | 395 (79.0%) | 5 (16.7%) | 7 (23.3%) | 25 (62.5%) | 37 | — | 25.53 |
| `4B-SFT1` (Matched Control) | `β=0.5` | 0 | **430 (86.0%)** | 10 (33.3%) | 10 (33.3%) | 31 (77.5%) | 51 | `1.44` | **19.87** |
| **`4B-Catalyzed` (this)** | **`β=0.0`** | **0** | 428 (85.6%) | 10 (33.3%) | **16 (53.3%)** | **33 (82.5%)** | **59** | **`2.38 (1.66×)`** | 23.02 |

### `confirm_think_4096` & Dev Suites
- **`confirm_think_4096`:** `MATH-500 371/500 (74.2%, 2292t)` | `AIME25 4/30 (13.3%)` | `AIME24 5/30 (16.7%)` | `AMC23 18/40 (45.0%)`
- **`nothink_512`:** `MATH 11/30 | AIME24 0/30 | AMC23 4/40 | GSM8K 47/50 | MBPP 18/25 | HumanEval 30/35`
- **`think_2048`:** `MATH 12/30 | AMC23 11/40 | GSM8K 49/50 (98.0%, 764t) | MBPP 17/25 | HumanEval 26/35`

---

## Exact Three-Phase Method (`path_b/train/catalyzed_sft.py`)
1. **Phase A (Catalyst):** Train temporary LoRA (`r=64, alpha=128, lr=3e-5`) for `100` steps on clean, decontaminated `FineWeb-Edu` (`~2.57M` tok pool, `cat_dw=3.026`, `WT2 PPL 25.07 → 16.27`).
2. **Phase B (Task SFT):** Train fresh task LoRA (`r=32, alpha=64, lr=1.5e-5, beta_anchor=0.0`) on `4,800` concise `DeepSeek-R1` traces (`final_sft_loss=0.4714`, `task_dw=2.379`).
3. **Phase C (Exact Transplant):** Discard the catalyst update completely and apply $\theta = \theta_{\text{post}} + \lambda (\theta_{\text{sim-ft}} - \theta_{\text{sim}})$ at `λ=1.0` (unit-tested to `< 1e-6` exact parity; bit-identical CPU merge on x86 and ARM).
- **Zero-Leakage Audit:** `overlap_count_after_filter=0` across all eval suites, catalyst chunks, and `1,609` sealed confirmation items.
- **Export Verification:** Standalone BF16 `safetensors` (`252/252` linear layers, `0` LoRA wrappers).
  - `model.safetensors` SHA-256: `4c20dfb6ada71f8e048932e2c3bdb4917d80e53c0c8864f9bcd9a2bba605f909`

---

## Quickstart
```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "Axyndra-Research/Axyndra-4B-R1-Catalyzed"
tok = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id, torch_dtype=torch.bfloat16, device_map="auto"
)

msgs = [{"role": "user", "content": "How many positive integer divisors does 2^5 * 3^4 * 5^2 have that are perfect squares?"}]
prompt = tok.apply_chat_template(
    msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True
)
inputs = tok(prompt, return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=8192, do_sample=False)
print(tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

## Sibling Models
[`Axyndra-4B-R1`](https://huggingface.co/Axyndra-Research/Axyndra-4B-R1) · [`Axyndra-4B-R1-CatRLVR`](https://huggingface.co/Axyndra-Research/Axyndra-4B-R1-CatRLVR) · [`Axyndra-4B-R1-Soup`](https://huggingface.co/Axyndra-Research/Axyndra-4B-R1-Soup) · [`Axyndra-14B-R1`](https://huggingface.co/Axyndra-Research/Axyndra-14B-R1) · [`Axyndra-35B-A3B-R1-LoRA`](https://huggingface.co/Axyndra-Research/Axyndra-35B-A3B-R1-LoRA)

## Intended Use & Limitations
- Best suited for deep-thinking (`8192`) math/Olympiad reasoning and research on Catalyzed Finetuning plasticity.
- For tighter `4096` budgets, prefer [`Axyndra-Research/Axyndra-4B-R1-CatRLVR`](https://huggingface.co/Axyndra-Research/Axyndra-4B-R1-CatRLVR) or [`Axyndra-Research/Axyndra-4B-R1`](https://huggingface.co/Axyndra-Research/Axyndra-4B-R1).
- Single-seed greedy decoding on `n=30–40` sets carries ±1–3 item binomial variance.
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
