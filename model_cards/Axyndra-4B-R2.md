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
- aimar00/OpenFrontier-10K
tags:
- reasoning
- math
- code
- catalyzed-finetuning
- rlvr
- grpo
- dapo
- model-soup
- qwen3
- axyndra
- consumer-hardware
model-index:
- name: Axyndra-4B-R2
  results:
  - task:
      type: text-generation
      name: Mathematical Reasoning (Greedy, Strict Post-</think>)
    dataset:
      name: MATH-500 (8192)
      type: HuggingFaceH4/MATH-500
    metrics:
    - type: accuracy
      value: 85.2
      name: Accuracy (%)
  - task:
      type: text-generation
      name: Mathematical Reasoning (Greedy, Strict Post-</think>)
    dataset:
      name: MATH-500 (4096)
      type: HuggingFaceH4/MATH-500
    metrics:
    - type: accuracy
      value: 81.6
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
      name: Olympiad Reasoning (Greedy, Strict Post-</think>)
    dataset:
      name: AIME 2025 (8192)
      type: MathArena/aime_2025
    metrics:
    - type: accuracy
      value: 26.7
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
      name: Graduate-Level Scientific Reasoning (Greedy, Strict Post-</think>)
    dataset:
      name: GPQA Diamond (8192)
      type: Idavidrein/gpqa
    metrics:
    - type: accuracy
      value: 42.93
      name: Accuracy (%)
  - task:
      type: text-generation
      name: Olympiad Reasoning (Greedy, Strict Post-</think>)
    dataset:
      name: HMMT Feb 2025 (8192)
      type: MathArena/hmmt_feb_2025
    metrics:
    - type: accuracy
      value: 20.0
      name: Accuracy (%)
  - task:
      type: text-generation
      name: Coding (Greedy, Strict Post-</think>)
    dataset:
      name: HumanEval+ (8192)
      type: evalplus/humanevalplus
    metrics:
    - type: accuracy
      value: 73.17
      name: Accuracy (%)
  - task:
      type: text-generation
      name: Coding (Greedy, Strict Post-</think>)
    dataset:
      name: MBPP+ (4096)
      type: evalplus/mbppplus
    metrics:
    - type: accuracy
      value: 74.87
      name: Accuracy (%)
  - task:
      type: text-generation
      name: Instruction Following (Greedy, Strict Post-</think>)
    dataset:
      name: IFEval (4096)
      type: google/IFEval
    metrics:
    - type: accuracy
      value: 75.05
      name: Prompt-Strict Accuracy (%)
  - task:
      type: text-generation
      name: Language Modeling
    dataset:
      name: WikiText-2 (16384 tok)
      type: Salesforce/wikitext
    metrics:
    - type: perplexity
      value: 18.51
      name: Perplexity (↓)
---

> **This repository hosts the flagship `Axyndra-4B-R2` (`Soup`: `0.5 × R2-Cat-L050 + 0.5 × R2-CatRLVR`)** — All-time Axyndra 4B record: **`933/1,200 (77.8%)`** Math (`MATH-500 85.2%`, `AIME24 46.7%`, `AMC23 85.0%`), **paired `8K` Tier 1 Frontier `494/770 (64.2%)` vs Base `468/770 (60.8%)` (`GPQA Diamond 42.9% [+12.1 pp]`, `HMMT Feb 2025 20.0% [3.0×]`, `HumanEval+ 73.2%`) at `1.61×` faster wall-clock (`−32.7%` tokens)**, `1,488/2,311 (64.4%)` Tier 1 @ `4K`, `WT2 16K = 18.51`, `5.0×` less KL drift than standard SFT. Paper #9: [`doi:10.5281/zenodo.25613747`](https://doi.org/10.5281/zenodo.25613747).

# Axyndra-4B-R2

![Axyndra-4B-R2 Hero Launch Card](figures/axyndra_4b_r2_hero_card.png)

**`Axyndra-4B-R2`** is the Round-2 flagship 4B reasoning model from **Axyndra Research**, built by combining **Continual Catalyzed Finetuning** (`arXiv:2612.34081`), **Adaptive-Budget Thinking RLVR**, and **linear weight-space model souping** (`0.5 × R2-Cat-L050 + 0.5 × R2-CatRLVR`, sharing the exact `Axyndra-4B-R1-Catalyzed` ancestor). Trained entirely on consumer hardware (**`$0.00` cloud spend** on RTX 4090 & RTX 3090).

### Highlights
- **All-time Axyndra 4B Confirmation Record: `933 / 1,200 (77.8%)`** across `4,096t + 8,192t` (`MATH-500`, `AIME 2025`, `AIME 2024`, `AMC 2023`):
  - **`confirm_think_4096`:** **`451 / 600 (75.2%)`** (`MATH-500 81.6%`, `AMC 2023 67.5%`, `AIME 2024 30.0%`, `AIME 2025 23.3%`)
  - **`confirm_think_8192`:** **`482 / 600 (80.3%)`** — *first 4B model over 80%* (**`MATH-500 85.2%`**, **`AMC 2023 85.0%`**, **`AIME 2024 46.7%`**, `AIME 2025 26.7%`)
  - Beats **`Qwen3-4B` Base (`721`) by `+212`**, **`Qwen3-14B` Base (`768`) by `+165`**, **`14B-SFT` (`891`) by `+42`**, **`R2-STD-L075` (`740`) by `+193`**, and **`Axyndra-4B-R1` (`908`) by `+25`**!
- **Frozen Tier 1 Generalization (`n = 2,311`, `4,096t`, `thinking=ON`):** **`1,488 / 2,311 (64.4%)`** (`+204` vs Base, `+34` vs `4B-R1-RLVR`):
  - **New 4B `MBPP+` record:** **`74.87%` (`283/378`)**
  - **`IFEval`:** **`75.05%` prompt / `82.01%` inst (`406/541`)**
  - **`MMLU-Pro 1000`:** **`61.70%` (`617/1,000`, `+13.8 pp` vs Base)**
  - **`HMMT Feb 2025`:** **`10.00%` (`3/30`, ties 4B record)**
  - **`GPQA Diamond`:** **`31.82%` (`63/198`, `2.43×` Base)**
  - **`HumanEval+`:** **`70.73%` (`116/164`, `+9.1 pp` vs Base)**
- **Strictly Paired `8,192t` Tier 1 Frontier (`n = 770`, `vLLM` BF16, `seed = 20261224`):** **`494 / 770 (64.16%)`** vs `Qwen3-4B` Base `468 / 770 (60.78%)` (**`+26 / +3.38 pp`**, **`1.61×` faster wall-clock**, **`−32.7%` fewer output tokens**):
  - **`GPQA Diamond` (`n=198`):** **`42.93%` (`85/198`, `4,566t`)** vs Base `30.81%` (`61/198`, `6,630t`) — **`+12.12 pp (+24)`, `−31.1%` tokens**
  - **`HMMT Feb 2025` (`n=30`):** **`20.00%` (`6/30`, `7,268t`)** vs Base `6.67%` (`2/30`, `7,940t`) — **`+13.33 pp (3.0× Base)`**
  - **`HumanEval+` (`n=164`):** **`73.17%` (`120/164`, `1,937t`)** vs Base `70.73%` (`116/164`, `3,311t`) — **`+2.44 pp (+4)`, `−41.5%` tokens**
  - **`MBPP+` (`n=378`):** `74.87%` (`283/378`, `1,361t`) vs Base `76.46%` (`289/378`, `2,141t`) — *`−1.59 pp (−6)`, `−36.4%` tokens*
- **Paper #9 (Zenodo):** [`https://doi.org/10.5281/zenodo.25613747`](https://doi.org/10.5281/zenodo.25613747)
- **Exceptional Retention:** **`WT2 16K PPL = 18.51`** (better than `R1-Catalyzed` `18.62`!), **`mean_kl_vs_r1 = 0.0517`** (**`5.0×` less KL drift** than matched standard SFT `R2-STD-L075` `0.2576`).

## Strictly Paired 8,192-Token Tier 1 Frontier Results

![Axyndra-4B-R2 Paired 8K Tier 1 Comparison](figures/axyndra_4b_r2_tier1_8k.png)

Both models were evaluated identically on a single Spark RTX 3090 under offline `vLLM` BF16 greedy decoding (`temperature=0.0`, `enable_thinking=True`, `max_new_tokens=8192`, `seed=20261224`):

| Benchmark (`n`) | `Qwen3-4B` Base (`8K`) | **`Axyndra-4B-R2` (`8K`)** | Accuracy Delta | Token Savings |
|---|---:|---:|---:|---:|
| **GPQA Diamond** (`198`) | `30.81%` (`61/198`, `6,630t`) | **`42.93%`** (`85/198`, `4,566t`) | **`+12.12 pp (+24)`** | **`−31.1%`** |
| **HMMT Feb 2025** (`30`) | `6.67%` (`2/30`, `7,940t`) | **`20.00%`** (`6/30`, `7,268t`) | **`+13.33 pp (3.0×)`** | **`−8.5%`** |
| **HumanEval+** (`164`) | `70.73%` (`116/164`, `3,311t`) | **`73.17%`** (`120/164`, `1,937t`) | **`+2.44 pp (+4)`** | **`−41.5%`** |
| **MBPP+** (`378`) | **`76.46%`** (`289/378`, `2,141t`) | `74.87%` (`283/378`, `1,361t`) | `−1.59 pp (−6)` *(honest)* | **`−36.4%`** |
| **TOTAL (`770`)** | `60.78%` (`468/770`, `4,122s`) | **`64.16%`** (`494/770`, **`2,553s`**) | **`+3.38 pp (+26)`** | **`−32.7%` (`1.61×` faster)** |

![Paper #9 Universal Lambda Peak and Loss-Capability Dissociation](figures/paper9_lambda_inverted_u.png)

## Benchmark Comparison

All numbers are strictly greedy (`temperature=0.0`) post-`</think>` evaluations from immutable JSON logs in `axyndra-path-b/results/`.

| Model | `n=1,200` Math (`4K+8K`) | `4K` Math (`/600`) | `8K` Math (`/600`) | Tier 1 (`/2,311`) | `WT2 16K` (↓) | `KL vs R1` (↓) |
|---|---:|---:|---:|---:|---:|---:|
| `Qwen/Qwen3-4B` (Base) | `721 (60.1%)` | — | — | `1,284 (55.6%)` | — | — |
| `Qwen/Qwen3-14B` (Base, 3.5×) | `768 (64.0%)` | — | — | — | — | — |
| `R2-STD-L075` *(matched std SFT)* | `740 (61.7%)` | `356 (59.3%)` | `384 (64.0%)` | `1,435 (62.1%)` | `15.57` | `0.2576` |
| `Axyndra-14B-R1` *(3.5× SFT)* | `891 (74.3%)` | — | — | — | — | — |
| `Axyndra-4B-R1-Catalyzed` | `885 (73.8%)` | — | — | `1,448 (62.7%)` | `18.62` | `0.0000` |
| `Axyndra-4B-R1` *(R1 flagship)* | `908 (75.7%)` | — | — | `1,454 (62.9%)` | — | — |
| `R2-Cat-L075` *(zero RLVR)* | `899 (74.9%)` | `439 (73.2%)` | `460 (76.7%)` | `1,472 (63.7%)` | `18.57` | `0.1106` |
| `Axyndra-4B-R2-CatRLVR` | `902 (75.2%)` | `436 (72.7%)` | `466 (77.7%)` | `1,478 (64.0%)` | `18.54` | `0.1099` |
| `Axyndra-4B-R2-Cat-L050` | `896 (74.7%)` | `419 (69.8%)` | `477 (79.5%)` | **`1,497 (64.8%)`** | **`18.49`** | **`0.0226`** |
| **`Axyndra-4B-R2` (`Soup` ★)** | **`933 (77.8%)`** | **`451 (75.2%)`** | **`482 (80.3%)`** | **`1,488 (64.4%)`** | `18.51` | `0.0517` |

## Training Recipe

1. **Base:** `Axyndra-4B-R1-Catalyzed` (Round-1 Catalyzed Finetuning from `Qwen/Qwen3-4B` on 4,800 verified concise R1 `<think>` traces).
2. **Round-2 Continual Catalyzed SFT (`OpenFrontier-10K`):** Strictly 13-gram decontaminated (`overlap_count_after_filter = 0`, `9,525` train / `500` held-out). Phase A catalyst LoRA trained on `FineWeb-Edu`, frozen & active during Phase B Task LoRA (`r=32, α=64, lr=1.5e-5, seed=20261224`), dropped in Phase C and scaled by sub-unit `λ`:
   - Parent A: **`Axyndra-4B-R2-Cat-L050`** (`λ = 0.50`) — Tier 1 champion (`1,497/2,311`, `GPQA 34.3%`, `MMLU-Pro 62.1%`).
   - Intermediate: **`Axyndra-4B-R2-Cat-L075`** (`λ = 0.75`) — `think_2048` record (`148/210 = 70.5%`).
3. **Round-2 Adaptive-Budget Verifier RLVR (`PB-R2-CATRLVR-4B`):** `120` updates (`235` attempts, `51.1%` active rate) of DAPO/GRPO on `path_b_hard_pool_v1.jsonl` (`group_size=6, max_new_tokens=2560, sweet_spot=1600, lr=1.5e-5, beta_kl=0.04, beta_anchor=0.5`) → Parent B: **`Axyndra-4B-R2-CatRLVR`** (`902/1,200`, `1,478/2,311`).
4. **Weight-Space Model Soup (`PB-R2-SOUP-4B`):** Exact FP32 linear average `0.5 × Axyndra-4B-R2-Cat-L050 + 0.5 × Axyndra-4B-R2-CatRLVR` across all 398 tensors, cast back to BF16.

## Quickstart

### `transformers`
```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "Axyndra-Research/Axyndra-4B-R2"
tok = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="auto")

prompt = tok.apply_chat_template(
    [{"role": "user", "content": "Prove that there are infinitely many primes."}],
    tokenize=False,
    add_generation_prompt=True,
    enable_thinking=True,
)
out = model.generate(**tok(prompt, return_tensors="pt").to(model.device), max_new_tokens=4096, do_sample=False)
print(tok.decode(out[0], skip_special_tokens=False))
```

### `vLLM`
```bash
vllm serve Axyndra-Research/Axyndra-4B-R2 --dtype bfloat16 --max-model-len 10240
```

## Limitations & Honest Negatives
- **`2,048t` short-budget trade-off:** `Axyndra-4B-R2` (`Soup`) generates slightly longer reasoning chains (`mean_tok = 1,508` vs `1,061` for `R2-CatRLVR`), so on strict `think_2048` sprint benchmarks it scores `131/210 (62.4%)`, trailing `R2-Cat-L075` (`148/210 = 70.5%`) and `R2-CatRLVR` (`147/210 = 70.0%`). At `4,096t` and `8,192t` (where serious reasoning actually happens), `Axyndra-4B-R2` decisively outperforms every parent (`451/600` & `482/600`).
- **Single-seed evaluation & greedy decoding:** All reported scores use deterministic greedy decoding (`temperature=0.0`); `pass@k` and multi-seed variance are future work.
- **Not a general web/vision agent:** This is a text/math/coding reasoning checkpoint (`Qwen3-4B` backbone).

## Prior Art & Acknowledgments

Our Dual-LoRA Catalyzed Finetuning (`Cat-LoRA`) workflow builds directly on and credits the following foundational research:

- **Catalyzed Finetuning:** Chen Henry Wu, Arnav Chavan, & Aditi Raghunathan (2026), *"Catalyzed Finetuning: Simulating Pretrained Models Improves Continual Learning for Post-Trained Models"*, [`arXiv:2612.34081`](https://arxiv.org/abs/2612.34081) — foundational catalytic finetuning paradigm (pretraining-simulated catalyst phase + task delta transplant).
- **Low-Rank Adaptation (LoRA):** Edward J. Hu et al. (2021), *"LoRA: Low-Rank Adaptation of Large Language Models"*, [`arXiv:2106.09685`](https://arxiv.org/abs/2106.09685).
- **Weight-Space Merging, Task Arithmetic & Model Soups:** Mitchell Wortsman et al. (2022), *"Robust Fine-Tuning of Zero-Shot Models (WiSE-FT)"*, [`arXiv:2109.01903`](https://arxiv.org/abs/2109.01903), and *"Model Soups: Averaging Weights of Multiple Fine-Tuned Models Improves Accuracy Without Increasing Inference Time"*, [`arXiv:2203.05482`](https://arxiv.org/abs/2203.05482); Gabriel Ilharco et al. (2022), *"Editing Models with Task Arithmetic"*, [`arXiv:2212.04089`](https://arxiv.org/abs/2212.04089).
- **Continual & Multi-Branch LoRA:** Xiao Wang et al. (2023), *"Orthogonal Subspace Learning for Language Model Continual Learning (O-LoRA)"*, [`arXiv:2310.14152`](https://arxiv.org/abs/2310.14152); Yan-Shuo Liang & Wu-Jun Li (2024), *"InfLoRA: Interference-Free Low-Rank Adaptation for Continual Learning"*, [`arXiv:2404.00228`](https://arxiv.org/abs/2404.00228).
- **Verifiable RL Post-Training (GRPO / DAPO):** DeepSeek-AI / Zhihong Shao et al. (2024), *"DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models (GRPO)"*, [`arXiv:2402.03300`](https://arxiv.org/abs/2402.03300); ByteDance Seed & Tsinghua AIR / Qiying Yu et al. (2025), *"DAPO: An Open-Source LLM Reinforcement Learning System at Scale"*, [`arXiv:2503.14476`](https://arxiv.org/abs/2503.14476).

## Citation

```bibtex
@misc{aleman2026axyndrapaper9,
  title  = {Continual Catalyzed Finetuning and Weight-Space Synergy for Consumer-Hardware Reasoning Models},
  author = {Aleman, Christopher},
  year   = {2026},
  howpublished = {Axyndra Research},
  url    = {https://huggingface.co/Axyndra-Research/Axyndra-4B-R2}
}
```
