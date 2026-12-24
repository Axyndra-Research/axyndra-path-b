---
license: apache-2.0
base_model: Qwen/Qwen3-14B
tags:
- reasoning
- deepseek-r1
- math
- sft
- anchor-kl
- axyndra
datasets:
- nvidia/OpenMathReasoning
- open-r1/Mixture-of-Thoughts
language:
- en
---

# Axyndra-14B-R1

**Axyndra-14B-R1** (`Axyndra-14B-R1-SFT`) is a standalone BF16 checkpoint fine-tuned from `Qwen/Qwen3-14B` using Anchor Top-64 KL-regularized concise `DeepSeek-R1` distillation (`4,800` strictly 13-gram decontaminated traces, `300` steps, `beta_anchor=0.5`, Spark GB10, `$0.00` cloud spend).

- **Paper #8 (Zenodo):** [Breaking the Overthinking Cliff on Consumer Hardware](https://doi.org/10.5281/zenodo.25585237) (`10.5281/zenodo.25585237`)
- **Code & Ledger:** [Axyndra-Research/axyndra-path-b (`v1.0.0`)](https://github.com/Axyndra-Research/axyndra-path-b)

## Benchmark Results (`n=600` Confirmation + WT2 PPL)
`Axyndra-14B-R1-SFT` strictly dominates untouched `Qwen/Qwen3-14B` on **all 8/8 confirmation cells** while reducing thinking token usage by `19–28%` and improving WikiText-2 perplexity by `-12.5%`:

| Model | Budget | MATH-500 (500) | Mean Tok / Tr. | AIME 2025 (30) | AIME 2024 (30) | AMC 2023 (40) | Oly./100 | WT2 PPL (↓) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Base-14B` | 4096 | 298 (59.6%) | 3016 / 188 | 0 (0.0%) | 1 (3.3%) | 14 (35.0%) | 15 | 15.70 |
| **`14B-SFT`** | 4096 | **375 (75.0%)** | **2311 / 108** | **4 (13.3%)** | **3 (10.0%)** | **19 (47.5%)** | **26** | **13.74** |
| `Base-14B` | 8192 | 412 (82.4%) | 3940 / 66 | 7 (23.3%) | 11 (36.7%) | 25 (62.5%) | 43 | 15.70 |
| **`14B-SFT`** | 8192 | **434 (86.8%)** | **2844 / 41** | **10 (33.3%)** | **12 (40.0%)** | **34 (85.0%)** | **56** | **13.74** |

### Zero-Regression & Tight-Budget Dev Suites
- **`nothink_512`:** `MATH 9→11/30 | AIME24 0→1/30 | AMC23 5/40 | GSM8K 49/50 | MBPP 24/25 | HumanEval 33/35` (zero regression!).
- **`think_2048`:** `MATH 5→10/30 | AMC23 5→9/40 | GSM8K 44→49/50 (657t) | MBPP 17→20/25 | HumanEval 17→24/35`.

## Limitations
- Single-seed greedy decoding; RLVR and Catalyzed Finetuning have not yet been applied to `14B` (strong headroom for follow-up runs).
- Standalone merged BF16 `safetensors` (`280/280`, `0` LoRA wrappers, SHA-256 `ffea18df...`).
