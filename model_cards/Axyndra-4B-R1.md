---
license: apache-2.0
base_model: Qwen/Qwen3-4B
tags:
- reasoning
- deepseek-r1
- rlvr
- grpo
- dapo
- catalyzed-finetuning
- math
- axyndra
datasets:
- nvidia/OpenMathReasoning
- open-r1/Mixture-of-Thoughts
- HuggingFaceFW/fineweb-edu
language:
- en
---

# Axyndra-4B-R1

**Axyndra-4B-R1** is a family of consumer-hardware reasoning models fine-tuned from `Qwen/Qwen3-4B` under **Axyndra Path B** (`$0.00` cloud spend, zero-leakage 13-gram decontaminated pipeline). All variants eliminate the `2,048–4,096`-token **overthinking cliff** and **outperform untouched `Qwen3-14B` (3.5× larger) on all 4/4 `n=600` confirmation suites at both `4096` and `8192` token budgets**.

- **Paper #8 (Zenodo):** [Breaking the Overthinking Cliff on Consumer Hardware](https://doi.org/10.5281/zenodo.25585237) (`10.5281/zenodo.25585237`)
- **Code & Ledger:** [Axyndra-Research/axyndra-path-b (`v1.0.0`)](https://github.com/Axyndra-Research/axyndra-path-b)

## Variant Guide

| Variant | Recipe | Best At | `4096` MATH-500 / Oly. | `8192` MATH-500 | `8192` AIME25 | `8192` AIME24 | `8192` AMC23 | Oly./100 | WT2 PPL (↓) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `Base-4B` | Untouched `Qwen3-4B` | Baseline | 55.2% / 13 | 79.0% | 16.7% | 23.3% | 62.5% | 37 | 25.53 |
| `4B-SFT1` | Anchor-KL SFT (4.8k) | Matched control | 76.2% / 28 | 86.0% | 33.3% | 33.3% | 77.5% | 51 | 19.87 |
| `4B-SFT-Full` | Anchor-KL SFT (9.7k) | Fastest `4096` MATH | **78.0%** / 31 | **86.2%** | 23.3% | 33.3% | 75.0% | 47 | 19.58 |
| **`4B-RLVR`** | `SFT1` + 120u RLVR | Best `8192` AIME25 + MATH | 77.2% / 33 | **86.2%** | **40.0%** | 50.0% | 77.5% | 58 | 19.82 |
| `4B-Final` | `SFT-Full` + 120u RLVR | Lowest PPL / tightest tok | 76.8% / **36** | 83.4% | 33.3% | 33.3% | **85.0%** | 54 | **19.49** |
| **`4B-Catalyzed`** | Catalyzed SFT (`arXiv:2612.34081`, 0 KL, 0 RLVR) | Best `8192` AIME24 & Oly. | 74.2% / 27 | 85.6% | 33.3% | **53.3%** | 82.5% | **59** | 23.02 |
| **`4B-CatRLVR`** | Catalyzed + 120u RLVR | Best `4096` AIME24 & Oly. | 77.4% / **36** | 85.0% | 33.3% | 46.7% | **85.0%** | 58 | 22.98 |
| **`4B-Soup`** | 50/50 BF16 `RLVR + CatRLVR` | Best all-rounder + `2048` code | 77.0% / 34 | 86.0% | 30.0% | 50.0% | 82.5% | 57 | 21.16 |
| *Ref: `Base-14B`* | Untouched `Qwen3-14B` (3.5×) | Reference | *59.6% / 15* | *82.4%* | *23.3%* | *36.7%* | *62.5%* | *43* | *15.70* |

*All evaluations use `vLLM v0.27.1`, greedy decoding (`temp=0.0`), and strict post-`</think>` answer extraction. WT2 PPL is measured apples-to-apples over `4,096` tokens (`seq_len=256, n_chunks=16`).*

## Zero-Regression & Tight-Budget Check (`think_2048` / `nothink_512`)
- **`4B-Soup` `think_2048`:** `GSM8K 49/50 (98.0%, 676 tok)`, `MBPP 19/25 (76.0%)`, **`HumanEval 30/35 (85.7%)`** (vs `Base-4B` `42/50 | 15/25 | 20/35`).
- **`4B-CatRLVR` `nothink_512`:** `GSM8K 48/50 (96.0%)`, `MBPP 19/25 (76.0%)`, `HumanEval 30/35 (85.7%)`.

## Usage (`transformers` & `vLLM`)
Standalone BF16 `safetensors` checkpoint (`0` LoRA wrappers, exact `Qwen3ForCausalLM` architecture):

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "<REPO_ID>"
tok = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype="bfloat16", device_map="auto")

msgs = [{"role": "user", "content": "Solve: Find all real x such that x^3 - 3x = 2."}]
prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)
inputs = tok(prompt, return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=4096, do_sample=False)
print(tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

## Limitations
- Single-seed greedy decoding on `n=30–40` Olympiad sets carries ±1–3 item binomial variance.
- Primary gains target mathematical/structured reasoning and tight-budget code generation; abstract visual/grid puzzles (`ARC-AGI-1` dev `0/16` exact solves despite `+12.4 pp` cell accuracy) remain limited by 4B capacity.
- Always apply standard safety filtering for user-facing deployments.
