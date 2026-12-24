---
license: apache-2.0
base_model: Qwen/Qwen4-35B-A3B-FP8
library_name: peft
tags:
- lora
- peft
- qwen4
- moe
- gdn
- axyndra
language:
- en
---

# Axyndra-35B-A3B-R1-LoRA

PEFT LoRA adapter (`r=32, alpha=64`, `100` attention + GDN layers, SHA-256 `e49b2c11...`) trained for `200` steps (`3,200` strictly decontaminated concise `DeepSeek-R1` traces) on `Qwen/Qwen4-35B-A3B-FP8` using Spark GB10 (`peak=58.66 GiB`, `9h08m`).

- **Paper #8 (Zenodo):** [Breaking the Overthinking Cliff on Consumer Hardware](https://doi.org/10.5281/zenodo.25585237) (`10.5281/zenodo.25585237`)
- **Code & Ledger:** [Axyndra-Research/axyndra-path-b (`v1.0.0`)](https://github.com/Axyndra-Research/axyndra-path-b)

## Honest Regime-Boundary Evaluation
This adapter is published as a **research artifact demonstrating an important regime boundary**:
- **Improved:** Chat NLL `1.5340 → 1.2722 (-17.1%)`, WikiText-2 PPL `12.2054 → 11.3455 (-7.0%)`, `think_2048` `MATH-500 dev 23→24/30 (80.0%)`, `MBPP 23→24/25 (96.0%)`, `HumanEval 34/35 (97.1%)`.
- **Slightly Regressed (Olympiad):** `think_4096` `MATH-500 dev 26→25/30`, `AIME 2024 20→17/30`, `AMC 2023 36→34/40`.

Because `Qwen4-35B-A3B-FP8`'s native thinking is already ultra-concise, off-policy longer `DeepSeek-R1` traces (`p50=1,403t`) improve fluency/PPL/MBPP while slightly diluting Olympiad precision. For peak Olympiad gains on `Qwen4-35B`, on-policy RLVR or Dual-LoRA Catalyzed Finetuning (planned in Path C) is preferred.

## Note on Qwen4 Tokenizer
When evaluating or serving `Qwen4`, preserve `</think>` (`248069`, flagged `special=True`) by decoding with `skip_special_tokens=False` and stripping `<|im_end|>`/`<|endoftext|>`.
