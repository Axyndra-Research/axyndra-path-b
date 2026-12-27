# Axyndra Path B — Breaking the Overthinking Cliff on Consumer Hardware

![Axyndra-4B-R1 Hero Launch Card](./figures/axyndra_4b_hero_launch_card.png)

Follow-up research & engineering program to [`axyndra-path-a` (`v1.0.0`, Paper #7 `10.5281/zenodo.25538007`)](https://github.com/Axyndra-Research/axyndra-path-a).

- **Paper #8 (Zenodo Preprint):** [Breaking the Overthinking Cliff on Consumer Hardware: Concise-R1 Distillation, Catalyzed Finetuning, and Adaptive-Budget Thinking RLVR](https://doi.org/10.5281/zenodo.25585237) (`10.5281/zenodo.25585237`)
- **HuggingFace Models (`axyndra1`):**
  - [`axyndra1/Axyndra-4B-R1`](https://huggingface.co/axyndra1/Axyndra-4B-R1) (Flagship `4B-RLVR`) · [`Axyndra-4B-R1-CatRLVR`](https://huggingface.co/axyndra1/Axyndra-4B-R1-CatRLVR) · [`Axyndra-4B-R1-Catalyzed`](https://huggingface.co/axyndra1/Axyndra-4B-R1-Catalyzed) · [`Axyndra-4B-R1-Soup`](https://huggingface.co/axyndra1/Axyndra-4B-R1-Soup) · [`Axyndra-14B-R1`](https://huggingface.co/axyndra1/Axyndra-14B-R1) · [`Axyndra-35B-A3B-R1-LoRA`](https://huggingface.co/axyndra1/Axyndra-35B-A3B-R1-LoRA)
- **Cloud Spend:** **`$0.00`** (authorized consumer hardware only: RTX 4090, RTX 3090, DGX Spark GB10)
- **Model Cards:** [`model_cards/`](model_cards/)
- **Full Ledger:** [`EXPERIMENT_LEDGER.md`](EXPERIMENT_LEDGER.md)
- **Roadmap (Paths C–F):** [`ROADMAP.md`](ROADMAP.md)

## Headline Verified Results (`n=600` Confirmation + Apples-to-Apples WT2 PPL)
All evaluations use `vLLM v0.27.1`, greedy decoding, and strict post-`</think>` answer extraction. Every RLVR or Catalyzed `4B` variant **beats untouched `Qwen3-14B` (3.5× larger) on all 4/4 suites at both `4096` and `8192` token budgets**.

| Model | Budget | MATH-500 (500) | Tok / Tr. | AIME 2025 (30) | AIME 2024 (30) | AMC 2023 (40) | Oly./100 | WT2 PPL (↓) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Base-4B` | 4096 / 8192 | 55.2% / 79.0% | 3102 / 4156 | 0.0% / 16.7% | 0.0% / 23.3% | 32.5% / 62.5% | 13 / 37 | 25.53 |
| `4B-SFT1` (Anc-KL 4.8k) | 4096 / 8192 | 76.2% / 86.0% | 2240 / 2762 | 13.3% / 33.3% | 13.3% / 33.3% | 50.0% / 77.5% | 28 / 51 | 19.87 |
| `4B-SFT-Full` (Anc-KL 9.7k) | 4096 / 8192 | **78.0%** / **86.2%** | 2105 / 2556 | **16.7%** / 23.3% | 16.7% / 33.3% | 52.5% / 75.0% | 31 / 47 | 19.58 |
| **`4B-RLVR`** (SFT1+RLVR) | 4096 / 8192 | 77.2% / **86.2%** | 2187 / 2670 | **16.7%** / **40.0%** | 16.7% / 50.0% | 57.5% / 77.5% | 33 / 58 | 19.82 |
| `4B-Final` (Full+RLVR) | 4096 / 8192 | 76.8% / 83.4% | **2079** / **2511** | **16.7%** / 33.3% | 23.3% / 33.3% | **60.0%** / **85.0%** | **36** / 54 | **19.49** |
| **`4B-Catalyzed`** (0 KL, 0 RLVR) | 4096 / 8192 | 74.2% / 85.6% | 2292 / 2741 | 13.3% / 33.3% | 16.7% / **53.3%** | 45.0% / 82.5% | 27 / **59** | 23.02 |
| **`4B-CatRLVR`** (Cat+RLVR) | 4096 / 8192 | 77.4% / 85.0% | 2194 / 2724 | **16.7%** / 33.3% | **26.7%** / 46.7% | 57.5% / **85.0%** | **36** / 58 | 22.98 |
| **`4B-Soup`** (RLVR+CatRLVR) | 4096 / 8192 | 77.0% / 86.0% | 2188 / 2708 | **16.7%** / 30.0% | 16.7% / 50.0% | **60.0%** / 82.5% | 34 / 57 | 21.16 |
| `Base-14B` | 4096 / 8192 | 59.6% / 82.4% | 3016 / 3940 | 0.0% / 23.3% | 3.3% / 36.7% | 35.0% / 62.5% | 15 / 43 | 15.70 |
| **`14B-SFT`** (`Axyndra-14B-R1`) | 4096 / 8192 | **75.0%** / **86.8%** | **2311** / **2844** | **13.3%** / **33.3%** | **10.0%** / **40.0%** | **47.5%** / **85.0%** | **26** / **56** | **13.74** |

## Honest Boundaries & Negative Results
- **`Qwen4-35B-A3B-FP8` (`PB-E005`):** Off-policy R1 SFT improved Chat NLL (`1.534 → 1.272`), WT2 PPL (`12.21 → 11.35`), `think_2048` `MATH-500 dev` (`23 → 24/30`), and `MBPP` (`23 → 24/25`), while slightly regressing `think_4096` Olympiad math (`MATH 26→25/30`, `AIME24 20→17/30`, `AMC23 36→34/40`). Native Qwen4 thinking is already ultra-concise, pointing to on-policy RLVR / Catalyzed Finetuning for future Qwen4 tracks.
- **`ARC-AGI-1` Dev (`PB-E004`):** `0/16` exact solves (honest negative), while lifting mean cell accuracy `0.5586 → 0.6822` raw / `0.6604` evolutionary (`+10.2–12.4 pp`) and passing ≥1 exact training pair on `4/16` puzzles (vs `0/16` in Path A `14B`).

## Strict Zero-Leakage Guarantee
Every training, catalyst, and RLVR pool is programmatically verified (`overlap_count == 0`, exact normalized text + 13-gram check) against:
- All `1,609` sealed `confirmation_items` in `split_manifest.json` (`fce9d0c7e2e6...`)
- All `500` `HuggingFaceH4/MATH-500` items
- All `AIME 2024` / `AIME 2025` / `AMC 2023` items
- All `164` `openai/openai_humaneval` items and `MBPP` test splits

## Quickstart & Tests
```bash
python -m unittest discover -s tests -v   # 23/23 PASS
```
See `path_b/train/catalyzed_sft.py` (exact `arXiv:2612.34081` three-phase Catalyzed Finetuning), `path_b/train/thinking_grpo.py` (memory-lean chunked DAPO/GRPO RLVR), and `path_b/eval/frontier_eval.py` (strict `vLLM` + HF evaluator).

## Roadmap
See [ROADMAP.md](ROADMAP.md) for the planned post-Path-B tracks (**Paths C–F**: Catalyzed Multimodal Computer-Use on `Qwen4-35B-A3B-FP8`, Repo-Scale Coding RLVR, 24 GB Serving Co-Design, and Continual "Sleep Consolidation" / MoE Expert Grafting).

## Prior Art & Acknowledgments

Our Dual-LoRA Catalyzed Finetuning (`Cat-LoRA`) and `CatRLVR` workflows build directly on and credit the following foundational research:

- **Catalyzed Finetuning:** Chen Henry Wu, Arnav Chavan, & Aditi Raghunathan (2026), *"Catalyzed Finetuning: Simulating Pretrained Models Improves Continual Learning for Post-Trained Models"*, [`arXiv:2612.34081`](https://arxiv.org/abs/2612.34081) — foundational catalytic finetuning paradigm (pretraining-simulated catalyst phase + task delta transplant).
- **Low-Rank Adaptation (LoRA):** Edward J. Hu et al. (2021), *"LoRA: Low-Rank Adaptation of Large Language Models"*, [`arXiv:2106.09685`](https://arxiv.org/abs/2106.09685).
- **Weight-Space Merging, Task Arithmetic & Model Soups:** Mitchell Wortsman et al. (2022), *"Robust Fine-Tuning of Zero-Shot Models (WiSE-FT)"*, [`arXiv:2109.01903`](https://arxiv.org/abs/2109.01903), and *"Model Soups: Averaging Weights of Multiple Fine-Tuned Models Improves Accuracy Without Increasing Inference Time"*, [`arXiv:2203.05482`](https://arxiv.org/abs/2203.05482); Gabriel Ilharco et al. (2022), *"Editing Models with Task Arithmetic"*, [`arXiv:2212.04089`](https://arxiv.org/abs/2212.04089).
- **Continual & Multi-Branch LoRA:** Xiao Wang et al. (2023), *"Orthogonal Subspace Learning for Language Model Continual Learning (O-LoRA)"*, [`arXiv:2310.14152`](https://arxiv.org/abs/2310.14152); Yan-Shuo Liang & Wu-Jun Li (2024), *"InfLoRA: Interference-Free Low-Rank Adaptation for Continual Learning"*, [`arXiv:2404.00228`](https://arxiv.org/abs/2404.00228).
- **Verifiable RL Post-Training (GRPO / DAPO):** DeepSeek-AI / Zhihong Shao et al. (2024), *"DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models (GRPO)"*, [`arXiv:2402.03300`](https://arxiv.org/abs/2402.03300); ByteDance Seed & Tsinghua AIR / Qiying Yu et al. (2025), *"DAPO: An Open-Source LLM Reinforcement Learning System at Scale"*, [`arXiv:2503.14476`](https://arxiv.org/abs/2503.14476).
