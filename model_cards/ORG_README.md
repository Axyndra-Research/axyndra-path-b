---
title: README
emoji: ⚡
colorFrom: blue
colorTo: indigo
sdk: static
pinned: false
---

# Welcome to Axyndra Research ⚡

**Axyndra Research** is an independent open-science lab building **frontier-grade reasoning and multimodal agents on consumer hardware** — zero cloud spend (`$0.00`), full raw-log transparency, and reproducible peer-grade artifacts.

![Axyndra 4B Hero Launch Card](assets/axyndra_4b_hero_launch_card.png)

## Path B Highlights — Verified `n=600` Confirmation Suite

Every model below was trained end-to-end on local consumer GPUs (`$0.00` cloud spend) and evaluated with strict post-`</think>` verification, zero-leakage decontamination audits, and apples-to-apples `WikiText-2` perplexity:

- **`Axyndra-4B-R1` (Flagship 4B-RLVR):** Beats untouched **`Qwen3-14B` (3.5× larger)** on `MATH-500` (**`86.2%`** vs `82.4%`), `AIME 2025` (**`40.0%`** vs `23.3%`), `AIME 2024` (**`50.0%`** vs `36.7%`), and `AMC 2023` (**`77.5%`** vs `62.5%`) — while cutting reasoning tokens **`-35.8%`** vs `Base-4B` and improving `WT2 PPL` (`25.53` → **`19.82`**).
- **`Axyndra-4B-R1-Catalyzed` (Pure Catalyzed SFT, `arXiv:2612.34081`):** All-time 4B records with zero Anchor-KL and zero RLVR — **`53.3%` AIME 2024** (`16/30`) and **`59/100` Olympiad**.
- **`Axyndra-4B-R1-CatRLVR`:** Breaks the `4096`-token reasoning cliff — **`26.7%` AIME 2024 @ `4096`** and **`85.0%` AMC 2023 @ `8192`** (tied record).
- **`Axyndra-4B-R1-Soup`:** 50/50 BF16 weight-space average — **`85.7%` HumanEval @ `2048`** and lowest `8192 MATH-500` truncations (`38/500`).
- **`Axyndra-14B-R1`:** Beats `Base-14B` on **8/8 confirmation cells** (`MATH-500 86.8%`, `AMC 2023 85.0%`, `WT2 PPL 13.74`, `-12.5%`).
- **`Axyndra-35B-A3B-R1-LoRA`:** Honest regime-boundary research adapter on `Qwen4-35B-A3B-FP8` (`WT2 PPL -7.0%`, `MBPP 96%`).

## Links & Artifacts

- **Paper #8 (Zenodo):** [https://doi.org/10.5281/zenodo.25585237](https://doi.org/10.5281/zenodo.25585237)
- **Code & Raw Logs (`v1.0.0`):** [https://github.com/Axyndra-Research/axyndra-path-b](https://github.com/Axyndra-Research/axyndra-path-b)
- **Papers Archive:** [https://github.com/Axyndra-Research/axyndra-papers](https://github.com/Axyndra-Research/axyndra-papers)

## Up Next — Path C

**Catalyzed Multimodal Computer-Use (`Qwen4-35B-A3B-FP8`):** Dual-LoRA Catalyzed Finetuning across language attention/GDN and `visual.merger` layers for desktop GUI grounding (`ScreenSpot-Pro`) and autonomous trajectories without regressing math, coding, or chat.

## Prior Art & Acknowledgments

Our Dual-LoRA Catalyzed Finetuning (`Cat-LoRA`) workflow builds directly on and credits the following foundational research:

- **Catalyzed Finetuning:** Chen Henry Wu, Arnav Chavan, & Aditi Raghunathan (2026), *"Catalyzed Finetuning: Simulating Pretrained Models Improves Continual Learning for Post-Trained Models"*, [`arXiv:2612.34081`](https://arxiv.org/abs/2612.34081) — foundational catalytic finetuning paradigm (pretraining-simulated catalyst phase + task delta transplant).
- **Low-Rank Adaptation (LoRA):** Edward J. Hu et al. (2021), *"LoRA: Low-Rank Adaptation of Large Language Models"*, [`arXiv:2106.09685`](https://arxiv.org/abs/2106.09685).
- **Weight-Space Merging, Task Arithmetic & Model Soups:** Mitchell Wortsman et al. (2022), *"Robust Fine-Tuning of Zero-Shot Models (WiSE-FT)"*, [`arXiv:2109.01903`](https://arxiv.org/abs/2109.01903), and *"Model Soups: Averaging Weights of Multiple Fine-Tuned Models Improves Accuracy Without Increasing Inference Time"*, [`arXiv:2203.05482`](https://arxiv.org/abs/2203.05482); Gabriel Ilharco et al. (2022), *"Editing Models with Task Arithmetic"*, [`arXiv:2212.04089`](https://arxiv.org/abs/2212.04089).
- **Continual & Multi-Branch LoRA:** Xiao Wang et al. (2023), *"Orthogonal Subspace Learning for Language Model Continual Learning (O-LoRA)"*, [`arXiv:2310.14152`](https://arxiv.org/abs/2310.14152); Yan-Shuo Liang & Wu-Jun Li (2024), *"InfLoRA: Interference-Free Low-Rank Adaptation for Continual Learning"*, [`arXiv:2404.00228`](https://arxiv.org/abs/2404.00228).
- **Verifiable RL Post-Training (GRPO / DAPO):** DeepSeek-AI / Zhihong Shao et al. (2024), *"DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models (GRPO)"*, [`arXiv:2402.03300`](https://arxiv.org/abs/2402.03300); ByteDance Seed & Tsinghua AIR / Qiying Yu et al. (2025), *"DAPO: An Open-Source LLM Reinforcement Learning System at Scale"*, [`arXiv:2503.14476`](https://arxiv.org/abs/2503.14476).
