# Axyndra Path B — Frontier Reasoning on Consumer Hardware

Follow-up research & engineering program to [`axyndra-path-a` (`v1.0.0`, Paper #7 `10.5281/zenodo.25538007`)](https://github.com/Axyndra-Research/axyndra-path-a).

**Goal:** Deliver a breakthrough weight-level leap (`Axyndra-4B-R1` & `Axyndra-14B-R1`) on authorized consumer hardware (`$0.00` cloud spend) by combining:
1. **Verified Long-CoT Distillation (B1):** Shortest-correct, programmatically verified `<think>` traces from Spark frontier teachers (`Qwen/Qwen3-30B-A3B` & `Qwen/Qwen4-35B-A3B-FP8` on GB10).
2. **Anchor-Regularized Long-CoT SFT + Adaptive-Budget RLVR (B2–B3):** High-rank LoRA / full-weight `4B` + entropy-normalized Anchor Top-64 KL + dynamic thinking-budget RLVR (`1024 -> 2048 -> 3072` tok) beating **both Base Thinking-OFF and Base Thinking-ON**.
3. **Executable Search & Geometric TTT for `ARC-AGI-1` (B4):** `axyndra-ttt` + evolutionary Python/grid-DSL execution feedback.
4. **Blind Frontier Confirmation, Standalone Exports, HuggingFace Upload & Paper #8 (B5).**

## Strict Zero-Leakage Guarantee
Every training and distillation pool is programmatically verified (`overlap_count == 0`, exact normalized text + 13-gram check) against:
- All `1,609` sealed `confirmation_items` in `split_manifest.json` (`fce9d0c7e2e6...`)
- All `500` `HuggingFaceH4/MATH-500` items
- All `AIME 2024` / `AIME 2025` / `AMC 2023` items
- All `164` `openai/openai_humaneval` items and `MBPP` test splits

## Roadmap
See [ROADMAP.md](ROADMAP.md) for active Path B completion priorities and the planned post-Path-B roadmap (**Paths C–F**: Catalyzed Multimodal Computer-Use, Repo-Scale Coding RLVR, 24 GB Serving Co-Design, Continual "Sleep Consolidation" / MoE Expert Grafting, plus the **`Dory2.0-4B` 3D Voxel / Procedural Rendering Pocket Specialist** companion track).
