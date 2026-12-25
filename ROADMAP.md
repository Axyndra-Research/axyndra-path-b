# Axyndra Roadmap

## Active Priority — Complete & Ship Path B First
Do **not** interrupt or reprioritize active Path B runs until Path B ships:
- Finish `PB-E008-CAT-RLVR-4B` (Spark RTX 3090) + full `vLLM` evaluation (`exports/Axyndra-4B-R1-CatRLVR`).
- Finish `PB-E006-CONFIRM-BASE-14B` → `PB-E006-CONFIRM-14B-SFT` (Spark GB10) + any approved Path B confirmation/expansion.
- Publish **Paper #8** (Zenodo + `Axyndra-Research/axyndra-papers`).
- Release `Axyndra-Research/axyndra-path-b` `v1.0.0` on GitHub.
- Upload verified standalone models + Model Cards to HuggingFace.
- **Hardware constraint:** Keep local RTX 4090 hands-off until the owner confirms it is free (DesktopBig RTX 5070 and Laptop RTX 4060 remain hands-off).

---

## Planned Post-Path-B Roadmap
**Status for Paths C–G:** `PLANNED` (deferred until Path B ships; no downloads or new jobs started).

### Path C — Catalyzed Multimodal Computer-Use (`Qwen4-35B-A3B-FP8`)
- **Goal:** Add visual desktop GUI control onto `Qwen4-35B-A3B-FP8` (native `Qwen4MoeForConditionalGeneration` VLM, 3B active params) without regressing math, coding, or chat.
- **Method:** Dual-LoRA **Catalyzed Finetuning** (`arXiv:2612.34081`) on Spark GB10:
  - **Phase A:** `FineWeb-Edu` Catalyst LoRA (~100 steps).
  - **Phase B:** Frozen Catalyst LoRA (active in forward passes) + Task LoRA on language attention/GDN & vision-projector layers via `AutoProcessor` (`pixel_values` + `image_grid_thw`).
  - **Phase C:** Drop Catalyst LoRA and export only the Task LoRA PEFT adapter (with tunable `lambda`).
- **Data (curated disk- & pixel-capped subsets first):**
  - **Stage 1 (GUI Grounding):** `ServiceNow/GroundCUA`, `smolagents/aguvis-stage-1`.
  - **Stage 2 (Desktop Trajectories):** `xlangai/AgentNet` (OpenCUA), `vyokky/GUI-360`.
  - **Stage 3 (APPROVED — Owner Committed):** sandboxed OSWorld / `xlangai/CUA-Gym` multi-step VM rollouts + verifier-gated RLVR.
- **Completion Sequence (after `PB-E010-EVAL-35B`):** (1) one-shot sealed `n=1,281` `ScreenSpot-Pro` confirmation (`Base-35B` vs `PC-E003-L075`), (2) `PB-E005` math/coding zero-regression check, (3) `Path B + Path C` LoRA merge test, (4) HuggingFace release `Axyndra-Research/Axyndra-35B-A3B-CUA-LoRA`, (5) **Stage 3** sandboxed live OSWorld / `xlangai/CUA-Gym` verifier-gated RLVR.
- **Eval Gates:** Frozen GUI grounding (ScreenSpot / ScreenSpot-Pro) + desktop action accuracy + full `Qwen4-35B` math/coding/chat/WT2 PPL zero-regression check.

### Path D — Repo-Scale Coding & Tool-Use via Sandboxed Verifier RLVR
- **Goal:** Stack autonomous software-engineering & CLI/tool-use capability onto the same `Qwen4-35B-A3B` backbone without losing Path B reasoning or Path C GUI control.
- **Method:** Catalyzed SFT on multi-turn repo-debugging trajectories (`SWE-bench` / `SWE-smith` / `R2E-Gym` style) → Docker-sandboxed RLVR rewarded directly by unit tests, compilers, and git diffs.
- **Candidate Dataset (bookmarked, not downloaded yet):** [`aimar00/OpenFrontier-10K`](https://huggingface.co/datasets/aimar00/OpenFrontier-10K) (MIT repo, `10,051` frontier traces with `default` SFT, `preferences` DPO, and `rollouts` GRPO splits across SWE, GPU kernels, AI/ML research, stretch math, low-hallucination, and long-context — also a candidate for an optional Round-2 continual Catalyzed trial on `Axyndra-4B-R1` / `14B-R1`). *Pre-use gate: full exact + 13-gram decontamination audit, verification-method check, and upstream provider ToS review.*
- **Candidate Dataset (bookmarked, not downloaded yet):** [`commontraces.org`](https://commontraces.org/) (CC0 public domain, `4,647` real multi-turn coding-agent traces / `483,060` model turns / `563.5M` tokens / `3.5 GB` text as of 2026-12-24, distributed in HuggingFace trace JSONL format via `https://files.commontraces.org/exports/index.jsonl.gz`). *Pre-use guardrails: (1) outcome/quality filtering (drop noisy/abandoned loops) + Qwen tool-schema normalization with assistant/tool-call-only loss masking, (2) coherent `4K–8K` multi-turn context windowing, and (3) fresh `index.jsonl.gz` takedown sync + local secret/PII scan immediately before training.*
- **Candidate Dataset (bookmarked, not downloaded yet):** [`nebius/SWE-rebench-leaderboard-trajectories`](https://huggingface.co/datasets/nebius/SWE-rebench-leaderboard-trajectories) (`CC-BY-4.0`, `27,348` execution-verified trajectories across `221` tasks in `Python`, `Go`, `Java`, `Rust`, `TypeScript` from `30` models across `swelike` + real CLIs, with binary `resolved` pass/fail labels and final patches).
  - **Curation & SWE Data Strategy:** (1) **Deduplicate by unique issue** — select only the `1–3` cleanest/shortest distinct `resolved=True` trajectories per issue (~400–600 high-signal multi-language SFT traces) rather than overfitting `100+` redundant runs of the same `221` issues; optionally extract same-issue `(resolved=True, resolved=False)` pairs for DPO/critic training; (2) **Pair precision with breadth** — mix those curated multi-language traces with **`commontraces.org`** (`4,647` diverse repos) + execution-verified tool formatting (`xLAM 60k` / `Hermes`) so the model learns broad real-world tool use rather than memorizing `221` repos; (3) **Strict anti-leakage evaluation rule** — either keep `SWE-rebench-leaderboard` (`221` Spring/July 2026 tasks) 100% sealed as a held-out benchmark (training only on `commontraces.org` + disjoint non-leaderboard `SWE-rebench` / `SWE-smith` splits), OR if training on curated leaderboard trajectories, never score on those `221` tasks and evaluate strictly on repo-/issue-disjoint **SWE-bench Verified**, untouched **Aug–Dec 2026** tasks, and **LiveCodeBench**.
- **Approved 3D Code Dataset (not downloaded yet):** [`3DCodeFactory/3DCodeFactory`](https://huggingface.co/datasets/3DCodeFactory/3DCodeFactory) (`Apache-2.0`, `6,414` Qwen-formatted SFT records in `data/qwen-sft-6414` [`302.6 GB` across 401 `.zst` shards — full ~300 GB disk usage explicitly approved by owner] + `artifacts/catalog/part-*.parquet`; `2,125` Three.js interactive web scenes + `2,920` Blender `bpy` procedural modeling trajectories, `4,270` median LOC, plus open-source Playwright + multi-view VLM verification pipeline at [`github.com/3DCodeFactory/3DCodeFactory`](https://github.com/3DCodeFactory/3DCodeFactory)). Target use: train a **Catalyzed 3D Code LoRA** on `Qwen4-35B-A3B` evaluated directly on our saved Skeleton Warrior and Cyan Orbital Spaceport Three.js prompts (`prompts/qwen4_35b_*.txt`) alongside full math/chat retention gates.

### Path E — Consumer-Hardware Serving Co-Design (Single 24 GB GPU Target)
- **Goal:** Make the multi-skill `Axyndra-35B-A3B` agent run at interactive SOTA speed on a single consumer 24 GB GPU (RTX 4090 / 3090 / 5090).
- **Method:**
  - Reasoning- & grounding-calibrated 4-bit quantization (`MXFP4` / `NVFP4` / `AWQ`) calibrated specifically on `<think>`, code, and `(x, y)` coordinate trajectories.
  - Custom speculative decoding (`Eagle-3` / lightweight draft head) matched to our post-trained weights for `2x–3x` lossless speedup and deeper test-time compute.

### Path F — Continual Verifier-Gated Self-Improvement ("Sleep Consolidation")
- **Goal:** Turn a static open-weight model into a continually improving local agent.
- **Method:** Iterated test-time search + strict verifier filtering (math/code/OSWorld) → periodic Catalyzed Finetuning + light RLVR re-alignment to absorb harder verified trajectories and personal workflows without model collapse or forgetting.
- **Long-Term Moonshot:** Modular MoE "expert grafting" (adding specialized Catalyzed experts for Math, Code, GUI, and Voice/Audio while keeping active params ~3B/token).

### Companion Track — Pocket Specialist: Catalyzed `Dory2.0-4B` (Looped-Hybrid Continual Learning & 3D Voxel / Procedural Rendering)
- **Status:** `PLANNED` (scheduled **strictly AFTER Paper #9 [`Axyndra-4B-R2`] and `Qwen4-35B` `PB-E010` complete** — no downloads or new jobs started yet).
- **Target model:** `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16` (OpenMDW 1.1 commercial-friendly license, ~2.5 GB NVFP4 / ~8 GB BF16, hybrid Gated DeltaProduct + Attention, Elastic Latent Recurrence $K = 1\text{–}4$ loops, 256K context).
- **Role in Lineup:** Ultra-fast 4B edge/desktop companion alongside the flagship multimodal `Qwen4-35B-A3B` agent.
- **Execution Sequence (post-Paper #9 & post-`PB-E010`):**
  1. **Architecture / LoRA / Loop-Schedule Probe (Spark):** Verify `NeMo AutoModel` / HuggingFace compatibility, target module naming across shared recurrent blocks, and loop-count gradient behavior for $K \in \{1, 2, 4\}$.
  2. **Catalyzed Continual Learning (`OpenFrontier-10K`, `λ ∈ [0.25, 0.75]`):** Prove zero-forgetting skill injection on a looped hybrid architecture (generalizing Axyndra's recipe across Dense Transformer `Qwen3-4B`, Sparse MoE VLM `Qwen4-35B-A3B`, and Looped Hybrid `Dory2.0-4B`).
  3. **4-Loop → 1-Loop / 2-Loop Catalyzed Self-Distillation + RLVR:** Generate verified hard math/coding rollouts at $K=4$ loops (`94.6` AIME25 / `65.5` SWE-bench teacher) and Catalyzed-distill + RLVR them into fast $K=1, 2$ loop inference (`2×–4×` speedup).
- **Domain Extension — 3D Voxel / Procedural Rendering:**
  - Add flagship **3D voxel / Three.js / WebGL / Blender (`bpy`) procedural scene generation** (plus fast local coding/CLI workflows) without degrading `Dory2.0-4B`'s strong base (`94.6` AIME25 / `65.5` SWE-bench Verified at $K=4$).
  - **Primary Approved Corpus:** [`3DCodeFactory/3DCodeFactory`](https://huggingface.co/datasets/3DCodeFactory/3DCodeFactory) (`data/qwen-sft-6414` [302.6 GB, owner-approved] + `artifacts/catalog/part-*.parquet`, plus Playwright + multi-view VLM verification pipeline from [`github.com/3DCodeFactory/3DCodeFactory`](https://github.com/3DCodeFactory/3DCodeFactory)) as our primary curated Three.js & Blender training and Render-and-Verify RLVR source.
  - **Catalyzed SFT (`arXiv:2612.34081`):** Curated, render-verified procedural 3D/voxel scripts with coordinate-first spatial planning in `<think>` (`y = 0` grounding, bounding boxes, `InstancedMesh` composition, lighting, camera framing).
  - **Render-and-Verify RLVR:** Headless Chromium (Playwright/WebGL) and/or Blender renders 3–4 camera angles per rollout; hybrid reward combines hard deterministic checks (zero JS/WebGL/Python errors, non-blank/framed viewport, `y = 0` grounding, voxel connected-component anti-floating check, minimum geometric complexity) with an offline **multi-view VLM judge** (e.g., `Qwen4-35B-A3B` on Spark GB10).
  - **Novel Scientific Question:** Test whether Catalyzed Finetuning on a looped latent-recurrence architecture (GDP + Attention) cleanly preserves elastic loop scaling across $K = 1 \to 4$ loops.
- **Eval Gates:** `AIME25` / `MATH-500` / `SWE-bench` / `WT2 PPL` retention checks across $K \in \{1, 2, 4\}$ loops, plus render pass rate, programmatic geometry/grounding checks, and blind multi-view visual quality rubric (`VoxelCodeBench`-style spatial coding tasks).

### Path G — Zero-Tax Modality Grafting (`Dory2.0-4B-Vision` Pocket Multimodal Computer-Use)
- **Status:** `PLANNED` (scheduled strictly **after** `Axyndra-4B-R2` / Paper #9, `Qwen4-35B` `PB-E010`, and our base `Dory2.0-4B` Catalyzed + loop-distillation + 3D improvements complete — no downloads or jobs yet).
- **Goal & Hypothesis:** Graft a native/dynamic-resolution vision encoder onto our improved text-only `Dory2.0-4B` backbone (~2.5 GB NVFP4 / ~8 GB BF16, hybrid Gated DeltaProduct + Attention, elastic $K = 1\text{–}4$ loops, 256K context) using **Catalyzed Finetuning** (`arXiv:2612.34081`) to build a ~3–4 GB edge/desktop GUI + CLI + 3D multimodal agent with zero (or near-zero) "multimodal forgetting tax" on text math/coding reasoning. Target paper angle: *"Zero-Tax Vision Grafting onto a Looped-Hybrid Reasoning Model via Catalyzed Finetuning."*
- **Architecture:** Native/dynamic-resolution ViT (`SigLIP-2 NaFlex`, `Qwen2.5-ViT`, or `MoonViT` with 2D spatial embeddings — not fixed `384x384`) + lightweight MLP projector (`~10M–40M` params) into `Dory2.0-4B`.
- **Staged Execution Sequence:**
  0. **Gate 0 — 2D Coordinate Sanity Probe (~30 min):** Synthetic grid-clicking test confirming `(x, y)` spatial precision propagates cleanly through Dory's hybrid GDP + Attention stack across $K = 1 \to 4$ loops before full training.
  1. **Round 1 — Projector Alignment + Catalyzed General Vision SFT:** Freeze `Dory2.0-4B` (`0%` text forgetting) to align the MLP projector on clean image-caption/OCR/chart pairs, then run Stage-2 Catalyzed Visual Tuning (`FineWeb-Edu` Catalyst LoRA + Vision Task LoRA + projector, $\lambda \in [0.50, 0.75]$).
  2. **Round 2 — High-Res OCR, Diagrams & Desktop GUI:** Escalate to dense OCR, charts, STEM diagrams, code screenshots, and desktop GUI grounding (reusing clean Path C corpora like `stage2_combined_functional_v1.jsonl` + local `Qwen4-35B-A3B` teacher trajectories; optionally lightly unfreezing top ViT layers at small LR).
  3. **Round 3 — Multimodal Verifier RLVR ("Latent Visual Thinking"):** Verifier-gated RLVR on visual math, chart QA, GUI click accuracy, and screenshot-to-code, leveraging elastic recurrence ($K = 1$ fast routine clicks, $K = 4$ latent visual reasoning on dense UIs).
- **Eval Gates:** `ScreenSpot-v2 Desktop`, `ScreenSpot-Pro dev300` (keeping `confirm_sealed` strictly sealed), `ChartQA` / `DocVQA` / `MathVista`, paired with full text-retention verification (`AIME25`, `MATH-500`, `SWE-bench`, `WT2 PPL` across $K \in \{1, 2, 4\}$).
- **Future Modality Extension:** Apply the same zero-tax Catalyzed grafting recipe to **Audio/Voice** (`Whisper` / audio encoder + projector).
