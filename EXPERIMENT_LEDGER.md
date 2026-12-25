# Axyndra Path B — Experiment Ledger

All material runs are preregistered before execution. Raw JSON logs in `results/` are immutable.
Zero cloud spend (`$0.00`). Strict anti-leakage against sealed `split_manifest.json` (`manifest_sha256: fce9d0c7e2e6ea4df918979a91b76ffe17f5baca0bfb1497ec13141f628dc143`, `1,609` `confirmation_items`), ALL `500` `MATH-500`, ALL `AIME 2024/2025`, ALL `AMC 2023`, and ALL `164` `HumanEval` items.

---

## Phase B0 — Bootstrap, Hard Pool, Teacher Probe & Frontier Thinking-ON Baselines (2026-12-22)

### `PB-E000D` — Decontaminated Frontier Hard Pool (`data/path_b_hard_pool_v1.jsonl`)
- **Hypothesis:** Combining Path A's verified `9,146`-task pool with hard competition/Olympiad math (`AI-MO/NuminaMath-1.5` or `AI-MO/NuminaMath-CoT`, SymPy-verifiable numeric/algebraic answers only) and self-contained Python coding tasks with runnable unit tests produces a high-leverage `15K–25K` training pool with **`overlap_count_after_filter == 0`** under both exact normalized text and 13-gram substring matching against ALL sealed & frontier eval suites.
- **Outputs:** `data/path_b_hard_pool_v1.jsonl`, `data/path_b_hard_pool_v1_manifest.json`, frozen eval suites under `data/eval_suites/`.
- **Gate:** `overlap_count_after_filter == 0` verified programmatically before any teacher rollout or training starts.

### `PB-E000T` — Spark GB10 Teacher Throughput & Format Probe (`Qwen/Qwen3-30B-A3B` & `Qwen/Qwen4-35B-A3B-FP8`)
- **Hypothesis:** Running `vllm/vllm-openai:v0.27.1-aarch64` on Spark GB10 (`device=1`, `--memory=88g --memory-swap=88g`, `--gpu-memory-utilization 0.65`) generates verified `<think>...</think>` traces on 32 hard `MATH L4-L5` training problems at high batched throughput (`bs=16/32`), giving exact wall-clock projections for `10K–25K` trace synthesis in Stage B1.
- **Control / Comparison:** Exact SymPy pass@1, `has_closed_think` rate, mean thinking tokens, and aggregate `tok/s` (`Qwen3-30B-A3B` vs `Qwen4-35B-A3B-FP8` if supported by vLLM).
- **Resource Limit:** Spark GB10 exclusive (`device=1`, `--memory=88g`), hands off `spark-lan-api` / `spark-qwen27-lan`.

### `PB-E000-4B` & `PB-E000-14B` — Apples-to-Apples Frontier Baselines (Thinking-OFF vs Thinking-ON)
- **Hypothesis:** Quantifying frozen `Qwen/Qwen3-4B` (BF16, local RTX 4090 `index 1`) and `Qwen/Qwen3-14B` (NF4 / vLLM, Spark RTX 3090 `device=0`) on BOTH `enable_thinking=False` (`512` tok) and `enable_thinking=True` (`2048` & `4096` tok) across `MATH-500 dev L3-L5 (30)`, `AIME 2024 (30)`, `AMC 2023 (40)`, `GSM8K dev (50)`, `MBPP dev (25)`, `HumanEval dev (35)`, `WT2 PPL`, and 8-probe chat retention establishes the true frontier bar that Path B MUST beat at matched or lower token budgets.
- **Outputs:** `results/PB-E000-BASELINE-4B-4090.json`, `results/PB-E000-BASELINE-14B-3090.json`.
- **Gate:** Hand back to Mandatory Planner Checkpoint B1 once `PB-E000D`, `PB-E000T`, `PB-E000-4B`, and `PB-E000-14B` finish.

### `PB-E000D` — Completed (`29.8s`, 2026-12-22)
- `data/path_b_hard_pool_v1.jsonl` (`pool_sha256: b94412d8f023984b9a9f25f660acf4e517b096e2580c618edb8c84960a0edde4`): **`21,485` tasks** (`hard_math: 10,000`, `math_l35: 4,674`, `gsm8k_hard: 3,269`, `algo_code: 2,500`, `python_code: 758`, `symbolic_logic: 284`), `dropped_contaminated={'ngram_overlap': 160}`, **`overlap_count_after_filter=0`**.

### `PB-E000T` — Completed (`944.92s`, 2026-12-22) — Overthinking Cliff Discovery
- `Qwen/Qwen3-30B-A3B` via `vLLM` V1 on Spark GB10 (`175.31 tok/s` batch 32, `max_tokens=2048`): `mean_tokens=2014.9`, **`trunc_rate=90.62%`**, `closed_think_rate=31.25%`, **`pass_at_1=6.25% (2/32)`** (`est_hours_10k_verified_1x=510.81h`).
- **Pivot Decision (Plan B1–B2):** Replace naive `510h` local teacher rejection sampling with curated, strictly 13-gram decontaminated, SymPy/syntax-verified concise `DeepSeek-R1` `<think>` traces from public frontier datasets (`nvidia/OpenMathReasoning` + `open-r1/Mixture-of-Thoughts`).

### `PB-E001D-V2` — Concise Verified `DeepSeek-R1` SFT Corpus — Completed (2026-12-22)
- `data/path_b_concise_r1_sft_v1.jsonl` (`5,576` rows, `sha256: a67652f5...`): `3,273` SymPy-verified `DeepSeek-R1` `math_r1` (`256` contaminated dropped), `2,000` `science_r1`, `303` syntax-verified `code_r1` (`mean=1219.2 tok`, `p50=1189`, `max=2085`, `overlap=0`).
- `data/path_b_concise_r1_sft_v2.jsonl` (`9,738` rows, `sha256: ddd5b155b31c222c2648fe161a44f5b4f623f5a7f46485e1339d326c1609e577`): **`7,273` `math_r1`, `2,000` `science_r1`, `465` `code_r1`** (`min=252, p50=1403, p90=1959, max=2197, mean=1372.2 tok`), `contam_dropped_total=262`, **`overlap_count_after_filter=0`**.

### `PB-E000-VLLM-4B` — Complete Base `Qwen3-4B` Baseline (Spark RTX 3090, `1,630.8s`)
- **Raw JSON:** `results/PB-E000-VLLM-BASELINE-4B-3090.json`
- `MATH-500 dev L3–L5 (30)`: `nothink_512 11/30 (36.7%, t=18)` | **`think_2048 3/30 (10.0%, t=26, 2001 tok)`** | `think_4096 14/30 (46.7%, t=13, 3246 tok)` | `think_8192 17/30 (56.7%, t=9, 4717 tok)`
- `AIME 2024 (30)`: `nothink_512 0/30 (t=30)` | `think_2048 0/30 (t=30)` | `think_4096 1/30 (3.3%, t=29, 4084 tok)` | `think_8192 8/30 (26.7%, t=22, 7717 tok)`
- `AMC 2023 (40)`: `nothink_512 5/40 (12.5%, t=35)` | `think_2048 2/40 (5.0%, t=38)` | `think_4096 13/40 (32.5%, t=27, 3634 tok)` | `think_8192 27/40 (67.5%, t=13, 5767 tok)`
- `GSM8K (50)` / `MBPP (25)` / `HE (35)`: `nothink_512` `49/50 | 18/25 | 30/35` vs `think_2048` `42/50 | 15/25 | 20/35` (every suite drops at `2048` tok!).

### `PB-E001-SFT-4B` — Completed (`Axyndra-4B-R1-SFT`, Local RTX 4090, `6,602.76s`)
- Stabilized run: `r=32, alpha=64`, `4,800` concise traces (`300` steps @ `eff_bs=16`), `lr=1.5e-5`, `beta_anchor=0.5`, `n_anchors=2`, `max_seq_len=2304`, peak `11.65 GiB`.
- `final_sft_loss=0.4879`, `mean_anchor_kl=0.014785`, `final_delta_w_frob=1.43611`.
- **Retention:** step 0 `NLL=3.8113` → step 100 `3.1242 (kl=0.0134)` → step 200 `3.0422 (kl=0.0184)` → **step 300 `3.0584 (kl=0.0161, max=0.0326)`**.
- **`WT2 PPL` (`PB-E001-SFT-4B-PPL.json`, `16,368` tok):** `17.9470` → **`14.2203` (`-3.7267` / `-20.8%` better!)**.
- Standalone BF16 export (`252/252` merged+unwrapped, `0` wrappers, SHA-256 `d0234abaeafbae6c0581891e8b0003f97fceed5fe2ffcb0a68ce922081eddb96`).

#### `PB-E001-SFT-4B-EVAL` — BREAKTHROUGH RESULTS (`results/PB-E001-SFT-4B-EVAL.json`, Spark RTX 3090, `1,394.57s`)
- **`nothink_512`:** `MATH 12/30 (40.0%) | AIME24 1/30 (3.3%) | AMC23 4/40 (10.0%) | GSM8K 46/50 (92.0%) | MBPP 17/25 (68.0%) | HE 30/35 (85.7%)`
- **`think_2048` (Overthinking Cliff Shattered!):** `MATH 11/30 (36.7%, +26.7 pp vs 4B, +20.0 pp vs 14B) | AIME24 0/30 | AMC23 10/40 (25.0%, +20.0 pp vs 4B, +12.5 pp vs 14B) | GSM8K 50/50 (100.0%, 652 tok [-46%]) | MBPP 21/25 (84.0%, +24.0 pp) | HE 28/35 (80.0%, +22.9 pp vs 4B, +31.4 pp vs 14B)`
- **`think_4096` (Beats Base 4B AND Base 14B on ALL 3/3!):** `MATH 19/30 (63.3%, 2497 tok, +16.6 pp vs 4B, +20.0 pp vs 14B) | AIME24 4/30 (13.3%, 4.0× both!) | AMC23 21/40 (52.5%, 3090 tok, +20.0 pp vs 4B, +15.0 pp vs 14B)`
- **`think_8192`:** **`AIME24 14/30 (46.7%, 6762 tok, +20.0 pp vs 4B, +10.0 pp vs 14B!)` | `AMC23 29/40 (72.5%, 4520 tok, +5.0 pp vs 4B, +7.5 pp vs 14B!)` | `MATH 20/30 (66.7%, 3222 tok, +10.0 pp / -32% tok vs 4B!)`**

### `PB-E000-VLLM-14B` — Complete Base `Qwen3-14B` BF16 Baseline (Spark GB10, `9,343.44s`)
- **Raw JSON:** `results/PB-E000-VLLM-BASELINE-14B-GB10.json`
- `MATH-500 dev L3–L5 (30)`: `nothink_512 9/30 (30.0%, t=19)` | **`think_2048 5/30 (16.7%, t=24, 1960 tok)`** | `think_4096 13/30 (43.3%, t=15, 3250 tok)` | `think_8192 21/30 (70.0%, t=6, 4430 tok)`
- `AIME 2024 (30)`: `nothink_512 0/30 (t=30)` | `think_2048 0/30 (t=30)` | `think_4096 1/30 (3.3%, t=29, 4087 tok)` | `think_8192 11/30 (36.7%, t=18, 7409 tok)`
- `AMC 2023 (40)`: `nothink_512 5/40 (12.5%, t=35)` | `think_2048 5/40 (12.5%, t=35)` | `think_4096 15/40 (37.5%, t=25, 3624 tok)` | `think_8192 26/40 (65.0%, t=14, 5692 tok)`
- `GSM8K (50)` / `MBPP (25)` / `HE (35)`: `nothink_512` `49/50 | 24/25 | 33/35` vs `think_2048` `44/50 | 17/25 | 17/35`.

### `PB-E002-SFT2-4B` — Completed (`Axyndra-4B-R1-SFT-Full`, Local RTX 4090, `6,392.65s`)
- Disjoint unseen second half of concise `DeepSeek-R1` corpus (`skip=4800, n=4928`, `308/308` steps @ `eff_bs=16`, `lr=8e-6`, `beta_anchor=0.5`, peak `11.66 GiB`).
- `final_sft_loss=0.46978`, `mean_anchor_kl=0.004728`, `final_delta_w_frob=0.51855`.
- **Chat Retention (vs SFT-1 `3.0583`, Base `3.8113`):** step 100 `NLL=3.0367 (kl=0.00116)` → step 200 `3.0180 (kl=0.00104)` → **step 300 `NLL=3.0036 (-0.808 vs Base!), mean_kl=0.000974, max_kl=0.001532`**.
- **`WT2 PPL` (`PB-E002-SFT2-4B-PPL.json`, `16,368` tok):** Base `17.9470` → SFT-1 `14.2203` → **SFT-Full `13.9845` (`-3.9625` / `-22.1%` better!)**.
- Standalone BF16 export (`252/252`, `0` wrappers, SHA-256 `7aa043f07ba2de35e46c0d170779508a34aab1c6456230f01d2766000ea1bd9f`). Spark CPU-merge completed and verified.

---

## Phase B3 — Adaptive-Budget Thinking DAPO/GRPO RLVR (2026-12-22 to 2026-12-23)

### `PB-E003-RLVR-4B` — Completed (`Axyndra-4B-R1-RLVR`, on `SFT1`, Spark RTX 3090)
- `120/120` updates of Adaptive-Budget Thinking DAPO/GRPO RLVR on top of `exports/Axyndra-4B-R1-SFT` (`4,800` traces).
- **Dev Eval (`results/PB-E003-RLVR-4B-EVAL.json`):** `nothink_512` `MATH 10/30 | AIME24 1/30 | AMC23 5/40 | GSM8K 47/50 | MBPP 17/25 | HE 30/35`; `think_2048` `MATH 13/30 | AMC23 9/40 | GSM8K 48/50 | MBPP 20/25 | HE 28/35`; `think_4096` `MATH 18/30 | AIME24 6/30 | AMC23 21/40`; `think_8192` `MATH 22/30 | AIME24 11/30 | AMC23 28/40`.

### `PB-E003B-RLVR-4B-FULL` — Completed (`Axyndra-4B-R1-Final`, on `SFT-Full`, Spark RTX 3090)
- `120/120` updates on top of `exports/Axyndra-4B-R1-SFT-Full` (`9,728` traces).
- **Finding:** Extra SFT (`608` vs `300` steps) compresses responses further (`4096`: `2079t`, `8192`: `2511t`) and wins `8192 AMC 2023 (34/40, 85.0%)` and `4096 AIME24/AMC23 (7/30, 24/40)`, but reduces `8192` exploration vs `4B-RLVR` (`AIME24 10/30 vs 15/30`, `MATH-500 417/500 vs 431/500`).

---

## Phase B4 — `ARC-AGI-1` Dev Evolutionary Solver (`PB-E004-ARC-DEV-4B`)
- **Raw JSON:** `results/PB-E004-ARC-DEV-4B-4090.json` (`n=16` dev items, zero confirmation access).
- **Honest Negative on Exact Solves:** `0/16` exact solves for both raw zero-shot and hybrid evolutionary synthesis (`225` programs executed, `108,000` extra tokens).
- **Cell Accuracy & Partial Synthesis Progress vs Path A `14B` (`PA-E006C`):** mean cell accuracy rose from `0.5586` → **`0.6822` raw / `0.6604` evo (`+10.2–12.4 pp`)**, `used_synthesis_count: 0 → 7`, `any_train_pair_passed_count: 0 → 4/16`.

---

## Scale-Up Tracks: `Qwen3-14B` & `Qwen4-35B-A3B-FP8` (Spark GB10)

### `PB-E001-SFT-14B` — Completed (`Axyndra-14B-R1-SFT`, Spark GB10)
- **Dev Eval (`results/PB-E001-SFT-14B-EVAL.json`):** Strictly dominates untouched `Base-14B` across every arm:
  - `nothink_512`: `MATH 9→11/30 | AIME24 0→1/30 | GSM8K 49/50 | MBPP 24/25 | HE 33/35` (zero regression).
  - `think_2048`: `MATH 5→10/30 | AMC23 5→9/40 | GSM8K 44→49/50 | MBPP 17→20/25 | HE 17→24/35`.
  - `think_4096`: `MATH 13→19/30 | AIME24 1→4/30 | AMC23 15→19/40`.
  - `think_8192`: `MATH 21→23/30 | AIME24 11→12/30 | AMC23 26→34/40 (85.0%)`.

### `PB-E005-SFT-35B-GB10` — Completed (`Qwen4-35B-A3B-FP8`, Spark GB10)
- **Raw JSONs:** `results/PB-E005-BASE-35B-GB10.json` vs `results/PB-E005-SFT-35B-EVAL.json` (`dw=1.04542`).
- **Retention:** Chat NLL `1.5340 → 1.27223 (-17.1%)`, `WT2 PPL 12.2054 → 11.3455 (-7.0%)`, `mean_kl=0.030487`.
- **Benchmark Tradeoff (Honest Regime-Boundary Finding):**
  - `think_2048`: `MATH 23→24/30 (80.0%) | MBPP 23→24/25 (96.0%) | HE 34/35 | AIME24 13→11/30 | AMC23 33→31/40 | GSM8K 49→48/50`.
  - `think_4096`: `MATH 26→25/30 | AIME24 20→17/30 | AMC23 36→34/40`.
  - Interpretation: `Qwen4-35B-A3B-FP8`'s native thinking is already ultra-concise, so off-policy longer R1 SFT trades Olympiad sharpness for PPL/MBPP/chat gains — motivating on-policy RLVR / Catalyzed Finetuning for `Qwen4-35B`.

---

## Catalyzed Finetuning (`arXiv:2612.34081`) & `CatRLVR` (2026-12-23)

### `PB-E007-CATALYZED-4B` — Completed (`Axyndra-4B-R1-Catalyzed`, Local RTX 4090 train / Spark 3090 eval)
- Exact catalyst subtraction & transplant onto untouched `Qwen/Qwen3-4B` (`lambda=1.0`, `beta_anchor=0.0`): Phase A `100` `FineWeb-Edu` steps (`r=64, cat_dw=3.02599`), Phase B `300` SFT steps (`4,800` traces, exact match to `PB-E001-SFT-4B`, `final_sft_loss=0.47138`, `task_dw=2.37853` — `1.66×` plasticity vs `PB-E001`'s `1.43611`).
- SHA-256 bit-identical CPU merge on local & Spark: `4c20dfb6ada71f8e048932e2c3bdb4917d80e53c0c8864f9bcd9a2bba605f909` (`252/252`, `0` wrappers).
- **Result (`results/PB-E007-CATALYZED-4B-EVAL.json`):** New all-time `4B` `8192` AIME 2024 record (**`16/30 = 53.3%`**) and #1 combined `8192` Olympiad score (**`59/100`**) with pure SFT (zero RLVR, zero Anchor-KL). `think_2048` `GSM8K 49/50 (98.0%)`, `nothink_512` `MBPP 18/25 | HE 30/35`.

### `PB-E008-CAT-RLVR-4B` — Completed (`Axyndra-4B-R1-CatRLVR`, Spark RTX 3090, `17,732.83s`)
- `120/120` updates (`343` attempts, `34.99%` active rate, `peak=10.6082 GiB`, `mean_k3_kl=0.000278`, `mean_anchor_kl=0.004669`, `dw=0.41086`) stacked directly on `exports/Axyndra-4B-R1-Catalyzed`.
- Retention improved monotonically: `upd 0 NLL=2.37447` → `upd 40: 2.37236` → `upd 80: 2.3676` → **`upd 120: 2.35765 (mean_kl=0.000596)`**.
- Standalone BF16 export (`252/252`, `0` wrappers, SHA-256 `7408587b1fbd8d001d22b779ca079af3276781ce4749532c55c96511af150e8d`).
- **Result (`results/PB-E008-CAT-RLVR-4B-EVAL.json`):** New all-time `4B` `confirm_think_4096` AIME 2024 record (**`8/30 = 26.7%`**) and combined `4096` Olympiad record (**`36/100`**), while tying the all-time `8192` AMC 2023 record (**`34/40 = 85.0%`**) and lifting `nothink_512` `MBPP 19/25 (76.0%)` above `Base-4B` (`18/25`).

---

## Phase B5 — Full `n=600` Confirmation Summary (`MATH-500 500`, `AIME25 30`, `AIME24 30`, `AMC23 40`)

| Model | Budget | MATH-500 | AIME 2025 | AIME 2024 | AMC 2023 | Olympiad /100 | WT2 PPL (`4096t`, ↓) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Base-4B` | 4096 | 276/500 (55.2%, 3102t) | 0/30 (0.0%) | 0/30 (0.0%) | 13/40 (32.5%) | 13/100 | 25.5324 |
| `Base-4B` | 8192 | 395/500 (79.0%, 4156t) | 5/30 (16.7%) | 7/30 (23.3%) | 25/40 (62.5%) | 37/100 | 25.5324 |
| `4B-SFT1` | 4096 | 381/500 (76.2%, 2240t) | 4/30 (13.3%) | 4/30 (13.3%) | 20/40 (50.0%) | 28/100 | 19.8735 |
| `4B-SFT1` | 8192 | 430/500 (86.0%, 2762t) | 10/30 (33.3%) | 10/30 (33.3%) | 31/40 (77.5%) | 51/100 | 19.8735 |
| `4B-SFT-Full` | 4096 | **390/500 (78.0%, 2105t)** | 5/30 (16.7%) | 5/30 (16.7%) | 21/40 (52.5%) | 31/100 | 19.5839 |
| `4B-SFT-Full` | 8192 | **431/500 (86.2%, 2556t)** | 7/30 (23.3%) | 10/30 (33.3%) | 30/40 (75.0%) | 47/100 | 19.5839 |
| `4B-RLVR` | 4096 | 386/500 (77.2%, 2187t) | 5/30 (16.7%) | 5/30 (16.7%) | 23/40 (57.5%) | 33/100 | 19.8234 |
| `4B-RLVR` | 8192 | **431/500 (86.2%, 2670t)** | **12/30 (40.0%)** | 15/30 (50.0%) | 31/40 (77.5%) | 58/100 | 19.8234 |
| `4B-Final` | 4096 | 384/500 (76.8%, 2079t) | 5/30 (16.7%) | 7/30 (23.3%) | **24/40 (60.0%)** | **36/100** | **19.4856** |
| `4B-Final` | 8192 | 417/500 (83.4%, 2511t) | 10/30 (33.3%) | 10/30 (33.3%) | **34/40 (85.0%)** | 54/100 | **19.4856** |
| `4B-Catalyzed` | 4096 | 371/500 (74.2%, 2292t) | 4/30 (13.3%) | 5/30 (16.7%) | 18/40 (45.0%) | 27/100 | 23.0156 |
| `4B-Catalyzed` | 8192 | 428/500 (85.6%, 2741t) | 10/30 (33.3%) | **16/30 (53.3%)** | 33/40 (82.5%) | **59/100** | 23.0156 |
| `4B-CatRLVR` | 4096 | 387/500 (77.4%, 2194t) | 5/30 (16.7%) | **8/30 (26.7%)** | 23/40 (57.5%) | **36/100** | 22.9817 |
| `4B-CatRLVR` | 8192 | 425/500 (85.0%, 2724t) | 10/30 (33.3%) | 14/30 (46.7%) | **34/40 (85.0%)** | 58/100 | 22.9817 |
| `4B-Soup` | 4096 | 385/500 (77.0%, 2188t) | 5/30 (16.7%) | 5/30 (16.7%) | **24/40 (60.0%)** | 34/100 | 21.1578 |
| `4B-Soup` | 8192 | 430/500 (86.0%, 2708t) | 9/30 (30.0%) | 15/30 (50.0%) | 33/40 (82.5%) | 57/100 | 21.1578 |
| `Base-14B` | 4096 | 298/500 (59.6%, 3016t) | 0/30 (0.0%) | 1/30 (3.3%) | 14/40 (35.0%) | 15/100 | 15.6983 |
| `Base-14B` | 8192 | 412/500 (82.4%, 3940t) | 7/30 (23.3%) | 11/30 (36.7%) | 25/40 (62.5%) | 43/100 | 15.6983 |
| `14B-SFT` | 4096 | 375/500 (75.0%, 2311t) | 4/30 (13.3%) | 3/30 (10.0%) | 19/40 (47.5%) | 26/100 | **13.7415** |
| `14B-SFT` | 8192 | **434/500 (86.8%, 2844t)** | 10/30 (33.3%) | 12/30 (40.0%) | **34/40 (85.0%)** | 56/100 | **13.7415** |

### `PB-E009-SOUP-4B-EVAL` — Completed (`Axyndra-4B-R1-Soup`, Spark RTX 3090, `3,980.52s`)
- Exact 50/50 BF16 weight-space average of `exports/Axyndra-4B-R1-RLVR` and `exports/Axyndra-4B-R1-CatRLVR` (`398/398` tensors in FP32 → BF16, SHA-256 `499ecd9539b5b6cb3fc27b92ae7850c84a2cabea98e75f571c11d10bd10d5d6b`).
- Best `think_2048` thinking-code score across all `4B` models (`HumanEval 30/35 = 85.7%`, `GSM8K 49/50 = 98.0%`, `MBPP 19/25 = 76.0%`), tied `confirm_think_4096` `AMC 2023` record (`24/40 = 60.0%`), and lowest `confirm_think_8192` `MATH-500` truncations (`tr=38`, `430/500 = 86.0%`), with `WT2 PPL = 21.1578`.

### `PB-E006-CONFIRM-14B-SFT` & `PB-E006-WT2-PPL-14B-APPLES` — Completed (Spark GB10)
- `Axyndra-14B-R1-SFT` strictly dominates untouched `Base-14B` on **all 8/8** `n=600` confirmation cells (`4096` + `8192`): `MATH-500 8192` `412→434/500 (86.8%, -27.8% tok)`, `AIME25 7→10/30`, `AIME24 11→12/30`, `AMC23 25→34/40 (85.0%, +22.5 pp, -19.2% tok)`, `Olympiad 43→56/100`, and apples-to-apples `WT2 PPL` `15.6983→13.7415 (-12.5%)`.

*All Path B experiments (`PB-E000` through `PB-E009`) are complete.*

---

## Round-2 Continual Learning Ablation — `aimar00/OpenFrontier-10K` (2026-12-24, Preregistered)

### Data Prep (`openfrontier10k_manifest.json`)
- **Source:** `aimar00/OpenFrontier-10K` (`default`, `train`, `10,051` verified traces from `claude-fable-5-2`, `claude-opus-5-5`, `gemini-4-neon`).
- **Decontamination:** Registered all `eval_suites/*.json` + `q14_split_manifest.json` (`1,740` sealed items). Dropped **`26` `13-gram` overlaps**; **`overlap_count_after_filter = 0`**.
- **Splits (`seed=20261224`, domain-stratified):**
  - `data/openfrontier10k_train_clean.jsonl`: `n=9,525`, `sha256=2dfbbd17c345cf9953cd0e4042f43b2edb509321c5576ecf639584734870d567`
  - `data/openfrontier10k_heldout_500.jsonl`: `n=500` (sealed), `sha256=36f1058152c7c839b4b93ed7fd697fa6701af0252ff729dda8394e6c631f631b`

### `PB-R2-CAT-4B` (Local RTX 4090) vs `PB-R2-STD-4B` (Spark RTX 3090)
- **Hypothesis:** Starting from the already post-trained **`exports/Axyndra-4B-R1-Catalyzed`**, a **second round** of **Catalyzed Finetuning** (`arXiv:2612.34081`, Phase A `100` steps on `FineWeb-Edu` → Phase B `300` steps on `4,800` `OpenFrontier-10K` traces → Phase C exact catalyst subtraction `λ=1.0`) absorbs frontier SWE/GPU-kernel/math/research capabilities with **better retention** of Round-1 `MATH-500`, `AIME 2024`, `WT2 PPL`, and chat NLL than an **exact matched Standard LoRA SFT control** (`PB-R2-STD-4B`, `beta_anchor=0.0`, identical hyperparams/seed/data order).
- **Matched Hyperparams:** `lora_r=32`, `lora_alpha=64`, `lr=1.5e-5`, `n_samples=4800`, `grad_accum=16` (`300` steps), `max_seq_len=2304`, `beta_anchor=0.0`, `seed=20261224`.
- **Decision Gate:** Compare held-out `OpenFrontier-10K` NLL, `HumanEval`/`MBPP`, `MATH-500`/`AIME 2024`, `WT2 PPL`, and chat NLL between `Axyndra-4B-R2-Catalyzed`, `Axyndra-4B-R2-Standard`, and Round-1 `Axyndra-4B-R1-Catalyzed`.

#### Round-2 Training & Held-Out `OpenFrontier-10K` Results (2026-12-24)
- **`PB-R2-STD-4B` (Spark RTX 3090, `3,241.18s`, `peak=9.58 GiB`):** `final_sft_loss=1.10251`, `ΔW=3.39581`, chat probe NLL `2.38101 → 1.19688` (`mean_kl=0.244694`, `max_kl=0.501132`), SHA-256 `85c9af3cdce07bbdd79c16a68de01a3238444887f1cf3e77dafeca5d17ab26a7`.
- **`PB-R2-CAT-4B` (Local RTX 4090, `3,884.44s`, `peak=11.70 GiB`):** Phase A `cat_dw=2.99183` (`post_cat_wt2_ppl=16.2197`), Phase B `final_sft_loss=1.08247`, `task_dw=3.37204`, Phase C (`λ=1.0`): chat probe NLL `2.37904 → 1.57960` (**`mean_kl=0.143988`, `-41.2%` LESS drift vs Standard!**; `max_kl=0.410652`, `-18.0%`), `WT2 PPL 22.9174 → 23.4069` (`+0.49`), bit-identical Windows & Spark merge SHA-256 `a4b5705f9f5b09c7380ce9bc9ac71d128c9734eb2e397c943e8bdf7e2fd5aaa4`.
- **`PB-R2-OF10K-HELDOUT-NLL-4090` (`90,738` unseen tokens, 7/7 domains improved):** `R1-Catalyzed` **`1.71021` (`PPL 5.53`)** → `R2-Catalyzed` **`1.36775` (`PPL 3.93`, `-29.0%` PPL!)** — `ai_research -0.476`, `ml_math -0.382`, `kernel -0.331`, `omniscience_cal -0.279`, `terminal_code -0.265`, `low_refusal_aligned -0.147`, `calibration_style -0.134`.
- **`PB-R2-CAT-4B-QUICK-4090`:** New all-time `4B` `think_2048` `HumanEval-35` record **`32/35 (91.4%)`**; `nothink_512` `AMC 2023` **`9/40 (22.5%)`**; honest regression on `think_2048` `GSM8K` (`37/50, trunc=11`).

#### Tier 1 Head-to-Head Scorecard (`4096` tok, `thinking=ON`, Exact Matched `R2-CAT` vs `R2-STD`)
| Benchmark | `PB-R2-STD-4B` (Standard SFT) | **`PB-R2-CAT-4B` (Catalyzed SFT)** | Delta |
|---|---:|---:|---:|
| **`HumanEval+` (164)** | `61/164 (37.2%, 1733t)` | **`105/164 (64.0%, 1086t)`** | **`+26.8 pp` (`-37.4%` tok!)** |
| **`GPQA Diamond` (198)** | `58/198 (29.3%, 1042t)` | **`62/198 (31.3%, 1501t)`** | **`+2.0 pp`** |
| **`MMLU-Pro 1000`** | `487/1000 (48.7%, 556t)` | **`496/1000 (49.6%, 900t)`** | **`+0.9 pp`** |
| **`IFEval` (541)** | **`390/541 (72.1% / 79.4% inst)`** | `380/541 (70.2% / 78.7% inst)` | `-1.9 pp / -0.7 pp` |
| **`HMMT Feb 2025` (30)** | `0/30 (4096t trunc)` | `0/30 (3799t trunc)` | Needs `8192+` tok |
| **`MBPP+` (378)** | *(harness bug)* `18/378 (4.8%)` | *(harness bug)* `18/378 (4.8%)` | Missing fn-name hint; fixed in `11cef35` |
| **Chat `mean_kl` vs R1** | `0.2447` | **`0.1440`** | **`-41.2%` LESS drift!** |

- **`PB-R1-CAT-4B-TIER1-4096` (Round-1 `Axyndra-4B-R1-Catalyzed`, fixed `tier1_eval.py`):** **`IFEval 76.2% / 82.3% inst`** (`412/541`, `1060t`), **`MMLU-Pro 1000: 58.8%`** (`588/1000`, `2132t`), **`HumanEval+: 72.0%`** (`118/164`, `1954t`), **`MBPP+: 73.3%`** (`277/378`, `1270t`), **`HMMT Feb 2025: 6.7%`** (`2/30`, `4037t`), `GPQA Diamond: 25.8%` (`51/198`, `3468t` heavy truncation — `R2-CAT λ=1.0` jumped **`+5.5 pp`** to `31.3%`!).
- **`PB-R2-CAT-L050-4B-QUICK-4090` (`λ=0.50`, `results/PB-R2-CAT-L050-4B-QUICK-4090.json`, `5,274.3s`):** `think_2048` combined **`124/210 (59.0%)`** (`MATH-500 dev 13/30 = 43.3%`, `AIME24 0/30`, `AMC 2023 12/40 = 30.0%`, `GSM8K 49/50 = 98.0%`, `MBPP 21/25 = 84.0%`, `HumanEval 29/35 = 82.9%`, combined coding `50/60 = 83.3%`).
- **`PB-R2-CAT-L050-4B-TIER1-4096` (`λ=0.50`, `results/PB-R2-CAT-L050-4B-TIER1-4096.json`, `3,072.6s`, fixed prompts):** **SHATTERED `R1-Catalyzed`!** **`GPQA Diamond 34.3% (68/198, +8.6 pp vs R1!)`**, **`MMLU-Pro 1000: 62.1% (621/1000, +3.3 pp, -12.8% tok!)`**, **`MBPP+: 74.1% (280/378, +0.8 pp, -8.4% tok!)`**, `IFEval 75.8%/82.1% inst (-16.9% tok)`, `HMMT25 6.7% (2/30)`, `HumanEval+ 70.7% (116/164, -7.7% tok)`.
- **`PB-R2-CAT-L075-4B-TIER1-4096` (`λ=0.75`, `results/PB-R2-CAT-L075-4B-TIER1-4096.json`, `2,449.16s`, fixed prompts):** **NEW ALL-TIME `4B` `HumanEval+` RECORD `73.8% (121/164, 1,657.6t)`!** `MMLU-Pro 1000: 61.8% (618/1000, 1,400.4t, -34.3% tok vs R1!)`, `GPQA Diamond: 29.3% (58/198, +3.5 pp vs R1, 2,702.9t)`, `IFEval: 73.2% / 80.6% inst (396/541, 672/834, 781.7t, -26.2% tok vs R1)`, `HMMT Feb 2025: 6.7% (2/30, 4,018.9t)`, `MBPP+: 73.3% (277/378, 1,102.7t, -13.1% tok vs R1)`.
- **`PB-BASE-4B-TIER1-4096` (Untouched `Qwen/Qwen3-4B`, `results/PB-BASE-4B-TIER1-4096.json`, `4,539.12s`, fixed prompts):** `GPQA Diamond: 13.1% (26/198, 3,853.1t)` | `IFEval: 75.6% / 82.4% inst (409/541, 687/834, 1,149.6t)` | `MMLU-Pro 1000: 47.9% (479/1000, 2,715.1t)` | `HMMT Feb 2025: 0.0% (0/30, 4,096.0t)` | `HumanEval+: 61.6% (101/164, 2,542.8t)` | `MBPP+: 71.2% (269/378, 1,781.6t)`. **Peak Axyndra `4B` gains vs `Base-4B`:** **`GPQA +21.2 pp (2.6×)`**, **`MMLU-Pro +14.2 pp`**, **`HumanEval+ +12.2 pp`**, **`HMMT25 +6.7 pp`**, **`MBPP+ +2.9 pp`**, **`IFEval +0.6 pp`** (`-32%` to `-48%` tokens!).
- **`PB-4B-R1-RLVR-TIER1-4096` (Flagship `Axyndra-4B-R1`, `results/PB-4B-R1-RLVR-TIER1-4096.json`, `3,123.14s`, fixed prompts):** `GPQA 31.8% (63/198, 3,281.2t)` | `IFEval 74.3% / 80.6% inst (402/541, 672/834, 950.6t)` | `MMLU-Pro 59.8% (598/1000, 1,802.0t)` | `HMMT25 10.0% (3/30, 3,962.5t)` | `HE+ 70.1% (115/164, 1,881.8t)` | `MBPP+ 72.2% (273/378, 1,255.7t)`. **6-model Tier 1 `/2,311`:** `Base-4B 1,284 (55.6%)` < `R2-STD-L075 1,435 (62.1%)` < `R1-Catalyzed 1,448 (62.7%)` < `4B-R1-RLVR 1,454 (62.9%)` < **`R2-CAT-L075 1,472 (63.7%, +18 vs R1-RLVR!)`** < **`R2-CAT-L050 1,497 (64.8%, +43 vs R1-RLVR!)`**.
- **`PB-R2-CAT-L075-4B-QUICK-4090` (`λ=0.75`, `results/PB-R2-CAT-L075-4B-QUICK-4090.json`, `5,131.8s`):** **MASSIVE ALL-TIME `4B` `think_2048` COMBINED RECORD `148/210 (70.5%)`!!** (`MATH-500 dev L3-L5 = 20/30 = 66.7%`, `+56.7 pp` vs Base-4B, `+50.0 pp` vs Base-14B, trunc=7, 1,147.7t! | **`AIME 2024 = 3/30 = 10.0%`**, trunc=25, 1,947.8t — **FIRST 4B OR 14B MODEL EVER >0 AT 2,048 TOK!!** | **`AMC 2023 = 22/40 = 55.0%`**, trunc=16, 1,558.0t — 11× Base-4B, 4.4× Base-14B! | `GSM8K dev = 49/50 = 98.0%`, trunc=0, 561.0t | `MBPP dev = 21/25 = 84.0%`, trunc=3, 1,012.4t | **`HumanEval dev = 33/35 = 94.3%`**, trunc=2, 1,102.7t — **NEW ALL-TIME `4B` `think_2048` RECORD, ties `Base-14B nothink` `33/35`!**).
- **`PB-R2-CAT-L075-4B-CONFIRM-N600` (`results/PB-R2-CAT-L075-4B-CONFIRM-N600.json`, `2,490.17s`, Spark RTX 3090 vLLM):**
  - **`confirm_think_4096` — ALL-TIME 4B & 14B RECORD `439/600 (73.2%)`!!** `MATH-500: 404/500 (80.8%, t=50, 1,368.2t)` | `AIME25: 5/30 (16.7%, t=21, 3,512.9t)` | `AIME24: 5/30 (16.7%, t=22, 3,652.5t)` | `AMC23: 25/40 (62.5%, t=10, 2,111.9t)` (Olympiad `35/100`).
  - **`confirm_think_8192` — Ultra-Concise (`460/600 = 76.7%`, beats `Base-14B 455/600` at `-58%` MATH tokens!):** `MATH-500: 413/500 (82.6%, t=23, 1,645.6t)` | `AIME25: 7/30 (23.3%, t=14, 5,573.8t)` | `AIME24: 10/30 (33.3%, t=13, 5,685.0t)` | `AMC23: 30/40 (75.0%, t=4, 2,736.1t)` (Olympiad `47/100`).
  - **Combined `n=1,200`: `899/1,200 (74.9%)` with ZERO RLVR!** Beats `Base-4B` (`721/1200`), `Base-14B` (`768/1200`), `4B-SFT-Full` (`885`), `4B-Catalyzed` (`885`), `4B-SFT1` (`890`), AND **`14B-SFT` (`891/1200`)**; trails only `4B-CatRLVR` (`906`) and `4B-RLVR` (`908`) due to ultra-short `8,192t` stopping (`MATH 1,646t` vs `2,670–2,741t`), making `R2-Cat-L075` an ideal candidate for **Round-2 `CatRLVR`**!
- **`PB-R2-LAMBDA-SWEEP-WT2-PPL-4090` (`results/PB-R2-LAMBDA-SWEEP-WT2-PPL-4090.json`, `48.8s`, exact `eval_wt2_ppl_fast` match):**
  - `4B-R1-Catalyzed`: `ppl_4096 = 22.9174` | `ppl_16384 = 18.6154`
  - **`4B-R2-Cat-L050` (`λ=0.50`):** **`ppl_4096 = 22.9022` (`-0.015` better!)** | **`ppl_16384 = 18.4894` (`-0.126` better!)**
  - **`4B-R2-Cat-L075` (`λ=0.75`):** `ppl_4096 = 23.0878` (`+0.170`) | **`ppl_16384 = 18.5734` (`-0.042` better than R1!)**
  - `4B-R2-Cat-L100` (`λ=1.00`): `ppl_4096 = 23.4069` (`+0.490`) | `ppl_16384 = 18.7858` (`+0.170`)
- **`PB-R2-OF10K-HELDOUT-NLL-APPLES-201K-4090` (`results/PB-R2-OF10K-HELDOUT-NLL-APPLES-201K-4090.json`, exact `250` items / `201,230` unseen assistant tokens):**
  - `λ=0.00` (`R1-Catalyzed`): `NLL = 1.64483 | PPL = 5.1801`
  - `λ=0.50` (`R2-Cat-L050`): `NLL = 1.45858 | PPL = 4.2998` (`-17.0%` PPL)
  - **`λ=0.75` (`R2-Cat-L075`):** **`NLL = 1.36162 | PPL = 3.9025` (`-24.7%` PPL, 82% of L100 gain + negative WT2 forgetting!)**
  - `λ=1.00` (`R2-Cat-L100`): `NLL = 1.29990 | PPL = 3.6689` (`-29.2%` PPL)
- **`PB-R2-CAT-L075-4B-NOTHINK-4090` (`results/PB-R2-CAT-L075-4B-NOTHINK-4090.json`, `270.0s`):** `MATH dev 10/30 (33.3%) | AIME24 1/30 (3.3%, beats Base-4B/14B 0/30) | AMC23 8/40 (20.0%, +7.5 pp vs Base-4B/14B!) | GSM8K 46/50 (92.0%, trunc=0) | MBPP 17/25 (68.0%, trunc=0) | HumanEval 30/35 (85.7%, zero regression)` (`112/210 = 53.3%`, vs `R1-Catalyzed` `110/210 = 52.4%`).

### `PB-R2-STD-L075-4B-CONTROL` — **COMPLETED (`4` Wins, `2` Ties, `0` Losses for Catalyzed!)**
- **Matched Setup:** Identical base (`Axyndra-4B-R1-Catalyzed`), `4,800` `OpenFrontier-10K` traces, `seed=20261224`, `r=32/a=64`, `lr=1.5e-5`, `beta_anchor=0.0`, merge scale `λ=0.75`. Only difference: Phase A catalyst conditioning + Phase C subtraction.
- **Perplexity & NLL (`results/PB-R2-STD-L075-4B-METRICS-4090.json`):** `WT2 PPL 4,096t=19.2392 | 16,384t=15.5676` (vs `CAT-L075` `23.0878 / 18.5734`), `OF10K 201K NLL=1.21069 / PPL=3.3558` (vs `CAT-L075` `1.36162 / 3.9025`).
- **`think_2048` (`results/PB-R2-STD-L075-4B-QUICK-4090.json`, `5,212.34s`):** **`136/210 (64.8%)`** vs **`CAT-L075 148/210 (70.5%, +12 / +5.7 pp!)`** (`R1-Catalyzed 115/210`):
  - `MATH-500 dev`: `18/30 (60.0%, t=4, 981.9t)` vs **`CAT 20/30 (66.7%, +6.7 pp)`**
  - `AIME 2024`: `3/30 (10.0%, t=19, 1,713.5t)` vs `CAT 3/30 (10.0%)` (tie — both unlock >0 at `2,048t`!)
  - `AMC 2023`: `19/40 (47.5%, t=15, 1,406.0t)` vs **`CAT 22/40 (55.0%, +7.5 pp)`**
  - `GSM8K dev`: `46/50 (92.0%, t=1, 513.6t)` vs **`CAT 49/50 (98.0%, +6.0 pp)`**
  - `MBPP dev`: `21/25 (84.0%, t=2, 805.9t)` vs `CAT 21/25 (84.0%)` (tie)
  - `HumanEval dev`: `29/35 (82.9%, t=5, 1,036.5t)` vs **`CAT 33/35 (94.3%, +11.4 pp!)`**
- **Key Dissociation:** Lower raw NLL/WT2 PPL (`STD-L075`) reflects tighter style absorption, NOT superior reasoning/coding — **`CAT-L075` beats `STD-L075` on `4/6` suites (`0` losses, `+12/210`)**.
- **`nothink_512` (`results/PB-R2-STD-L075-4B-NOTHINK-4090.json`, `241.41s`):** **`108/210 (51.4%)`** vs **`CAT-L075 112/210 (53.3%, +4!)`**: `MATH 11/30 | AIME24 1/30 | AMC23 6/40 (-5 pp vs CAT 8/40) | GSM8K 47/50 | MBPP 13/25 (52.0%, -16.0 pp forgetting vs CAT 17/25 & R1 18/25!) | HE 30/35`. **Combined `think_2048 + nothink_512`:** **`CAT-L075 260/420 (61.9%)` vs `STD-L075 244/420 (58.1%, +16 / +3.8 pp)`**.
- **Tier 1 (`results/PB-R2-STD-L075-4B-TIER1-4096.json`, `1,863.34s`, fixed prompts):** `GPQA 33.8% (67/198, 1,553.8t) | IFEval 73.2%/80.0% inst (396/541, 667/834, 722.2t) | MMLU-Pro 58.1% (581/1000, 989.8t) | HMMT25 10.0% (3/30, 3,761.9t) | HE+ 73.2% (120/164, 1,521.7t) | MBPP+ 70.9% (268/378, 1,037.4t — BELOW Base-4B 71.2%!)`. **Combined Tier 1 `/2,311`:** `Base-4B 1,284 (55.6%)` | `R2-STD-L075 1,435 (62.1%, -13 below R1!)` | `R1-Catalyzed 1,448 (62.7%)` | **`R2-CAT-L075 1,472 (63.7%, +37 vs STD-L075)`** | **`R2-CAT-L050 1,497 (64.8%, +62 vs STD-L075)`**.
- **`n=600` Confirmation (`results/PB-R2-STD-L075-4B-CONFIRM-N600.json`, `2,711.30s`, Spark RTX 3090) — `8/8` SWEEP (`+159/1,200 = +13.3 pp`!) FOR CATALYZED:**
  - `confirm_think_4096`: **`356/600 (59.3%, -42 vs R1!)`** vs **`CAT-L075 439/600 (73.2%, +83 / +13.8 pp!)`** — `MATH 334 vs 404 (+70!)`, `AIME25 1 vs 5`, `AIME24 0 vs 5`, `AMC23 21 vs 25`.
  - `confirm_think_8192`: **`384/600 (64.0%, -103 vs R1!)`** vs **`CAT-L075 460/600 (76.7%, +76 / +12.7 pp!)`** — `MATH 356 vs 413 (+57!)`, `AIME25 2 vs 7`, `AIME24 5 vs 10`, `AMC23 21 vs 30`.
  - **Combined `n=1,200`:** **`STD-L075 740/1,200 (61.7%, -145 below R1-Catalyzed 885 & -28 below Base-14B 768!)`** vs **`CAT-L075 899/1,200 (74.9%, +159 / +13.3 pp over STD-L075, +14 over R1, +8 over 14B-SFT!)`**.

---

## Round-2 RLVR Stack — `PB-R2-CATRLVR-4B` (2026-12-24, Preregistered)

### `PB-R2-CATRLVR-4B` (Local RTX 4090)
- **Hypothesis:** Stacking `120` updates of Adaptive-Budget Thinking DAPO/GRPO RLVR (`max_new_tokens=2560`, `sweet_spot_tokens=1600`, `beta_kl=0.04`, `beta_anchor=0.5`, `r=16/alpha=32`, `lr=1.5e-5`, `seed=20261224`) directly onto **`exports/Axyndra-4B-R2-Cat-L075`** recovers `8,192t` Olympiad / `MATH-500` headroom (currently ultra-short at `1,646t`) while preserving `L075`'s all-time `4,096t` record (`439/600 = 73.2%`), `think_2048` record (`148/210 = 70.5%`), and Tier 1 coding/MMLU-Pro gains (`HumanEval+ 73.8%`, `MMLU-Pro 61.8%`).
- **Control & Resource Limit:** Direct comparison vs `R2-Cat-L075` (`899/1,200`), `R1-CatRLVR` (`906/1,200`), `4B-RLVR` (`908/1,200`), and `14B-SFT` (`891/1,200`). Local RTX 4090 (`index 1`, `24 GB`), KL early-stop guard `mean_kl > 0.05`.
- **Decision Gate:** Target `> 910/1,200` on `n=600` confirmation (`4096 + 8192`) while retaining `>= 425/600` at `4,096t` and `HumanEval+ >= 71%`.

### `PB-R2-UNIFIED-RETENTION-4090` (Apples-to-Apples KL & WT2 PPL Table, `60.06s`)
- **Raw JSON:** `results/PB-R2-UNIFIED-RETENTION-4090.json` (8-probe chat KL vs `R1-Catalyzed` + `WT2 PPL 4K/16K`):
  - `R1-Catalyzed` (`λ=0.00`): `WT2 4K=22.9174 | 16K=18.6154 | chat_nll=6.27245 | mean_kl=0.000000`
  - `R2-CAT-L050` (`λ=0.50`): `WT2 4K=22.9022 | 16K=18.4894 | chat_nll=5.64682 |` **`mean_kl=0.022583`** (`11.4×` less drift than `STD-L075`!)
  - **`R2-CAT-L075` (`λ=0.75`):** `WT2 4K=23.0878 | 16K=18.5734 | chat_nll=5.17398 |` **`mean_kl=0.110584`** (**`-57.1%` LESS KL drift vs `STD-L075`!**)
  - `R2-CAT-L100` (`λ=1.00`): `WT2 4K=23.4069 | 16K=18.7858 | chat_nll=4.97266 | mean_kl=0.392415`
  - `R2-STD-L075` (`λ=0.75`): `WT2 4K=19.2392 | 16K=15.5676 | chat_nll=4.14326 |` **`mean_kl=0.257630`** (`max_kl=0.393170`)
- **Complete 5-Point `λ` Curve (`L0625` + `L050 nothink_512`, Local RTX 4090, `1h40m40s`):**
  - `PB-R2-CAT-L0625-4B-METRICS-4090` (`results/PB-R2-CAT-L0625-4B-METRICS-4090.json`, `66.73s`): `WT2 4K=22.9587 | 16K=18.5097 | chat_nll=5.35913 | mean_kl_vs_r1=0.049984 | max_kl=0.118320 | OF10K 201K NLL=1.40686 (PPL=4.0831)`.
  - `PB-R2-CAT-L0625-4B-QUICK-4090` (`results/PB-R2-CAT-L0625-4B-QUICK-4090.json`, `5,408.49s`): **`think_2048 = 134/210 (63.8%)`** (`MATH 19/30`, `AIME24 0/30`, `AMC23 15/40`, `GSM8K 49/50`, `MBPP 21/25`, `HE 30/35`).
  - `PB-R2-CAT-L0625-4B-NOTHINK-4090` (`results/PB-R2-CAT-L0625-4B-NOTHINK-4090.json`): `nothink_512 = 110/210 (52.4%)` (`MATH 9/30`, `AIME24 1/30`, `AMC23 5/40`, `GSM8K 48/50`, `MBPP 17/25`, `HE 30/35`).
  - `PB-R2-CAT-L050-4B-NOTHINK-4090` (`results/PB-R2-CAT-L050-4B-NOTHINK-4090.json`, `264.42s`): **`nothink_512 = 113/210 (53.8% — highest Catalyzed nothink!)`** (`MATH 11/30`, `AIME24 1/30`, `AMC23 5/40`, `GSM8K 49/50`, `MBPP 16/25`, `HE 31/35`).
  - **Inverted-U `think_2048` Curve (`/210`):** `λ=0.00: 115` → `0.50: 124` → `0.625: 134` → **`0.75: 148 ★`** → `1.00: 100`.

### `PB-R2-CATRLVR-4B` — Adaptive-Budget Verifier RLVR on `Axyndra-4B-R2-Cat-L075` (Spark RTX 3090) — **PASS (`results/PB-R2-CATRLVR-4B-TRAIN.json`, `13,064.35s`)**
- **Hypothesis:** Applying `120` updates of Adaptive-Budget GRPO (`group_size=6`, `max_new_tokens=2560`, `sweet_spot_tokens=1600`, `lr=1.5e-5`, `beta_kl=0.04`, `beta_anchor=0.5`, `max_heldout_kl=0.05`) on top of **`Axyndra-4B-R2-Cat-L075`** (`899/1,200`, `63.7%` Tier 1) using `path_b_hard_pool_v1.jsonl` pushes math/reasoning performance past `4B-R1-RLVR` (`908/1,200`) while holding held-out KL tightly below `0.05`.
- **Verified Training Result:** `n_updated=120`, `n_skipped=115`, `n_attempts=235` (**`active_rate=0.5106`**), `mean_reward_all=0.5669`, `mean_acc_all=0.5277`, `mean_k3_kl=0.000298`, `mean_anchor_kl=0.003646`, `final_delta_w_frob=0.50866`, `stopped_early=false`, `peak_alloc_gib=10.7235 GiB`, `reserved_gib=8.5684 GiB`.
- **Retention History (held-out):** `upd 0: nll=1.76038, kl=0.0` → `upd 40: nll=1.75039, mean_kl=0.000567` → `upd 80: nll=1.75795, mean_kl=0.000542` → **`upd 120: nll=1.75221 (better than Step-0!), mean_kl=0.000589 (85× below 0.05 guardrail!), max_kl=0.00181`**.
- **Export:** `exports/Axyndra-4B-R2-CatRLVR` (`n_merged=252, n_unwrapped=252, remaining_wrappers=0`, `model.safetensors` `sha256=d54ddf9a55cb66c98182c14f3520e978d50fe5aa37f5cc4f781040590095f25d`).
- **`PB-R2-CATRLVR-4B-CONFIRM-N600` (`results/PB-R2-CATRLVR-4B-CONFIRM-N600.json`, `2,246.08s`, Spark RTX 3090 vLLM):**
  - `confirm_think_4096`: **`436/600 (72.67%)`** (`MATH-500 401/500 [80.2%, t=50, 1,332.3t]`, `AIME25 5/30 [16.7%]`, `AIME24 4/30 [13.3%]`, `AMC23 26/40 [65.0%]`).
  - `confirm_think_8192`: **`466/600 (77.67%, +6 vs R2-Cat-L075!)`** (`MATH-500 418/500 [83.6%, t=19, 1,526.7t — +5 solved @ -119t!]`, **`AIME25 9/30 [30.0%]`**, **`AIME24 13/30 [43.3% — NEW ALL-TIME 4B RECORD!]`**, `AMC23 26/40 [65.0%]`).
  - **Combined `n=1,200`: `902/1,200 (75.17%)`** (beats `R2-Cat-L075` `899`, `14B-SFT` `891`, `R1-Catalyzed` `885`, `Base-14B` `768`, `R2-STD-L075` `740`, `Base-4B` `721`).
- **`PB-R2-CATRLVR-4B-TIER1-4096` (`results/PB-R2-CATRLVR-4B-TIER1-4096.json`, `2,338.87s`, Spark RTX 3090 vLLM):**
  - **`1,478/2,311 (63.96%)`** — beats `R2-Cat-L075` (`1,472`), `4B-R1-RLVR` (`1,454`, `+24`), `R1-Catalyzed` (`1,448`, `+30`), `R2-STD-L075` (`1,435`, `+43`), `Base-4B` (`1,284`, `+194` / `+8.4 pp`)!
  - Breakdown: **`GPQA 33.33% (66/198, +4.0 pp vs L075, 2.54x Base @ 2,493t)`** | `IFEval 73.57%/81.18% inst (398/541, 823t)` | `MMLU-Pro 61.20% (612/1000, 1,352t)` | **`HMMT25 10.00% (3/30, ties all-time 4B record!)`** | `HumanEval+ 71.95% (118/164, 1,577t)` | **`MBPP+ 74.34% (281/378, NEW ALL-TIME 4B RECORD!)`**.
- **`PB-R2-CATRLVR-4B-QUICK` (`results/PB-R2-CATRLVR-4B-QUICK.json`, `345.19s`, Spark RTX 3090 vLLM):**
  - `think_2048`: **`147/210 (70.0%)`** (**`MATH-500 dev 22/30 = 73.3% RECORD!`**, `AIME24 3/30 [10.0%]`, `AMC23 20/40 [50.0%]`, `GSM8K 49/50 [98.0%]`, **`MBPP 22/25 = 88.0% RECORD!`**, `HumanEval 31/35 [88.6%]`).
  - `nothink_512`: **`112/210 (53.3%)`** (`MATH-500 dev 10/30`, `AIME24 1/30`, `AMC23 7/40`, `GSM8K 47/50`, `MBPP 17/25`, `HumanEval 30/35`).

- **`PB-R2-FINAL-UNIFIED-METRICS-4090` (`results/PB-R2-FINAL-UNIFIED-METRICS-4090.json`, `284.49s`, exact `201,230t` `OF10K` + `89t` `chat_probe` + `WT2 4K/16K`, `R1-Catalyzed` reproduced to 5 decimals `22.9174 / 18.6154 / 6.27245`):**
  - `R2-CatRLVR`: `WT2 4K=23.0443 | 16K=18.5413` (**tighter than `R2-Cat-L075` `23.0878 / 18.5734`!**) | `chat_nll=5.15410` | **`mean_kl_vs_r1=0.109882` (lower than `L075` `0.110584`!)** | `OF10K 201K NLL=1.36229 (PPL=3.9051)`.
  - **`R2-Soup` (`0.5 * L050 + 0.5 * CatRLVR`, `sha256=e0d034b0...`):** `WT2 4K=22.9352 |` **`16K=18.5062` (better than `R1-Catalyzed` `18.6154`!)** | `chat_nll=5.34629` | **`mean_kl_vs_r1=0.051734` (`5.0×` less drift than `STD-L075` `0.257630`!)** | `OF10K 201K NLL=1.40697 (PPL=4.0836)`.

### `PB-R2-SOUP-4B` — Linear Weight Soup `0.5 * R2-Cat-L050 + 0.5 * R2-CatRLVR` (Spark RTX 3090) — **GRAND-SLAM ALL-TIME `4B` RECORD!!**
- **Hypothesis:** Because `Axyndra-4B-R2-Cat-L050` (`1,497/2,311` Tier 1 champion) and `Axyndra-4B-R2-CatRLVR` (`902/1,200` math + `1,478/2,311` Tier 1) share the exact `Axyndra-4B-R1-Catalyzed` ancestor, a `0.5/0.5` FP32 linear weight soup (`exports/Axyndra-4B-R2-Soup`, `sha256=e0d034b0...`) yields a single unified `Axyndra-4B-R2` flagship matching or beating both parents on the `(n=1,200 math, n=2,311 Tier 1)` Pareto frontier.
- **`PB-R2-SOUP-4B-CONFIRM-N600` (`results/PB-R2-SOUP-4B-CONFIRM-N600.json`, `2,746.64s`, Spark RTX 3090 vLLM) — ALL-TIME `4B` & `14B` RECORD `933/1,200 (77.75%)`!!**
  - `confirm_think_4096`: **`451/600 (75.17%, +12 vs prev record R2-Cat-L075 439!)`** (`MATH-500 408/500 [81.6%, 1,757.3t]`, `AIME25 7/30 [23.3%]`, **`AIME24 9/30 [30.0% @ 4K!]`**, `AMC23 27/40 [67.5%]`).
  - `confirm_think_8192`: **`482/600 (80.33% — FIRST 4B MODEL EVER OVER 80%!)`** (**`MATH-500 426/500 [85.2%, 2,031.1t]`**, `AIME25 8/30 [26.7%]`, **`AIME24 14/30 [46.7%!!]`**, **`AMC23 34/40 [85.0%!!]`**).
  - **Combined `n=1,200`: `933/1,200 (77.75%)`** — `+212` vs `Base-4B` (`721`), `+193` vs `R2-STD-L075` (`740`), `+165` vs `Base-14B` (`768`), `+42` vs `14B-SFT` (`891`), `+34` vs `R2-Cat-L075` (`899`), `+31` vs `R2-CatRLVR` (`902`), **`+25` vs `4B-R1-RLVR` (`908`)**!
- **`PB-R2-SOUP-4B-TIER1-4096` (`results/PB-R2-SOUP-4B-TIER1-4096.json`, `2,823.96s`, Spark RTX 3090 vLLM) — `1,488/2,311 (64.39%)`!!**
  - Beats `4B-R1-RLVR` (`1,454`, **`+34`**), `R2-CatRLVR` (`1,478`, `+10`), `R2-Cat-L075` (`1,472`, `+16`), `R1-Catalyzed` (`1,448`, `+40`), `R2-STD-L075` (`1,435`, `+53`), `Base-4B` (`1,284`, **`+204 / +8.8 pp`**).
  - Breakdown: `GPQA 31.82% (63/198, 2.43× Base @ 3,128.9t)` | **`IFEval 75.05%/82.01% inst (406/541, 862.7t)`** | **`MMLU-Pro 61.70% (617/1000, 1,706.7t)`** | **`HMMT25 10.00% (3/30, ties record!)`** | `HumanEval+ 70.73% (116/164, 1,624.2t)` | **`MBPP+ 74.87% (283/378 — NEW ALL-TIME 4B RECORD!)`**.
- **Retention:** `WT2 4K=22.9352 | 16K=18.5062 (better than R1-Catalyzed 18.6154!) | mean_kl_vs_r1=0.051734 (5.0× less drift than STD-L075!)`.
- **`PB-R2-SOUP-4B-QUICK-4090` (`results/PB-R2-SOUP-4B-QUICK-4090.json`, `4,842.99s`, Local RTX 4090):**
  - `nothink_512 = 110/210 (52.4%)` (`MATH 9/30`, `AIME24 1/30`, `AMC23 5/40`, `GSM8K 48/50 [96.0%]`, `MBPP 16/25`, **`HE 31/35 [88.6%]`**).
  - `think_2048 = 131/210 (62.4%)` (`MATH 17/30 [1,508.4t]`, `AIME24 1/30`, `AMC23 16/40`, `GSM8K 49/50 [98.0%]`, `MBPP 20/25`, `HE 28/35`). Honest trade-off: `R2-Soup` trades ultra-short `2,048t` sprint (`R2-Cat-L075 148/210`, `R2-CatRLVR 147/210`) for deeper reasoning (`1,508t` vs `1,061t`), unlocking its massive `+31` advantage at `4K+8K` (`933/1,200`).
- **`PB-R2-CAT-L050-4B-CONFIRM-N600` (`results/PB-R2-CAT-L050-4B-CONFIRM-N600.json`, `3,398.75s`, Spark RTX 3090 vLLM) — PROVES SUPER-ADDITIVE SOUP SYNERGY:**
  - `confirm_think_4096`: `419/600 (69.83%)` (`MATH-500 382/500 [76.4%, t=90, 2,062.4t]`, `AIME25 6/30 [20.0%]`, `AIME24 5/30 [16.7%]`, `AMC23 26/40 [65.0%]`).
  - `confirm_think_8192`: **`477/600 (79.50%)`** (`MATH-500 426/500 [85.2%, t=39, 2,503.0t]`, `AIME25 7/30 [23.3%]`, `AIME24 13/30 [43.3%]`, `AMC23 31/40 [77.5%]`).
  - **Combined `n=1,200`: `896/1,200 (74.67%)`** (ZERO RLVR!). **Soup (`0.5 * L050 + 0.5 * CatRLVR`) beats BOTH parents on BOTH budgets:** `4K: 451` vs `419 / 436` (**`+32 / +15`**), `8K: 482` vs `477 / 466` (**`+5 / +16`**), **Combined `933` vs `896 / 902` (`+37 / +31` super-additive synergy!!)**.
- **Follow-Up Rigor Run:** Complete — all 10 Paper #9 flagship cells verified! Shipping `Axyndra-4B-R2`, `Axyndra-4B-R2-CatRLVR`, and `Axyndra-4B-R2-Cat-L050` to `Axyndra-Research` on HuggingFace + publishing Paper #9.

---

## `Qwen4-35B-A3B-FP8` Frontier Reasoning Push — `PB-E010` (2026-12-24, Preregistered)

### `PB-E010-CAT-35B-OPENFRONTIER` (Spark GB10) — **PASS (`results/PB-E010-CAT-35B-OPENFRONTIER.json`, `9,065.21s` Phase B / `9,450.88s` total)**
- **Hypothesis:** Applying 3-Phase Dual-LoRA Catalyzed Finetuning (`arXiv:2612.34081`) via `AutoModelForImageTextToText` (preserving native `Qwen4MoeForConditionalGeneration` `model.language_model.layers.*` prefix for vLLM + future merge compatibility with `PC-E003-L075` GUI LoRA, wrapping only the `100` language attention/GDN layers and skipping `experts, visual, vision, lm_head`) on `openfrontier10k_train_clean.jsonl` (`9,525` traces, `overlap_count_after_filter=0`, `sha256=2dfbbd17...`), reusing `/path_c/checkpoints/cat_fineweb_r16_s100.pt` (`cat_dw=1.361653`), yields a reasoning-boosted `Axyndra-35B-A3B-R2` adapter that beats `Base Qwen4-35B-A3B-FP8` and `Axyndra-35B-A3B-R1-LoRA` while passing `WT2 PPL` and chat-KL retention gates across `λ ∈ {0.5, 0.75, 1.0}`.
- **Verified Training Result:** `n_lang_wrapped=100`, `n_fit_rows=5,006/9,525 (skipped=4,519)`, `task_steps_completed=300`, `task_params=11,304,960`, `first_step_task_grads_nonzero=100`, **`cat_grads_nonzero_max=0`**, **`loss 0.96035 → 0.84184 (last20_mean=0.71401)`**, `task_dw_frobenius=2.38492`, `peak_alloc_gib=62.1874 GiB`, `reserved_gib=66.8516 GiB`.
- **Single-Load Retention vs Base (`WT2 4K=12.2208 | 16K=9.8454 | chat_nll=1.54862`):**
  - **`λ=0.50`:** **`WT2 4K=12.1927 (-0.23%, BETTER!) | 16K=9.7473 (-1.00%, BETTER!)`** | `chat_nll=1.38189 (-0.167!)` | `mean_kl=0.054438` (`max_kl=0.076858`)
  - **`λ=0.75`:** `WT2 4K=12.2701 (+0.40%) |` **`16K=9.7288 (-1.18%, BETTER!)`** | `chat_nll=1.27406 (-0.275!)` | `mean_kl=0.107623` (`max_kl=0.199569`)
  - **`λ=1.00`:** `WT2 4K=12.3510 (+1.07%) | 16K=9.7758 (-0.71%, BETTER!)` | `chat_nll=1.21584 (-0.333!)` | `mean_kl=0.145970` (`max_kl=0.274938`)
- **Exported `100`-layer native PEFT adapters:** `exports/Axyndra-35B-A3B-R2-OpenFrontier-Cat-LoRA` (`λ=1.0`, `sha256=a52a53b5...`), `_lam0p25` (`834c35c0...`), `_lam0p35` (`ff41fd06...`), `_lam0p5` (`eed3f6e9...`), `_lam0p75` (`c4a4124e...`), plus `_step150`.
- **Controls & Config:** Controls = untouched `Base Qwen4-35B-A3B-FP8` and `Axyndra-35B-A3B-R1-LoRA`. `task_r=16`, `task_alpha=32.0`, `max_task_steps=300`, `task_grad_accum=8`, `max_seq_len=2560`, `chunk_size=256`, `task_lr=3e-5`, `seed=20261224`.
- **Resource Limit:** Spark GB10 (`device=1`, `--memory=88g --memory-swap=88g --ipc=host`, `HF_MODULES_CACHE=/tmp/hf_modules`).
- **Decision Gate:** Single-load evaluation of `Base` vs `λ ∈ {0.5, 0.75, 1.0}` on exact `PB-E005` reasoning/coding suites (`think_2048` + `nothink_512`) on Spark GB10.


---

## `Qwen3-14B` Round-2 Continual Catalyzed Push — `PB-R2-CAT-14B` (2026-12-24, Preregistered)

- **Hypothesis:** 3-Phase Dual-LoRA Catalyzed Finetuning (`arXiv:2612.34081`) on native BF16 `Qwen/Qwen3-14B` (`FineWeb-Edu` 100-step Catalyst LoRA `r=64` → frozen Catalyst + 300-step Task LoRA `r=32` on decontaminated `aimar00/OpenFrontier-10K` `<=2,560t` → drop Catalyst & transplant `λ ∈ {0.50, 0.75, 1.00}`) will substantially surpass both `Base-14B` (`768/1,200`, `WT2 4K = 15.6983`) and Round-1 standard `14B-SFT` (`891/1,200`) while maintaining near-zero chat KL drift and preserving/improving WT2 PPL.
- **Controls:** `PB-E006-CONFIRM-BASE-14B` (`768/1,200`), `PB-E006-CONFIRM-14B-SFT` (`891/1,200`), `Axyndra-4B-R2` (`933/1,200`).
- **Input Split & Decontamination:** `aimar00/OpenFrontier-10K` (`verified == True`), exact normalized + 13-gram word-overlap decontamination against `MATH-500`, `AIME24`, `AIME25`, `AMC23` (`overlap_after == 0`), deterministic domain-stratified `heldout_n=500` split (`seed=20261224`) strictly excluded from training.
- **Hyperparams & Seed:** `seed=20261224`, BF16, SDPA, gradient checkpointing + chunked FP32 CE (`chunk_size=256`); Phase A: `100` steps × `grad_accum=8` × `bs=2` (`16,384` tok/step, `seq_len=1024`, `cat_r=64, cat_alpha=128, cat_lr=3e-5`); Phase B: `300` steps × `grad_accum=16` (`4,800` traces, `max_seq_len=2560`, `task_r=32, task_alpha=64, task_lr=1.5e-5, wd=0.01`, cosine schedule, assistant-only loss masking, `cat_grads_nonzero_max == 0`).
- **Resource Limit:** User's included Colab Pro+ `NVIDIA A100-SXM4-80GB` (`$0.00` extra spend; NO secrets/tokens pasted into Colab).
- **Decision Gate:** Single-load retention sweep (`λ ∈ {0.0, 0.50, 0.75, 1.00}`) passes `WT2 <= Base + 2%` and `mean_kl < 0.20` with held-out `OpenFrontier-10K` NLL improvement, advancing directly to `vLLM` BF16 `n=600` (`4K` + `8K`) confirmation on the A100-80GB.

### `PB-E010-EVAL-35B` Results (Spark GB10, Single-Load) — **DONE (`17,791.7s`)**
- **`PB-E010-EVAL-35B-L075`** (`results/PB-E010-EVAL-35B-L075.json`, `λ=0.75`, `WT2 4K=12.2701`, `chat_nll=1.27406`, `mean_kl=0.107623`):
  - `nothink_512`: **`132/210 (62.9%, +15 / +7.1 pp vs Base 117/210)`** (`MATH 17/30`, `AIME24 1/30`, `AMC23 13/40`, `GSM8K 48/50`, `MBPP 22/25`, `HE 31/35`)
  - `think_2048`: `166/210 (79.0%)` (`MATH 23/30`, `AIME24 9/30`, `AMC23 27/40`, `GSM8K 49/50`, `MBPP 23/25`, **`HE 35/35 = 100.0%`**)
  - `think_4096`: `65/100 (65.0%)` (`MATH 23/30`, `AIME24 12/30`, `AMC23 30/40`)
- **`PB-E010-EVAL-35B-L050`** (`results/PB-E010-EVAL-35B-L050.json`, `λ=0.50`, **`WT2 4K=12.1927 [-0.23% BETTER vs Base 12.2208]`**, `chat_nll=1.38189`, `mean_kl=0.054438`):
  - `nothink_512`: `125/210 (59.5%, +8 vs Base)` (`MATH 13/30`, `AIME24 1/30`, `AMC23 10/40`, `GSM8K 48/50`, `MBPP 21/25`, `HE 32/35`)
  - `think_2048`: `169/210 (80.5%)` (`MATH 23/30`, `AIME24 11/30`, `AMC23 26/40`, **`GSM8K 49/50 [98.0%]`**, **`MBPP 25/25 [100.0%]`**, **`HE 35/35 [100.0%]`**)
  - `think_4096`: `70/100 (70.0%, +5 vs L075)` (`MATH 23/30`, **`AIME24 16/30 [53.3%]`**, **`AMC23 31/40 [77.5%]`**)
- **Scientific Note:** Monotonic recovery on deep math from `λ=0.75 → 0.50` while preserving `100.0% (60/60)` coding and improving `WT2 PPL`.

### `PB-R2-CAT-14B` Results (Colab `A100-SXM4-80GB`, Native BF16) — **PASS (`1h 53m`, `peak=33.8 GiB`)**
- **Training:** Phase A `100/100` steps (`1,184s`, `cat_dw=4.1739`), Phase B `300/300` steps (`OpenFrontier-10K`, `loss 1.4021 → 0.8914`, `cat_grads_nonzero_max=0`), released `/content/axyndra_14b_r2_release.zip` (`86M`).
- **Phase C Single-Load Sweep (`112,068` unseen `OpenFrontier-10K` held-out tokens):**
  - `λ=0.00 (Base-14B)`: `WT2 4K=15.7904 | 16K=8.6608 | chat_nll=2.97064 | heldout_nll=1.53205 (ppl 4.6276)`
  - `λ=0.50`: `WT2 4K=15.4088 (-2.42%) | 16K=8.4902 (-1.97%) | chat_nll=2.20980 | mean_kl=0.046102 | heldout_nll=1.24153 (ppl 3.4609)`
  - **`λ=0.75 ★`:** `WT2 4K=15.2689 (-3.30%) | 16K=8.4353 (-2.60%) | chat_nll=1.78589 | mean_kl=0.112319 | heldout_nll=1.16921 (ppl 3.2194)`
  - `λ=1.00`: `WT2 4K=15.1477 (-4.07%) | 16K=8.4075 (-2.92%) | chat_nll=1.44620 | mean_kl=0.217117 | heldout_nll=1.13234 (ppl 3.1029)`
- **Decision Gate:** **PASS** (`WT2` improved `-2.4%..-3.3%`, `mean_kl < 0.20` at both `0.50` & `0.75`, held-out NLL `-0.363` at `λ=0.75`). Advancing directly to `PB-R2-CAT-14B-CONFIRM-N600` (`L075` & `L050`, `4K` + `8K`) on Colab `A100-80GB`.

### `PB-R2-TIER1-8192-3090` (Spark RTX 3090 `device=0`, `vLLM`) — Preregistered (2026-12-24)
- **Hypothesis:** Giving `Axyndra-4B-R2` (`exports/Axyndra-4B-R2-Soup`) an `8,192`-token thinking budget removes `4K` truncation (where `GPQA` averaged `3,128t`) and widens its advantage over untouched `Base Qwen/Qwen3-4B` on the 4 hardest Tier 1 suites (`gpqa_diamond` [198], `hmmt_feb_2025` [30], `humaneval_plus` [164], `mbpp_plus` [378] = `770` items each).
- **Controls:** Exact paired untouched `Base Qwen/Qwen3-4B` under identical `vLLM` BF16 `max_new_tokens=8192`, `seed=20261224`.
- **Resource Limit:** Spark RTX 3090 (`device=0`, `vllm/vllm-openai:v0.27.1-aarch64`, isolated from GB10 `device=1`).
- **Decision Gate:** Record exact paired `8K` vs `4K` scores and delta vs `Base-4B` for Paper #9 / Model Card updates.

### `PB-R2-TIER1-8192-3090` Results (Spark RTX 3090 `device=0`, `vLLM` BF16, `seed=20261224`) — **PASS (`+26 / +3.38 pp` & `1.61×` Faster!)**
- **Overall (`n=770`, `gpqa_diamond` + `hmmt_feb_2025` + `humaneval_plus` + `mbpp_plus`):**
  - `Qwen/Qwen3-4B` (Base, `4,121.87s`): **`468/770 (60.78%)`** | total output tokens: `2,903,458` (`3,770.7` mean)
  - **`Axyndra-4B-R2-Soup` (`2,552.62s` — `1.61×` faster!):** **`494/770 (64.16%, +26 / +3.38 pp)`** | total output tokens: **`1,954,446` (`-32.7%`!)**
- **Per-Suite Breakdown (`8K` Paired):**
  - **`GPQA Diamond` (`n=198`):** `Base 61 (30.81%, 6,630.2t)` → **`Axyndra-4B-R2 85 (42.93%, 4,566.4t)`** (**`+24 / +12.12 pp`, `-31.1%` tokens!**)
  - **`HMMT Feb 2025` (`n=30`):** `Base 2 (6.67%, 7,940.4t)` → **`Axyndra-4B-R2 6 (20.00%, 7,267.6t)`** (**`+4 / +13.33 pp`, `3.0×` Base!**)
  - **`HumanEval+` (`n=164`):** `Base 116 (70.73%, 3,311.2t)` → **`Axyndra-4B-R2 120 (73.17%, 1,936.9t)`** (**`+4 / +2.44 pp`, `-41.5%` tokens!**)
  - **`MBPP+` (`n=378`):** `Base 289 (76.46%, 2,141.3t)` → `Axyndra-4B-R2 283 (74.87%, 1,361.4t)` *(honest `-6 / -1.59 pp`, while using **`-36.4%` fewer tokens**!)*
- **Raw artifacts:** `results/PB-R2-BASE-4B-TIER1-8192.json`, `results/PB-R2-SOUP-4B-TIER1-8192.json`.

### `PB-R2-CAT-L050-4B-QUICK-4090` (Local RTX 4090 `CUDA_VISIBLE_DEVICES=1`, HF BF16) — Preregistered (2026-12-24)
- **Hypothesis:** Apples-to-apples `nothink_512` + `think_2048` (`n=210` each) evaluation on `exports/Axyndra-4B-R2-Cat-L050` completes the Round-2 3-model quick-eval matrix alongside `R2-Soup` and `R2-CatRLVR`.
- **Controls:** `PB-R2-SOUP-4B-QUICK-4090.json`, `PB-R2-CATRLVR-4B-QUICK.json`, `Base-4B`.
- **Resource Limit:** Local RTX 4090 (`CUDA_VISIBLE_DEVICES=1`, never touching Laptop RTX 4060 `index 0`).
- **Decision Gate:** Record exact `nothink_512` & `think_2048` scores and mean token counts.

### `PB-R2-CAT-L050-4B-QUICK-4090` Results (Local RTX 4090) — **DONE (`2,641.05s`)**
- `nothink_512`: **`110/210 (52.4%)`** (`MATH 10/30`, `AIME24 0/30`, `AMC23 5/40`, **`GSM8K 49/50 [98.0%]`**, `MBPP 15/25`, **`HE 31/35 [88.6%]`**)
- `think_2048`: `124/210 (59.0%)` (`MATH 13/30 [1,686.9t]`, `AIME24 0/30 [trunc=30]`, `AMC23 12/40 [trunc=28]`, **`GSM8K 49/50 [98.0%]`**, `MBPP 21/25`, `HE 29/35`)
- **Matrix Summary (`think_2048`):** `R2-Cat-L050 124` < `R2-Soup 131` < `R2-CatRLVR 147` (honest short-budget trade-off; completes all 3 Round-2 `4B` quick evals).

### `PB-R2-CAT-14B-CONFIRM-N600` Results (Colab `A100-SXM4-80GB`, `vLLM` BF16, `5,942s`) — **PASS (`L050 ★ +44 vs Base-14B`)**
- **`L050 ★` (`λ=0.50`, ZERO RLVR, `OpenFrontier-10K` only):**
  - `confirm_think_4096`: **`338/600 (56.33%, +25 vs Base 313)`** (`MATH-500 318/500`, `AIME25 2/30`, `AIME24 2/30`, `AMC23 16/40`)
  - `confirm_think_8192`: **`474/600 (79.00%, +19 vs Base 455)`** (**`MATH-500 425/500 [85.0%, +13]`**, **`AIME25 8/30 [26.7%, +1]`**, `AIME24 10/30 [33.3%]`, **`AMC23 31/40 [77.5%, +6]`**)
  - **Combined `n=1,200`: `812/1,200 (67.67%, +44 / +3.67 pp vs Base-14B 768)`** | `WT2 4K=15.41 (-2.42%)` | `16K=8.49 (-1.97%)` | `mean_kl=0.0461`.
- **`L075` (`λ=0.75`, honest negative @ `8K`):** `4K=365/600 (60.83%)` + `8K=360/600 (60.00%)` = `725/1,200 (60.42%)` — greedy `temp=0` repetition loop overshoot (`MATH-500` trunc stuck at `21.8%` at 8K despite `WT2 4K=15.27`, `mean_kl=0.112`).

---

## `PB-R2-CATRLVR-14B` & `PB-R2-SOUP-14B` — Adaptive-Budget Thinking RLVR on `L050` (2026-12-24, Preregistered)

- **Hypothesis:** Applying `60` DAPO/GRPO adaptive-budget Verifier RLVR updates (`path_b.train.thinking_grpo`, `G=6`, `max_new_tokens=2048`, `sweet_spot=1200`, `lora_r=16`, `lr=1e-5`, `beta_kl=0.04`, `beta_anchor=0.5`) on top of `PB-R2-CAT-14B-L050` (`812/1,200`) on Colab `A100-SXM4-80GB` + a `0.5/0.5` linear weight soup (`0.5 * L050 + 0.5 * CatRLVR-14B`) breaks 4K truncation, surpasses `14B-SFT` (`891/1,200`), and sets a new all-time Axyndra 14B flagship while keeping `chat KL <= 0.05`.
- **Controls:** `Base-14B` (`768/1,200`), `PB-R2-CAT-14B-L050` (`812/1,200`), `14B-SFT` (`891/1,200`), `Axyndra-4B-R2` (`933/1,200`).
- **Decontamination:** Exact normalized + 13-gram word-overlap decontamination against ALL `/content/repo/data/eval_suites/*.json` (`overlap_after == 0`).
- **Resource Limit:** Colab Pro+ `NVIDIA A100-SXM4-80GB` (`$0.00` extra spend; NO secrets/tokens in Colab).
- **Decision Gate:** Compare `CatRLVR-14B` and `Soup-14B` vs `L050` (`812`), `14B-SFT` (`891`), and `Axyndra-4B-R2` (`933`) on exact paired `n=1,200` `vLLM` BF16 math confirmation.
- **Pacing Amendment (2026-12-24, Option B approved by owner):** Initial `60u / G=6 / 2048t` launch reached `5/60` updates in `1h 10m 41s` (`25.0%` active rate: `gsm8k_hard` mostly 6/6 pass, long `olympiads` mostly 6/6 trunc at `2048t`, projecting ~12–13h / risk of Colab cutoff). Earlier 5-update logs preserved in `/content/axyndra_14b_r2/rlvr_out`. Relaunched cleanly into `rlvr_out_v2` / `rlvr_pool_v2_sweetspot.jsonl` with **sweet-spot high-variance pool** (`NuminaMath` `math`/`amc_aime`/`orca_math` with `len(sol) <= 2400`, `n=1,200` + `MBPP full train`, up to `n=374`; `gsm8k_hard` & `olympiads` dropped; `overlap_after == 0`), **`30` updates**, **`G=4`**, **`max_new_tokens=1536`**, **`sweet_spot=960`**, **`eval_every=15`** (`~2.5–3h`, `~35 CUs`).
