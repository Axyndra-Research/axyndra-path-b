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
- Standalone BF16 export (`252/252`, `0` wrappers, SHA-256 `7aa043f07ba2de35e46c0d170779508a34aab1c6456230f01d2766000ea1bd9f`). Spark CPU-merge in progress (`task-2152`) ready for `vLLM` eval once 3090 finishes `PB-E003-RLVR-4B`.
