---
license: apache-2.0
base_model: Qwen/Qwen4-35B-A3B-FP8
base_model_relation: adapter
pipeline_tag: text-generation
library_name: peft
language:
- en
datasets:
- nvidia/OpenMathReasoning
- open-r1/Mixture-of-Thoughts
tags:
- lora
- peft
- qwen4
- moe
- gdn
- reasoning
- regime-boundary
- axyndra
- research-artifact
model-index:
- name: Axyndra-35B-A3B-R1-LoRA
  results:
  - task:
      type: text-generation
      name: Mathematical Reasoning (Greedy, think_2048 Dev)
    dataset:
      name: MATH-500 Dev L3-L5 (30)
      type: HuggingFaceH4/MATH-500
    metrics:
    - type: accuracy
      value: 80.0
      name: Accuracy (%)
  - task:
      type: text-generation
      name: Code Generation (Greedy, think_2048 Dev)
    dataset:
      name: MBPP Dev (25)
      type: google-research-datasets/mbpp
    metrics:
    - type: accuracy
      value: 96.0
      name: Pass@1 (%)
  - task:
      type: text-generation
      name: Code Generation (Greedy, think_2048 Dev)
    dataset:
      name: HumanEval Dev (35)
      type: openai/openai_humaneval
    metrics:
    - type: accuracy
      value: 97.1
      name: Pass@1 (%)
  - task:
      type: text-generation
      name: Language Modeling
    dataset:
      name: WikiText-2 (4096 tok)
      type: Salesforce/wikitext
    metrics:
    - type: perplexity
      value: 11.35
      name: Perplexity (↓)
---

# Axyndra-35B-A3B-R1-LoRA *(Honest Regime-Boundary Research Artifact)*

> [!NOTE]
> **PEFT LoRA adapter** (`r=32, alpha=64`, `100` hybrid attention + Gated DeltaNet layers) for `Qwen/Qwen4-35B-A3B-FP8`. Compatible with `peft` + `transformers` (`trust_remote_code=True`).

> [!IMPORTANT]
> **Honest Regime Boundary Disclosure:** This adapter is published transparently to document **where off-policy `DeepSeek-R1` SFT stops helping**. It improves **fluency (`WT2 PPL −7.0%`), chat NLL (`−17.1%`), `think_2048` `MATH-500 dev`, and `MBPP`**, while **slightly regressing `think_4096` Olympiad math** because `Qwen4-35B-A3B-FP8`'s native reasoning is already shorter and sharper than off-policy R1 traces. Preprint: [Paper #8 · DOI 10.5281/zenodo.25585237](https://doi.org/10.5281/zenodo.25585237).

> **Paper #8 (Zenodo DOI):** [10.5281/zenodo.25585237](https://doi.org/10.5281/zenodo.25585237) · **Code & Ledger:** [Axyndra-Research/axyndra-path-b (`v1.0.0`)](https://github.com/Axyndra-Research/axyndra-path-b) · **All Path B Models:** [huggingface.co/Axyndra-Research](https://huggingface.co/Axyndra-Research)

![Axyndra 35B vs Base Regime Boundary Comparison](./assets/axyndra_35b_vs_base.png)

---

## Full Base vs. Adapted Comparison (`HF Batched Eval`, Greedy, Strict Post-`</think>`)

| Metric / Arm | Base `Qwen4-35B-A3B-FP8` | `Axyndra-35B-A3B-R1-LoRA` | Delta |
|---|---:|---:|---:|
| **Chat Retention NLL (↓)** | `1.5340` | **`1.2722`** | **`−17.1%`** |
| **WikiText-2 PPL (↓, 4096 tok)** | `12.21` | **`11.35`** | **`−7.0%`** |
| `think_2048` · `MATH-500 dev (30)` | 23/30 (76.7%) | **24/30 (80.0%)** | `+3.3 pp` |
| `think_2048` · `MBPP (25)` | 23/25 (92.0%) | **24/25 (96.0%)** | `+4.0 pp` |
| `think_2048` · `HumanEval (35)` | 34/35 (97.1%) | 34/35 (97.1%) | `0.0 pp` |
| `think_2048` · `GSM8K (50)` | 49/50 (98.0%) | 48/50 (96.0%) | `−2.0 pp` |
| `think_2048` · `AMC 2023 (40)` | 33/40 (82.5%) | 31/40 (77.5%) | `−5.0 pp` |
| `think_2048` · `AIME 2024 (30)` | 13/30 (43.3%) | 11/30 (36.7%) | `−6.6 pp` |
| `think_4096` · `MATH-500 dev (30)` | 26/30 (86.7%) | 25/30 (83.3%) | `−3.4 pp` |
| `think_4096` · `AIME 2024 (30)` | 20/30 (66.7%) | 17/30 (56.7%) | `−10.0 pp` |
| `think_4096` · `AMC 2023 (40)` | 36/40 (90.0%) | 34/40 (85.0%) | `−5.0 pp` |

**Key Takeaway for `Qwen4-35B`:** Native Qwen4 thinking is already ultra-concise, so distilling longer off-policy R1 traces (`p50=1,403t`) dilutes Olympiad precision. Next tracks on `Qwen4-35B-A3B-FP8` (**Paths C–D**) will use **Dual-LoRA Catalyzed Finetuning (`arXiv:2612.34081`)** and **on-policy sandboxed RLVR** instead.

---

## Adapter Metadata & Verification
- **Run ID:** `PB-E005-SFT-35B-GB10` (`200` steps, `3,200` traces, `delta_w_frob=1.0454`, `mean_kl=0.0305`)
- **Target Modules (`100` layers):** `q_proj`, `k_proj`, `v_proj`, `o_proj`, `in_proj_qkv`, `out_proj` (`r=32`, `lora_alpha=64.0`)
- **`adapter_model.safetensors` SHA-256:** `e49b2c119a98130c4156a9a94d25aebe52ee5690957718e4c5d124248dbb7142`
- **Zero-Leakage Audit:** `overlap_count_after_filter=0` across all eval suites and `1,609` sealed confirmation items.

---

## Quickstart (`peft` + `Qwen4` Tokenizer Note)
> **Important:** On `Qwen4Tokenizer`, `</think>` (token ID `248069`) is flagged `special=True`. Always decode with `skip_special_tokens=False` and strip `<|im_end|>` / `<|endoftext|>` manually so `</think>` is not silently deleted.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base_id = "Qwen/Qwen4-35B-A3B-FP8"
adapter_id = "Axyndra-Research/Axyndra-35B-A3B-R1-LoRA"

tok = AutoTokenizer.from_pretrained(base_id, trust_remote_code=True)
base = AutoModelForCausalLM.from_pretrained(base_id, trust_remote_code=True, device_map="auto")
model = PeftModel.from_pretrained(base, adapter_id)

inputs = tok.apply_chat_template(
    [{"role": "user", "content": "Explain why FlashAttention reduces HBM memory reads."}],
    tokenize=True, add_generation_prompt=True, reasoning_effort="high", return_tensors="pt",
).to(model.device)
out = model.generate(inputs, max_new_tokens=2048, do_sample=False)
txt = tok.decode(out[0][inputs.shape[1]:], skip_special_tokens=False)
txt = txt.replace("<|im_end|>", "").replace("<|endoftext|>", "")
print(txt)
```

## Sibling Models (Recommended for Reasoning Gains)
[`Axyndra-4B-R1`](https://huggingface.co/Axyndra-Research/Axyndra-4B-R1) · [`Axyndra-4B-R1-CatRLVR`](https://huggingface.co/Axyndra-Research/Axyndra-4B-R1-CatRLVR) · [`Axyndra-4B-R1-Catalyzed`](https://huggingface.co/Axyndra-Research/Axyndra-4B-R1-Catalyzed) · [`Axyndra-4B-R1-Soup`](https://huggingface.co/Axyndra-Research/Axyndra-4B-R1-Soup) · [`Axyndra-14B-R1`](https://huggingface.co/Axyndra-Research/Axyndra-14B-R1)

## Prior Art & Acknowledgments

Our Dual-LoRA Catalyzed Finetuning (`Cat-LoRA`) workflow builds directly on and credits the following foundational research:

- **Catalyzed Finetuning:** Chen Henry Wu, Arnav Chavan, & Aditi Raghunathan (2026), *"Catalyzed Finetuning: Simulating Pretrained Models Improves Continual Learning for Post-Trained Models"*, [`arXiv:2612.34081`](https://arxiv.org/abs/2612.34081) — foundational catalytic finetuning paradigm (pretraining-simulated catalyst phase + task delta transplant).
- **Low-Rank Adaptation (LoRA):** Edward J. Hu et al. (2021), *"LoRA: Low-Rank Adaptation of Large Language Models"*, [`arXiv:2106.09685`](https://arxiv.org/abs/2106.09685).
- **Weight-Space Merging, Task Arithmetic & Model Soups:** Mitchell Wortsman et al. (2022), *"Robust Fine-Tuning of Zero-Shot Models (WiSE-FT)"*, [`arXiv:2109.01903`](https://arxiv.org/abs/2109.01903), and *"Model Soups: Averaging Weights of Multiple Fine-Tuned Models Improves Accuracy Without Increasing Inference Time"*, [`arXiv:2203.05482`](https://arxiv.org/abs/2203.05482); Gabriel Ilharco et al. (2022), *"Editing Models with Task Arithmetic"*, [`arXiv:2212.04089`](https://arxiv.org/abs/2212.04089).
- **Continual & Multi-Branch LoRA:** Xiao Wang et al. (2023), *"Orthogonal Subspace Learning for Language Model Continual Learning (O-LoRA)"*, [`arXiv:2310.14152`](https://arxiv.org/abs/2310.14152); Yan-Shuo Liang & Wu-Jun Li (2024), *"InfLoRA: Interference-Free Low-Rank Adaptation for Continual Learning"*, [`arXiv:2404.00228`](https://arxiv.org/abs/2404.00228).
- **Verifiable RL Post-Training (GRPO / DAPO):** DeepSeek-AI / Zhihong Shao et al. (2024), *"DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models (GRPO)"*, [`arXiv:2402.03300`](https://arxiv.org/abs/2402.03300); ByteDance Seed & Tsinghua AIR / Qiying Yu et al. (2025), *"DAPO: An Open-Source LLM Reinforcement Learning System at Scale"*, [`arXiv:2503.14476`](https://arxiv.org/abs/2503.14476).

## Citation
```bibtex
@misc{aleman2026pathb,
  title  = {Breaking the Overthinking Cliff on Consumer Hardware: Concise-R1 Distillation, Catalyzed Finetuning, and Adaptive-Budget Thinking RLVR},
  author = {Aleman, Christopher},
  year   = {2026},
  month  = dec,
  publisher = {Zenodo},
  doi    = {10.5281/zenodo.25585237},
  url    = {https://doi.org/10.5281/zenodo.25585237}
}
```
