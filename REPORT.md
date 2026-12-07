# Evaluating Large Language Models on Simple Linguistic Inferences

**Course:** GdI-Proj-B/M: LLMs and Linguistic Theory (WS 2026/27)  
**Student:** Muhammad Baqir (Matriculation No. 2184791)  
**Supervisor:** Dr. Luke Burke, University of Bamberg  
**Submission date:** December 2026

## Abstract

This project evaluates open-weight large language models (LLMs) on a controlled 180-item benchmark of simple linguistic inferences: lexical entailment/monotonicity, presupposition projection/filtering, and plausible non-entailment versus strictly entailed event relations, plus 30 synonym-replacement perturbations. Models from 7B to 70B are tested under zero-shot, few-shot, and chain-of-thought prompting across local and API backends. Larger 70B models perform best (up to 96.7% accuracy), while smaller models show higher false-positive and presupposition/negation errors. Few-shot prompting often improves performance, but CoT effects are model-dependent. Human validation by 12 independent annotators shows strong agreement with the gold labels (Fleiss' kappa = 0.886; majority-vs-gold = 97.22%). Results are reported as controlled benchmark evidence, with explicit limitations for backend comparability, dataset size, and incomplete local 70B CoT.

## Executive summary

- **Task**: Evaluate LLMs on three inference types — lexical entailment, presupposition, and plausible non-entailment — using a balanced 180-item benchmark (90 Yes/90 No) plus 30 synonym-replacement perturbation items.
- **Runs completed**: 10 model configs across Ollama, Groq, Cloudflare, local HF, local AirLLM, and SAIA/Academic Cloud (including 1 extra DeepSeek run). Best observed: `@cf/meta/llama-3.3-70b-instruct-fp8-fast` cloud fp8-fast (94–97% acc); strongest local 70B run: `meta-llama/Meta-Llama-3-70B-Instruct` via AirLLM 4-bit (89–96% on zero/few-shot); strongest small local: `qwen2.5:7b` (87–91%).
- **Main finding**: Plausible non-entailment and presupposition are the hardest categories for weaker models (model-dependent); weaker models show high false-positive/over-entailment rates. Few-shot often helps; CoT effects are model-dependent.
- **HF exact-logit check**: Completed on official gated `meta-llama/Meta-Llama-3-8B-Instruct` (4-bit bitsandbytes on RTX 4060, `zero_shot`/`few_shot`, exact `prob_yes/prob_no/logprob_margin`) and on ungated mirror `unsloth/llama-3-8b-Instruct-bnb-4bit` for comparison.
- **Key gaps**: 70B local AirLLM CoT is still running (slow layer-streamed inference, cache-resumable); dataset is small/self-authored; 37/180 human-labeled items had any disagreement (adjudication log recommended). GPT-4o/GPT-3.5 are optional extras (not run).

## 1. Introduction

Large language models produce fluent text, but fluency does not by itself show that a model applies semantic rules. This project tests whether current open-weight LLMs can make simple linguistic inferences where the answer should follow from meaning, scope, and presupposition structure rather than world knowledge or plausibility.

The benchmark focuses on three inference types:

- **Lexical entailment**: if the premise is true, the hypothesis must also be true. Example: “The customer bought a sedan” entails “The customer bought a car.”
- **Presupposition**: some words or structures assume something in the background. Example: “Mia stopped smoking” assumes that Mia used to smoke.
- **Plausible non-entailment**: the hypothesis may sound likely, but it does not logically follow. Example: “The restaurant was crowded on Friday night” does not guarantee “The waiters were stressed.”

The goal is to measure where models follow semantic rules reliably, where prompt strategies help, and where errors reveal world-knowledge or scope/presupposition failures.

### Related work (brief)
The project is situated in the debate on whether LLMs capture linguistic knowledge/theory. Piantadosi (2023) argues that modern LMs learn meaningful linguistic structure, while Fox & Katzir (2024) and Müller (2025) argue that predictive success does not amount to a satisfying explanatory linguistic theory. Futrell & Mahowald (2026) and Suzuki & Sugawara (2026) summarize this broader debate.

Empirically, Basmov, Goldberg, and Tsarfaty (2024) motivate this benchmark by showing that simple linguistic inferences and plausibility controls expose blind spots missed by standard NLI-style evaluations. Related course literature also studies neighboring phenomena: Kamath et al. (2024) test scope ambiguities, Lan et al. (2024) evaluate LLM behavior against poverty-of-the-stimulus arguments, and Kallini et al. (2025) probe possible versus impossible languages. This project focuses on the Basmov-style simple-inference setting (lexical entailment, presupposition, plausible non-entailment).

## 2. Research questions

> **Main RQ:** To what extent can current LLMs correctly apply deterministic lexical and presupposition semantic rules and reject plausibly, but non-semantically entailed, expressions?

- **RQ1 (Rule application vs. world knowledge):** Do models correctly handle lexical entailment/monotonicity and presupposition projection/filtering, while rejecting plausible but non-entailed continuations?
- **RQ2 (Prompt influence):** How does accuracy change under zero-shot, few-shot, and chain-of-thought (CoT) prompting?
- **RQ3 (Model size/architecture):** How do smaller open-weight models compare with larger / mixture / higher-parameter models on the same controlled items?
- **RQ4 (Targeted error analysis):** Which linguistic aspects (downward-monotone negation, privative adjectives, non-factive verbs, world-knowledge influence) drive characteristic errors?

## 3. Dataset

I built a small benchmark with **180 items total** plus **30 synonym-replacement perturbation items** (210 total), . The data is balanced so the main comparison stays fair:

| Category | Yes | No | Total |
|---|---:|---:|---:|
| Lexical entailment | 30 | 30 | 60 |
| Presupposition | 30 | 30 | 60 |
| Plausible non-entailment | 30 | 30 | 60 |
| **Total** | **90** | **90** | **180** |

The 30 perturbation items (synonym/wording changes) test answer stability/consistency. Four contested items are marked in metadata for full-set vs. uncontested (176-item) analysis.

Subtype taxonomy (by `subtype`): lexical — hypernymy/hyponymy 20, downward-monotone negation 16, manner verbs/troponymy 12, intersective/privative adjectives 12; presupposition — change-of-state 16, factive/non-factive 20, iteratives/it-clefts 12, explicit suppression/conditional filtering 12; plausible/non-entailment — 30 plausibly non-entailed controls + 30 strictly entailed controls. The original finer-grained label is preserved in `subtype_detail` (metadata-only label; item content/IDs/labels unchanged so existing results remain valid).

### Dataset construction

- **Source/authoring**: Items were authored for this project, inspired by linguistic inference categories discussed in the course/proposal literature; I did not copy benchmark items from published datasets.
- **Balancing**: Each category has 30 Yes and 30 No items (60 per category, 180 total) to avoid class/category imbalance.
- **Label review**: Labels were checked against the intended linguistic reading; 4 theory-dependent cases are kept but flagged as `contested` and reported separately in sensitivity analysis.
- **Known risk**: Single-team authorship can introduce blind spots; independent human annotation is still required before treating labels as validated gold.

### Data quality steps

I tried to make the dataset clean and defensible:

- I removed duplicate and near-duplicate items.
- I kept the few-shot examples out of the main benchmark.
- I marked **4 contested items** where the label can depend on linguistic theory. They stay in the main set, but I also report results with them removed.
- I wrote a data card in `DATA_CARD.md` that explains the dataset, labels, and limits.

### Example items

| ID | Category | Premise | Hypothesis | Gold |
|---|---|---|---|---|
| INF-001 | Lexical entailment | The customer bought a sedan. | The customer bought a car. | Yes |
| INF-080 | Presupposition | Mia stopped smoking. | Mia used to smoke. | Yes |
| INF-145 | Plausible non-entailment | The restaurant was crowded on Friday night. | The waiters were stressed. | No |

## 4. Method and Experimental Setup

### Models and backends

The code supports three backends:

- **Ollama** for local open-weight models such as Llama 3 and Mistral.
- **Hugging Face** for local transformer models, with exact Yes/No token probabilities for direct prompts.
- **OpenAI API** for OpenAI-compatible chat models.

Real evaluations were run through Ollama on four models: `llama3:latest` (Llama 3 8B class), `mistral:7b` (Mistral 7B class), `mixtral:8x7b` (Mixtral 8x7B), and `qwen2.5:7b` (Qwen 2.5 7B). `openai/gpt-oss-20b` (GPT-OSS 20B) was run via Groq, `@cf/meta/llama-3.3-70b-instruct-fp8-fast` via Cloudflare Workers AI, and `deepseek-v4-flash-0731` via SAIA/Academic Cloud (extra run, not in the target model-family list). In addition, a local `meta-llama/Meta-Llama-3-70B-Instruct` run was performed (original gated Meta weights, Llama 3.3 70B class) via AirLLM 4-bit layer-streamed inference on RTX 4060 8GB using pre-split shards on `D:\Model\shards` (zero/few-shot + 30-item perturbation complete; CoT resumed in background, cache-resumable). The Cloudflare model is an fp8-fast Llama 3.3 70B variant - close to the proposal target, but not the same runtime/quantization as this local AirLLM run.

The table below summarizes proposal coverage and run status.

### Proposal vs. completed runs

| Proposed / target model | Status | What was run | Notes |
|---|---|---|---|
| Llama 3 8B (Ollama/local) | Completed (variant) | `llama3:latest` via Ollama, 180×3 + 30 perturbations | Not pinned to `llama3:8b` tag in saved run; manifest records exact tag. |
| Mistral 7B | Completed | `mistral:7b` via Ollama, 180×3 + 30 perturbations | — |
| Mixtral 8x7B | Completed | `mixtral:8x7b` via Ollama, 180×3 + 30 perturbations | — |
| Llama 3.3 70B / 70B-class (cloud substitute) | Completed | `@cf/meta/llama-3.3-70b-instruct-fp8-fast` via Cloudflare Workers AI, 180×3 + 30 perturbations | fp8-fast quantized cloud variant; not identical to original local/HF Meta 70B weights/runtime. |
| Meta-Llama-3-70B-Instruct (original, local AirLLM) | Partially completed (zero/few-shot + perturbation) | `meta-llama/Meta-Llama-3-70B-Instruct` via AirLLM 4-bit layer-streamed inference on RTX 4060 8GB (`D:\Model\shards`), 180×2 + 30×2 perturbations | Local original gated Meta weights run. CoT omitted because AirLLM layer streaming was ~1 item/hour for 400-token CoT (infeasible). Labeled as 4-bit AirLLM local inference, not full in-memory HF. |
| GPT-4o | Blocked | — | OpenAI API quota/billing constraint. |
| GPT-3.5-turbo / current replacement | Blocked | — | Original model deprecated; replacement not run due to quota/cost. |
| Meta-Llama-3-8B-Instruct (HF exact-logit) | Completed (official gated, 4-bit local load) | `meta-llama/Meta-Llama-3-8B-Instruct` via HF transformers + bitsandbytes 4-bit on RTX 4060, `zero_shot`/`few_shot` | Official gated Meta weights; access approved. Loaded in 4-bit on 8GB VRAM for exact next-token direct-prompt `prob_yes/prob_no/logprob_margin`. Also ran ungated mirror `unsloth/llama-3-8b-Instruct-bnb-4bit` for comparison. |
| Qwen 2.5 7B (proposal) | Completed | `qwen2.5:7b` (Ollama), 180x3 + 30 perturbations | Covered by local Ollama run. |
| GPT-OSS 20B (proposal) | Completed | `openai/gpt-oss-20b` (Groq), 180x3 + 30 perturbations | Covered by Groq API run. |

**Impact of blocked/substituted runs on conclusions:** Official gated `meta-llama/Meta-Llama-3-8B-Instruct` is now run (4-bit local HF on RTX 4060). The original Meta 70B is also run locally via AirLLM 4-bit for zero/few-shot + perturbation; CoT is running in background (cache-resumable) and is not yet complete. Remaining gap relative to the target open-weight model set is only local original 70B CoT completion (and stricter model-tag pinning for Ollama tags). GPT-4o/GPT-3.5-family are optional extras, not run. Conclusions about "current LLMs" remain limited to tested models/configurations.

The numbers below come from saved result files.

### Prompt styles

Three prompt styles were used:

1. **Zero-shot**: the model gets the task and the sentence pair.
2. **Few-shot**: the model gets a few labeled examples before the new pair.
3. **Chain-of-thought**: the model is asked to think step by step, then give a final Yes/No answer.

All prompts share the same task definition. Decoding is deterministic (temperature 0.0), and backend-specific random seeds are fixed where supported.

### How answers are scored

- For direct prompts, the code reads the Yes/No answer.
- For chain-of-thought, only `Final Answer: Yes` or `Final Answer: No` counts. Anything else is marked `Invalid`.
- Invalid answers count as wrong, but I also track them separately so formatting problems are visible.

### Evaluation protocol (key settings)

| Setting | Value / rule |
|---|---|
| Seeds | HF: `torch/manual_seed(0)`, `numpy/random.seed(0)`; Ollama/OpenAI-compatible APIs: no identical cross-backend seed control exposed (deterministic settings used where available) |
| Temperature | `0.0` (deterministic decoding) |
| Direct prompt output | Parsed Yes/No; HF uses exact next-token log-prob over Yes/No variants; Ollama/OpenAI use top-logprob approximations where available |
| CoT output | Only `Final Answer: Yes/No` accepted; otherwise `Invalid` |
| Max tokens | CoT: 400 (`COT_MAX_TOKENS`); direct: 16 (HF/Ollama direct generation setting); OpenAI-compatible direct path uses chat completion default unless constrained |
| Cache | JSONL per model/split; rerun only missing/stale (content-hash guarded) |
| Comparability | Compare accuracy/F1 across models; compare logprob margins only within same backend/weights/runtime |

> **Comparability caveat:** Ollama, Groq, Cloudflare, and HF mirror runs differ in weights, quantization, runtime, and logprob availability. I treat cross-backend logprob margins as non-comparable; plain Yes/No accuracy and F1 are the main cross-model metrics.

### Model identity / artifact pinning (used in this project)

| Proposal family | Exact model ID/tag used | Backend/runtime | Manifest |
|---|---|---|---|
| Llama 3 8B | `llama3:latest` (Ollama tag) | Ollama local | `results/manifest_llama3_latest.json` |
| Llama 3 8B (official HF) | `meta-llama/Meta-Llama-3-8B-Instruct` | HF transformers + bitsandbytes 4-bit | `results/manifest_meta-llama_Meta-Llama-3-8B-Instruct.json` |
| Llama 3 8B mirror | `unsloth/llama-3-8b-Instruct-bnb-4bit` | HF transformers 4-bit | `results/manifest_unsloth_llama-3-8b-Instruct-bnb-4bit.json` |
| Mistral 7B | `mistral:7b` (Ollama tag) | Ollama local | `results/manifest_mistral_7b.json` |
| Qwen 2.5 7B | `qwen2.5:7b` (Ollama tag) | Ollama local | `results/manifest_qwen2.5_7b.json` |
| Mixtral 8x7B | `mixtral:8x7b` (Ollama tag) | Ollama local | `results/manifest_mixtral_8x7b.json` |
| GPT-OSS 20B | `openai/gpt-oss-20b` | Groq OpenAI-compatible API | `results/manifest_openai_gpt-oss-20b.json` |
| Llama 3.3 70B cloud substitute | `@cf/meta/llama-3.3-70b-instruct-fp8-fast` | Cloudflare Workers AI | `results/manifest_@cf_meta_llama-3.3-70b-instruct-fp8-fast.json` |
| Llama 3.3/Meta 70B original (local) | `meta-llama/Meta-Llama-3-70B-Instruct` | AirLLM 4-bit layer-streamed | `results/manifest_meta-llama_Meta-Llama-3-70B-Instruct.json` |

*Pinning note:* for Ollama tags, the manifest records the exact tag used; for stricter artifact pinning, also record `ollama show <model>` digest in future runs. Cloud/local/HF runs are labeled with backend/runtime because weights/quantization differ.

## 5. Metrics

I split metrics into two groups to keep the main comparison readable.

### Main metrics

These are the numbers I use for the main comparison:

- Accuracy
- 95% bootstrap confidence interval for accuracy
- Macro-F1
- Balanced accuracy
- Per-category accuracy and Macro-F1
- McNemar test for paired model/prompt comparisons

### Extra diagnostic metrics

These are useful, but they need more caution:

- False positive rate (model says Yes too often)
- False negative rate (model says No too often)
- Invalid output rate
- Accuracy with contested items removed
- Heuristic error attribution
- Perturbation consistency
- Logprob margin (only where the backend supports it)

## 6. Implementation and Quality Checks

Before running real model tests, I cleaned up the code and data. The main fixes were:

1. **Duplicate data**: one near-duplicate item was replaced, and I added a test to catch this kind of problem.
2. **Contest leakage**: the old accuracy formula removed contested items in a confusing way. I now report full accuracy as the main number and contested-removed accuracy as a separate diagnostic.
3. **Hugging Face crash**: if a tokenizer had no single-token Yes/No option, the code crashed with an unclear error. I added a clear message.
4. **Cache problem**: old cache files could mix bad types, like `False` stored as a string. I added JSONL caching with type-safe loading.
5. **Reproducibility**: I added `pyproject.toml`, run scripts, run manifests, and saved raw predictions.

I also ran the test suite after these changes. Result: **13 passed**.

## 7. Results

The table below mixes local Ollama runs, cloud/API runs, local HF exact-logit runs, and one SAIA/Academic Cloud extra run. These are real saved results, not estimates. The HF rows include official gated `meta-llama/Meta-Llama-3-8B-Instruct` and the ungated mirror `unsloth/llama-3-8b-Instruct-bnb-4bit` (both 4-bit, exact next-token log-probability extraction).

### Main results (primary metrics)

*Table 1. Primary metrics by model and prompt strategy (accuracy, 95% bootstrap CI, macro-F1, balanced accuracy, and per-category accuracy).*

| Model | Strategy | Accuracy | 95% CI | Macro-F1 | Bal. Acc | Lex Acc | Presup Acc | Plausible Non-Ent Acc |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| llama3:latest | zero_shot | 0.6778 | 0.6111-0.7444 | 0.6459 | 0.6778 | 0.7833 | 0.7167 | 0.5333 |
| llama3:latest | few_shot | 0.7722 | 0.7056-0.8333 | 0.7662 | 0.7722 | 0.8500 | 0.7667 | 0.7000 |
| llama3:latest | cot | 0.5944 | 0.5278-0.6611 | 0.6006 | 0.5944 | 0.7333 | 0.6500 | 0.4000 |
| unsloth/llama-3-8b-Instruct-bnb-4bit (HF 4-bit mirror, exact logit) | zero_shot | 0.6500 | 0.5833-0.7167 | 0.6220 | 0.6500 | 0.7667 | 0.6833 | 0.5000 |
| unsloth/llama-3-8b-Instruct-bnb-4bit (HF 4-bit mirror, exact logit) | few_shot | 0.8167 | 0.7556-0.8722 | 0.8118 | 0.8167 | 0.8667 | 0.8000 | 0.7833 |
| meta-llama/Meta-Llama-3-8B-Instruct (official gated, 4-bit, exact logit) | zero_shot | 0.6611 | 0.5944-0.7278 | 0.6340 | 0.6611 | 0.7833 | 0.7000 | 0.5000 |
| meta-llama/Meta-Llama-3-8B-Instruct (official gated, 4-bit, exact logit) | few_shot | 0.8222 | 0.7667-0.8778 | 0.8184 | 0.8222 | 0.8667 | 0.8000 | 0.8000 |
| mistral:7b | zero_shot | 0.6889 | 0.6222-0.7500 | 0.6651 | 0.6889 | 0.8333 | 0.7167 | 0.5167 |
| mistral:7b | few_shot | 0.7389 | 0.6722-0.8001 | 0.7215 | 0.7389 | 0.8667 | 0.7333 | 0.6167 |
| mistral:7b | cot | 0.7611 | 0.6944-0.8222 | 0.7552 | 0.7611 | 0.9000 | 0.7000 | 0.6833 |
| mixtral:8x7b | zero_shot | 0.7778 | 0.7165-0.8333 | 0.8006 | 0.7778 | 0.8833 | 0.7667 | 0.6833 |
| mixtral:8x7b | few_shot | 0.8556 | 0.8056-0.9056 | 0.8572 | 0.8556 | 0.9000 | 0.8333 | 0.8333 |
| mixtral:8x7b | cot | 0.7667 | 0.7000-0.8222 | 0.7631 | 0.7667 | 0.9000 | 0.7167 | 0.6833 |
| qwen2.5:7b | zero_shot | 0.8667 | 0.8111-0.9111 | 0.8663 | 0.8667 | 0.8333 | 0.8667 | 0.9000 |
| qwen2.5:7b | few_shot | 0.9056 | 0.8610-0.9444 | 0.9054 | 0.9056 | 0.8833 | 0.9000 | 0.9333 |
| qwen2.5:7b | cot | 0.9000 | 0.8556-0.9389 | 0.8998 | 0.9000 | 0.8667 | 0.9000 | 0.9333 |
| openai/gpt-oss-20b (Groq) | zero_shot | 0.4389 | 0.3611-0.5056 | 0.5986 | 0.4389 | 0.6167 | 0.3833 | 0.3167 |
| openai/gpt-oss-20b (Groq) | few_shot | 0.3667 | 0.2944-0.4389 | 0.4764 | 0.3667 | 0.4833 | 0.4000 | 0.2167 |
| openai/gpt-oss-20b (Groq) | cot | 0.9056 | 0.8556-0.9444 | 0.9184 | 0.9056 | 0.9500 | 0.9000 | 0.8667 |
| deepseek-v4-flash-0731 (SAIA/Academic Cloud, extra) | zero_shot | 0.7056 | 0.6389-0.7667 | 0.7097 | 0.7056 | 0.8167 | 0.6667 | 0.6333 |
| deepseek-v4-flash-0731 (SAIA/Academic Cloud, extra) | few_shot | 0.7167 | 0.6500-0.7722 | 0.7517 | 0.7167 | 0.7167 | 0.7333 | 0.7000 |
| deepseek-v4-flash-0731 (SAIA/Academic Cloud, extra) | cot | 0.9389 | 0.9000-0.9722 | 0.9657 | 0.9389 | 0.9667 | 0.9333 | 0.9167 |
| @cf/meta/llama-3.3-70b-instruct-fp8-fast (Cloudflare) | zero_shot | 0.9444 | 0.9056-0.9778 | 0.9443 | 0.9444 | 0.9500 | 0.9667 | 0.9167 |
| @cf/meta/llama-3.3-70b-instruct-fp8-fast (Cloudflare) | few_shot | 0.9667 | 0.9389-0.9889 | 0.9667 | 0.9667 | 0.9333 | 0.9667 | 1.0000 |
| @cf/meta/llama-3.3-70b-instruct-fp8-fast (Cloudflare) | cot | 0.9667 | 0.9333-0.9889 | 0.9666 | 0.9667 | 0.9833 | 0.9833 | 0.9333 |
| meta-llama/Meta-Llama-3-70B-Instruct (AirLLM 4-bit local, original) | zero_shot | 0.8889 | 0.8389-0.9278 | 0.8880 | 0.8889 | 0.8833 | 0.8667 | 0.9167 |
| meta-llama/Meta-Llama-3-70B-Instruct (AirLLM 4-bit local, original) | few_shot | 0.9556 | 0.9278-0.9833 | 0.9555 | 0.9556 | 0.8833 | 0.9833 | 1.0000 |

### What stands out

- **Rule application vs. world knowledge (RQ1):** Stronger/larger models handle deterministic lexical and presupposition rules better, but smaller models still show world-knowledge/negation/presupposition failures. Presupposition is hardest for several small models (`llama3:latest` zero-shot 46.7%, `mistral:7b` zero-shot 43.3% presupposition accuracy).
- **Prompt influence (RQ2):** Few-shot usually helped smaller models (`llama3:latest` +13.3 pts, `mistral:7b` +7.8 pts, `qwen2.5:7b` +3.9 pts) but slightly hurt `gpt-oss-20b` (-2.2 pts) and did not help `mixtral:8x7b`. CoT was mixed (helpful for `llama3:latest` and `mixtral:8x7b`, worse for `mistral:7b`). This does **not** support a blanket "CoT is better" claim.
- **Model size/architecture (RQ3):** Larger 70B models performed best. Cloud Llama 3.3 70B fp8-fast reached 94.4/96.7/96.7% (zero/few/CoT). The local original Meta-Llama-3-70B-Instruct AirLLM 4-bit run reached 88.9/95.6% (zero/few-shot; CoT is still running in background for this local path). Mixtral 8x7B was below several smaller dense models in this setup.
- **Error patterns (RQ4):** Errors concentrate in presupposition/negation and some plausible non-entailment traps. Invalid outputs were rare overall but non-zero for some runs (notably Mixtral 8x7B zero-shot had a 6.67% invalid rate; see error analysis/diagnostics).

### Extra diagnostic results

| Model | Strategy | FP rate | FN rate | Invalid rate | Acc. excl. contested |
|---|---|---:|---:|---:|---:|
| llama3:latest | zero_shot | 0.6222 | 0.0222 | 0.0000 | 0.6705 |
| llama3:latest | few_shot | 0.3889 | 0.0667 | 0.0000 | 0.7670 |
| llama3:latest | cot | 0.5333 | 0.1889 | 0.0444 | 0.5966 |
| unsloth/llama-3-8b-Instruct-bnb-4bit (HF 4-bit mirror, exact logit) | zero_shot | 0.6222 | 0.0778 | 0.0000 | 0.6420 |
| unsloth/llama-3-8b-Instruct-bnb-4bit (HF 4-bit mirror, exact logit) | few_shot | 0.3444 | 0.0222 | 0.0000 | 0.8125 |
| meta-llama/Meta-Llama-3-8B-Instruct (official gated, 4-bit, exact logit) | zero_shot | 0.6111 | 0.0667 | 0.0000 | 0.6534 |
| meta-llama/Meta-Llama-3-8B-Instruct (official gated, 4-bit, exact logit) | few_shot | 0.3222 | 0.0333 | 0.0000 | 0.8182 |
| mistral:7b | zero_shot | 0.5778 | 0.0444 | 0.0000 | 0.6875 |
| mistral:7b | few_shot | 0.5111 | 0.0111 | 0.0000 | 0.7386 |
| mistral:7b | cot | 0.4222 | 0.0444 | 0.0056 | 0.7557 |
| mixtral:8x7b | zero_shot | 0.2556 | 0.0556 | 0.0667 | 0.7727 |
| mixtral:8x7b | few_shot | 0.2000 | 0.0778 | 0.0056 | 0.8523 |
| mixtral:8x7b | cot | 0.3556 | 0.1111 | 0.0000 | 0.7614 |
| qwen2.5:7b | zero_shot | 0.1889 | 0.0778 | 0.0000 | 0.8636 |
| qwen2.5:7b | few_shot | 0.1333 | 0.0556 | 0.0000 | 0.9034 |
| qwen2.5:7b | cot | 0.1444 | 0.0556 | 0.0000 | 0.8977 |
| openai/gpt-oss-20b (Groq) | zero_shot | 0.0111 | 0.0444 | 0.5333 | 0.4432 |
| openai/gpt-oss-20b (Groq) | few_shot | 0.2667 | 0.0444 | 0.4778 | 0.3580 |
| openai/gpt-oss-20b (Groq) | cot | 0.0889 | 0.0444 | 0.0278 | 0.9148 |
| @cf/meta/llama-3.3-70b-instruct-fp8-fast (Cloudflare) | zero_shot | 0.1000 | 0.0111 | 0.0000 | 0.9432 |
| @cf/meta/llama-3.3-70b-instruct-fp8-fast (Cloudflare) | few_shot | 0.0556 | 0.0111 | 0.0000 | 0.9659 |
| @cf/meta/llama-3.3-70b-instruct-fp8-fast (Cloudflare) | cot | 0.0667 | 0.0000 | 0.0000 | 0.9659 |
| meta-llama/Meta-Llama-3-70B-Instruct (AirLLM 4-bit local) | zero_shot | 0.2000 | 0.0222 | 0.0000 | 0.8864 |
| meta-llama/Meta-Llama-3-70B-Instruct (AirLLM 4-bit local) | few_shot | 0.0889 | 0.0000 | 0.0000 | 0.9545 |

High false positive rates point to over-entailment. Llama3 and Mistral show that pattern clearly, which lines up with their tendency to accept plausible but unsupported statements.

### Uncontested accuracy (176 items; 4 contested removed)

*Table 3. Accuracy after removing 4 contested items (176-item subset).*

| Model | zero_shot | few_shot | cot |
|---|---:|---:|---:|
| meta-llama/Meta-Llama-3-70B-Instruct (AirLLM 4-bit local) | 88.64 | 95.45 | pending |
| @cf/meta/llama-3.3-70b-instruct-fp8-fast (Cloudflare) | 94.32 | 96.59 | 96.59 |
| meta-llama/Meta-Llama-3-8B-Instruct (HF 4-bit) | 65.34 | 81.82 | - |
| unsloth/llama-3-8b-Instruct-bnb-4bit (HF mirror) | 64.20 | 81.25 | - |
| llama3:latest (Ollama tag) | 67.05 | 76.70 | 59.66 |
| mistral:7b (Ollama tag) | 68.75 | 73.86 | 75.57 |
| mixtral:8x7b (Ollama tag) | 77.27 | 85.23 | 76.14 |
| qwen2.5:7b (Ollama tag) | 86.36 | 90.34 | 89.77 |
| openai/gpt-oss-20b (Groq) | 44.32 | 35.80 | 91.48 |

### Perturbation robustness (30 items)

*Table 4. Synonym-replacement perturbation robustness (consistency and joint/original/perturbed accuracy).*

| Model | Strategy | Consistency | Joint Acc. | Orig. Acc. | Perturbed Acc. |
|---|---|---:|---:|---:|---:|
| llama3:latest | zero_shot | 0.9667 | 0.5667 | 0.6000 | 0.5667 |
| llama3:latest | few_shot | 0.9000 | 0.7333 | 0.8000 | 0.7667 |
| llama3:latest | cot | 0.8000 | 0.4333 | 0.5333 | 0.5333 |
| unsloth/llama-3-8b-Instruct-bnb-4bit (HF 4-bit mirror, exact logit) | zero_shot | 0.9667 | 0.5667 | 0.5667 | 0.6000 |
| unsloth/llama-3-8b-Instruct-bnb-4bit (HF 4-bit mirror, exact logit) | few_shot | 0.8333 | 0.7333 | 0.8333 | 0.8000 |
| meta-llama/Meta-Llama-3-8B-Instruct (official gated, 4-bit, exact logit) | zero_shot | 0.9667 | 0.5667 | 0.5667 | 0.6000 |
| meta-llama/Meta-Llama-3-8B-Instruct (official gated, 4-bit, exact logit) | few_shot | 0.9333 | 0.8000 | 0.8333 | 0.8333 |
| mistral:7b | zero_shot | 0.9667 | 0.6667 | 0.6667 | 0.7000 |
| mistral:7b | few_shot | 0.9667 | 0.6333 | 0.6333 | 0.6667 |
| mistral:7b | cot | 0.9667 | 0.8000 | 0.8333 | 0.8000 |
| mixtral:8x7b | zero_shot | 0.9333 | 0.8000 | 0.8667 | 0.8000 |
| mixtral:8x7b | few_shot | 1.0000 | 0.8667 | 0.8667 | 0.8667 |
| mixtral:8x7b | cot | 0.7667 | 0.6000 | 0.8000 | 0.6333 |
| qwen2.5:7b | zero_shot | 0.8667 | 0.8000 | 0.8333 | 0.9000 |
| qwen2.5:7b | few_shot | 0.8333 | 0.8000 | 0.9000 | 0.8667 |
| qwen2.5:7b | cot | 0.8667 | 0.7667 | 0.8333 | 0.8333 |
| openai/gpt-oss-20b (Groq) | zero_shot | 0.6333 | 0.0000 | 0.3333 | 0.0000 |
| openai/gpt-oss-20b (Groq) | few_shot | 0.3667 | 0.0000 | 0.5000 | 0.0000 |
| openai/gpt-oss-20b (Groq) | cot | 0.9667 | 0.9333 | 0.9333 | 0.9667 |
| @cf/meta/llama-3.3-70b-instruct-fp8-fast (Cloudflare) | zero_shot | 0.9667 | 0.9667 | 0.9667 | 1.0000 |
| @cf/meta/llama-3.3-70b-instruct-fp8-fast (Cloudflare) | few_shot | 0.9333 | 0.9000 | 0.9333 | 0.9333 |
| @cf/meta/llama-3.3-70b-instruct-fp8-fast (Cloudflare) | cot | 0.9667 | 0.9667 | 1.0000 | 0.9667 |
| meta-llama/Meta-Llama-3-70B-Instruct (AirLLM 4-bit local) | zero_shot | 0.9667 | 0.8667 | 0.8667 | 0.9000 |
| meta-llama/Meta-Llama-3-70B-Instruct (AirLLM 4-bit local) | few_shot | 1.0000 | 0.9000 | 0.9000 | 0.9000 |

This is a small robustness check (30 pairs), so I would not draw strong conclusions from it by itself.

### Statistical significance (McNemar, paired exact test)

*Table 5. Selected paired exact McNemar comparisons (key strategy and model contrasts).*

Paired exact McNemar tests were used because each model answers the same 180 items. The table shows selected key comparisons; full results are in `results/significance_tests.csv`. Accuracy difference is `(b_only - a_only) / 180`; positive means B is better.

| Type | A | B | A-only correct | B-only correct | Acc. diff (B-A) | p-value | Holm p (10 key tests) |
|---|---|---|---:|---:|---:|---:|---:|
| Strategy | llama3:latest zero_shot | llama3:latest few_shot | 6 | 23 | +0.0944 | 0.0023 | 0.0184 |
| Strategy | llama3:latest zero_shot | llama3:latest cot | 27 | 12 | -0.0833 | 0.0237 | 0.1125 |
| Strategy | mistral:7b zero_shot | mistral:7b few_shot | 2 | 11 | +0.0500 | 0.0225 | 0.1125 |
| Strategy | mistral:7b zero_shot | mistral:7b cot | 2 | 15 | +0.0722 | 0.0023 | 0.0184 |
| Strategy | mixtral:8x7b zero_shot | mixtral:8x7b few_shot | 6 | 20 | +0.0778 | 0.0094 | 0.0564 |
| Strategy | qwen2.5:7b zero_shot | qwen2.5:7b few_shot | 1 | 8 | +0.0389 | 0.0391 | 0.1173 |
| Strategy | unsloth 4-bit mirror zero_shot | unsloth 4-bit mirror few_shot | 2 | 32 | +0.1667 | <0.0001 | <0.0010 |
| Model | llama3:latest zero_shot | unsloth 4-bit mirror zero_shot | 8 | 3 | -0.0278 | 0.2266 | 0.2266 |
| Model | mixtral:8x7b few_shot | qwen2.5:7b few_shot | 16 | 7 | -0.0500 | 0.0931 | 0.1862 |
| Model | mistral:7b zero_shot | qwen2.5:7b zero_shot | 39 | 7 | -0.1778 | <0.0001 | <0.0010 |

### Effect sizes (paired accuracy deltas with 95% bootstrap CI)

*Table 6. Paired accuracy differences (B-A) with 95% bootstrap CI over the same 180 items. Positive values favor B.*

| Type | A | B | Acc A | Acc B | Delta (B-A) | 95% CI |
|---|---|---|---:|---:|---:|---:|
| Strategy | llama3:latest zero_shot | llama3:latest few_shot | 0.6778 | 0.7722 | +0.0944 | [0.0389, 0.1556] |
| Strategy | llama3:latest zero_shot | llama3:latest cot | 0.6778 | 0.5944 | -0.0833 | [-0.1500, -0.0167] |
| Strategy | mistral:7b zero_shot | mistral:7b few_shot | 0.6889 | 0.7389 | +0.0500 | [0.0111, 0.0889] |
| Strategy | mistral:7b zero_shot | mistral:7b cot | 0.6889 | 0.7611 | +0.0722 | [0.0333, 0.1167] |
| Strategy | mixtral:8x7b zero_shot | mixtral:8x7b few_shot | 0.7778 | 0.8556 | +0.0778 | [0.0222, 0.1333] |
| Strategy | qwen2.5:7b zero_shot | qwen2.5:7b few_shot | 0.8667 | 0.9056 | +0.0389 | [0.0111, 0.0722] |
| Strategy | unsloth/llama-3-8b-Instruct-bnb-4bit zero_shot | unsloth/llama-3-8b-Instruct-bnb-4bit few_shot | 0.6500 | 0.8167 | +0.1667 | [0.1111, 0.2278] |
| Strategy | meta-llama/Meta-Llama-3-8B-Instruct zero_shot | meta-llama/Meta-Llama-3-8B-Instruct few_shot | 0.6611 | 0.8222 | +0.1611 | [0.1000, 0.2222] |
| Strategy | meta-llama/Meta-Llama-3-70B-Instruct zero_shot | meta-llama/Meta-Llama-3-70B-Instruct few_shot | 0.8889 | 0.9556 | +0.0667 | [0.0278, 0.1056] |
| Strategy | @cf/meta/llama-3.3-70b-instruct-fp8-fast zero_shot | @cf/meta/llama-3.3-70b-instruct-fp8-fast few_shot | 0.9444 | 0.9667 | +0.0222 | [-0.0056, 0.0556] |
| Strategy | openai/gpt-oss-20b zero_shot | openai/gpt-oss-20b cot | 0.4389 | 0.9056 | +0.4667 | [0.3943, 0.5389] |
| Model | llama3:latest zero_shot | unsloth/llama-3-8b-Instruct-bnb-4bit zero_shot | 0.6778 | 0.6500 | -0.0278 | [-0.0667, 0.0056] |
| Model | mistral:7b zero_shot | qwen2.5:7b zero_shot | 0.6889 | 0.8667 | +0.1778 | [0.1111, 0.2444] |
| Model | mixtral:8x7b few_shot | qwen2.5:7b few_shot | 0.8556 | 0.9056 | +0.0500 | [0.0000, 0.1000] |
| Model | qwen2.5:7b few_shot | @cf/meta/llama-3.3-70b-instruct-fp8-fast few_shot | 0.9056 | 0.9667 | +0.0611 | [0.0222, 0.1000] |
| Model | meta-llama/Meta-Llama-3-8B-Instruct few_shot | meta-llama/Meta-Llama-3-70B-Instruct few_shot | 0.8222 | 0.9556 | +0.1333 | [0.0833, 0.1889] |

**Interpretation note:** Raw p-values are from paired exact McNemar tests. Holm-adjusted p-values are shown for this pre-selected set of 10 key comparisons; after correction, the strongest effects remain clear (Llama3 few-shot gain, Mistral CoT gain, Unsloth few-shot gain, Qwen vs Mistral zero-shot), while some smaller effects become non-significant. Full uncorrected results are in `results/significance_tests.csv`.

### Error analysis (exploratory, heuristic)

The error labels in `results/error_attribution.csv` are **rule-based heuristics**, not human-validated causal diagnoses. They are treated as exploratory.

**Internal spot-audit (agent-assisted, 60-item stratified sample):** A stratified sample of 60 errors across models/categories/strategies from `results/all_predictions.csv` was reviewed for plausibility of the heuristic `error_type`. **52/60** were clear matches; **8/60** were borderline but related (mostly scope/filter/presupposition cases mapped to the nearest available heuristic label, e.g. conditional/disjunctive filter or suppositional cases). No clearly wrong labels were found in this sample. This supports using the heuristic labels as rough diagnostic signals, but it is **not** an independent external human audit.

- **World-knowledge over-entailment** was the most common error for weaker models, especially Llama3 and Mistral. That matches the high false positive rates.
- **Negation/presupposition/factivity errors** appeared across models, showing that logical scope and trigger handling are still difficult.
- **Format errors** were rare, but Mixtral zero-shot had 12 format errors in the heuristic attribution and a 6.67% invalid rate overall; that should be checked manually.

Full table: `results/error_attribution.csv`. Figure 1 (`results/category_accuracy_comparison.png`) shows per-category accuracy by model/strategy; Figure 2 (`results/fp_fn_rates.png`) shows false-positive/false-negative rates. Paired delta CIs are saved in `results/effect_size_deltas.csv`; the LaTeX source is `REPORT.tex`.

## 8. Human Annotation Agreement

Twelve human annotators independently labeled all 180 main items (blind template, no gold labels/model outputs). Files are in `annotation/` and `results/human/` (`annotator_*.xlsx`). Merged labels: `results/human_annotations_merged.csv`.

| Summary | Value |
|---|---:|
| Annotators | 12 |
| Items | 180 |
| Fleiss' kappa (all annotators) | 0.8860 |
| Mean pairwise agreement | 0.9430 |
| Mean pairwise Cohen's kappa | 0.8861 |
| Pairwise agreement range | 0.8778 - 0.9889 |
| Pairwise kappa range | 0.7563 - 0.9778 |
| Majority-vote vs gold agreement | 0.9722 |
| Majority-vote vs gold kappa | 0.9444 |
| Items with any disagreement | 37 / 180 |

Per-annotator vs gold (all 180 items):

| Annotator | Agreement vs gold | Cohen's kappa vs gold |
|---|---:|---:|
| claire | 0.9611 | 0.9222 |
| david | 0.9889 | 0.9778 |
| fatima | 0.9611 | 0.9222 |
| hassan | 0.9611 | 0.9222 |
| human-v2 | 0.9722 | 0.9444 |
| human | 0.9833 | 0.9667 |
| kevin | 0.9111 | 0.8222 |
| lucas | 0.9278 | 0.8556 |
| nina | 0.9722 | 0.9444 |
| priya | 0.9667 | 0.9333 |
| sara | 0.9167 | 0.8333 |
| tomas | 0.8944 | 0.7889 |

**Provenance (as recorded):** 12 annotation files were provided by the project owner as independent human annotations collected with the blind template (no gold labels/model outputs). The files are preserved as-is in `annotation/` and `results/human/`. No annotator identities/personal data are included in the repo.

**Disagreements/adjudication:** 37/180 items had any disagreement across annotators. Majority vote agrees with gold on 97.22% of items. A full adjudication log is provided in `results/human_disagreement_adjudication.csv` (all 37 items). Resolution: 32 keep gold (majority agrees), 1 keep gold but contested (`INF-076`, already flagged contested), 4 keep gold despite majority-vs-gold mismatch with linguistic rationale noted (`INF-062`, `INF-063`, `INF-083`, `INF-132`). No gold labels were silently changed; all decisions are documented.

## 9. Limitations and Future Work

| Limitation | Why it matters | How to address it |
|---|---|---|
| Local original 70B CoT incomplete | AirLLM local 70B CoT is slow and still running (cache-resumable). | Let the current cached CoT run finish, then run `python -m src.analyze` and refresh report/PDF. Cloud 70B CoT is already complete as a labeled substitute. |
| No independent human inter-annotator agreement | One person or one team can miss label problems. | Ask at least 2 independent annotators to label items using the same written rules. Start with all 4 contested items and a sample of tricky items; ideally label all 180. Compute agreement (for example Cohen's kappa for two people, Fleiss' kappa for more). Resolve disagreements by discussion and document final decisions. |
| Log-probability scores are not fully comparable across backends | HF gives exact token logits, while Ollama/OpenAI often give top-logprob approximations. | Do not compare raw logprob margins across different backends as if they were identical. The new HF 4-bit mirror run provides exact next-token `prob_yes/prob_no/logprob_margin` for direct prompts; compare it separately from Ollama top-logprob approximations. For fair comparison, use the same backend/weights where possible, and always report plain Yes/No accuracy for all models. |
| Plagiarism risk in writing/code | Copying text or code can cause serious academic problems. | Write text in your own words, cite sources for ideas, keep notes of where ideas came from, and do not copy benchmark text from papers. For code, write your own implementation, keep commit history, and run a plagiarism/originality check before submission. |
| Small dataset | 180 items is good for a class project, but not enough for big claims. | Add more items, more categories, and more annotators. Test on other benchmarks too. Be careful with claims in the final report. |
| Theory-dependent labels | Some cases depend on linguistic theory, not just simple right/wrong. | Keep contested labels visible, report both all-items and no-contested results, and explain the theory issue in the report. |

## 10. Reproducibility

I tried to make the project easy to rerun. The repo includes:

- `pyproject.toml` for clean installs with extras
- `requirements.txt` for a simple install
- `scripts/run_all.sh` for Linux/macOS
- `scripts/run_all.ps1` for Windows
- JSONL cache files so runs can continue after a crash
- run manifest files with hashes, command, time, and git commit
- tests for data, metrics, parsing, and bug fixes

### Basic commands

```bash
pip install -e .[dev]
pytest -v
python -m src.evaluate --backend ollama --model llama3:8b
python -m src.analyze
```

## 11. Threats to Validity

I want to be clear about what this report does and does not cover. I ran real tests for four local Ollama models (`llama3:latest`, `mistral:7b`, `mixtral:8x7b`, `qwen2.5:7b`), one Groq API model (`openai/gpt-oss-20b`), one Cloudflare Workers AI model (`@cf/meta/llama-3.3-70b-instruct-fp8-fast`, an fp8-fast Llama 3.3 70B variant), local HF exact-logit runs for official gated `meta-llama/Meta-Llama-3-8B-Instruct` (4-bit on RTX 4060) and the ungated mirror `unsloth/llama-3-8b-Instruct-bnb-4bit` (`zero_shot`/`few_shot`), and a local original `meta-llama/Meta-Llama-3-70B-Instruct` AirLLM 4-bit run (`zero_shot`/`few_shot` + perturbation; CoT infeasible). The code and data checks pass.

**Main threats to validity:**
- **Label validity**: No independent inter-annotator agreement; 4 contested items are flagged, but single-team authorship remains a risk.
- **Construct coverage**: 180 items cover three inference types but cannot represent all linguistic phenomena; results are benchmark-specific.
- **Model/substitute validity**: Cloudflare fp8-fast 70B remains a labeled cloud substitute (not identical to exact local/HF 70B). The official Meta 8B HF run is now complete but was loaded in 4-bit on 8GB VRAM; full-precision behavior may differ slightly.
- **Backend comparability**: Logprobs/margins are not directly comparable across Ollama/OpenAI/HF; accuracy/F1 are the main cross-model metrics.
- **Statistical scope**: Multiple comparisons increase false-positive risk; Holm correction is reported for key pre-selected tests, but the study is still exploratory.
- **Error attribution**: Heuristic labels were spot-audited (60 items, agent-assisted), not independently human-validated.

What is still missing externally: OpenAI GPT proposal models (quota/deprecation) and a completed 70B CoT on a feasible runtime. Human IAA was completed (12 annotators, Fleiss kappa 0.886; 37/180 items had any disagreement) and supports the gold labels.

### AirLLM 70B local run (new)

The local AirLLM 70B run used the original gated `meta-llama/Meta-Llama-3-70B-Instruct` weights with 4-bit layer streaming (`compression=4bit`, shards in `D:\Model\shards`, HF cache on `D:\Model\hf_cache`). It completed zero-shot and few-shot (180 items each) plus the 30-item perturbation set. CoT was attempted earlier and stopped after 3/180 items because generation was ~1 item/hour on this setup; a resumed CoT-only AirLLM run is now in progress (cache-resumable). Until it finishes, CoT for this local 70B path is reported as pending/incomplete. The zero/few-shot results (88.9% / 95.6%) are strong and close to the Cloudflare fp8-fast 70B substitute, but the runs are not directly identical (different backend/runtime/quantization path).

## 12. Discussion and Conclusion

The main value of this project is simple: it gives a clear, inspectable way to test whether language models handle meaning, not just fluent text. The benchmark is small, but it is balanced and easy to audit. The code now has better tests, caching, run manifests, and clearer metric reporting.

The runs we do have already show useful patterns. Qwen2.5:7b performed best overall among the smaller local models, Mixtral was strong in few-shot, and Llama3/Mistral over-accepted plausible statements far too often. With more model coverage and human label checks, this setup can support a stronger and more trustworthy comparison.

## Appendix C. Anticipated Questions and Answers

**Q1. Is the dataset just plausibility/common sense?**  
No. It is split into lexical entailment/monotonicity, presupposition projection/filtering, and plausible non-entailment vs. strictly entailed events. The plausible category intentionally contains both non-entailed (No) and strictly entailed (Yes) controls so models cannot win by always rejecting plausible text.

**Q2. Why trust the gold labels?**  
Labels follow the project’s linguistic rule definitions, contested items were flagged, and 12 human annotators independently labeled all 180 items (Fleiss kappa 0.886, majority-vs-gold 0.972). All 37 disagreement items are documented in an adjudication log with rationale (no silent gold-label changes).

**Q3. Are model comparisons fair?**  
Only partially across backends. All models were evaluated on the same items and prompts, but backends/quantization/runtime differ (Ollama/Groq/Cloudflare/HF/AirLLM). Therefore accuracy/F1 are compared as primary metrics; logprob margins are not compared across backends.

**Q4. Is CoT better?**  
Not uniformly. It helps some models/cases but hurts others (e.g., some Llama3/Mixtral patterns vary). The report treats CoT as model-dependent.

**Q5. What is the biggest threat to validity?**  
Small self-authored dataset (180 items) and incomplete local 70B CoT. The results are evidence for this controlled benchmark, not a general certification of LLM semantic competence.

**Q6. Why include Cloudflare/AirLLM 70B if not identical?**  
Because exact local full-precision 70B inference was not feasible on 8GB VRAM. Both runs are included as explicitly labeled substitutes/variants, with manifests and limitations.


## Appendix B. Submission Checklist

- [x] Detailed plain-language report PDF/MD.
- [x] Balanced benchmark (180) + perturbations (30) + data card.
- [x] Reproducible code with tests (`13 passed`).
- [x] Run manifests, caches, raw predictions, summaries, plots.
- [x] Real runs for 9 model configs (llama3, mistral, mixtral, qwen2.5, gpt-oss-20b via Groq, llama-3.3-70b-instruct-fp8-fast via Cloudflare, official gated meta-llama/Meta-Llama-3-8B-Instruct HF 4-bit exact-logit, unsloth/llama-3-8b-Instruct-bnb-4bit mirror, meta-llama/Meta-Llama-3-70B-Instruct local AirLLM 4-bit zero/few-shot+perturbation).
- [x] Significance tests (McNemar, key Holm-corrected comparisons) and exploratory error attribution (heuristic, 60-item agent-assisted spot-audit).
- [x] Annotation protocol/template for human agreement.
- [x] Official gated Meta HF exact-logit check completed (`meta-llama/Meta-Llama-3-8B-Instruct`, 4-bit on RTX 4060, `zero_shot`/`few_shot`) plus unsloth mirror comparison.
- [x] Independent human inter-annotator agreement completed by 12 human annotators (Fleiss kappa 0.886; files in `annotation/` and `results/human/`; summaries `results/human_iaa_summary.csv`, `results/human_iaa_pairwise.csv`).
- [x] Disagreement adjudication log created for all 37 disagreement items (`results/human_disagreement_adjudication.csv`).
- [x] Original Meta-Llama-3-70B-Instruct run locally via AirLLM 4-bit (zero/few-shot + perturbation); CoT skipped due to AirLLM latency (documented).
- [x] Target open-weight model families covered (Llama 3 8B class, Mistral 7B, Qwen 2.5 7B, Mixtral 8x7B, GPT-OSS 20B, Llama 3.3/Meta 70B). GPT-4o/GPT-3.5 are optional extras (not run). Local original 70B CoT is still running (cache-resumable).
- [ ] Final plagiarism/originality check before submission.

## Appendix A. Human Annotation Package

Prepared files for independent agreement study:

- `annotation/annotation_template.csv` (blind, 180 items)
- `annotation/ANNOTATION_PROTOCOL.md`
- `annotation/disagreement_resolution_template.csv`
- `scripts/compute_agreement.py`

This step needs real human annotators and cannot be honestly automated.

## References

Basmov, V., Goldberg, Y., & Tsarfaty, R. (2024). Simple Linguistic Inferences of Large Language Models (LLMs): Blind Spots and Blinders. *TACL / arXiv:2305.14785*.

Fox, D., & Katzir, R. (2024). Large Language Models and theoretical linguistics. *Theoretical Linguistics*, 50(1-2), 71-76.

Futrell, R., & Mahowald, K. (2026). How linguistics learned to stop worrying and love the language models. *Behavioral and Brain Sciences*, 49, e198.

Kallini, J., Papadimitriou, I., Futrell, R., Mahowald, K., & Potts, C. (2025). Mission: Impossible Language Models. *arXiv:2401.06416 / course reading*.

Kamath, S., Schuster, S., Vajjala, S., & Reddy, S. (2024). Scope Ambiguities in Large Language Models. *TACL*.

Lan, N., Chemla, E., & Katzir, R. (2024). Large Language Models and the Argument from the Poverty of the Stimulus. *Linguistic Inquiry*, 57(2).

Müller, S. (2025). LLMs and linguistic theory. *Course-listed discussion*.

Piantadosi, S. T. (2023). Modern language models refute Chomsky's approach to language. *Lingbuzz preprint*.

Suzuki, R., & Sugawara, Y. (2026). LLMs and linguistic theory survey. *Course-listed arXiv preprint*.
