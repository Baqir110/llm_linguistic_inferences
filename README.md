# Evaluating Large Language Models on Simple Linguistic Inferences

**Author:** Muhammad Baqir (Matriculation No. 2184791)

**Course:** GdI-Proj-B/M: LLMs and Linguistic Theory (WS 2026/27)

**University:** [University of Bamberg](https://www.uni-bamberg.de/en/)

**Supervisor:** [Dr. Luke Burke](https://www.uni-bamberg.de/en/)

> [Project report](REPORT.md) · [PDF report](REPORT.pdf) · [LaTeX source](REPORT.tex) · [Data card](DATA_CARD.md)

## Overview

This repository provides a controlled benchmark and reproducible evaluation pipeline for examining whether large language models distinguish strict linguistic inference from plausible but unsupported conclusions.

The main benchmark contains 180 premise-hypothesis pairs:

- 60 lexical entailment items
- 60 presupposition projection items
- 60 plausible non-entailment items
- 30 Yes and 30 No examples in each category
- 30 truth-preserving lexical perturbations
- 4 theory-dependent items marked as contested

The project evaluates prompt effects and model behavior across zero-shot, few-shot, and chain-of-thought prompting. It also records invalid responses, log probabilities where supported, robustness under perturbations, confidence intervals, paired significance tests, and rule-based error categories.

## Key Results

The complete methodology and interpretation are in [REPORT.md](REPORT.md). The strongest configurations in the saved results include:

| Model or configuration | Strategy | Accuracy |
|---|---|---:|
| Cloudflare Llama 3.3 70B fp8-fast | Few-shot | 96.67% |
| Cloudflare Llama 3.3 70B fp8-fast | Chain-of-thought | 96.67% |
| Local Meta-Llama-3-70B-Instruct 4-bit | Few-shot | 95.56% |
| Qwen 2.5 7B | Few-shot | 90.56% |
| GPT-OSS 20B via Groq | Chain-of-thought | 90.56% |

Human annotation results are also preserved:

- 12 annotators labeled all 180 items.
- Fleiss' kappa: 0.8860.
- Mean pairwise kappa: 0.8861.
- Majority-vote agreement with project gold labels: 97.22%.
- 37 items had at least one differing human label.

All disagreement decisions and linguistic rationales are documented in [results/human_disagreement_adjudication.csv](results/human_disagreement_adjudication.csv).

## Repository Structure

```text
data/
  inference_benchmark.csv
  perturbation_benchmark.csv

src/
  backends.py       # Ollama, Hugging Face, AirLLM, and OpenAI-compatible backends
  config.py         # Model IDs and backend defaults
  evaluate.py       # Evaluation CLI, caching, and run manifests
  prompts.py        # Shared task definition and prompt strategies
  metrics.py        # Metrics, bootstrap intervals, significance tests, robustness
  analyze.py        # Aggregate analysis and publication-ready plots

scripts/
  run_all.sh        # Linux/macOS batch runner
  run_all.ps1       # Windows batch runner
  make_report_pdf.py

tests/
  test_pipeline.py  # Prompt, parsing, metrics, integrity, and regression tests

annotation/
  # Blind templates and human annotation protocol

results/
  # Raw predictions, manifests, summaries, agreement results, and plots
```

## Installation

Python 3.10 or newer is required.

### Core environment

```bash
python -m venv .venv

# Linux/macOS
source .venv/bin/activate

# Windows PowerShell
# .venv\Scripts\Activate.ps1

python -m pip install -e ".[dev]"
```

Install optional backend dependencies when required:

```bash
python -m pip install -e ".[openai]"
python -m pip install -e ".[hf]"
python -m pip install -e ".[all]"
```

The Hugging Face backend requires substantial GPU memory for some model families. The 4-bit configuration is intended for lower-VRAM systems.

## Running Evaluations

### Ollama

```bash
ollama pull llama3:8b
python -m src.evaluate --backend ollama --model llama3:8b
```

The local runs saved in `results/` include `llama3:latest`, `mistral:7b`, `mixtral:8x7b`, and `qwen2.5:7b`.

### Hugging Face

```bash
python -m src.evaluate --backend hf
```

To select a gated or alternative model:

```bash
export MODEL_ID="meta-llama/Meta-Llama-3-8B-Instruct"
export HF_TOKEN="your-hugging-face-token"
python -m src.evaluate --backend hf --load-in-4bit
```

### OpenAI-compatible APIs

```bash
export OPENAI_API_KEY="your-api-key"
python -m src.evaluate --backend openai --model gpt-4o
```

A custom endpoint can be supplied with `--base-url`.

### Aggregate all saved results

```bash
python -m src.analyze
```

### Run the complete batch

```bash
# Linux/macOS
bash scripts/run_all.sh

# Windows PowerShell
powershell -ExecutionPolicy Bypass -File scripts/run_all.ps1
```

## Evaluation Design

- **Shared task definition:** Zero-shot, few-shot, and chain-of-thought prompts use the same inference criteria.
- **Balanced benchmark:** 30 Yes and 30 No items per category.
- **Contested sensitivity:** The 4 contested items are included in the main metrics and excluded in `acc_excl_contested`.
- **Invalid outputs:** Malformed or non-binary answers are counted as `invalid_rate`.
- **Chain-of-thought parsing:** A response is valid only when it contains an explicit `Final Answer: Yes` or `Final Answer: No`.
- **Direct log probabilities:** Hugging Face exact next-token probabilities and API top-logprob approximations are recorded separately.
- **Resumable runs:** JSONL cache files preserve completed predictions and verify premise/hypothesis content before reuse.
- **Reproducibility:** Each run can write a manifest containing model, backend, prompts, dataset hashes, platform, command, timestamp, and git commit.

Primary metrics and exploratory diagnostics are intentionally separated:

- Primary: accuracy, macro-F1, balanced accuracy, confidence intervals, and paired significance tests.
- Exploratory: false-positive rate, false-negative rate, invalid rate, contested-item sensitivity, robustness, error attribution, and log-probability margin.

## Outputs

The evaluation runner creates per-model prediction, summary, robustness, perturbation, and manifest files.

The analysis runner creates cross-model summaries, significance tests, error attribution, robustness comparisons, effect-size deltas, and plots:

- [results/master_summary.csv](results/master_summary.csv)
- [results/primary_summary.csv](results/primary_summary.csv)
- [results/exploratory_summary.csv](results/exploratory_summary.csv)
- [results/significance_tests.csv](results/significance_tests.csv)
- [results/error_attribution.csv](results/error_attribution.csv)
- [results/robustness_summary.csv](results/robustness_summary.csv)
- [results/category_accuracy_comparison.png](results/category_accuracy_comparison.png)
- [results/fp_fn_rates.png](results/fp_fn_rates.png)
- [results/metrics_designation.json](results/metrics_designation.json)

## Tests

```bash
python -m pytest -v
```

The test suite covers prompt construction, chain-of-thought parsing, log-probability parsing, metrics, benchmark integrity, perturbation integrity, cache behavior, and backend guards.

## Documentation

- [REPORT.md](REPORT.md) — complete academic report.
- [REPORT.pdf](REPORT.pdf) — PDF version of the report.
- [REPORT.tex](REPORT.tex) — LaTeX source.
- [DATA_CARD.md](DATA_CARD.md) — dataset composition and annotation documentation.
- [annotation/ANNOTATION_PROTOCOL.md](annotation/ANNOTATION_PROTOCOL.md) — human annotation procedure.

## Results and Reproducibility

Saved evaluations include:

- Ollama: Llama 3, Mistral 7B, Mixtral 8x7B, and Qwen 2.5 7B.
- Groq: GPT-OSS 20B.
- Cloudflare Workers AI: a Llama 3.3 70B fp8-fast cloud variant.
- Hugging Face: official gated Meta-Llama-3-8B-Instruct 4-bit and an Ungated Llama 3 8B mirror.
- Local AirLLM: original Meta-Llama-3-70B-Instruct 4-bit for zero-shot, few-shot, and perturbation runs.
- Academic Cloud: DeepSeek V4 Flash 0731 as an additional run.

The original Meta-Llama-3-70B-Instruct chain-of-thought run was not completed because AirLLM layer-streamed generation was too slow on the available RTX 4060 8GB hardware. Cloud 70B chain-of-thought results are preserved separately and should not be treated as a direct substitute for the local run.

## Limitations

- The benchmark contains 180 items and is not a general test of linguistic competence.
- Labels are project-authored and include theory-dependent contested cases.
- The 12 human annotators provide an inter-annotator agreement check, but the annotation process should be independently replicated before external publication.
- Log-probability margins are not directly comparable across exact Hugging Face logits and API top-logprob approximations.
- Quantization, model mirrors, runtime, and backend differences limit direct model comparisons.
- Automatic error attribution is heuristic and not a human-validated causal explanation.

Before public release or formal publication, the dataset license and source/derivation terms should also be reviewed.
