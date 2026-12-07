# [Evaluating Large Language Models on Simple Linguistic Inferences](REPORT.md)

**Author:** Muhammad Baqir (Matriculation No. 2184791)  
**Course:** GdI-Proj-B/M: LLMs and Linguistic Theory (WS 2026/27) — [University of Bamberg](https://www.uni-bamberg.de/en/)  
**Supervisor:** [Dr. Luke Burke](https://www.uni-bamberg.de/en/)

> Repository: [github.com/Baqir110/llm_linguistic_inferences](https://github.com/Baqir110/llm_linguistic_inferences) · Report: [REPORT.md](REPORT.md) · [REPORT.pdf](REPORT.pdf) · [REPORT.tex](REPORT.tex)

## Overview

This repository implements a controlled benchmark and evaluation pipeline for testing whether language models distinguish strict linguistic inference from plausible but unsupported conclusions. The benchmark contains **180 balanced premise–hypothesis pairs** (60 per category, 30 Yes/30 No each) and **30 truth-preserving lexical perturbations**.

### Categories

1. **Lexical entailment (`lexical_entailment`)** — hypernyms, manner verbs, intersective/privative modifiers, and downward-monotone negation controls.
2. **Presupposition projection (`presupposition`)** — change-of-state verbs, factives, iteratives, clefts, projection under negation/questions, and non-factive/filter controls.
3. **Plausible non-entailment (`plausible_non_entailment`)** — world-plausible but logically unsupported continuations, paired with strictly entailed controls.

## Repository structure

```text
llm_linguistic_inferences/
├── data/
│   ├── inference_benchmark.csv       # 180 gold-annotated, balanced items
│   └── perturbation_benchmark.csv    # 30 truth-preserving paraphrases
├── scripts/
│   ├── run_all.sh                    # Linux/macOS batch runner (resumable)
│   └── run_all.ps1                   # Windows PowerShell batch runner (resumable)
├── src/
│   ├── analyze.py                    # Aggregation, primary/exploratory summaries, plots
│   ├── backends.py                   # Ollama, Hugging Face, and OpenAI backends
│   ├── evaluate.py                   # CLI runner, JSONL cache, run manifest
│   ├── metrics.py                    # Metrics, CIs, McNemar, baselines, error attribution
│   └── prompts.py                    # Shared task definition and prompt builders
├── tests/
│   └── test_pipeline.py              # Unit tests + benchmark integrity + regressions
├── results/                          # Predictions, summaries, plots, manifests
├── annotation/                       # Human annotation templates/materials
├── DATA_CARD.md                      # Dataset documentation and contested-item review
├── REPORT.md                         # Detailed project report
├── REPORT.pdf                        # Report PDF
├── REPORT.tex                        # LaTeX report source
├── pyproject.toml                    # Package metadata and optional extras
└── requirements.txt                  # Convenience dependency list
```

### Key files (linked)

- Data: [`data/inference_benchmark.csv`](data/inference_benchmark.csv), [`data/perturbation_benchmark.csv`](data/perturbation_benchmark.csv)
- Code: [`src/analyze.py`](src/analyze.py), [`src/backends.py`](src/backends.py), [`src/evaluate.py`](src/evaluate.py), [`src/metrics.py`](src/metrics.py), [`src/prompts.py`](src/prompts.py), [`src/config.py`](src/config.py)
- Scripts: [`scripts/run_all.sh`](scripts/run_all.sh), [`scripts/run_all.ps1`](scripts/run_all.ps1), [`scripts/make_report_pdf.py`](scripts/make_report_pdf.py)
- Tests: [`tests/test_pipeline.py`](tests/test_pipeline.py)
- Docs: [`DATA_CARD.md`](DATA_CARD.md), [`REPORT.md`](REPORT.md), [`REPORT.pdf`](REPORT.pdf), [`REPORT.tex`](REPORT.tex)
- Config: [`pyproject.toml`](pyproject.toml), [`requirements.txt`](requirements.txt), [`.gitignore`](.gitignore)
- Results: [`results/`](results/) (see [Outputs](#outputs))

## Setup

### Option A: [pip](https://pip.pypa.io/) + requirements

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell
# .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Option B: [pyproject](pyproject.toml) extras

```bash
pip install -e .
pip install -e .[openai]   # OpenAI backend
pip install -e .[hf]       # Hugging Face backend
pip install -e .[dev]      # pytest
pip install -e .[all]      # everything
```

## Design notes

- **Shared task definition:** all strategies use the same task definition so prompt comparisons are not confounded by extra hints (see [`src/prompts.py`](src/prompts.py)).
- **Balanced labels:** 30 Yes / 30 No per category; constant guesser = 50%.
- **Contested items:** 4 theory-dependent items are flagged with `contested` and `contested_note`; report `acc_excl_contested` alongside main metrics (see [`DATA_CARD.md`](DATA_CARD.md)).
- **Invalid outputs:** malformed/non-Yes/No outputs count as errors and are reported as `invalid_rate`.
- **CoT parsing:** CoT requires an explicit `Final Answer: Yes|No`; reasoning text alone is scored `Invalid`.
- **Log-probabilities:** direct prompts record `prob_yes`, `prob_no`, and `logprob_margin` where backend support exists. HF gives exact next-token probabilities; [Ollama](https://ollama.com/)/OpenAI-compatible use top-logprob approximations.
- **Resumable runs:** predictions are cached in `results/.cache_*.jsonl`; reruns resume after interruptions. Cache entries are validated against premise/hypothesis content.
- **Run manifest:** each run writes `results/manifest_<model>.json` with command, timestamp, prompt hash, dataset hashes, platform, and git commit when available.
- **Primary vs exploratory metrics:** [`src/analyze.py`](src/analyze.py) writes [`results/primary_summary.csv`](results/primary_summary.csv), [`results/exploratory_summary.csv`](results/exploratory_summary.csv), and [`results/metrics_designation.json`](results/metrics_designation.json). Primary metrics are intended for main comparisons; exploratory metrics are diagnostic.

## Running experiments

### 1. [Ollama](https://ollama.com/) (local open-weight models)

```bash
ollama pull llama3:8b
python -m src.evaluate --backend ollama --model llama3:8b
```

### 2. [Hugging Face](https://huggingface.co/) (exact direct log-probabilities)

```bash
# Default: ungated mirror (no HF_TOKEN required), configured in src/config.py
python -m src.evaluate --backend hf

# Optional: explicitly choose a model / switch back after Meta approval
# export MODEL_ID="meta-llama/Meta-Llama-3-8B-Instruct"
# export HF_TOKEN="hf_..."
# python -m src.evaluate --backend hf
```

### 3. [OpenAI API](https://platform.openai.com/docs/api-reference)

```bash
# Linux/macOS
export OPENAI_API_KEY="your-key-here"
# Windows PowerShell
# $env:OPENAI_API_KEY="your-key-here"
python -m src.evaluate --backend openai --model gpt-4o
```

### 4. Aggregate results

```bash
python -m src.analyze
```

### 5. Full batch

```bash
# Linux/macOS
bash scripts/run_all.sh
# Windows PowerShell
powershell -ExecutionPolicy Bypass -File scripts/run_all.ps1
```

## Outputs

[`src/evaluate.py`](src/evaluate.py) writes per-model prediction/summary/robustness CSVs and a manifest. [`src/analyze.py`](src/analyze.py) writes:

- [`results/master_summary.csv`](results/master_summary.csv), [`results/primary_summary.csv`](results/primary_summary.csv), [`results/exploratory_summary.csv`](results/exploratory_summary.csv)
- [`results/majority_baselines.csv`](results/majority_baselines.csv), [`results/significance_tests.csv`](results/significance_tests.csv)
- [`results/error_attribution.csv`](results/error_attribution.csv), [`results/robustness_summary.csv`](results/robustness_summary.csv)
- [`results/effect_size_deltas.csv`](results/effect_size_deltas.csv), [`results/metrics_designation.json`](results/metrics_designation.json)
- [`results/category_accuracy_comparison.png`](results/category_accuracy_comparison.png), [`results/fp_fn_rates.png`](results/fp_fn_rates.png)

## Tests

```bash
pytest -v
```

The test suite ([`tests/test_pipeline.py`](tests/test_pipeline.py)) covers prompt behavior, CoT parsing, logprob parsing, metrics, benchmark integrity, perturbation integrity, cache round-trip/type safety, HF guard behavior, and OpenAI whitespace-token handling.

## Documentation

- [`DATA_CARD.md`](DATA_CARD.md) — dataset composition, labeling protocol, contested-item second-pass review, limitations.
- [`REPORT.md`](REPORT.md) — detailed project report with methodology, results, and reproducibility.
- [`REPORT.pdf`](REPORT.pdf) — report PDF.
- [`REPORT.tex`](REPORT.tex) — LaTeX report source.

## Limitations

- Real runs included: [`llama3:latest`](https://ollama.com/library/llama3), [`mistral:7b`](https://ollama.com/library/mistral), [`mixtral:8x7b`](https://ollama.com/library/mixtral), and [`qwen2.5:7b`](https://ollama.com/library/qwen2.5) via [Ollama](https://ollama.com/); [`openai/gpt-oss-20b`](https://huggingface.co/openai/gpt-oss-20b) via [Groq](https://groq.com/); [`@cf/meta/llama-3.3-70b-instruct-fp8-fast`](https://developers.cloudflare.com/workers-ai/models/llama-3.3-70b-instruct-fp8-fast/) via [Cloudflare Workers AI](https://developers.cloudflare.com/workers-ai/) (labeled fp8-fast 70B cloud substitute); original gated [`meta-llama/Meta-Llama-3-70B-Instruct`](https://huggingface.co/meta-llama/Meta-Llama-3-70B-Instruct) via local [AirLLM](https://github.com/lyogavin/airllm) 4-bit on RTX 4060 (`zero_shot`/`few_shot` + perturbation complete; CoT running, cache-resumable); official gated [`meta-llama/Meta-Llama-3-8B-Instruct`](https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct) via local HF 4-bit exact-logit (`zero_shot`/`few_shot`); [`unsloth/llama-3-8b-Instruct-bnb-4bit`](https://huggingface.co/unsloth/llama-3-8b-Instruct-bnb-4bit) ungated mirror; and `deepseek-v4-flash-0731` via [SAIA/Academic Cloud](https://academiccloud.de/) (extra run, complete). See [`REPORT.md`](REPORT.md)/[`REPORT.pdf`](REPORT.pdf) for full metrics and caveats.
- Human inter-annotator agreement completed (12 annotators, 180 items): Fleiss kappa 0.8860, mean pairwise kappa 0.8861, majority-vs-gold 0.9722 (37/180 items had any disagreement). See [`results/human_iaa_summary.csv`](results/human_iaa_summary.csv) and [`results/human_annotations_merged.csv`](results/human_annotations_merged.csv).
- Backend/model log-probability comparability differs (exact HF logits vs. Ollama/OpenAI top-logprob approximations; mirror/quantization/runtime differ from official Meta weights).
- The dataset is small and should not be used as a general certification of model capability.
