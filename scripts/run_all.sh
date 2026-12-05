#!/usr/bin/env bash
# Runs every model named in the project proposal. Resumable: re-run after a failure.
set -e
for m in llama3:8b mistral:7b llama3:70b mixtral:8x7b; do
  ollama pull "$m"
  python -m src.evaluate --backend ollama --model "$m"
done
# needs OPENAI_API_KEY
for m in gpt-4o gpt-3.5-turbo; do
  python -m src.evaluate --backend openai --model "$m"
done
# Exact P(Yes)/P(No) for the open-weights 8B model (needs a GPU).
# Default is an ungated mirror (see src/config.py). After Meta approval, set:
#   export MODEL_ID="meta-llama/Meta-Llama-3-8B-Instruct" HF_TOKEN="hf_..."
HF_MODEL="${MODEL_ID:-NousResearch/Meta-Llama-3-8B-Instruct}"
python -m src.evaluate --backend hf --model "$HF_MODEL" --strategies zero_shot few_shot
python -m src.analyze
