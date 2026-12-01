"""Central model configuration.

Set MODEL_ID in your environment to override the backend default, e.g.:
  # After Meta approves your Hugging Face access, switch back to the gated original:
  # export MODEL_ID="meta-llama/Meta-Llama-3-8B-Instruct"
  # PowerShell:
  # $env:MODEL_ID="meta-llama/Meta-Llama-3-8B-Instruct"

HF_TOKEN / HUGGING_FACE_HUB_TOKEN is optional for public ungated mirrors.
It is only required for gated models such as meta-llama/Meta-Llama-3-8B-Instruct.
"""

from __future__ import annotations

import os

# --- Single place to change the default HF model ---
# Gated original (requires Meta/HF approval + HF_TOKEN):
GATED_HF_MODEL_ID = "meta-llama/Meta-Llama-3-8B-Instruct"

# Ungated mirror defaults by runtime:
# Full-weight transformers mirror (fp16/bf16 depending on hardware):
DEFAULT_HF_MODEL_ID = "NousResearch/Meta-Llama-3-8B-Instruct"
# 4-bit bitsandbytes mirror for limited VRAM (e.g. RTX 4060 8GB exact-logit runs):
DEFAULT_HF_4BIT_MODEL_ID = "unsloth/llama-3-8b-Instruct-bnb-4bit"

HF_MODEL_PRESETS = {
    # Ungated mirrors
    "llama3-8b-instruct-mirror": DEFAULT_HF_MODEL_ID,
    "llama3-8b-instruct-4bit-mirror": DEFAULT_HF_4BIT_MODEL_ID,
    "unsloth-llama3-8b-4bit": DEFAULT_HF_4BIT_MODEL_ID,
    # Gated original (switch back after Meta approval; requires HF_TOKEN)
    "meta-llama-3-8b-instruct": GATED_HF_MODEL_ID,
}

DEFAULT_OLLAMA_MODEL_ID = "llama3:8b-instruct-q8_0"  # alternative: "llama3"
DEFAULT_OPENAI_MODEL_ID = "gpt-4o-mini"


def resolve_model_id(backend: str, cli_model: str | None = None) -> str:
    """Resolve model id: explicit CLI arg > MODEL_ID env var > backend default.

    HF presets are accepted for convenience, but the resolved value is always the
    actual Hugging Face repo/model id so manifests and result filenames preserve
    transparent provenance.
    """
    model = cli_model or os.environ.get("MODEL_ID")
    if model:
        if backend == "hf":
            return HF_MODEL_PRESETS.get(model, model)
        return model

    if backend == "hf":
        return DEFAULT_HF_MODEL_ID
    if backend == "ollama":
        return DEFAULT_OLLAMA_MODEL_ID
    if backend == "openai":
        return DEFAULT_OPENAI_MODEL_ID
    raise ValueError(f"Unknown backend: {backend}")
