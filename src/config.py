"""Model IDs and defaults for the supported inference backends.

Set MODEL_ID to override a backend default. HF_TOKEN or
HUGGING_FACE_HUB_TOKEN is only required for gated Hugging Face models.
"""

from __future__ import annotations

import os

# Hugging Face model defaults.
# The original Meta model requires approved access and an HF token.
GATED_HF_MODEL_ID = "meta-llama/Meta-Llama-3-8B-Instruct"

# Public mirrors, selected by runtime:
# Full-weight Transformers model (fp16/bf16, depending on hardware).
DEFAULT_HF_MODEL_ID = "NousResearch/Meta-Llama-3-8B-Instruct"
# 4-bit bitsandbytes model for systems with limited VRAM.
DEFAULT_HF_4BIT_MODEL_ID = "unsloth/llama-3-8b-Instruct-bnb-4bit"

HF_MODEL_PRESETS = {
    # Public mirrors.
    "llama3-8b-instruct-mirror": DEFAULT_HF_MODEL_ID,
    "llama3-8b-instruct-4bit-mirror": DEFAULT_HF_4BIT_MODEL_ID,
    "unsloth-llama3-8b-4bit": DEFAULT_HF_4BIT_MODEL_ID,
    # Original gated Meta model.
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
