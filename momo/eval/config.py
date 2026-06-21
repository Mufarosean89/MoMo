"""Model registry and default configuration for the evaluation harness."""

from momo.eval.models import ModelSpec

# ── Default model registry ────────────────────────────────────────────────────

MODELS: list[ModelSpec] = [
    ModelSpec(
        id="anthropic/claude-sonnet-4-20250514",
        provider="anthropic",
        model_name="claude-sonnet-4-20250514",
    ),
    ModelSpec(
        id="openai/gpt-4o-2025-05-13",
        provider="openai",
        model_name="gpt-4o-2025-05-13",
    ),
    ModelSpec(
        id="gemini/gemini-2.5-flash",
        provider="gemini",
        model_name="gemini-2.5-flash",
    ),
    ModelSpec(
        id="groq/meta-llama/llama-4-scout-17b-16e-instruct",
        provider="groq",
        model_name="meta-llama/llama-4-scout-17b-16e-instruct",
        api_key_env="GROQ_API_KEY",
        base_url="https://api.groq.com/openai/v1",
    ),
    ModelSpec(
        id="groq/deepseek-r1-distill-llama-70b",
        provider="groq",
        model_name="deepseek-r1-distill-llama-70b",
        api_key_env="GROQ_API_KEY",
        base_url="https://api.groq.com/openai/v1",
    ),
    # ── NVIDIA NIM (OpenAI-compatible API) ─────────────────────────────────
    ModelSpec(
        id="nvidia/llama-3.1-8b-instruct",
        provider="openai",
        model_name="meta/llama-3.1-8b-instruct",
        api_key_env="NVIDIA_NIM_API_KEY",
        base_url="https://integrate.api.nvidia.com/v1",
    ),
    ModelSpec(
        id="nvidia/llama-3.1-70b-instruct",
        provider="openai",
        model_name="meta/llama-3.1-70b-instruct",
        api_key_env="NVIDIA_NIM_API_KEY",
        base_url="https://integrate.api.nvidia.com/v1",
    ),
    ModelSpec(
        id="nvidia/mistral-neMo-12b-instruct",
        provider="openai",
        model_name="nv-mistralai/mistral-nemo-12b-instruct",
        api_key_env="NVIDIA_NIM_API_KEY",
        base_url="https://integrate.api.nvidia.com/v1",
    ),
]

# ── Default eval parameters ──────────────────────────────────────────────────

DEFAULT_N = 5              # attempts per prompt × model
DEFAULT_TEMPERATURE = 0.7  # sampling temperature
DEFAULT_MAX_TOKENS = 1024  # max completion tokens
DEFAULT_MAX_CONCURRENT = 10  # max concurrent API calls overall
DEFAULT_OUTPUT = "data/eval_results.json"

# ── Environment variable names for API keys ───────────────────────────────────

API_KEY_ENV: dict[str, str] = {
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "google": "GOOGLE_API_KEY",
    "groq": "GROQ_API_KEY",
}

# ── Rate-limit semaphore sizes (max concurrent per provider) ──────────────────

PROVIDER_CONCURRENCY: dict[str, int] = {
    "anthropic": 4,
    "openai": 10,
    "gemini": 10,
    "groq": 10,
    "mock": 50,
}
