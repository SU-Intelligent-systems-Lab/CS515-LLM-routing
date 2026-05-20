"""Paper-aligned Arena model tier helpers for router training views."""

from typing import Literal

ArenaModelClass = Literal["strong", "weak", "excluded"]

STRONG_TIER_MODELS: frozenset[str] = frozenset(
    {
        "gpt-4-0125-preview",
        "gpt-4-1106-preview",
        "gpt-4-0314",
        "gpt-4-0613",
        "mistral-medium",
        "claude-1",
        "qwen1.5-72b-chat",
    }
)

WEAK_TIER_MODELS: frozenset[str] = frozenset(
    {
        "claude-2.0",
        "mixtral-8x7b-instruct-v0.1",
        "claude-2.1",
        "gemini-pro-dev-api",
        "gpt-3.5-turbo-0314",
        "gpt-3.5-turbo-0613",
        "gemini-pro",
        "gpt-3.5-turbo-0125",
        "claude-instant-1",
        "yi-34b-chat",
        "starling-lm-7b-alpha",
        "wizardlm-70b",
        "vicuna-33b",
        "tulu-2-dpo-70b",
        "nous-hermes-2-mixtral-8x7b-dpo",
        "llama-2-70b-chat",
        "openchat-3.5",
    }
)

MODEL_NAME_ALIASES: dict[str, str] = {
    "gpt-3.5-turbo0314": "gpt-3.5-turbo-0314",
    "gpt-3.5-turbo0613": "gpt-3.5-turbo-0613",
    "gpt-3.5-turbo1106": "gpt-3.5-turbo-1106",
    "gpt-3.5-turbo0125": "gpt-3.5-turbo-0125",
    "yi-34bchat": "yi-34b-chat",
    "mixtral-8x7b-instruct": "mixtral-8x7b-instruct-v0.1",
}


def normalize_model_name(model_name: str) -> str:
    """Normalize only known naming variants before exact tier lookup."""
    normalized = model_name.strip().lower()
    return MODEL_NAME_ALIASES.get(normalized, normalized)


def get_arena_model_class(model_name: str) -> ArenaModelClass:
    """Return the paper's binary Arena class for a model name."""
    normalized = normalize_model_name(model_name)
    if normalized in STRONG_TIER_MODELS:
        return "strong"
    if normalized in WEAK_TIER_MODELS:
        return "weak"
    return "excluded"
