"""Config-driven token cost estimation for cached inference results."""

from routellm.config import Settings
from routellm.models import ModelPricing, TokenUsage


def estimate_generation_cost_usd(
    model_name: str,
    token_usage: TokenUsage,
    settings: Settings,
) -> float | None:
    """Estimate generation cost from configured per-million-token prices."""
    if token_usage.input_tokens is None or token_usage.output_tokens is None:
        return None

    pricing = pricing_for_model(model_name, settings)
    if (
        pricing.input_cost_per_million_tokens is None
        or pricing.output_cost_per_million_tokens is None
    ):
        return None

    input_cost = token_usage.input_tokens * pricing.input_cost_per_million_tokens / 1_000_000
    output_cost = token_usage.output_tokens * pricing.output_cost_per_million_tokens / 1_000_000
    return input_cost + output_cost


def estimate_embedding_cost_usd(token_count: int | None, settings: Settings) -> float | None:
    """Estimate embedding cost when token usage and configured price are available."""
    if token_count is None or settings.embedding_cost_per_million_tokens is None:
        return None
    return token_count * settings.embedding_cost_per_million_tokens / 1_000_000


def pricing_for_model(model_name: str, settings: Settings) -> ModelPricing:
    """Return configured pricing for one of the project generation models."""
    if model_name == "gpt-5.4-nano":
        return ModelPricing(
            input_cost_per_million_tokens=settings.gpt54_nano_input_cost_per_million_tokens,
            output_cost_per_million_tokens=settings.gpt54_nano_output_cost_per_million_tokens,
        )
    if model_name == "gpt-5.4-mini":
        return ModelPricing(
            input_cost_per_million_tokens=settings.gpt54_mini_input_cost_per_million_tokens,
            output_cost_per_million_tokens=settings.gpt54_mini_output_cost_per_million_tokens,
        )
    if model_name == "gpt-5.4":
        return ModelPricing(
            input_cost_per_million_tokens=settings.gpt54_input_cost_per_million_tokens,
            output_cost_per_million_tokens=settings.gpt54_output_cost_per_million_tokens,
        )
    if model_name == "ministral-3b":
        return ModelPricing(
            input_cost_per_million_tokens=settings.ministral_3b_input_cost_per_million_tokens,
            output_cost_per_million_tokens=settings.ministral_3b_output_cost_per_million_tokens,
        )
    return ModelPricing()
