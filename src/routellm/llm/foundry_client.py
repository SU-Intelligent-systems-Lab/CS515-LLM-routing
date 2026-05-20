"""Shared Foundry OpenAI client construction."""

from openai import OpenAI

from routellm.config import Settings


def build_foundry_openai_client(settings: Settings) -> OpenAI:
    """Create an OpenAI SDK client for the Foundry /openai/v1 endpoint."""
    if settings.azure_openai_endpoint is None:
        raise ValueError("AZURE_OPENAI_ENDPOINT must be configured")
    if settings.azure_openai_api_key is None:
        raise ValueError("AZURE_OPENAI_API_KEY must be configured")
    return OpenAI(
        base_url=settings.azure_openai_endpoint.rstrip("/"),
        api_key=settings.azure_openai_api_key,
        timeout=float(settings.request_timeout_seconds),
        max_retries=settings.retry_count,
    )
