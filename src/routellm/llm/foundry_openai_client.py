"""Foundry chat client that returns project-standard inference records."""

from datetime import UTC, datetime

from openai import OpenAI
from openai.types.responses import Response

from routellm.config import Settings, get_settings
from routellm.llm.answer_parsing import grade_answer, parse_answer
from routellm.llm.cost_tracking import estimate_generation_cost_usd
from routellm.llm.foundry_client import build_foundry_openai_client
from routellm.models import (
    EvaluationSample,
    FoundryChatResponse,
    LLMInferenceResult,
    TokenUsage,
)


class FoundryChatClient:
    """Client for Foundry OpenAI v1 Responses API deployments."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.client: OpenAI = build_foundry_openai_client(self.settings)

    def generate(self, sample: EvaluationSample, model_name: str) -> LLMInferenceResult:
        """Generate, parse, grade, and package one evaluation sample result."""
        response = self.generate_text(model_name=model_name, prompt=sample.prompt)
        parsed_answer = parse_answer(sample.dataset, response.raw_response)
        is_correct = grade_answer(sample.dataset, parsed_answer, sample.gold_answer)
        token_usage = TokenUsage(
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
        )
        return LLMInferenceResult(
            sample_id=sample.id,
            dataset=sample.dataset,
            model_name=model_name,
            prompt=sample.prompt,
            raw_response=response.raw_response,
            parsed_answer=parsed_answer,
            gold_answer=sample.gold_answer,
            is_correct=is_correct,
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
            estimated_cost_usd=estimate_generation_cost_usd(
                model_name=model_name,
                token_usage=token_usage,
                settings=self.settings,
            ),
            created_at=datetime.now(UTC).isoformat(),
        )

    def generate_text(self, model_name: str, prompt: str) -> FoundryChatResponse:
        """Return raw response text and token usage for one prompt."""
        deployment_name = self.deployment_for_model(model_name)
        response = self.client.responses.create(
            model=deployment_name,
            input=prompt,
            max_output_tokens=self.settings.chat_max_completion_tokens,
        )
        return _parse_response(response)

    def deployment_for_model(self, model_name: str) -> str:
        """Map a logical project model name to its configured Foundry deployment."""
        if model_name == "gpt-5.4-nano":
            return self.settings.azure_openai_gpt54_nano_deployment or model_name
        if model_name == "gpt-5.4-mini":
            return self.settings.azure_openai_gpt54_mini_deployment or model_name
        if model_name == "gpt-5.4":
            return self.settings.azure_openai_gpt54_deployment or model_name
        if model_name == "ministral-3b":
            return self.settings.azure_openai_ministral_3b_deployment or model_name
        raise ValueError(f"Unsupported model_name: {model_name}")


def _parse_response(response: Response) -> FoundryChatResponse:
    """Extract output text and usage from a Responses API response."""
    content = response.output_text
    if not content:
        raise ValueError("Responses API response did not include output text")

    input_tokens: int | None = None
    output_tokens: int | None = None
    if response.usage is not None:
        input_tokens = response.usage.input_tokens
        output_tokens = response.usage.output_tokens

    return FoundryChatResponse(
        raw_response=content,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
    )
