"""Project configuration for the RouteLLM reproduction.

The settings object keeps paths, dataset limits, model names, and service
configuration in one typed place. Credentials are loaded from environment
variables or a local .env file and should never be committed.
"""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def _default_project_root() -> Path:
    """Return the repository root inferred from this source file."""
    return Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Typed runtime settings used by data preparation and later pipelines."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    azure_openai_endpoint: str | None = Field(
        default=None, alias="AZURE_OPENAI_ENDPOINT"
    )
    azure_openai_api_key: str | None = Field(default=None, alias="AZURE_OPENAI_API_KEY")
    azure_openai_embedding_deployment: str | None = Field(
        default=None,
        alias="AZURE_OPENAI_EMBEDDING_DEPLOYMENT",
    )
    azure_openai_gpt54_nano_deployment: str | None = Field(
        default=None,
        alias="AZURE_OPENAI_GPT54_NANO_DEPLOYMENT",
    )
    azure_openai_gpt54_mini_deployment: str | None = Field(
        default=None,
        alias="AZURE_OPENAI_GPT54_MINI_DEPLOYMENT",
    )
    azure_openai_gpt54_deployment: str | None = Field(
        default=None,
        alias="AZURE_OPENAI_GPT54_DEPLOYMENT",
    )
    azure_openai_ministral_3b_deployment: str | None = Field(
        default="Ministral-3B",
        alias="AZURE_OPENAI_MINISTRAL_3B_DEPLOYMENT",
    )

    project_root: Path = Field(
        default_factory=_default_project_root, alias="PROJECT_ROOT"
    )
    data_dir_name: str = Field(default="data", alias="DATA_DIR")
    raw_data_dir_name: str = Field(default="data/raw", alias="RAW_DATA_DIR")
    processed_data_dir_name: str = Field(
        default="data/processed",
        alias="PROCESSED_DATA_DIR",
    )
    checkpoint_dir_name: str = Field(default="checkpoints", alias="CHECKPOINT_DIR")
    plots_dir_name: str = Field(default="plots", alias="PLOTS_DIR")
    tables_dir_name: str = Field(default="tables", alias="TABLES_DIR")

    random_seed: int = Field(default=42, alias="RANDOM_SEED")
    eval_sample_limit_mmlu: int = Field(default=100, alias="EVAL_SAMPLE_LIMIT_MMLU")
    eval_sample_limit_gsm8k: int = Field(default=100, alias="EVAL_SAMPLE_LIMIT_GSM8K")

    embedding_model_name: str = Field(
        default="text-embedding-3-small",
        alias="EMBEDDING_MODEL_NAME",
    )
    weak_model_name: str = Field(default="gpt-5.4-nano", alias="WEAK_MODEL_NAME")
    strong_model_name: str = Field(default="gpt-5.4", alias="STRONG_MODEL_NAME")
    model_names: tuple[str, ...] = Field(
        default=("ministral-3b", "gpt-5.4-nano", "gpt-5.4-mini", "gpt-5.4"),
        alias="MODEL_NAMES",
    )

    max_concurrent_requests: int = Field(default=4, alias="MAX_CONCURRENT_REQUESTS")
    request_timeout_seconds: int = Field(default=120, alias="REQUEST_TIMEOUT_SECONDS")
    retry_count: int = Field(default=3, alias="RETRY_COUNT")
    inference_save_every_samples: int = Field(
        default=1, alias="INFERENCE_SAVE_EVERY_SAMPLES"
    )
    chat_max_completion_tokens: int = Field(
        default=1024, alias="CHAT_MAX_COMPLETION_TOKENS"
    )

    gpt54_nano_input_cost_per_million_tokens: float | None = Field(
        default=None,
        alias="GPT54_NANO_INPUT_COST_PER_MILLION_TOKENS",
    )
    gpt54_nano_output_cost_per_million_tokens: float | None = Field(
        default=None,
        alias="GPT54_NANO_OUTPUT_COST_PER_MILLION_TOKENS",
    )
    gpt54_mini_input_cost_per_million_tokens: float | None = Field(
        default=None,
        alias="GPT54_MINI_INPUT_COST_PER_MILLION_TOKENS",
    )
    gpt54_mini_output_cost_per_million_tokens: float | None = Field(
        default=None,
        alias="GPT54_MINI_OUTPUT_COST_PER_MILLION_TOKENS",
    )
    gpt54_input_cost_per_million_tokens: float | None = Field(
        default=None,
        alias="GPT54_INPUT_COST_PER_MILLION_TOKENS",
    )
    gpt54_output_cost_per_million_tokens: float | None = Field(
        default=None,
        alias="GPT54_OUTPUT_COST_PER_MILLION_TOKENS",
    )
    ministral_3b_input_cost_per_million_tokens: float | None = Field(
        default=None,
        alias="MINISTRAL_3B_INPUT_COST_PER_MILLION_TOKENS",
    )
    ministral_3b_output_cost_per_million_tokens: float | None = Field(
        default=None,
        alias="MINISTRAL_3B_OUTPUT_COST_PER_MILLION_TOKENS",
    )
    embedding_cost_per_million_tokens: float | None = Field(
        default=None,
        alias="EMBEDDING_COST_PER_MILLION_TOKENS",
    )

    @field_validator(
        "gpt54_nano_input_cost_per_million_tokens",
        "gpt54_nano_output_cost_per_million_tokens",
        "gpt54_mini_input_cost_per_million_tokens",
        "gpt54_mini_output_cost_per_million_tokens",
        "gpt54_input_cost_per_million_tokens",
        "gpt54_output_cost_per_million_tokens",
        "ministral_3b_input_cost_per_million_tokens",
        "ministral_3b_output_cost_per_million_tokens",
        "embedding_cost_per_million_tokens",
        mode="before",
    )
    @classmethod
    def empty_cost_string_as_none(cls, value: object) -> object:
        """Allow optional cost fields to be left blank in local .env files."""
        if value == "":
            return None
        return value

    @field_validator("azure_openai_ministral_3b_deployment", mode="before")
    @classmethod
    def empty_ministral_deployment_as_default(cls, value: object) -> object:
        """Use the exact Foundry deployment casing when the env value is blank."""
        if value == "":
            return "Ministral-3B"
        return value

    @property
    def data_dir(self) -> Path:
        """Return the root directory for all local data artifacts."""
        return self._resolve_project_path(self.data_dir_name)

    @property
    def raw_data_dir(self) -> Path:
        """Return the directory for raw downloaded datasets."""
        return self._resolve_project_path(self.raw_data_dir_name)

    @property
    def processed_data_dir(self) -> Path:
        """Return the directory for normalized datasets."""
        return self._resolve_project_path(self.processed_data_dir_name)

    @property
    def checkpoint_dir(self) -> Path:
        """Return the directory for router checkpoints."""
        return self._resolve_project_path(self.checkpoint_dir_name)

    @property
    def plots_dir(self) -> Path:
        """Return the directory for generated plots."""
        return self._resolve_project_path(self.plots_dir_name)

    @property
    def tables_dir(self) -> Path:
        """Return the directory for generated metric tables."""
        return self._resolve_project_path(self.tables_dir_name)

    def _resolve_project_path(self, path_text: str) -> Path:
        """Resolve relative configured paths against the project root."""
        path = Path(path_text)
        if path.is_absolute():
            return path
        return self.project_root / path


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings for scripts that import configuration repeatedly."""
    return Settings()
