"""Environment configuration. Secrets are never included in agent state."""
from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from typing import Literal


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    openai_api_key: SecretStr | None = None
    openai_model: str = "gpt-4o-mini"
    temperature: float = Field(default=0, ge=0, le=2)
    fact_check_prompt: Literal["baseline", "evidence_first", "abstention_first"] = "baseline"
    firecrawl_api_key: SecretStr | None = None
    search_provider: Literal["auto", "duckduckgo", "firecrawl"] = "auto"
    max_research_rounds: int = Field(default=2, ge=1, le=4)
    max_sources: int = Field(default=12, ge=2, le=24)
    search_results: int = Field(default=3, ge=1, le=5)
    request_timeout: float = Field(default=30, ge=1, le=120)
    source_char_limit: int = Field(default=8000, ge=500, le=16000)

    @model_validator(mode="after")
    def validate_credentials(self):
        if self.openai_api_key is None or not self.openai_api_key.get_secret_value().strip():
            raise ValueError("Set OPENAI_API_KEY in .env or the environment.")
        if self.search_provider == "firecrawl" and not self.firecrawl_api_key:
            raise ValueError("FIRECRAWL_API_KEY is required for Firecrawl search.")
        return self
