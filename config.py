"""Environment configuration. Secrets are never included in agent state."""
from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from typing import Literal
import os


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=os.getenv("RESEARCH_ENV_FILE", ".env"), extra="ignore")

    llm_provider: Literal["openai", "openrouter", "groq"] = "openai"
    openrouter_api_key: SecretStr | None = None
    openrouter_api_key_backup: SecretStr | None = None
    openrouter_api_key_backup2: SecretStr | None = None
    openrouter_model: str = "nvidia/nemotron-3.5-lightning:free"

    groq_api_key: SecretStr | None = None
    groq_model: str = "openai/gpt-oss-120b"
    tavily_api_key: SecretStr | None = None
    search_provider: Literal["tavily", "firecrawl", "hybrid"] = "hybrid"

    openai_api_key: SecretStr | None = None
    openai_model: str = "gpt-4o-mini"
    temperature: float = Field(default=0, ge=0, le=2)
    fact_check_prompt: Literal["baseline", "evidence_first"] = "baseline"
    firecrawl_api_key: SecretStr | None = None
    max_research_rounds: int = Field(default=2, ge=1, le=4)
    max_sources: int = Field(default=12, ge=2, le=24)
    search_results: int = Field(default=3, ge=1, le=5)
    request_timeout: float = Field(default=30, ge=1, le=120)
    source_char_limit: int = Field(default=8000, ge=500, le=16000)

    @model_validator(mode="after")
    def validate_credentials(self):
        allowed_models = {
            "openai": {"gpt-4o-mini"},
            "groq": {"openai/gpt-oss-120b"},
            "openrouter": {"nvidia/nemotron-3-ultra-550b-a55b:free", "nvidia/nemotron-3.5-lightning:free"},
        }
        if getattr(self, self.llm_provider + "_model") not in allowed_models[self.llm_provider]:
            raise ValueError("Unsupported model for the selected provider; use a model listed in README.md.")
        if self.llm_provider == "groq":
            if not self.groq_api_key or not self.groq_api_key.get_secret_value().strip():
                raise ValueError("Set GROQ_API_KEY.")
            return self
        if self.llm_provider == "openrouter":
            from openrouter_client import configured_keys
            if not any((self.openrouter_api_key, self.openrouter_api_key_backup,
                        self.openrouter_api_key_backup2)) and not configured_keys():
                raise ValueError("Set an OPENROUTER_API_KEY in .env or the environment.")
            return self
        if self.openai_api_key is None or not self.openai_api_key.get_secret_value().strip():
            raise ValueError("Set OPENAI_API_KEY in .env or the environment.")
        return self
