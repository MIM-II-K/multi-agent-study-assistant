"""Application configuration, read from environment variables and an optional .env file.

Every tunable lives here so that no module reads os.environ directly. Secrets are SecretStr so they
never appear in reprs, logs or tracebacks.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Application
    app_env: Literal["dev", "test", "prod"] = "dev"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    data_dir: Path = Path("./data")

    # MongoDB
    mongodb_uri: SecretStr = SecretStr("mongodb://localhost:27017")
    mongodb_db: str = Field("study_assistant", pattern=r"^[A-Za-z0-9_-]{1,63}$")
    mongodb_timeout_ms: int = Field(5000, ge=500, le=60000)

    # LLM
    llm_provider: Literal["gemini", "fake"] = "gemini"
    llm_model: str = "gemini-3.8-flash"
    llm_api_key: SecretStr | None = None
    llm_base_url: str = "https://generativelanguage.googleapis.com"
    llm_timeout_s: float = Field(60.0, gt=0, le=600)
    llm_input_price_per_mtok: float = Field(0.0, ge=0)
    llm_output_price_per_mtok: float = Field(0.0, ge=0)

    # Uploads and PDF processing
    upload_max_mb: int = Field(25, ge=1, le=200)
    upload_max_pages: int = Field(500, ge=1, le=5000)
    ocr_min_chars_per_page: int = Field(50, ge=1, le=1000)
    ocr_scanned_page_ratio: float = Field(0.8, gt=0, le=1)
    chunk_size_tokens: int = Field(300, ge=64, le=480)   # the embedding model's limit is 512
    chunk_overlap_tokens: int = Field(50, ge=0, le=200)

    # Embeddings and retrieval
    embedding_provider: Literal["sentence_transformers", "hashing"] = "sentence_transformers"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_query_prefix: str = "Represent this sentence for searching relevant passages: "
    embedding_batch_size: int = Field(32, ge=1, le=512)
    embedding_device: str = "cpu"
    topic_tag_min_score: float = Field(0.5, ge=0, le=1)
    retrieval_candidates: int = Field(20, ge=1, le=200)
    retrieval_top_k: int = Field(6, ge=1, le=50)
    retrieval_min_score: float = Field(0.35, ge=-1, le=1)
    retrieval_mmr_lambda: float = Field(0.7, ge=0, le=1)    # 1 = relevance only, 0 = diversity only
    context_max_tokens: int = Field(2500, ge=200, le=30000)

    # Agents and orchestration
    research_history_turns: int = Field(6, ge=0, le=20)
    research_answer_max_tokens: int = Field(1200, ge=100, le=8000)
    llm_max_attempts: int = Field(3, ge=1, le=6)
    llm_retry_initial_s: float = Field(1.0, ge=0, le=30)

    # Authentication
    auth_max_failed_logins: int = Field(5, ge=1, le=50)
    auth_lockout_minutes: int = Field(15, ge=1, le=24 * 60)
    auth_session_timeout_minutes: int = Field(120, ge=5, le=7 * 24 * 60)
    auth_bcrypt_rounds: int = Field(12, ge=4, le=16)

    @field_validator("llm_api_key", mode="before")
    @classmethod
    def _empty_key_is_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @model_validator(mode="after")
    def _check_consistency(self) -> Settings:
        if self.app_env == "prod":
            if self.llm_provider == "fake":
                raise ValueError("LLM_PROVIDER=fake is not allowed when APP_ENV=prod")
            if self.mongodb_uri.get_secret_value().startswith("mongomock://"):
                raise ValueError("mongomock:// URIs are only allowed when APP_ENV=test")
            if self.auth_bcrypt_rounds < 12:
                raise ValueError("AUTH_BCRYPT_ROUNDS must be at least 12 in production")
            if self.embedding_provider == "hashing":
                raise ValueError("EMBEDDING_PROVIDER=hashing is a test embedder and is not allowed in production")
        if self.chunk_overlap_tokens >= self.chunk_size_tokens:
            raise ValueError("CHUNK_OVERLAP_TOKENS must be smaller than CHUNK_SIZE_TOKENS")
        if self.mongodb_uri.get_secret_value().startswith("mongomock://") and self.app_env != "test":
            raise ValueError("mongomock:// URIs are only allowed when APP_ENV=test")
        if self.llm_provider == "gemini" and self.app_env == "prod" and self.llm_api_key is None:
            raise ValueError("LLM_API_KEY is required for the gemini provider in production")
        return self

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def indexes_dir(self) -> Path:
        return self.data_dir / "indexes"