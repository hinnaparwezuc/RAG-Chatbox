"""Application settings, loaded from environment variables or a .env file."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(REPO_ROOT / ".env", ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- Generation ---
    # "ollama" runs a model on this machine: free, offline, no account.
    # "anthropic" calls the Claude API and needs a key.
    llm_backend: str = Field(default="ollama", alias="LLM_BACKEND")

    # --- Ollama ---
    ollama_base_url: str = Field(default="http://localhost:11434", alias="OLLAMA_BASE_URL")
    ollama_model: str = Field(default="llama3.2:3b", alias="OLLAMA_MODEL")
    ollama_small_model: str = Field(default="llama3.2:3b", alias="OLLAMA_SMALL_MODEL")
    ollama_timeout: float = Field(default=180.0, alias="OLLAMA_TIMEOUT")

    # --- Anthropic ---
    anthropic_api_key: str = Field(default="", alias="ANTHROPIC_API_KEY")
    anthropic_model: str = Field(default="claude-sonnet-5-5", alias="ANTHROPIC_MODEL")
    anthropic_small_model: str = Field(
        default="claude-haiku-5-5", alias="ANTHROPIC_SMALL_MODEL"
    )
    max_output_tokens: int = Field(default=1600, alias="MAX_OUTPUT_TOKENS")

    # --- Embeddings ---
    embedding_backend: str = Field(default="sentence-transformers", alias="EMBEDDING_BACKEND")
    embedding_model: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2", alias="EMBEDDING_MODEL"
    )

    # --- Retrieval ---
    chunk_size: int = Field(default=900, alias="CHUNK_SIZE")
    chunk_overlap: int = Field(default=150, alias="CHUNK_OVERLAP")
    top_k: int = Field(default=5, alias="TOP_K")
    max_distance: float = Field(default=0.75, alias="MAX_DISTANCE")

    # --- Memory ---
    history_window: int = Field(default=12, alias="HISTORY_WINDOW")

    # --- Storage ---
    data_dir: Path = Field(default=REPO_ROOT / "data", alias="DATA_DIR")

    # --- Server ---
    cors_origins: str = Field(
        default="http://localhost:5173,http://127.0.0.1:5173", alias="CORS_ORIGINS"
    )

    @field_validator("llm_backend")
    @classmethod
    def _check_llm_backend(cls, value: str) -> str:
        allowed = {"ollama", "anthropic"}
        if value not in allowed:
            raise ValueError(f"LLM_BACKEND must be one of {sorted(allowed)}")
        return value

    @field_validator("embedding_backend")
    @classmethod
    def _check_backend(cls, value: str) -> str:
        allowed = {"sentence-transformers", "hash"}
        if value not in allowed:
            raise ValueError(f"EMBEDDING_BACKEND must be one of {sorted(allowed)}")
        return value

    @field_validator("chunk_overlap")
    @classmethod
    def _check_overlap(cls, value: int) -> int:
        if value < 0:
            raise ValueError("CHUNK_OVERLAP cannot be negative")
        return value

    @property
    def chroma_dir(self) -> Path:
        return self.data_dir / "chroma"

    @property
    def sqlite_path(self) -> Path:
        return self.data_dir / "memory.db"

    @property
    def allowed_origins(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    def ensure_dirs(self) -> None:
        self.chroma_dir.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    if settings.chunk_overlap >= settings.chunk_size:
        raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
    return settings
