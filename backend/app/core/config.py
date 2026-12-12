from functools import lru_cache
from pathlib import Path
from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Centralized application settings loaded from the project-root .env."""

    app_name: str = "OmniDoc AI API"
    app_version: str = "0.1.0"
    app_env: str = "development"
    api_v1_prefix: str = "/api/v1"

    # Local development origins. Add deployed frontend origins in production.
    frontend_origins: str = "http://localhost:5173,http://127.0.0.1:5173"

    # Database
    database_url: str = "postgresql://postgres:postgres@10.1.2.3:5432/cognis"

    # Hosted answer generation
    model_provider: str = "hosted"
    hosted_base_url: str = "https://api.openai.com/v1"
    hosted_api_key: str = ""
    hosted_model: str = "gpt-4o-mini"
    hosted_timeout_seconds: int = 60
    temperature: float = 0.0
    max_new_tokens: int = 2500

    # OpenAI embeddings (the legacy store.py currently uses SentenceTransformers;
    # the OpenAI implementation will be connected during RAG integration).
    embedding_provider: str = "openai"
    openai_api_key: str = ""
    openai_embedding_model: str = "text-embedding-3-small"
    embedding_batch_size: int = 64

    # Existing RAG storage and retrieval settings
    chroma_path: str = "./chroma_db"
    chroma_collection: str = "omnidoc_openai_v1"
    pdf_storage_path: str = "./data/pdfs"
    chunk_size: int = 800
    chunk_overlap: int = 100
    top_k: int = 6
    retrieve_candidates: int = 20
    rerank_enabled: bool = True
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    query_expansion_mode: str = "deterministic"
    query_expansion_count: int = 4

    # Optional services
    redis_url: str = ""
    cache_enabled: bool = True
    cache_ttl_seconds: int = 86400

    # Authentication settings will be used in Milestone 2.
    jwt_secret_key: str = "CHANGE_ME_BEFORE_RUNNING_AUTH"
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = 60

    max_upload_size_mb: int = 25
    max_chats_loaded: int = 50
    ocr_enabled: bool = False
    ocr_lang: str = "eng"
    ocr_dpi: int = 180
    table_extraction_enabled: bool = True

    model_config = SettingsConfigDict(
        env_file=Path(__file__).resolve().parents[3] / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    @field_validator("model_provider")
    @classmethod
    def validate_model_provider(cls, value: str) -> str:
        value = value.lower().strip()
        if value not in {"hosted", "local"}:
            raise ValueError("MODEL_PROVIDER must be 'hosted' or 'local'")
        return value

    @field_validator("embedding_provider")
    @classmethod
    def validate_embedding_provider(cls, value: str) -> str:
        value = value.lower().strip()
        if value not in {"openai", "local"}:
            raise ValueError("EMBEDDING_PROVIDER must be 'openai' or 'local'")
        return value

    @property
    def cors_origins(self) -> list[str]:
        return [origin.strip() for origin in self.frontend_origins.split(",") if origin.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
