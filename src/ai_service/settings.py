from functools import lru_cache

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All configuration comes from env vars (or .env). Names match .env.example."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    env: str = "local"
    log_level: str = "INFO"
    service_name: str = "ai-service"

    # Postgres: plain postgresql:// URL; converted per driver below
    database_url: str = "postgresql://ai:ai@localhost:5433/ai_system"
    db_pool_size: int = 10
    langgraph_pool_size: int = 10

    redis_url: str = "redis://localhost:6380/0"

    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: SecretStr | None = None
    embed_url: str = "http://localhost:8081"
    embed_dim: int = 1024  # BGE-M3
    embed_timeout_s: float = 10.0
    rerank_url: str | None = "http://localhost:8082"   # TEI serving bge-reranker-v2-m3; None = no rerank

    # Uploads (shopping list / estimate PDFs)
    upload_max_bytes: int = 5 * 1024 * 1024
    upload_max_pages: int = 10
    upload_max_chars: int = 15_000

    anthropic_api_key: SecretStr | None = None

    # Gateway → AI service auth
    gateway_hmac_secret: SecretStr
    gateway_ctx_max_age_s: int = 300

    # AI service → Nest internal tool API
    nest_internal_url: str = "http://localhost:3000"
    nest_timeout_s: float = 3.0

    # Chat limits
    rate_limit_per_minute: int = 20
    chat_max_input_chars: int = 2000
    chat_history_messages: int = 40
    agent_recursion_limit: int = 16

    # LLM behaviour
    llm_send_effort: bool = True           # send output_config.effort via model_kwargs; set false if your SDK rejects it
    query_llm_timeout_s: float = 3.0       # max wait for query understanding/rewrite before falling back
    query_cache_ttl_s: int = 86_400

    # Optional tracing (Langfuse). Off when keys are empty or LANGFUSE_ENABLED=false.
    langfuse_enabled: bool = True              # kill switch without removing keys
    langfuse_public_key: str | None = None
    langfuse_secret_key: SecretStr | None = None
    langfuse_host: str | None = None
    langfuse_sample_rate: float = Field(default=1.0, ge=0.0, le=1.0)  # e.g. 0.2 in prod at high volume
    langfuse_timeout_s: int = 5               # export timeout (background thread, not request path)
    langfuse_flush_interval_s: float = 5.0

    @property
    def sqlalchemy_url(self) -> str:
        return self.database_url.replace("postgresql://", "postgresql+asyncpg://", 1)

    @property
    def psycopg_url(self) -> str:
        return self.database_url

    @property
    def is_local(self) -> bool:
        return self.env == "local"


@lru_cache
def get_settings() -> Settings:
    return Settings()  # type: ignore[call-arg]
