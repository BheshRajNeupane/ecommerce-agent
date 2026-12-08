from functools import lru_cache

from pydantic import SecretStr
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

    llm_provider: str = "anthropic"        # "anthropic" (Claude) | "groq" (free tier, gpt-oss models)
    anthropic_api_key: SecretStr | None = None
    groq_api_key: SecretStr | None = None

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

    # ---- AI-only test mode (run the AI module without Nest / frontend / Postgres / Redis) ----
    nest_enabled: bool = True              # false → no Nest calls; product search = vector side only
    embed_provider: str = "tei"            # "tei" = BGE-M3 server at EMBED_URL; "hash" = offline fake (no docker)
    dev_skip_auth: bool = False            # ENV=local only: requests without gateway headers get a dev user
    flow_log: bool = True                  # console data-flow trace (core/flow.py)
    flow_log_preview: int = 120            # max chars of text shown per value
    seed_demo_data: bool = False           # on startup, load demo products/FAQ/reviews into Qdrant

    # Optional tracing
    langfuse_public_key: str | None = None
    langfuse_secret_key: SecretStr | None = None
    langfuse_host: str | None = None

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
