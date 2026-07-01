from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    app_name: str = "stock-research-agent"
    app_env: str = "dev"
    app_host: str = "127.0.0.1"
    app_port: int = 8000
    app_debug: bool = True
    app_timezone: str = "Asia/Shanghai"

    project_root: Path = Field(default=DEFAULT_PROJECT_ROOT, alias="PROJECT_ROOT")
    runtime_dir: Path = Field(default=DEFAULT_PROJECT_ROOT / "runtime", alias="RUNTIME_DIR")
    data_dir: Path = Field(default=DEFAULT_PROJECT_ROOT / "data", alias="DATA_DIR")
    log_dir: Path = Field(default=DEFAULT_PROJECT_ROOT / "logs", alias="LOG_DIR")
    cache_dir: Path = Field(default=DEFAULT_PROJECT_ROOT / "data" / "cache", alias="CACHE_DIR")
    temp_dir: Path = Field(default=DEFAULT_PROJECT_ROOT / "data" / "temp", alias="TEMP_DIR")
    artifact_dir: Path = Field(default=DEFAULT_PROJECT_ROOT / "data" / "artifacts", alias="ARTIFACT_DIR")
    raw_data_dir: Path = Field(default=DEFAULT_PROJECT_ROOT / "data" / "raw", alias="RAW_DATA_DIR")
    staged_data_dir: Path = Field(default=DEFAULT_PROJECT_ROOT / "data" / "staged", alias="STAGED_DATA_DIR")
    sqlite_dir: Path = Field(default=DEFAULT_PROJECT_ROOT / "runtime" / "sqlite", alias="SQLITE_DIR")
    sqlite_db_path: Path = Field(
        default=DEFAULT_PROJECT_ROOT / "runtime" / "sqlite" / "stock_agent_public.db",
        alias="SQLITE_DB_PATH",
    )

    database_backend: str = Field(default="sqlite", alias="DATABASE_BACKEND")

    postgres_host: str = Field(default="127.0.0.1", alias="POSTGRES_HOST")
    postgres_port: int = Field(default=5432, alias="POSTGRES_PORT")
    postgres_db: str = Field(default="stock_agent", alias="POSTGRES_DB")
    postgres_user: str = Field(default="postgres", alias="POSTGRES_USER")
    postgres_password: str = Field(default="replace_me", alias="POSTGRES_PASSWORD")
    postgres_data_dir: Path = Field(
        default=DEFAULT_PROJECT_ROOT / "runtime" / "postgres" / "data",
        alias="POSTGRES_DATA_DIR",
    )
    postgres_backup_dir: Path = Field(
        default=DEFAULT_PROJECT_ROOT / "runtime" / "postgres" / "backup",
        alias="POSTGRES_BACKUP_DIR",
    )

    redis_host: str = Field(default="127.0.0.1", alias="REDIS_HOST")
    redis_port: int = Field(default=6379, alias="REDIS_PORT")
    redis_db: int = Field(default=0, alias="REDIS_DB")
    redis_dir: Path = Field(
        default=DEFAULT_PROJECT_ROOT / "runtime" / "redis",
        alias="REDIS_DIR",
    )

    secret_key: str = Field(default="replace_with_strong_secret_key", alias="SECRET_KEY")
    access_token_expire_minutes: int = Field(default=1440, alias="ACCESS_TOKEN_EXPIRE_MINUTES")

    primary_market_vendor: str = Field(default="free", alias="PRIMARY_MARKET_VENDOR")
    primary_news_vendor: str = Field(default="free", alias="PRIMARY_NEWS_VENDOR")
    primary_financial_vendor: str = Field(default="free", alias="PRIMARY_FINANCIAL_VENDOR")
    enable_paid_vendor: bool = Field(default=False, alias="ENABLE_PAID_VENDOR")
    choice_api_enabled: bool = Field(default=False, alias="CHOICE_API_ENABLED")
    choice_api_sdk_path: str = Field(default="", alias="CHOICE_API_SDK_PATH")
    choice_api_login_options: str = Field(default="ForceLogin=1", alias="CHOICE_API_LOGIN_OPTIONS")
    choice_api_news_count: int = Field(default=20, alias="CHOICE_API_NEWS_COUNT")
    news_cn_rss_bridge_base_url: str = Field(default="", alias="NEWS_CN_RSS_BRIDGE_BASE_URL")
    news_cn_rss_bridge_routes: str = Field(
        default="cls/telegraph,eastmoney/kuaixun,ths/kuaixun",
        alias="NEWS_CN_RSS_BRIDGE_ROUTES",
    )
    news_extra_rss_feeds_json: str = Field(default="", alias="NEWS_EXTRA_RSS_FEEDS_JSON")
    news_paid_json_sources_json: str = Field(default="", alias="NEWS_PAID_JSON_SOURCES_JSON")

    dify_base_url: str = Field(default="", alias="DIFY_BASE_URL")
    dify_api_key: str = Field(default="", alias="DIFY_API_KEY")
    dify_api_mode: str = Field(default="workflow", alias="DIFY_API_MODE")
    dify_workflow_endpoint: str = Field(default="/v1/workflows/run", alias="DIFY_WORKFLOW_ENDPOINT")
    dify_chat_endpoint: str = Field(default="/v1/chat-messages", alias="DIFY_CHAT_ENDPOINT")
    dify_user_id: str = Field(default="public-demo-user", alias="DIFY_USER_ID")
    dify_extract_response_key: str = Field(default="extraction_json", alias="DIFY_EXTRACT_RESPONSE_KEY")
    evidence_extractor_backend: str = Field(default="rule", alias="EVIDENCE_EXTRACTOR_BACKEND")
    llm_provider: str = Field(default="glm", alias="LLM_PROVIDER")
    llm_model_name: str = Field(default="glm-5.1", alias="LLM_MODEL_NAME")
    llm_timeout_seconds: int = Field(default=60, alias="LLM_TIMEOUT_SECONDS")

    enable_vector: bool = Field(default=False, alias="ENABLE_VECTOR")
    pgvector_enabled: bool = Field(default=False, alias="PGVECTOR_ENABLED")
    knowledge_base_search_backend: str = Field(default="auto", alias="KNOWLEDGE_BASE_SEARCH_BACKEND")
    knowledge_base_remote_search_url: str = Field(default="", alias="KNOWLEDGE_BASE_REMOTE_SEARCH_URL")
    knowledge_base_remote_timeout_seconds: int = Field(default=120, alias="KNOWLEDGE_BASE_REMOTE_TIMEOUT_SECONDS")
    vector_embedding_url: str = Field(default="", alias="VECTOR_EMBEDDING_URL")
    vector_reranker_url: str = Field(default="", alias="VECTOR_RERANKER_URL")
    vector_embedding_model: str = Field(default="bge-m3", alias="VECTOR_EMBEDDING_MODEL")
    vector_timeout_seconds: int = Field(default=60, alias="VECTOR_TIMEOUT_SECONDS")
    vector_top_k: int = Field(default=8, alias="VECTOR_TOP_K")
    vector_output_dir: Path = Field(
        default=DEFAULT_PROJECT_ROOT / "data" / "artifacts" / "vector_store",
        alias="VECTOR_OUTPUT_DIR",
    )

    temp_retention_days: int = Field(default=3, alias="TEMP_RETENTION_DAYS")
    cache_retention_days: int = Field(default=7, alias="CACHE_RETENTION_DAYS")
    news_retention_days: int = Field(default=21, alias="NEWS_RETENTION_DAYS")
    log_retention_days: int = Field(default=15, alias="LOG_RETENTION_DAYS")
    error_log_retention_days: int = Field(default=30, alias="ERROR_LOG_RETENTION_DAYS")
    task_log_retention_days: int = Field(default=30, alias="TASK_LOG_RETENTION_DAYS")
    artifact_keep_versions: int = Field(default=5, alias="ARTIFACT_KEEP_VERSIONS")

    default_feature_version: str = Field(default="feat_v1", alias="DEFAULT_FEATURE_VERSION")
    default_label_version: str = Field(default="label_v1", alias="DEFAULT_LABEL_VERSION")
    default_model_version: str = Field(default="model_v1", alias="DEFAULT_MODEL_VERSION")
    forecast_windows: str = Field(default="5,20,60", alias="FORECAST_WINDOWS")

    @field_validator(
        "project_root",
        "runtime_dir",
        "data_dir",
        "log_dir",
        "cache_dir",
        "temp_dir",
        "artifact_dir",
        "raw_data_dir",
        "staged_data_dir",
        "sqlite_dir",
        "sqlite_db_path",
        "postgres_data_dir",
        "postgres_backup_dir",
        "redis_dir",
        "vector_output_dir",
        mode="before",
    )
    @classmethod
    def _normalize_paths(cls, value: str | Path) -> Path:
        return Path(value).expanduser().resolve()

    @property
    def postgres_dsn(self) -> str:
        return (
            f"postgresql+psycopg://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    @property
    def sqlite_dsn(self) -> str:
        return f"sqlite:///{self.sqlite_db_path.as_posix()}"

    @property
    def database_url(self) -> str:
        if self.database_backend.lower() == "postgresql":
            return self.postgres_dsn
        return self.sqlite_dsn

    @property
    def managed_directories(self) -> list[Path]:
        return [
            self.runtime_dir,
            self.data_dir,
            self.log_dir,
            self.cache_dir,
            self.temp_dir,
            self.artifact_dir,
            self.vector_output_dir,
            self.raw_data_dir,
            self.staged_data_dir,
            self.sqlite_dir,
            self.postgres_data_dir,
            self.postgres_backup_dir,
            self.redis_dir,
        ]

    @property
    def forecast_window_list(self) -> list[int]:
        return [int(item.strip()) for item in self.forecast_windows.split(",") if item.strip()]

    def ensure_managed_directories(self) -> None:
        for directory in self.managed_directories:
            directory.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_managed_directories()
    return settings


settings = get_settings()
