from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    device: str = "auto"  # cpu|cuda|auto
    repo_root: str = "models"  # model repository root
    preload: bool = True  # preload on startup
    uvicorn_access_log: bool = False
    metrics_buckets: str = "0.005,0.01,0.02,0.04,0.08,0.16,0.32,0.64,1.28"
    redis_url: str | None = None
    redis_prefix: str = "inferno:model_state"
    state_reconcile_enabled: bool = True
    state_reconcile_interval_s: float = 5.0

    model_config = SettingsConfigDict(
        env_prefix="", env_file=None, extra="ignore"
    )


settings = Settings()
