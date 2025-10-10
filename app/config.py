"""Runtime configuration settings for the Inferno service.

Configuration is sourced from environment variables using
``pydantic-settings`` which provides type coercion and validation. These
settings are imported throughout the application to control runtime behavior.
"""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application configuration values loaded from environment variables.

    Each attribute maps to a configurable knob for the server runtime. The
    default values are suitable for local development but can be overridden via
    environment variables or a ``.env`` file.

    Attributes:
        device: Execution device for models (``cpu``, ``cuda``, or ``auto``).
        repo_root: File-system path containing model repository metadata.
        preload: Whether to load active models during startup.
        uvicorn_access_log: Enables Uvicorn access logging when set.
        metrics_buckets: Comma-delimited histogram bucket boundaries.
        redis_url: Connection string used for Redis-backed state storage.
        redis_prefix: Key prefix applied to Redis state keys.
        state_reconcile_enabled: Governs whether background reconciliation is
            performed when Redis-based state is enabled.
        state_reconcile_interval_s: Interval in seconds between reconciliation
            cycles.
    """

    device: str = "auto"  # cpu|cuda|auto
    repo_root: str = "models"  # model repository root
    preload: bool = True  # preload on startup
    uvicorn_access_log: bool = False
    metrics_buckets: str = "0.005,0.01,0.02,0.04,0.08,0.16,0.32,0.64,1.28"
    redis_url: str | None = None
    redis_prefix: str = "inferno:model_state"
    state_reconcile_enabled: bool = True
    state_reconcile_interval_s: float = 5.0

    model_config = SettingsConfigDict(env_prefix="", env_file=None, extra="ignore")


settings = Settings()
