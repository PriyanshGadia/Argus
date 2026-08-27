"""Argus Core — Environment-based configuration via pydantic-settings."""

from pydantic_settings import BaseSettings


class ArgusSettings(BaseSettings):
    """Central configuration for the Argus system.

    All settings can be overridden via environment variables prefixed with ARGUS_.
    Example: ARGUS_DB_HOST=localhost
    """

    # Database
    db_host: str = "localhost"
    db_port: int = 5432
    db_name: str = "argus"
    db_user: str = "argus"
    db_password: str = "argus_dev"

    # Redis
    redis_url: str = "redis://localhost:6379/0"

    # API
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_debug: bool = True

    # Model
    model_device: str = "cpu"  # 'cpu', 'cuda', 'mps'
    model_checkpoint_dir: str = "./checkpoints"

    # External platforms
    wq_brain_api_key: str = ""
    numerai_public_id: str = ""
    numerai_secret_key: str = ""
    quantconnect_user_id: str = ""
    quantconnect_token: str = ""

    # Sentinel
    sebi_master_circular_path: str = "./data/regulations/sebi_master_circular_2026.pdf"
    it_act_2025_path: str = "./data/regulations/it_act_2025.pdf"

    @property
    def database_url(self) -> str:
        """Construct the async-compatible database URL."""
        return (
            f"postgresql+psycopg://{self.db_user}:{self.db_password}"
            f"@{self.db_host}:{self.db_port}/{self.db_name}"
        )

    @property
    def database_url_sync(self) -> str:
        """Construct a synchronous database URL (for Alembic)."""
        return (
            f"postgresql+psycopg://{self.db_user}:{self.db_password}"
            f"@{self.db_host}:{self.db_port}/{self.db_name}"
        )

    model_config = {"env_prefix": "ARGUS_", "env_file": ".env", "extra": "ignore"}


# Singleton instance
settings = ArgusSettings()
