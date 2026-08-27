"""Unit tests for argus_core — config, DB models, schemas."""

from argus_core.config import ArgusSettings


class TestArgusSettings:
    """Test the configuration system."""

    def test_default_settings(self) -> None:
        """Default settings should load without errors."""
        s = ArgusSettings(
            _env_file=None,  # type: ignore[call-arg]
        )
        assert s.db_host == "localhost"
        assert s.db_port == 5432
        assert s.db_name == "argus"

    def test_database_url(self) -> None:
        """database_url property should construct a valid connection string."""
        s = ArgusSettings(
            _env_file=None,  # type: ignore[call-arg]
        )
        url = s.database_url
        assert url.startswith("postgresql+psycopg://")
        assert "argus" in url
        assert "5432" in url

    def test_env_prefix(self) -> None:
        """Settings should use ARGUS_ prefix for env vars."""
        assert ArgusSettings.model_config["env_prefix"] == "ARGUS_"
