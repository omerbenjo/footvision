"""API settings, read from the environment / `.env` (see `.env.example`)."""

from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    database_url: str = "postgresql+psycopg://footvision:change-me@localhost:5433/footvision"
    redis_url: str = "redis://localhost:6380/0"
    s3_endpoint_url: str = "http://localhost:9100"
    s3_access_key: str = "footvision"
    s3_secret_key: str = "change-me-minio"  # placeholder; real value comes from .env
    s3_bucket: str = "footvision"
    health_timeout_s: float = 2.0


@lru_cache
def get_settings() -> Settings:
    return Settings()
