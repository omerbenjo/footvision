"""API settings, read from the environment / `.env` (see `.env.example`)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    database_url: str = "postgresql+psycopg://footvision:change-me@localhost:5433/footvision"
    redis_url: str = "redis://localhost:6380/0"
    s3_endpoint_url: str | None = "http://localhost:9100"  # None: AWS S3
    s3_region: str = "us-east-1"
    s3_access_key: str = "footvision"
    s3_secret_key: str = "change-me-minio"  # placeholder; real value comes from .env
    s3_bucket: str = "footvision"
    health_timeout_s: float = 2.0
    # Spec security: presigned URLs with a short lifetime.
    presign_expiry_s: int = 900
    upload_part_size_mb: int = 64  # multipart part size (S3 minimum 5 MiB, max 10,000 parts)
    max_upload_gb: float = 20.0
    retention_days: int = 30  # source video kept this long (spec default), processed data kept
    queue_name: str = "footvision"
    job_timeout_s: int = 6 * 3600
    job_retries: int = 2
    work_dir: Path = Path("work")  # worker cache: downloaded videos + outputs/<video_id>/
    notify_webhook_url: str | None = None  # POSTed {match_id, status} when a job ends
    cors_origins: list[str] = []  # web app origins when it is not served behind the same host


@lru_cache
def get_settings() -> Settings:
    return Settings()
