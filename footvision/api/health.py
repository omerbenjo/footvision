"""Connectivity checks for Postgres, Redis and MinIO."""

from __future__ import annotations

import httpx
import redis
import sqlalchemy as sa

from footvision.api.settings import Settings


def check_db(s: Settings) -> None:
    engine = sa.create_engine(
        s.database_url, connect_args={"connect_timeout": max(1, int(s.health_timeout_s))}
    )
    try:
        with engine.connect() as conn:
            conn.execute(sa.text("SELECT 1"))
    finally:
        engine.dispose()


def check_redis(s: Settings) -> None:
    client = redis.Redis.from_url(
        s.redis_url, socket_timeout=s.health_timeout_s, socket_connect_timeout=s.health_timeout_s
    )
    try:
        if not client.ping():
            raise RuntimeError("PING failed")
    finally:
        client.close()


def check_s3(s: Settings) -> None:
    if s.s3_endpoint_url is None:  # AWS S3: check the bucket with the credentials
        from footvision.api.storage import S3Storage

        st = S3Storage(s)
        st.client.head_bucket(Bucket=st.bucket)
        return
    # MinIO's unauthenticated liveness endpoint.
    r = httpx.get(f"{s.s3_endpoint_url.rstrip('/')}/minio/health/live", timeout=s.health_timeout_s)
    r.raise_for_status()
