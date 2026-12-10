"""Object storage (S3 / MinIO): browser multipart upload with presigned URLs (the video never
passes through the API), short-lived presigned downloads, worker upload/download."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from footvision.api.settings import Settings

MiB = 1 << 20


@dataclass(frozen=True)
class UploadPlan:
    upload_id: str
    part_size: int
    parts: list[dict[str, Any]]  # [{part_number, url}]


class Storage(Protocol):
    def start_upload(self, key: str, size: int, content_type: str) -> UploadPlan: ...
    def complete_upload(self, key: str, upload_id: str, parts: list[dict[str, Any]]) -> None: ...
    def abort_upload(self, key: str, upload_id: str) -> None: ...
    def presign_get(self, key: str) -> str: ...
    def read_bytes(self, key: str) -> bytes: ...
    def download(self, key: str, dest: Path) -> Path: ...
    def upload(self, path: Path, key: str, content_type: str | None = None) -> str: ...
    def delete(self, key: str) -> None: ...
    def delete_prefix(self, prefix: str) -> int: ...


def part_plan(size: int, part_size: int) -> tuple[int, int]:
    """(part_size, n_parts) respecting S3's 10,000-part limit and 5 MiB minimum."""
    part = max(part_size, 5 * MiB, -(-size // 10_000))
    return part, max(1, -(-size // part))


class S3Storage:
    def __init__(self, s: Settings):
        import boto3

        self.bucket = s.s3_bucket
        self.expiry = s.presign_expiry_s
        self.part_size = s.upload_part_size_mb * MiB
        self.client = boto3.client(
            "s3",
            endpoint_url=s.s3_endpoint_url,
            region_name=s.s3_region,
            aws_access_key_id=s.s3_access_key,
            aws_secret_access_key=s.s3_secret_key,
        )

    def start_upload(self, key: str, size: int, content_type: str) -> UploadPlan:
        part, n = part_plan(size, self.part_size)
        up = self.client.create_multipart_upload(
            Bucket=self.bucket, Key=key, ContentType=content_type
        )
        upload_id = up["UploadId"]
        parts = [
            {"part_number": i, "url": self._presign_part(key, upload_id, i)}
            for i in range(1, n + 1)
        ]
        return UploadPlan(upload_id, part, parts)

    def _presign_part(self, key: str, upload_id: str, n: int) -> str:
        params = {"Bucket": self.bucket, "Key": key, "UploadId": upload_id, "PartNumber": n}
        return str(
            self.client.generate_presigned_url("upload_part", Params=params, ExpiresIn=self.expiry)
        )

    def complete_upload(self, key: str, upload_id: str, parts: list[dict[str, Any]]) -> None:
        self.client.complete_multipart_upload(
            Bucket=self.bucket,
            Key=key,
            UploadId=upload_id,
            MultipartUpload={
                "Parts": [
                    {"PartNumber": int(p["part_number"]), "ETag": str(p["etag"])}
                    for p in sorted(parts, key=lambda p: int(p["part_number"]))
                ]
            },
        )

    def abort_upload(self, key: str, upload_id: str) -> None:
        self.client.abort_multipart_upload(Bucket=self.bucket, Key=key, UploadId=upload_id)

    def presign_get(self, key: str) -> str:
        return str(
            self.client.generate_presigned_url(
                "get_object", Params={"Bucket": self.bucket, "Key": key}, ExpiresIn=self.expiry
            )
        )

    def read_bytes(self, key: str) -> bytes:
        return bytes(self.client.get_object(Bucket=self.bucket, Key=key)["Body"].read())

    def download(self, key: str, dest: Path) -> Path:
        dest.parent.mkdir(parents=True, exist_ok=True)
        self.client.download_file(self.bucket, key, str(dest))
        return dest

    def upload(self, path: Path, key: str, content_type: str | None = None) -> str:
        extra = {"ContentType": content_type} if content_type else {}
        self.client.upload_file(str(path), self.bucket, key, ExtraArgs=extra)
        return key

    def delete(self, key: str) -> None:
        self.client.delete_object(Bucket=self.bucket, Key=key)

    def delete_prefix(self, prefix: str) -> int:
        n = 0
        for page in self.client.get_paginator("list_objects_v2").paginate(
            Bucket=self.bucket, Prefix=prefix
        ):
            keys: Any = [{"Key": o["Key"]} for o in page.get("Contents", [])]
            if keys:
                self.client.delete_objects(Bucket=self.bucket, Delete={"Objects": keys})
                n += len(keys)
        return n


def video_key(match_id: str, filename: str) -> str:
    ext = Path(filename).suffix.lower() or ".mp4"
    return f"matches/{match_id}/source{ext}"


def report_prefix(match_id: str) -> str:
    return f"matches/{match_id}/report/"
