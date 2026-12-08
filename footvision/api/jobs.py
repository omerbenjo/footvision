"""Job queue: one processing job per match and step, with retry (spec: Redis + RQ).

Kinds: `preview` (court + tracking -> player crops), `process` (full DAG + ingest),
`refresh` (stats + insights after a correction). The worker functions live in
`footvision.api.worker`; run a worker with `footvision worker`.
"""

from __future__ import annotations

from typing import Protocol

from footvision.api.settings import Settings

KINDS = ("preview", "process", "refresh")


class JobQueue(Protocol):
    def enqueue(self, kind: str, match_id: str) -> str: ...


class RQQueue:
    def __init__(self, s: Settings):
        from redis import Redis
        from rq import Queue

        self.queue = Queue(
            s.queue_name, connection=Redis.from_url(s.redis_url), default_timeout=s.job_timeout_s
        )
        self.retries = s.job_retries

    def enqueue(self, kind: str, match_id: str) -> str:
        from rq import Retry

        if kind not in KINDS:
            raise ValueError(f"unknown job kind {kind}")
        job = self.queue.enqueue(
            f"footvision.api.worker.{kind}_job",
            match_id,
            retry=Retry(max=self.retries, interval=[60, 300]) if self.retries else None,
            description=f"{kind} {match_id}",
        )
        return str(job.id)
