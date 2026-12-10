"""FastAPI app: `GET /health` plus the product API (`footvision.api.routes`)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Annotated, Any

from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from footvision import __version__
from footvision.api import health
from footvision.api.routes import router
from footvision.api.settings import Settings, get_settings

app = FastAPI(title="FootVision API", version=__version__)
app.include_router(router)
if get_settings().cors_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=get_settings().cors_origins,
        allow_methods=["*"],
        allow_headers=["Authorization", "Content-Type"],
    )

CHECKS: dict[str, Callable[[Settings], None]] = {
    "db": health.check_db,
    "redis": health.check_redis,
    "s3": health.check_s3,
}


@app.get("/health")
def get_health(settings: Annotated[Settings, Depends(get_settings)]) -> JSONResponse:
    results: dict[str, Any] = {}
    for name, check in CHECKS.items():
        try:
            check(settings)
            results[name] = "ok"
        except Exception as exc:  # report every failure instead of stopping at the first
            results[name] = f"error: {type(exc).__name__}: {exc}"[:300]
    ok = all(v == "ok" for v in results.values())
    return JSONResponse(
        status_code=200 if ok else 503,
        content={"status": "ok" if ok else "degraded", "version": __version__, "checks": results},
    )
