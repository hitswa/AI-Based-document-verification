"""
FastAPI application entrypoint.

Endpoints:
- GET /health
- POST /verify  (multipart upload: image/pdf) -> JSON report
"""

from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse

from src.pipeline import VerificationPipeline
from src.mlops.monitoring import REQUESTS_TOTAL, REQUEST_ERRORS_TOTAL, INFERENCE_LATENCY

logger = logging.getLogger(__name__)


def _is_allowed_suffix(filename: str) -> bool:
    suffix = Path(filename).suffix.lower()
    return suffix in {".png", ".jpg", ".jpeg", ".pdf"}


def _safe_suffix(filename: str) -> str:
    suffix = Path(filename).suffix.lower()
    return suffix if suffix in {".png", ".jpg", ".jpeg", ".pdf"} else ""


def create_app() -> FastAPI:
    app = FastAPI(
        title="Govt Doc Verification",
        version="0.1.0",
        description="Self-hosted AI-based document verification pipeline (Aadhaar first).",
    )

    pipeline = VerificationPipeline()

    @app.get("/health")
    async def health() -> dict:
        return {
            "status": "ok",
            "environment": pipeline.config.get("environment", "unknown") if isinstance(pipeline.config, dict) else "unknown",
            "enabled_modules": sorted(list(pipeline.enabled)),
        }

    @app.post("/verify")
    async def verify(file: UploadFile = File(...)) -> JSONResponse:
        REQUESTS_TOTAL.labels(endpoint="/verify").inc()
        if not file.filename:
            REQUEST_ERRORS_TOTAL.labels(endpoint="/verify").inc()
            raise HTTPException(status_code=400, detail="filename_missing")

        if not _is_allowed_suffix(file.filename):
            REQUEST_ERRORS_TOTAL.labels(endpoint="/verify").inc()
            raise HTTPException(status_code=400, detail="unsupported_file_type (allowed: png/jpg/jpeg/pdf)")

        suffix = _safe_suffix(file.filename)

        # Save upload to temp file so pipeline can use path-based handlers.
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp_path = Path(tmp.name)
                content = await file.read()
                tmp.write(content)
        except Exception as e:
            logger.exception("Failed to save uploaded file")
            raise HTTPException(status_code=500, detail=f"upload_save_failed: {e}")

        try:
            with INFERENCE_LATENCY.labels(stage="pipeline_total").time():
                report = pipeline.verify_file(tmp_path)
            return JSONResponse(content=report)
        finally:
            # Clean up temp file
            try:
                tmp_path.unlink(missing_ok=True)
            except Exception:
                pass

    # Prometheus scraping endpoint
    try:
        from prometheus_client import generate_latest, CONTENT_TYPE_LATEST
        from fastapi import Response

        @app.get("/metrics")
        async def metrics() -> Response:
            return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)
    except Exception:
        # If prometheus_client not installed, skip.
        pass

    return app


app = create_app()

