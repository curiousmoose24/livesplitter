"""The review UI: two static pages served by the API app, plus the media they load.

``/`` lists the jobs, ``/review/{id}`` edits one. No build step: plain HTML and ES
modules in ``static/``, with wavesurfer.js vendored there. Everything else goes through the
JSON API (``/jobs``, ``/settings``).
"""

from __future__ import annotations

import gzip
import logging
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Request, Response, status
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from concert_splitter.config import Settings
from concert_splitter.ingest.tools import IngestError
from concert_splitter.models import AudioAssets
from concert_splitter.service.store import JobStore
from concert_splitter.ui import media

log = logging.getLogger(__name__)

STATIC = Path(__file__).parent / "static"
NO_CACHE = {"Cache-Control": "no-cache"}  # pages and scripts change with upgrades


class RevalidatedFiles(StaticFiles):
    """Static files the browser must revalidate (a cheap 304 by ETag) before each use.

    Without a Cache-Control header browsers cache them by heuristic: after an upgrade a
    page could run a new ``review.js`` against an old ``plan.js`` and fail on the import.
    """

    def file_response(self, *args: Any, **kwargs: Any) -> Response:
        response = super().file_response(*args, **kwargs)
        response.headers.update(NO_CACHE)
        return response


class BrowserError(BaseModel):
    """A problem in a page (``static/report.js``): only the browser saw it."""

    kind: Literal["error", "rejection", "blocked"]
    message: str = Field(max_length=2000)
    stack: str = Field(default="", max_length=8000)
    page: str = Field(default="", max_length=300)
    last_input: str = Field(default="", max_length=300)  # what the user did just before
    user_agent: str = Field(default="", max_length=400)


def mount(app: FastAPI, store: JobStore, settings: Settings) -> None:
    def assets_for(job_id: str) -> AudioAssets:
        record = store.get(job_id)
        if record is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, f"no job {job_id}")
        if record.assets is None or not record.assets.analysis_wav.is_file():
            raise HTTPException(status.HTTP_409_CONFLICT, "the job has no analyzed audio yet")
        return record.assets

    @app.get("/", include_in_schema=False)
    def list_page() -> FileResponse:
        return FileResponse(STATIC / "list.html", headers=NO_CACHE)

    @app.get("/review/{job_id}", include_in_schema=False)
    def review_page(job_id: str) -> FileResponse:
        return FileResponse(STATIC / "review.html", headers=NO_CACHE)

    @app.get("/jobs/{job_id}/peaks")
    def peaks(job_id: str, request: Request) -> Response:
        """Waveform peaks: ``{"duration", "scale", "peaks": [0..scale, ...]}``."""
        body = media.peaks_gz(assets_for(job_id), settings.work_dir / job_id)
        headers = {"Cache-Control": "no-cache", "Vary": "Accept-Encoding"}
        if "gzip" in request.headers.get("accept-encoding", ""):
            headers["Content-Encoding"] = "gzip"
        else:
            body = gzip.decompress(body)
        return Response(body, media_type="application/json", headers=headers)

    @app.get("/jobs/{job_id}/preview.mp3")
    def preview(job_id: str) -> FileResponse:
        """Low-bitrate mono preview of the analysis audio (range requests for seeking)."""
        try:
            path = media.preview(assets_for(job_id), settings.work_dir / job_id)
        except IngestError as e:
            raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, str(e)) from e
        return FileResponse(path, media_type="audio/mpeg", headers=NO_CACHE)

    @app.post("/ui/errors", status_code=status.HTTP_204_NO_CONTENT, include_in_schema=False)
    def browser_error(report: BrowserError, request: Request) -> None:
        client = request.client.host if request.client else None
        fields = report.model_dump()
        fields["error"] = fields.pop("message")  # "message" is the log record's own
        log.warning("browser error", extra={**fields, "client": client})

    app.mount("/static", RevalidatedFiles(directory=STATIC), name="static")
