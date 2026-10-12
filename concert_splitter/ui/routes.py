"""The review UI: two static pages served by the API app, plus the media they load.

``/`` lists the jobs, ``/review/{id}`` edits one. No build step: plain HTML and ES
modules in ``static/``, with wavesurfer.js vendored there. Everything else goes through the
JSON API (``/jobs``, ``/settings``).
"""

from __future__ import annotations

import gzip
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, Response, status
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from concert_splitter.config import Settings
from concert_splitter.ingest.tools import IngestError
from concert_splitter.models import AudioAssets
from concert_splitter.service.store import JobStore
from concert_splitter.ui import media

STATIC = Path(__file__).parent / "static"
NO_CACHE = {"Cache-Control": "no-cache"}  # pages and scripts change with upgrades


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

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
