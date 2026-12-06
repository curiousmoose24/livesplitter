"""The review UI: two static pages served by the API app, plus the media they load.

``/`` lists the jobs, ``/review/{id}`` edits one. No build step: plain HTML and ES
modules in ``static/``, with wavesurfer.js vendored there. Everything else goes through the
JSON API (``/jobs``, ``/settings``).
"""

from __future__ import annotations

import gzip
import logging
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import FastAPI, HTTPException, Request, Response, status
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from livesplitter.config import Settings
from livesplitter.export import COVER_ALBUM, COVER_ALBUM_INFO, COVER_UPLOAD, stored_cover
from livesplitter.ingest.tools import IngestError, probe
from livesplitter.models import AudioAssets, Priors
from livesplitter.priors import coverart
from livesplitter.priors.coverart import AlbumCover
from livesplitter.service.store import JobStore
from livesplitter.ui import media

log = logging.getLogger(__name__)

STATIC = Path(__file__).parent / "static"
UNPROCESSABLE = 422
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


MAX_COVER_BYTES = 20 << 20
# ffprobe's codec for an uploaded picture → the extension it is kept under
IMAGE_CODECS = {"mjpeg": ".jpg", "png": ".png", "webp": ".webp", "bmp": ".bmp",
                "gif": ".gif", "tiff": ".tif"}  # fmt: skip


class CoverOptions(BaseModel):
    """Which cover art a job can have (the review page's "Cover art" menu)."""

    thumbnail: bool  # the source has one (YouTube and most yt-dlp sites)
    album: AlbumCover | None  # looked up already (POST .../cover/album)
    file: bool  # one was uploaded


class BrowserError(BaseModel):
    """A problem in a page (``static/report.js``): only the browser saw it."""

    kind: Literal["error", "rejection", "blocked"]
    message: str = Field(max_length=2000)
    stack: str = Field(default="", max_length=8000)
    page: str = Field(default="", max_length=300)
    last_input: str = Field(default="", max_length=300)  # what the user did just before
    user_agent: str = Field(default="", max_length=400)
    # a freeze's story: the last inputs and app steps ("-2.3 s click on …"), the page's state
    # (theme, window, open job…) and, where the browser can say, the scripts that ran long
    recent: list[Annotated[str, Field(max_length=300)]] = Field(default=[], max_length=20)
    context: dict[str, Annotated[str, Field(max_length=200)] | int | float | bool | None] = Field(
        default={}, max_length=30
    )
    scripts: list[Annotated[str, Field(max_length=300)]] = Field(default=[], max_length=10)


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

    def album_info(job_dir: Path) -> AlbumCover | None:
        try:
            return AlbumCover.model_validate_json((job_dir / COVER_ALBUM_INFO).read_text())
        except (OSError, ValueError):
            return None

    @app.get("/jobs/{job_id}/covers")
    def covers(job_id: str) -> CoverOptions:
        assets = assets_for(job_id)
        job_dir = assets.analysis_wav.parent
        thumb = assets.source_meta.get("thumbnail")
        album = album_info(job_dir) if stored_cover(job_dir, COVER_ALBUM) else None
        return CoverOptions(thumbnail=bool(thumb and Path(thumb).is_file()), album=album,
                            file=stored_cover(job_dir, COVER_UPLOAD) is not None)  # fmt: skip

    @app.post("/jobs/{job_id}/cover/album")
    def find_album(job_id: str, priors: Priors | None = None) -> AlbumCover:
        """Look the album cover up (MusicBrainz, Cover Art Archive) and keep it with the job.

        ``priors``: the album fields and setlist as edited on the page (default: the plan's).
        """
        assets = assets_for(job_id)
        record = store.get(job_id)
        priors = priors or (record.plan.priors if record and record.plan else None)
        if priors is None:
            raise HTTPException(status.HTTP_409_CONFLICT, "the job has no plan yet")
        found = coverart.find_album_cover(priors, settings)
        if found is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "no album cover found on MusicBrainz")
        info, image = found
        job_dir = assets.analysis_wav.parent
        for old in job_dir.glob(f"{COVER_ALBUM}.*"):
            old.unlink(missing_ok=True)
        ext = ".png" if image.startswith(b"\x89PNG") else ".jpg"
        coverart.save(info, image, job_dir, f"{COVER_ALBUM}{ext}", COVER_ALBUM_INFO)
        return info

    @app.put("/jobs/{job_id}/cover/file")
    async def upload_cover(job_id: str, request: Request) -> CoverOptions:
        """A picture of the user's, as the raw body: kept with the job as its cover."""
        assets = assets_for(job_id)
        job_dir = assets.analysis_wav.parent
        tmp = job_dir / f"{COVER_UPLOAD}.part"
        size = 0
        try:
            with tmp.open("wb") as f:
                async for chunk in request.stream():
                    size += len(chunk)
                    if size > MAX_COVER_BYTES:
                        raise HTTPException(413, f"pictures up to {MAX_COVER_BYTES >> 20} MB")
                    f.write(chunk)
            try:
                streams = probe(tmp)["streams"] if size else []
            except IngestError:
                streams = []
            codec = next((s.get("codec_name") for s in streams
                          if s.get("codec_type") == "video" and s.get("width")), None)  # fmt: skip
            if codec not in IMAGE_CODECS:
                raise HTTPException(
                    UNPROCESSABLE, "not a picture (JPEG, PNG, WebP, BMP, GIF or TIFF)"
                )
            for old in job_dir.glob(f"{COVER_UPLOAD}.*"):
                if old != tmp:
                    old.unlink(missing_ok=True)
            tmp.replace(job_dir / f"{COVER_UPLOAD}{IMAGE_CODECS[codec]}")
        finally:
            tmp.unlink(missing_ok=True)
        log.info("cover uploaded", extra={"job_id": job_id, "bytes": size, "codec": codec})
        return covers(job_id)

    @app.get("/jobs/{job_id}/cover/{which}.jpg")
    def cover_preview(
        job_id: str, which: Literal["thumbnail", "thumbnail_wide", "album", "file"]
    ) -> Response:
        """The cover as export embeds it: squared (bars trimmed, padded; ``thumbnail_wide``:
        trimmed only), JPEG."""
        assets = assets_for(job_id)
        job_dir = assets.analysis_wav.parent
        thumb = assets.source_meta.get("thumbnail")
        path = {"thumbnail": Path(thumb) if thumb else None,
                "thumbnail_wide": Path(thumb) if thumb else None,
                "album": stored_cover(job_dir, COVER_ALBUM),
                "file": stored_cover(job_dir, COVER_UPLOAD)}[which]  # fmt: skip
        if path is None or not path.is_file():
            raise HTTPException(status.HTTP_404_NOT_FOUND, f"no {which} cover")
        # squared once per picture, kept until it changes (media.cover_preview); a file, so
        # the browser revalidates it by ETag (304) instead of fetching it again
        made = media.cover_preview(path, job_dir, which)
        return FileResponse(made, media_type="image/jpeg", headers=NO_CACHE)

    @app.post("/ui/errors", status_code=status.HTTP_204_NO_CONTENT, include_in_schema=False)
    def browser_error(report: BrowserError, request: Request) -> None:
        client = request.client.host if request.client else None
        fields = report.model_dump()
        fields["error"] = fields.pop("message")  # "message" is the log record's own
        log.warning("browser error", extra={**fields, "client": client})

    app.mount("/static", RevalidatedFiles(directory=STATIC), name="static")
