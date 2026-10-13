"""YouTube (and any yt-dlp URL) download through the yt-dlp Python API."""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path
from typing import Any

import yt_dlp

from concert_splitter import progress
from concert_splitter.config import Settings
from concert_splitter.ingest.tools import IngestError

log = logging.getLogger(__name__)

_COMMENT_FIELDS = ("id", "parent", "author", "text", "like_count", "timestamp")


def ydl_options(job_dir: Path, settings: Settings) -> dict[str, Any]:
    return {
        "format": "bestaudio/best",
        "outtmpl": {
            "default": str(job_dir / "source.%(ext)s"),
            "thumbnail": str(job_dir / "thumbnail.%(ext)s"),
        },
        "noplaylist": True,
        "writeinfojson": True,
        "writethumbnail": True,
        "postprocessors": [
            {"key": "FFmpegThumbnailsConvertor", "format": "jpg", "when": "before_dl"}
        ],
        "getcomments": settings.fetch_comments,
        # max-comments, max-parents, max-replies: replies never carry the setlist (task 03
        # ignores them), so spend the whole budget on top-level comments.
        "extractor_args": {"youtube": {"max_comments": [str(settings.max_comments), "all", "0"]}},
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "logger": logging.getLogger("yt_dlp"),
    }


def _report(d: dict[str, Any], tracker: progress.Tracker) -> None:
    if d.get("status") == "downloading":
        tracker.step("Downloading the audio")
        total = d.get("total_bytes") or d.get("total_bytes_estimate")
        tracker.advance(d.get("downloaded_bytes") or 0, total, "bytes")
    elif d.get("status") == "finished":
        tracker.step("Download finished; saving the thumbnail and metadata")


def download(url: str, job_dir: Path, settings: Settings) -> tuple[Path, dict[str, Any]]:
    """Download best audio for ``url``. Returns the media path and the source metadata."""
    progress.step("Reading the video page (yt-dlp)")
    options = ydl_options(job_dir, settings)
    tracker = progress.current()  # the hook may run on yt-dlp's fragment threads
    if tracker is not None:
        options["progress_hooks"] = [lambda d: _report(d, tracker)]
    try:
        with yt_dlp.YoutubeDL(options) as ydl:
            info = ydl.extract_info(url, download=True)
    except yt_dlp.utils.YoutubeDLError as e:
        raise IngestError(f"yt-dlp failed for {url}: {e}") from e
    if info is None:
        raise IngestError(f"yt-dlp returned no info for {url}")

    downloads = info.get("requested_downloads") or []
    if not downloads or not Path(downloads[0].get("filepath", "")).is_file():
        raise IngestError(f"yt-dlp reported no downloaded file for {url}")
    media = Path(downloads[0]["filepath"])

    thumbnail = job_dir / "thumbnail.jpg"
    comments = [
        {k: c.get(k) for k in _COMMENT_FIELDS}
        for c in (info.get("comments") or [])[: settings.max_comments]
    ]
    meta = {
        "title": info.get("title"),
        "description": info.get("description"),
        "chapters": info.get("chapters") or [],
        "comments": comments,
        "thumbnail": str(thumbnail) if thumbnail.is_file() else None,
        "upload_date": info.get("upload_date"),
        "uploader": info.get("uploader"),
        "webpage_url": info.get("webpage_url") or url,
    }
    log.info(
        "downloaded",
        extra={
            "url": url,
            "file": str(media),
            "format": info.get("format_id"),
            "chapters": len(meta["chapters"]),
            "comments": len(comments),
        },
    )
    return media, meta


MAX_SITE_NAME = 40  # a longer IE_DESC is a sentence, not a name


@lru_cache(maxsize=1)  # per process: yt-dlp is upgraded at start (CS_UPDATE_YTDLP)
def supported_sites() -> list[str]:
    """The sites this yt-dlp can download from, one name each, sorted.

    One extractor module is one site (YouTube has ~30 extractors: videos, playlists,
    tabs ...). It is named by its main extractor: its description when that is a short
    name ("archive.org video and audio"), else its IE name without the ":variant".
    Broken extractors and the generic one (any page with a media link) are left out.
    """
    from yt_dlp.extractor import gen_extractor_classes

    modules: dict[str, list[type]] = {}
    for ie in gen_extractor_classes():
        if ie.IE_NAME != "generic" and ie.working():
            modules.setdefault(getattr(ie, "_module", ie.__module__), []).append(ie)
    names = set()
    for ies in modules.values():
        main = min(ies, key=lambda ie: (":" in ie.IE_NAME, len(ie.IE_NAME)))
        desc = main.IE_DESC if isinstance(main.IE_DESC, str) else ""
        short = desc and len(desc) <= MAX_SITE_NAME and ";" not in desc
        names.add(desc if short else main.IE_NAME.split(":")[0])
    return sorted(names, key=str.casefold)
