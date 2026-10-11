"""Classify a job source as a YouTube/URL, video file or audio file."""

from __future__ import annotations

from pathlib import Path
from urllib.parse import urlparse

from concert_splitter.ingest.tools import IngestError, has_video_stream, probe
from concert_splitter.models import SourceKind

# Containers that hold video. An audio-only file in one of these is still treated as
# video, so its audio gets stream-copied into a plain audio container.
VIDEO_EXTENSIONS = {
    ".mp4", ".m4v", ".mkv", ".webm", ".mov", ".avi", ".flv", ".wmv",
    ".ts", ".m2ts", ".mts", ".mpg", ".mpeg", ".vob", ".ogv", ".3gp",
}  # fmt: skip


def is_url(source: str) -> bool:
    parsed = urlparse(source)
    return parsed.scheme in ("http", "https") and bool(parsed.netloc)


def detect_kind(source: str) -> SourceKind:
    if is_url(source):
        return SourceKind.youtube  # any yt-dlp-supported URL
    path = Path(source)
    if not path.is_file():
        raise IngestError(f"source is not a URL or an existing file: {source}")
    if path.suffix.lower() in VIDEO_EXTENSIONS or has_video_stream(probe(path)):
        return SourceKind.video_file
    return SourceKind.audio_file
