"""What a job's files are: size, container, codec, bitrate and so on (``GET /jobs/{id}/files``).

ffprobe runs once per file version: results are kept by path, size and mtime.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from concert_splitter.ingest.tools import IngestError, duration_of, pick_audio_stream, probe
from concert_splitter.models import SourceKind
from concert_splitter.service.store import JobRecord

log = logging.getLogger(__name__)


class FileInfo(BaseModel):
    name: str
    path: str
    exists: bool
    size_bytes: int | None = None
    container: str | None = None  # ffprobe's format name, e.g. "flac", "mov,mp4,m4a,3gp,3g2,mj2"
    codec: str | None = None  # of the audio stream, e.g. "opus", "flac", "mp3"
    bitrate_kbps: float | None = None  # the audio stream's, else the file's average
    sample_rate_hz: int | None = None
    bit_depth: int | None = None  # lossless and PCM only
    channels: int | None = None
    duration_s: float | None = None
    has_video: bool = False


class JobFiles(BaseModel):
    source: FileInfo | None  # what was imported: the local file, or the YouTube download
    audio: FileInfo | None  # the audio pulled out of a video (None: it is ``source`` itself)
    tracks: list[FileInfo]  # the last export


def _int(value: Any) -> int | None:
    try:
        return int(value) if value not in (None, "", "N/A") else None
    except (TypeError, ValueError):
        return None


@lru_cache(maxsize=512)
def _probed(path: str, size: int, mtime_ns: int) -> FileInfo:  # size, mtime: the cache key
    info = FileInfo(name=Path(path).name, path=path, exists=True, size_bytes=size)
    try:
        data = probe(Path(path))
    except IngestError as e:
        log.warning("could not probe", extra={"path": path, "error": str(e)})
        return info
    fmt = data["format"]
    info.container = fmt.get("format_name")
    info.duration_s = duration_of(data)
    info.has_video = any(
        s.get("codec_type") == "video" and not s.get("disposition", {}).get("attached_pic")
        for s in data["streams"]
    )
    try:
        stream = pick_audio_stream(data)
    except IngestError:
        return info
    info.codec = stream.get("codec_name")
    info.sample_rate_hz = _int(stream.get("sample_rate"))
    info.channels = _int(stream.get("channels"))
    info.bit_depth = (  # 0 for lossy codecs: no bit depth
        _int(stream.get("bits_per_raw_sample")) or _int(stream.get("bits_per_sample")) or None
    )
    bitrate = _int(stream.get("bit_rate"))
    if bitrate is None and not info.has_video:  # FLAC, Opus in WebM: the file's average
        bitrate = _int(fmt.get("bit_rate"))
    info.bitrate_kbps = round(bitrate / 1000, 1) if bitrate else None
    return info


def file_info(path: Path | str) -> FileInfo:
    path = Path(path)
    try:
        st = path.stat()
    except OSError:
        return FileInfo(name=path.name, path=str(path), exists=False)
    return _probed(str(path), st.st_size, st.st_mtime_ns).model_copy()


def job_files(record: JobRecord) -> JobFiles:
    downloaded = record.assets.source_audio if record.assets else None
    if record.job.kind == SourceKind.youtube:
        source = file_info(downloaded) if downloaded else None
        audio = None
    else:
        source = file_info(record.job.source)
        audio = (
            file_info(downloaded) if downloaded and str(downloaded) != record.job.source else None
        )
    return JobFiles(source=source, audio=audio, tracks=[file_info(t) for t in record.tracks])
