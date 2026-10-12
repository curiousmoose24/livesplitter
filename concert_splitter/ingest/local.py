"""Local files: extract audio from video containers, use audio files in place."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from concert_splitter.ingest.tools import (
    IngestError,
    container_for_codec,
    duration_of,
    extract_as_flac,
    extract_copy_cmd,
    extract_flac_cmd,
    pick_audio_stream,
    run_cmd,
)

log = logging.getLogger(__name__)


def extract_audio(src: Path, info: dict[str, Any], job_dir: Path) -> Path:
    """Pull the best audio stream out of ``src`` into ``job_dir``.

    Stream copy into a matching container first; transcode to FLAC only if that fails.
    PCM and other container-less lossless codecs go straight to FLAC (still lossless).
    """
    stream = pick_audio_stream(info)
    codec = stream.get("codec_name", "unknown")
    total_s = duration_of(info)
    if not extract_as_flac(codec):
        dst = job_dir / f"source{container_for_codec(codec)}"
        try:
            run_cmd(extract_copy_cmd(src, stream["index"], dst), progress_s=total_s)
            log.info(
                "extracted audio by stream copy",
                extra={"codec": codec, "stream_index": stream["index"], "dst": str(dst)},
            )
            return dst
        except IngestError as e:
            dst.unlink(missing_ok=True)
            log.warning(
                "stream copy failed, transcoding to FLAC", extra={"codec": codec, "error": str(e)}
            )
    dst = job_dir / "source.flac"
    run_cmd(extract_flac_cmd(src, stream["index"], dst), progress_s=total_s)
    log.info("extracted audio by FLAC transcode", extra={"codec": codec, "dst": str(dst)})
    return dst


def file_meta(path: Path, info: dict[str, Any]) -> dict[str, Any]:
    """Source metadata from container tags and chapters, shaped like the YouTube metadata."""
    tags = {k.lower(): v for k, v in info["format"].get("tags", {}).items()}
    chapters = [
        {
            "start_time": float(c["start_time"]),
            "end_time": float(c["end_time"]),
            "title": c.get("tags", {}).get("title", ""),
        }
        for c in info["chapters"]
    ]
    return {
        "title": tags.get("title") or path.stem,
        "description": tags.get("description") or tags.get("comment"),
        "chapters": chapters,
        "comments": [],
        "thumbnail": None,
        "tags": tags,
        "source_name": path.name,
    }
