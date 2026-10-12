"""Ingest: turn a job source into analysis WAV + untouched source audio (task 02)."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

from concert_splitter import progress
from concert_splitter.config import Settings
from concert_splitter.ingest import youtube
from concert_splitter.ingest.detect import detect_kind
from concert_splitter.ingest.local import extract_audio, file_meta
from concert_splitter.ingest.tools import (
    IngestError,
    analysis_wav_cmd,
    duration_of,
    has_video_stream,
    pick_audio_stream,
    probe,
    run_cmd,
)
from concert_splitter.models import AudioAssets, Job, SourceKind

__all__ = ["IngestError", "detect_kind", "ingest"]

log = logging.getLogger(__name__)


ASSETS_FILE = "assets.json"


def ingest(job: Job, settings: Settings) -> AudioAssets:
    """Ingest ``job.source``, or reuse a previous complete ingest of the same job.

    Re-runs (service restart, "re-run with these priors") must not download a
    2-hour video again.
    """
    job_dir = settings.work_dir / job.id
    job_dir.mkdir(parents=True, exist_ok=True)
    if (cached := load_cached_assets(job, job_dir)) is not None:
        progress.step("Reusing the audio fetched earlier")
        log.info(
            "reusing ingest", extra={"job_id": job.id, "source_audio": str(cached.source_audio)}
        )
        return cached

    if job.kind is SourceKind.youtube:
        media, meta = youtube.download(job.source, job_dir, settings)
        info = probe(media)
        if has_video_stream(info):  # "bestaudio/best" fell back to a muxed format
            progress.step("Pulling the audio track out of the video")
            media = extract_audio(media, info, job_dir)
            info = probe(media)
    else:
        src = Path(job.source)
        if not src.is_file():
            raise IngestError(f"source file not found: {src}")
        progress.step(f"Reading {src.name}")
        src_info = probe(src)
        meta = file_meta(src, src_info)
        if job.kind is SourceKind.video_file:
            progress.step("Pulling the audio track out of the video")
            media = extract_audio(src, src_info, job_dir)
            info = probe(media)
        else:
            media, info = src, src_info  # used in place, never modified
    meta["source"] = job.source

    stream = pick_audio_stream(info)
    progress.step("Decoding to a mono 22 kHz WAV for analysis")
    analysis_wav = make_analysis_wav(media, stream["index"], job_dir, duration_of(info))
    # The decoded PCM length is exact; container durations are estimates (VBR MP3
    # without a Xing header can be minutes off). Both timelines are the same decode.
    duration_s = duration_of(probe(analysis_wav)) or duration_of(info)
    if duration_s is None:
        raise IngestError(f"could not determine duration of {media}")

    assets = AudioAssets(
        analysis_wav=analysis_wav,
        source_audio=media,
        source_codec=stream.get("codec_name", "unknown"),
        duration_s=duration_s,
        source_meta=meta,
    )
    log.info(
        "ingested",
        extra={
            "job_id": job.id,
            "kind": job.kind.value,
            "source_audio": str(media),
            "codec": assets.source_codec,
            "duration_s": round(duration_s, 3),
        },
    )
    save_assets(job, job_dir, assets)
    return assets


def _source_stamp(job: Job) -> list[int] | None:
    """Size and mtime of a local source, to notice it changed between runs."""
    if job.kind is SourceKind.youtube:
        return None
    st = Path(job.source).stat()
    return [st.st_size, st.st_mtime_ns]


def save_assets(job: Job, job_dir: Path, assets: AudioAssets) -> None:
    record: dict[str, Any] = {
        "source": job.source,
        "stamp": _source_stamp(job),
        "assets": assets.model_dump(mode="json"),
    }
    tmp = job_dir / f"{ASSETS_FILE}.part"
    tmp.write_text(json.dumps(record))
    os.replace(tmp, job_dir / ASSETS_FILE)


def load_cached_assets(job: Job, job_dir: Path) -> AudioAssets | None:
    """Assets from an earlier complete ingest of this job, if still valid."""
    try:
        record = json.loads((job_dir / ASSETS_FILE).read_text())
        if record["source"] != job.source or record["stamp"] != _source_stamp(job):
            return None
        assets = AudioAssets.model_validate(record["assets"])
    except (OSError, ValueError, KeyError):
        return None
    if not (assets.analysis_wav.is_file() and assets.source_audio.is_file()):
        return None
    return assets


def make_analysis_wav(
    src: Path, stream_index: int, job_dir: Path, duration_s: float | None = None
) -> Path:
    """Write ``analysis.wav`` atomically, so a partial file never looks complete."""
    dst = job_dir / "analysis.wav"
    tmp = job_dir / "analysis.wav.part"
    try:
        run_cmd(analysis_wav_cmd(src, stream_index, tmp), progress_s=duration_s)
    except IngestError:
        tmp.unlink(missing_ok=True)
        raise
    tmp.replace(dst)
    return dst
