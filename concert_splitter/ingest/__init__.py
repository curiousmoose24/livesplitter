"""Ingest: turn a job source into analysis WAV + untouched source audio (task 02)."""

from __future__ import annotations

import logging
from pathlib import Path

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


def ingest(job: Job, settings: Settings) -> AudioAssets:
    job_dir = settings.work_dir / job.id
    job_dir.mkdir(parents=True, exist_ok=True)

    if job.kind is SourceKind.youtube:
        media, meta = youtube.download(job.source, job_dir, settings)
        info = probe(media)
        if has_video_stream(info):  # "bestaudio/best" fell back to a muxed format
            media = extract_audio(media, info, job_dir)
            info = probe(media)
    else:
        src = Path(job.source)
        if not src.is_file():
            raise IngestError(f"source file not found: {src}")
        src_info = probe(src)
        meta = file_meta(src, src_info)
        if job.kind is SourceKind.video_file:
            media = extract_audio(src, src_info, job_dir)
            info = probe(media)
        else:
            media, info = src, src_info  # used in place, never modified
    meta["source"] = job.source

    stream = pick_audio_stream(info)
    analysis_wav = make_analysis_wav(media, stream["index"], job_dir)
    duration_s = duration_of(info) or duration_of(probe(analysis_wav))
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
    return assets


def make_analysis_wav(src: Path, stream_index: int, job_dir: Path) -> Path:
    """Write ``analysis.wav`` atomically, so a partial file never looks complete."""
    dst = job_dir / "analysis.wav"
    tmp = job_dir / "analysis.wav.part"
    try:
        run_cmd(analysis_wav_cmd(src, stream_index, tmp))
    except IngestError:
        tmp.unlink(missing_ok=True)
        raise
    tmp.replace(dst)
    return dst
