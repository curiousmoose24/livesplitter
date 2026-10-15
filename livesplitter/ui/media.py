"""What the review page plays and draws: a small preview MP3 and precomputed peaks.

Both come from the job's analysis WAV (not the source: nothing here touches the
recording) and are made once per job, in its work folder. A 3-hour show is
a ~60 MB preview and a ~200 KB gzipped peaks file, so the page loads instantly
instead of decoding the whole show in the browser.
"""

from __future__ import annotations

import gzip
import json
import logging
import threading
import time
import wave
from collections import defaultdict
from pathlib import Path

import numpy as np

from livesplitter import progress
from livesplitter.ingest.tools import run_cmd
from livesplitter.models import AudioAssets

log = logging.getLogger(__name__)

PREVIEW_FILE = "preview.mp3"
COVER_PREVIEW = "cover-preview"  # cover-preview-<which>.jpg: a cover squared as export does
PEAKS_FILE = "peaks.json.gz"
PREVIEW_BITRATE = "48k"  # mono speech/music check, not listening
PEAKS_PER_S = 20  # zoomed in to ~200 px/s this still looks smooth
PEAK_SCALE = 100  # peaks are stored as 0..100 integers (a third of the size of floats)

_locks: defaultdict[Path, threading.Lock] = defaultdict(threading.Lock)
_locks_guard = threading.Lock()


def _lock_for(path: Path) -> threading.Lock:
    """One lock per file: two page loads must not encode the same preview twice."""
    with _locks_guard:
        return _locks[path]


def _stale(made: Path, wav: Path) -> bool:
    """Missing, or older than the analysis WAV (a new ingest rewrote it)."""
    try:
        return made.stat().st_mtime_ns < wav.stat().st_mtime_ns
    except FileNotFoundError:
        return True


def preview_cmd(wav: Path, dst: Path) -> list[str]:
    return [
        "ffmpeg", "-nostdin", "-hide_banner", "-nostats", "-y", "-i", str(wav),
        "-ac", "1", "-c:a", "libmp3lame", "-b:a", PREVIEW_BITRATE,
        "-map_metadata", "-1", "-f", "mp3", str(dst),
    ]  # fmt: skip


def preview(assets: AudioAssets, folder: Path) -> Path:
    """The preview MP3 in ``folder`` (the job's work folder), encoded on first use."""
    dst = folder / PREVIEW_FILE
    dst.parent.mkdir(parents=True, exist_ok=True)
    with _lock_for(dst):
        if _stale(dst, assets.analysis_wav):
            t0 = time.perf_counter()
            tmp = dst.with_name(f"{dst.name}.part")
            try:
                run_cmd(preview_cmd(assets.analysis_wav, tmp), progress_s=assets.duration_s)
            except BaseException:
                tmp.unlink(missing_ok=True)
                raise
            tmp.replace(dst)
            log.info(
                "preview encoded",
                extra={"path": str(dst), "elapsed_s": round(time.perf_counter() - t0, 2)},
            )
    return dst


def compute_peaks(wav: Path, per_s: int = PEAKS_PER_S) -> tuple[list[int], float]:
    """Max |sample| per bucket, scaled to 0..PEAK_SCALE; and the duration in seconds.

    Streams the file: a 3-hour analysis WAV is ~480 MB.
    """
    with wave.open(str(wav), "rb") as w:
        if w.getsampwidth() != 2 or w.getnchannels() != 1:
            raise ValueError(f"{wav}: expected mono 16-bit PCM")
        rate, total = w.getframerate(), w.getnframes()
        bucket = max(1, round(rate / per_s))
        chunk = bucket * 4096
        out: list[np.ndarray] = []
        while frames := w.readframes(chunk):
            x = np.abs(np.frombuffer(frames, dtype="<i2").astype(np.int32))
            n = -(-len(x) // bucket)  # the last bucket may be short
            padded = np.zeros(n * bucket, dtype=np.int32)
            padded[: len(x)] = x
            out.append(padded.reshape(n, bucket).max(axis=1))
    peaks = np.concatenate(out) if out else np.zeros(0, dtype=np.int32)
    scaled = np.minimum(np.rint(peaks * (PEAK_SCALE / 32767)), PEAK_SCALE).astype(int)
    return scaled.tolist(), total / rate


def peaks_gz(assets: AudioAssets, folder: Path) -> bytes:
    """Gzipped JSON ``{"duration", "scale", "peaks"}`` kept in ``folder``, made on first use."""
    dst = folder / PEAKS_FILE
    dst.parent.mkdir(parents=True, exist_ok=True)
    with _lock_for(dst):
        if _stale(dst, assets.analysis_wav):
            t0 = time.perf_counter()
            peaks, duration = compute_peaks(assets.analysis_wav)
            body = json.dumps(
                {"duration": duration, "scale": PEAK_SCALE, "peaks": peaks}, separators=(",", ":")
            ).encode()
            tmp = dst.with_name(f"{dst.name}.part")
            tmp.write_bytes(gzip.compress(body, compresslevel=6, mtime=0))
            tmp.replace(dst)
            log.info(
                "peaks computed",
                extra={"path": str(dst), "peaks": len(peaks),
                       "elapsed_s": round(time.perf_counter() - t0, 2)},
            )  # fmt: skip
        return dst.read_bytes()


def cover_preview(source: Path, folder: Path, which: str) -> Path:
    """``source`` as export embeds it (bars trimmed, padded square; ``thumbnail_wide``:
    not padded), kept in ``folder`` and made again only when ``source`` changes (ffmpeg
    takes a moment)."""
    from livesplitter.export.cover import make_cover

    made = folder / f"{COVER_PREVIEW}-{which}.jpg"
    with _lock_for(made):
        if not made.is_file() or made.stat().st_mtime_ns < source.stat().st_mtime_ns:
            tmp = made.with_name(f"{made.name}.part")
            tmp.write_bytes(make_cover(source, square=which != "thumbnail_wide").data)
            tmp.replace(made)
    return made


def prepare(assets: AudioAssets, folder: Path) -> None:
    """Make them ahead of review (the worker calls this after analysis): the waveform, the
    preview MP3, and the thumbnail as the job list's background shows it."""
    progress.step("Computing the waveform")
    peaks_gz(assets, folder)
    progress.step("Encoding the small MP3 the review player streams")
    preview(assets, folder)
    thumb = assets.source_meta.get("thumbnail")
    if thumb and Path(thumb).is_file():
        cover_preview(Path(thumb), folder, "thumbnail")
