"""Wrappers around external commands (ffmpeg / ffprobe) and their command lines.

Every subprocess goes through ``run_cmd`` so failures surface as ``IngestError``
with stderr attached. Command builders are pure so they can be unit-tested.
"""

from __future__ import annotations

import json
import logging
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from concert_splitter import progress

log = logging.getLogger(__name__)

ANALYSIS_SAMPLE_RATE = 22050

# ffprobe codec_name → container extension that holds the stream without re-encoding.
_CODEC_CONTAINERS = {
    "aac": ".m4a",
    "alac": ".m4a",
    "opus": ".opus",
    "vorbis": ".ogg",
    "flac": ".flac",
    "mp3": ".mp3",
}
_LOSSLESS_CODECS = {"flac", "alac", "wavpack", "ape", "tta", "truehd", "mlp"}
# Lossless codecs with no taggable audio-only container: extracted straight to FLAC.
# Lossless → lossless, so this is not a lossy re-encode.
_TO_FLAC_CODECS = {"wavpack", "ape", "tta", "truehd", "mlp"}


class IngestError(RuntimeError):
    """An ingest step failed. The message carries the external tool's stderr."""


def run_cmd(
    args: list[str], timeout: float | None = None, progress_s: float | None = None
) -> subprocess.CompletedProcess[str]:
    """Run a command; ``progress_s``: an ffmpeg command over that much audio, reported live."""
    log.debug("run", extra={"cmd": args})
    tracker = progress.current()
    if progress_s and tracker is not None and args[0] == "ffmpeg":
        return _run_ffmpeg_tracked(args, progress_s, tracker)
    try:
        # Tags in arbitrary encodings show up in ffmpeg's stderr: never fail on decoding them.
        proc = subprocess.run(
            args,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
    except FileNotFoundError as e:
        raise IngestError(f"{args[0]} not found on PATH") from e
    except subprocess.TimeoutExpired as e:
        raise IngestError(f"{args[0]} timed out after {timeout}s") from e
    if proc.returncode != 0:
        stderr = (proc.stderr or "").strip()
        raise IngestError(f"{args[0]} exited with {proc.returncode}: {stderr[-2000:]}")
    return proc


def _run_ffmpeg_tracked(
    args: list[str], total_s: float, tracker: progress.Tracker
) -> subprocess.CompletedProcess[str]:
    """``ffmpeg -progress pipe:1``: its position, read line by line, goes to ``tracker``.

    Only for commands whose stdout carries no data; stderr goes to a temp file, so a
    chatty ffmpeg can't block on a full pipe.
    """
    cmd = [args[0], "-progress", "pipe:1", *args[1:]]
    with tempfile.TemporaryFile("w+", encoding="utf-8", errors="replace") as err:
        try:
            proc = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=err, encoding="utf-8", errors="replace"
            )
        except FileNotFoundError as e:
            raise IngestError(f"{args[0]} not found on PATH") from e
        assert proc.stdout is not None
        for line in proc.stdout:
            key, _, value = line.strip().partition("=")
            if key == "out_time_us" and value.isdigit():  # "N/A" before the first frame
                tracker.advance(round(min(int(value) / 1e6, total_s), 1), round(total_s, 1), "s")
        returncode = proc.wait()
        err.seek(0)
        stderr = err.read()
    if returncode != 0:
        raise IngestError(f"{args[0]} exited with {returncode}: {stderr.strip()[-2000:]}")
    return subprocess.CompletedProcess(args, returncode, "", stderr)


def ffprobe_cmd(path: Path) -> list[str]:
    return [
        "ffprobe", "-v", "error", "-print_format", "json",
        "-show_format", "-show_streams", "-show_chapters",
        str(path),
    ]  # fmt: skip


def probe(path: Path) -> dict[str, Any]:
    """ffprobe ``path`` → parsed JSON with ``format``, ``streams`` and ``chapters``."""
    proc = run_cmd(ffprobe_cmd(path))
    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError as e:
        raise IngestError(f"ffprobe returned invalid JSON for {path}") from e
    data.setdefault("streams", [])
    data.setdefault("chapters", [])
    data.setdefault("format", {})
    return data


def audio_streams(info: dict[str, Any]) -> list[dict[str, Any]]:
    return [s for s in info["streams"] if s.get("codec_type") == "audio"]


def has_video_stream(info: dict[str, Any]) -> bool:
    """True for real video. Embedded cover art (``attached_pic``) does not count."""
    return any(
        s.get("codec_type") == "video" and not s.get("disposition", {}).get("attached_pic")
        for s in info["streams"]
    )


def pick_audio_stream(info: dict[str, Any]) -> dict[str, Any]:
    """Best audio stream: lossless first, then the default track, then bitrate and channels."""
    streams = audio_streams(info)
    if not streams:
        raise IngestError("no audio stream found")

    def score(s: dict[str, Any]) -> tuple[int, int, int, int]:
        return (
            s.get("codec_name") in _LOSSLESS_CODECS,
            int(s.get("disposition", {}).get("default", 0)),
            int(s.get("bit_rate") or 0),
            int(s.get("channels") or 0),
        )

    return max(streams, key=score)


def duration_of(info: dict[str, Any]) -> float | None:
    for value in (
        info["format"].get("duration"),
        *(s.get("duration") for s in audio_streams(info)),
    ):
        try:
            if value is not None and float(value) > 0:
                return float(value)
        except ValueError:
            continue
    return None


def container_for_codec(codec: str) -> str:
    return _CODEC_CONTAINERS.get(codec, ".mka")


def extract_as_flac(codec: str) -> bool:
    """PCM and exotic lossless codecs go to FLAC: lossless, and taggable at export."""
    return codec.startswith("pcm_") or codec in _TO_FLAC_CODECS


def extract_copy_cmd(src: Path, stream_index: int, dst: Path) -> list[str]:
    """Stream-copy one audio stream out of a (video) container, no re-encode."""
    return [
        "ffmpeg", "-nostdin", "-hide_banner", "-nostats", "-y", "-i", str(src),
        "-map", f"0:{stream_index}", "-vn", "-sn", "-dn",
        "-c:a", "copy", "-map_metadata", "0",
        str(dst),
    ]  # fmt: skip


def extract_flac_cmd(src: Path, stream_index: int, dst: Path) -> list[str]:
    """Fallback when stream copy fails: lossless transcode to FLAC."""
    return [
        "ffmpeg", "-nostdin", "-hide_banner", "-nostats", "-y", "-i", str(src),
        "-map", f"0:{stream_index}", "-vn", "-sn", "-dn",
        "-c:a", "flac", "-map_metadata", "0",
        str(dst),
    ]  # fmt: skip


def analysis_wav_cmd(src: Path, stream_index: int, dst: Path) -> list[str]:
    """Mono, 22050 Hz, 16-bit PCM WAV for analysis. The only place we resample."""
    return [
        "ffmpeg", "-nostdin", "-hide_banner", "-nostats", "-y", "-i", str(src),
        "-map", f"0:{stream_index}", "-vn", "-sn", "-dn",
        "-ac", "1", "-ar", str(ANALYSIS_SAMPLE_RATE), "-c:a", "pcm_s16le",
        "-map_metadata", "-1", "-f", "wav",
        str(dst),
    ]  # fmt: skip


def decode_pcm_cmd(src: Path, sample_rate: int) -> list[str]:
    """Decode to mono float32 PCM on stdout (analysis only; nothing is written)."""
    return [
        "ffmpeg", "-nostdin", "-hide_banner", "-nostats", "-loglevel", "error",
        "-i", str(src), "-map", "0:a:0", "-vn", "-sn", "-dn",
        "-ac", "1", "-ar", str(sample_rate), "-f", "f32le", "-",
    ]  # fmt: skip


def silencedetect_cmd(src: Path, threshold_db: float, min_s: float) -> list[str]:
    """Run ``silencedetect`` over the first audio stream; results are on stderr."""
    return [
        "ffmpeg", "-nostdin", "-hide_banner", "-nostats", "-loglevel", "info",
        "-i", str(src), "-map", "0:a:0", "-vn", "-sn", "-dn",
        "-af", f"silencedetect=noise={threshold_db:g}dB:d={min_s:g}", "-f", "null", "-",
    ]  # fmt: skip
