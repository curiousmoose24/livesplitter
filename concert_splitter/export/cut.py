"""Cutting the original audio stream into tracks with ffmpeg.

Two ways, both in a single ffmpeg pass over the source:

- **copy**: lossy sources (MP3, AAC, Opus, Vorbis) are stream-copied by the segment
  muxer. Every packet lands in exactly one track, so nothing is lost or doubled, and
  cuts fall on codec frames (within ~26 ms of the plan). No re-encode.
- **exact**: lossless sources (and lossy ones with ``exact_lossy_cuts``) are decoded,
  split at exact sample positions with ``atrim``, and encoded per track: FLAC for
  lossless, or the source codec at the source bitrate. Codecs without a taggable
  audio container (AC-3, DTS, ...) also go to FLAC: lossless from their decode.

``export_format`` other than "original" (and other than the source's codec) always cuts
exactly, encoding each track once in that format: that encode is the only one.

Positions are in samples counted from the first decoded sample (``asetpts=N/SR/TB``),
the same timeline as the analysis WAV, so a source that starts at a non-zero timestamp
or has timestamp gaps still cuts where the plan says.
"""

from __future__ import annotations

import itertools
import logging
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

from concert_splitter.ingest.tools import (
    IngestError,
    duration_of,
    pick_audio_stream,
    probe,
    run_cmd,
)

log = logging.getLogger(__name__)

# codec → (extension, segment muxer format, encoder for exact cuts)
LOSSY_FORMATS: dict[str, tuple[str, str, str]] = {
    "mp3": (".mp3", "mp3", "libmp3lame"),
    "aac": (".m4a", "ipod", "aac"),
    "opus": (".opus", "opus", "libopus"),
    "vorbis": (".ogg", "ogg", "libvorbis"),
}
DEFAULT_BITRATE = {"mp3": 192_000, "aac": 192_000, "opus": 128_000, "vorbis": 192_000}
MIN_COPY_TRACK_S = 0.1  # a few codec frames: anything shorter is cut exactly instead
FRAME_SAMPLES = 4096  # exact cuts re-chunk to this (FLAC's usual block size)
# A copy cuts by timestamps; if they disagree with the decoded length by more than this,
# the stream has gaps and only sample positions are trustworthy.
TIMELINE_TOLERANCE_S = 0.5

Mode = Literal["copy", "exact"]


@dataclass(frozen=True)
class CutPlan:
    """How the source gets cut: the mode, output extension and encoder settings."""

    mode: Mode
    ext: str
    stream_index: int
    sample_rate: int
    codec: str  # source codec
    encoder: str  # output encoder ("copy" for stream copy)
    bitrate: int | None = None
    segment_format: str | None = None


def plan_cut(
    source: Path,
    analysis_duration_s: float,
    exact_lossy: bool,
    fmt: str = "original",
    bitrate_kbps: int | None = None,
) -> CutPlan:
    """Choose copy or exact cutting for ``source``, into ``fmt`` (see ``ExportFormat``).

    ``bitrate_kbps`` applies to a lossy ``fmt`` that differs from the source's codec; the
    source's own codec is cut as it is (re-encoding it would only lose quality)."""
    info = probe(source)
    stream = pick_audio_stream(info)
    codec = stream.get("codec_name", "unknown")
    rate = int(stream.get("sample_rate") or 0)
    if rate <= 0:
        raise IngestError(f"no sample rate for the audio stream of {source}")
    index = int(stream["index"])
    if fmt == "flac" and codec != "flac":
        return CutPlan("exact", ".flac", index, rate, codec, "flac")
    if fmt in LOSSY_FORMATS and fmt != codec:
        ext, _, encoder = LOSSY_FORMATS[fmt]
        bitrate = bitrate_kbps * 1000 if bitrate_kbps else DEFAULT_BITRATE[fmt]
        return CutPlan("exact", ext, index, rate, codec, encoder, bitrate)
    if codec not in LOSSY_FORMATS:  # lossless, or lossy without a taggable container
        return CutPlan("exact", ".flac", index, rate, codec, "flac")
    ext, fmt, encoder = LOSSY_FORMATS[codec]
    bitrate = _bitrate(stream, info) or DEFAULT_BITRATE[codec]
    container_s = duration_of(info)
    gaps = container_s is not None and abs(container_s - analysis_duration_s) > TIMELINE_TOLERANCE_S
    if gaps and not exact_lossy:
        log.warning(
            "source timestamps disagree with its decoded length: cutting by samples",
            extra={"container_s": container_s, "decoded_s": analysis_duration_s},
        )
    if exact_lossy or gaps:
        return CutPlan("exact", ext, index, rate, codec, encoder, bitrate)
    return CutPlan("copy", ext, index, rate, codec, "copy", bitrate, fmt)


def _bitrate(stream: dict[str, Any], info: dict[str, Any]) -> int | None:
    for value in (stream.get("bit_rate"), info["format"].get("bit_rate")):
        try:
            if value is not None and int(value) > 0:
                return int(value)
        except ValueError:
            continue
    return None


def copy_cmd(source: Path, cut: CutPlan, cuts_s: list[float], pattern: Path) -> list[str]:
    """One pass of the segment muxer: tracks ``pattern % i``, split before each cut."""
    cmd = [
        "ffmpeg", "-nostdin", "-hide_banner", "-nostats", "-y", "-i", str(source),
        "-map", f"0:{cut.stream_index}", "-vn", "-sn", "-dn", "-c", "copy",
        "-map_metadata", "-1", "-map_chapters", "-1",
        "-f", "segment", "-segment_format", str(cut.segment_format), "-reset_timestamps", "1",
    ]  # fmt: skip
    if cuts_s:
        cmd += ["-segment_times", ",".join(f"{t:.6f}" for t in cuts_s)]
    return [*cmd, str(pattern)]


def exact_cmd(
    source: Path, cut: CutPlan, cuts_s: list[float], outputs: list[Path | None]
) -> list[str]:
    """Decode once, ``atrim`` at sample positions, encode every track (one output each).

    A ``None`` output (a track deleted in review) is not encoded at all."""
    if len(outputs) != len(cuts_s) + 1:
        raise ValueError(f"{len(outputs)} outputs for {len(cuts_s)} cuts")
    kept = [i for i, out in enumerate(outputs) if out is not None]
    if not kept:
        raise ValueError("no outputs to write")
    n = len(kept)
    edges = [0, *(round(t * cut.sample_rate) for t in cuts_s), None]

    def trim(i: int) -> str:
        end = f":end_sample={edges[i + 1]}" if edges[i + 1] is not None else ""
        # atrim's first frame is whatever is left of a decoded frame (can be a few
        # samples); FLAC sizes its blocks from the first frame and refuses < 16
        return (
            f"atrim=start_sample={edges[i]}{end},asetpts=PTS-STARTPTS,"
            f"asetnsamples=n={FRAME_SAMPLES}:p=0[o{i}]"
        )

    head = f"[0:{cut.stream_index}]asetpts=N/SR/TB"  # timeline = decoded sample count
    if n == 1:
        graph = f"{head},{trim(kept[0])}"
    else:
        labels = "".join(f"[a{i}]" for i in kept)
        graph = ";".join([f"{head},asplit={n}{labels}", *(f"[a{i}]{trim(i)}" for i in kept)])
    cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-nostats", "-y", "-i", str(source),
           "-filter_complex", graph]  # fmt: skip
    for i in kept:
        cmd += ["-map", f"[o{i}]", "-map_metadata", "-1", "-c:a", cut.encoder]
        if cut.encoder != "flac" and cut.bitrate:
            cmd += ["-b:a", str(cut.bitrate)]
        cmd.append(str(outputs[i]))
    return cmd


def cut_tracks(
    source: Path, cut: CutPlan, cuts_s: list[float], outputs: list[Path | None], duration_s: float
) -> CutPlan:
    """Write ``outputs`` (one per segment, in order; ``None``: deleted, not written) from
    ``source``; returns how it cut."""
    if cut.mode == "exact":
        run_cmd(exact_cmd(source, cut, cuts_s, outputs), progress_s=duration_s)
        return cut
    lengths = [b - a for a, b in itertools.pairwise([0.0, *cuts_s, duration_s])]
    if min(lengths) >= MIN_COPY_TRACK_S:
        # the segment muxer writes every part (copying a deleted one costs next to nothing)
        folder = next(out for out in outputs if out is not None).parent
        pattern = folder / f"part%04d{cut.ext}"
        run_cmd(copy_cmd(source, cut, cuts_s, pattern), progress_s=duration_s)
        parts = sorted(folder.glob(f"part[0-9][0-9][0-9][0-9]{cut.ext}"))
        if len(parts) == len(outputs):
            for part, out in zip(parts, outputs, strict=True):
                if out is None:
                    part.unlink()
                else:
                    part.rename(out)
            return cut
        for part in parts:
            part.unlink()
    # A track of a frame or less (a hand-edited plan): a copy can't make it.
    log.warning(
        "stream copy can't place every cut, re-encoding for exact cuts",
        extra={"shortest_s": round(min(lengths), 3)},
    )
    exact = replace(cut, mode="exact", encoder=LOSSY_FORMATS[cut.codec][2], segment_format=None)
    run_cmd(exact_cmd(source, exact, cuts_s, outputs), progress_s=duration_s)
    return exact
