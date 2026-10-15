"""Album art (the source's thumbnail, an album cover, an upload): black bars trimmed,
padded to a square, as JPEG. Or, the thumbnail as it is wide (``"thumbnail_wide"``): bars
trimmed, not padded.

YouTube thumbnails are 16:9, often with the video's own letterbox or pillarbox bars
baked in. Players show album art square and crop the middle, which on a stage shot cuts
off the people at the edges, so the picture is padded instead (black bands, nothing lost).
"""

from __future__ import annotations

import logging
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from livesplitter.ingest.tools import IngestError, probe

log = logging.getLogger(__name__)

# A row or column is part of a bar when nearly all of it (DARK_QUANTILE) is this dark.
# JPEG noise keeps real black a little above 0.
DARK_LEVEL = 40
DARK_QUANTILE = 0.99
# Bars are the video's padding, so they come in equal pairs. Edges this uneven are part
# of the picture (a dark stage), and are kept.
BAR_SKEW_PX = 4
BAR_SKEW_FRACTION = 0.02
MAX_BARS_FRACTION = 0.5  # of the width or height; more is a dark picture, not bars
JPEG_QUALITY = 2  # ffmpeg -q:v, 2 (best) .. 31
JPEG_MAGIC = b"\xff\xd8"  # anything else (a PNG, WebP upload) is re-encoded: covers are JPEG


@dataclass(frozen=True)
class Cover:
    data: bytes  # JPEG
    width: int  # 0: unknown
    height: int


@dataclass(frozen=True)
class Crop:
    x: int
    y: int
    width: int
    height: int


def _bars(dark: np.ndarray) -> tuple[int, int]:
    """Bar widths at the start and end of one axis: ``dark`` is per row or column.
    (0, 0) unless they look like padding: a matching pair, leaving most of the picture."""
    n = len(dark)
    start = n if dark.all() else int(np.argmin(dark))
    end = n if dark.all() else int(np.argmin(dark[::-1]))
    if start == 0 or end == 0:  # one-sided: the picture's own dark edge
        return 0, 0
    if abs(start - end) > max(BAR_SKEW_PX, BAR_SKEW_FRACTION * n):
        return 0, 0
    if start + end > MAX_BARS_FRACTION * n:
        return 0, 0
    return start, end


def picture_area(gray: np.ndarray) -> Crop:
    """The part of a greyscale image (rows x columns) inside its black bars."""
    h, w = gray.shape
    dark_rows = np.quantile(gray, DARK_QUANTILE, axis=1) <= DARK_LEVEL
    dark_cols = np.quantile(gray, DARK_QUANTILE, axis=0) <= DARK_LEVEL
    top, bottom = _bars(dark_rows)
    left, right = _bars(dark_cols)
    return Crop(x=left, y=top, width=w - left - right, height=h - top - bottom)


def _ffmpeg(*args: str) -> bytes:
    cmd = ["ffmpeg", "-nostdin", "-v", "error", *args]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=60, check=False)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise IngestError(f"ffmpeg failed: {e}") from e
    if proc.returncode != 0:
        raise IngestError(f"ffmpeg failed: {proc.stderr.decode(errors='replace').strip()}")
    return proc.stdout


def square_cover(path: Path) -> Cover:
    """The image at ``path`` as square album art. If it can't be read as an image, its
    bytes as they are (the export embeds them as before)."""
    return make_cover(path, square=True)


def make_cover(path: Path, *, square: bool) -> Cover:
    """The image at ``path`` as album art: its black bars trimmed and, if ``square``, padded
    to a square (else its own shape, e.g. a thumbnail's 16:9). If it can't be read as an
    image, its bytes as they are (the export embeds them as before)."""
    data = path.read_bytes()
    try:
        stream = next(s for s in probe(path)["streams"] if s.get("codec_type") == "video")
        w, h = int(stream["width"]), int(stream["height"])
        raw = _ffmpeg("-i", str(path), "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "gray", "-")
        gray = np.frombuffer(raw, dtype=np.uint8)[: w * h].reshape(h, w)
    except (IngestError, StopIteration, KeyError, ValueError) as e:
        log.warning("thumbnail not decodable, cover used as is", extra={"error": str(e)})
        return Cover(data, 0, 0)

    area = picture_area(gray)
    whole = area == Crop(0, 0, w, h)
    if whole and (w == h or not square) and data.startswith(JPEG_MAGIC):
        return Cover(data, w, h)  # nothing to trim or pad, a JPEG already: kept as it is
    out_w, out_h = (max(area.width, area.height),) * 2 if square else (area.width, area.height)
    vf = f"crop={area.width}:{area.height}:{area.x}:{area.y}"
    if square:
        vf += f",pad={out_w}:{out_h}:(ow-iw)/2:(oh-ih)/2:color=black"
    try:
        out = _ffmpeg("-i", str(path), "-vf", vf, "-frames:v", "1",
                      "-q:v", str(JPEG_QUALITY), "-f", "mjpeg", "-")  # fmt: skip
    except IngestError as e:
        log.warning("cover not made, used as is", extra={"error": str(e)})
        return Cover(data, w, h)
    log.info(
        "cover squared" if square else "cover trimmed",
        extra={"size": [w, h], "picture": [area.x, area.y, area.width, area.height],
               "out": [out_w, out_h]},
    )  # fmt: skip
    return Cover(out, out_w, out_h)
