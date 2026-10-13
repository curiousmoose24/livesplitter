"""Export: cut from the original stream, tag, write cue sheet (task 09).

Everything is written to a hidden temporary folder next to the album's final place and
then renamed into it, so the library never sees a half-written album:

    output_dir/<Artist>/<YYYY-MM-DD> - <Venue>/<NN> - <Title>.<ext>
                                               cover.jpg, <album>.cue, plan.json
"""

from __future__ import annotations

import itertools
import logging
import math
import re
import shutil
import tempfile
import time
import uuid
from pathlib import Path

from concert_splitter import progress
from concert_splitter.config import Settings
from concert_splitter.export.cover import Cover, square_cover
from concert_splitter.export.cut import CutPlan, cut_tracks, plan_cut
from concert_splitter.export.layout import (
    UNKNOWN_ARTIST,
    Album,
    cue_sheet,
    exported,
    mbid_for,
    safe_name,
    track_name,
    unique_folder,
)
from concert_splitter.export.tags import TrackTags, write_tags
from concert_splitter.ingest.tools import IngestError
from concert_splitter.models import AudioAssets, SplitPlan

log = logging.getLogger(__name__)

PLAN_FILE = "plan.json"
COVER_FILE = "cover.jpg"
# An edited plan may end a little off the probed duration; more than this is an error.
END_TOLERANCE_S = 1.0


class ExportError(RuntimeError):
    """The plan could not be exported. Nothing was written to the library."""


def export(
    plan: SplitPlan, assets: AudioAssets, settings: Settings, replace: Path | None = None
) -> list[Path]:
    """Write the plan's tracks into the library; returns the track paths in order.

    ``replace``: where this job was exported before. A re-export after an edit replaces
    that album when it lands in the same place (also when it was a " (2)" copy).
    """
    t0 = time.perf_counter()
    check_plan(plan, assets.duration_s)
    album = _album(plan, assets)
    try:
        cut = plan_cut(assets.source_audio, assets.duration_s, settings.exact_lossy_cuts,
                       settings.export_format, settings.export_bitrate_kbps)  # fmt: skip
    except IngestError as e:
        raise ExportError(str(e)) from e

    artist_dir = settings.output_dir / safe_name(album.artist, UNKNOWN_ARTIST)
    artist_dir.mkdir(parents=True, exist_ok=True)
    target, overwrite = artist_dir / album.folder, settings.overwrite
    if replace is not None and replace.is_dir() and _same_album(replace, target):
        target, overwrite = replace, True
    # Hidden (Navidrome skips dot folders) and on the same filesystem: a rename moves it.
    tmp = Path(tempfile.mkdtemp(prefix=".cs-export-", dir=artist_dir))
    try:
        tmp.chmod(0o755)
        names, cut = _write_album(plan, assets, settings, album, cut, tmp)
        progress.step(f"Moving the album into {artist_dir.name}/")
        final = _move_into_place(tmp, target, overwrite)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    tracks = [final / n for n in names]
    log.info(
        "exported",
        extra={
            "job_id": plan.job_id,
            "album_dir": str(final),
            "tracks": len(tracks),
            "mode": cut.mode,
            "codec": cut.codec,
            "ext": cut.ext,
            "elapsed_s": round(time.perf_counter() - t0, 2),
        },
    )
    return tracks


def _album(plan: SplitPlan, assets: AudioAssets) -> Album:
    return Album.from_priors(plan.priors, fallback_title=assets.source_meta.get("title"))


def _same_album(previous: Path, target: Path) -> bool:
    """``previous`` is ``target`` or a `` (n)`` copy of it next to it."""
    if previous.parent != target.parent:
        return False
    return previous.name == target.name or bool(
        re.fullmatch(re.escape(target.name) + r" \(\d+\)", previous.name)
    )


def check_plan(plan: SplitPlan, duration_s: float) -> None:
    """Contiguous segments from 0 to (about) the end: a hand-edited plan may be broken."""
    segs = plan.segments
    if not segs:
        raise ExportError("the plan has no segments")
    if [s.index for s in segs] != list(range(len(segs))):
        raise ExportError("segment indexes are not 0..n-1 in order")
    if segs[0].start_s != 0.0:
        raise ExportError(f"the first segment starts at {segs[0].start_s}, not 0")
    for a, b in itertools.pairwise(segs):
        if not math.isclose(a.end_s, b.start_s, abs_tol=1e-6):
            raise ExportError(f"segments {a.index} and {b.index} are not contiguous")
    if abs(segs[-1].end_s - duration_s) > END_TOLERANCE_S:
        raise ExportError(f"the plan ends at {segs[-1].end_s}, the audio at {duration_s:.3f}")
    if all(s.skip for s in segs):
        raise ExportError("every track is deleted: nothing to export")


def _write_album(
    plan: SplitPlan,
    assets: AudioAssets,
    settings: Settings,
    album: Album,
    cut: CutPlan,
    folder: Path,
) -> tuple[list[str], CutPlan]:
    segs = plan.segments
    kept = exported(plan)
    number = {s.index: k for k, s in enumerate(kept, start=1)}
    # Every segment is cut (one pass over the source, gapless); deleted ones are dropped.
    outputs = [
        folder / (track_name(number[s.index], s.title, len(kept), cut.ext) if not s.skip
                  else f".deleted-{s.index}{cut.ext}")
        for s in segs
    ]  # fmt: skip
    how = "stream copy, no re-encode" if cut.mode == "copy" else f"encoding to {cut.encoder}"
    progress.step(f"Cutting {len(kept)} tracks from the source ({how})")
    try:
        cut = cut_tracks(assets.source_audio, cut, [s.start_s for s in segs[1:]],
                         outputs, segs[-1].end_s)  # fmt: skip
    except IngestError as e:
        raise ExportError(f"cutting failed: {e}") from e
    for s, out in zip(segs, outputs, strict=True):
        if s.skip:
            out.unlink(missing_ok=True)
    names = [out.name for s, out in zip(segs, outputs, strict=True) if not s.skip]

    cover = _cover(assets)
    mbids = mbid_for(plan)
    meta = assets.source_meta
    comment = meta.get("webpage_url") or Path(str(meta.get("source") or assets.source_audio)).name
    progress.step("Writing tags and cover art")
    for s, name in zip(kept, names, strict=True):
        progress.advance(number[s.index] - 1, len(kept), "tracks")
        tags = TrackTags(
            artist=album.artist,
            album=album.title,
            title=s.title,
            track=number[s.index],
            total=len(kept),
            genre=settings.export_genre,
            comment=comment,
            date=album.date,
            mbid=mbids.get(s.index),
        )
        write_tags(folder / name, tags, cover)
    if cover:
        (folder / COVER_FILE).write_bytes(cover.data)
    cue = cue_sheet(plan, album, assets.source_audio.name, settings.export_genre)
    (folder / f"{album.folder}.cue").write_text(cue, encoding="utf-8")
    (folder / PLAN_FILE).write_text(plan.model_dump_json(indent=2), encoding="utf-8")
    return names, cut


def _cover(assets: AudioAssets) -> Cover | None:
    """The source's thumbnail (YouTube, converted to JPEG at download) as square album
    art, if there is one."""
    path = assets.source_meta.get("thumbnail")
    if not path:
        return None
    try:
        return square_cover(Path(path))
    except OSError:
        log.warning("thumbnail unreadable, no cover art", extra={"path": path})
        return None


def _move_into_place(tmp: Path, final: Path, overwrite: bool) -> Path:
    """Rename the finished folder into place; never touch an existing album unless told."""
    if overwrite and final.exists():
        old = final.with_name(f".cs-replaced-{uuid.uuid4().hex[:8]}")
        final.rename(old)  # the swap: two renames, the old album removed afterwards
        tmp.rename(final)
        shutil.rmtree(old, ignore_errors=True)
        log.info("replaced existing album", extra={"album_dir": str(final)})
        return final
    final = unique_folder(final)
    tmp.rename(final)
    return final
