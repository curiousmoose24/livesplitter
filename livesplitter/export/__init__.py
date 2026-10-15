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

from livesplitter import progress
from livesplitter.config import Settings
from livesplitter.export.cover import Cover, make_cover
from livesplitter.export.cut import CutPlan, cut_tracks, plan_cut
from livesplitter.export.layout import (
    UNKNOWN_ARTIST,
    Album,
    as_exported,
    cue_sheet,
    exported,
    mbid_for,
    safe_name,
    track_name,
    unique_folder,
)
from livesplitter.export.tags import TrackTags, write_tags
from livesplitter.ingest.tools import IngestError
from livesplitter.models import AudioAssets, SplitPlan

log = logging.getLogger(__name__)

PLAN_FILE = "plan.json"
COVER_FILE = "cover.jpg"
# In the job's work folder (next to the analysis WAV): the covers chosen in review.
COVER_ALBUM = "cover-album"  # .jpg / .png, from the Cover Art Archive
COVER_ALBUM_INFO = "cover-album.json"  # which album it is (priors.coverart.AlbumCover)
COVER_UPLOAD = "cover-file"  # .jpg / .png / .webp ..., uploaded by the user
# An edited plan may end a little off the probed duration; more than this is an error.
END_TOLERANCE_S = 1.0


class ExportError(RuntimeError):
    """The plan could not be exported. Nothing was written to the library."""


def album_parent(settings: Settings, artist: str) -> Path:
    """The folder albums of ``artist`` go in: ``output_dir/<Artist>``, or with
    ``live_folder`` ``output_dir/<Artist>/<live_folder_name>``."""
    parent = settings.output_dir / safe_name(artist, UNKNOWN_ARTIST)
    return parent / safe_name(settings.live_folder_name, "Live") if settings.live_folder else parent


def export(
    plan: SplitPlan,
    assets: AudioAssets,
    settings: Settings,
    replace: Path | None = None,
    into: Path | None = None,
) -> list[Path]:
    """Write the plan's tracks into the library; returns the track paths in order.

    ``replace``: where this job was exported before. A re-export after an edit replaces
    that album when it lands in the same place (also when it was a " (2)" copy).
    ``into``: the folder the album goes in, instead of ``album_parent`` (``cs resplit``: where
    it is now).
    """
    t0 = time.perf_counter()
    check_plan(plan, assets.duration_s)
    saved, plan = plan, as_exported(plan)  # talk in songs: merged into them (plan.json: as is)
    album = _album(plan, assets)
    try:
        cut = plan_cut(assets.source_audio, assets.duration_s, settings.exact_lossy_cuts,
                       settings.export_format, settings.export_bitrate_kbps)  # fmt: skip
    except IngestError as e:
        raise ExportError(str(e)) from e

    artist_dir = into or album_parent(settings, album.artist)
    artist_dir.mkdir(parents=True, exist_ok=True)
    target, overwrite = destination(artist_dir / album.folder, replace, settings.overwrite)
    # Hidden (Navidrome skips dot folders) and on the same filesystem: a rename moves it.
    tmp = Path(tempfile.mkdtemp(prefix=".cs-export-", dir=artist_dir))
    try:
        tmp.chmod(0o755)
        names, cut = _write_album(plan, assets, settings, album, cut, tmp, saved)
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


def destination(target: Path, previous: Path | None, overwrite: bool) -> tuple[Path, bool]:
    """Where export puts an album meant for ``target``, and whether it replaces what is
    there: this job's earlier export of it (``previous``, also a " (2)" copy), or anything
    with ``overwrite``. Otherwise a folder that is taken gets " (2)" (``unique_folder``)."""
    if previous is not None and previous.is_dir() and _same_album(previous, target):
        return previous, True
    if overwrite and target.exists():
        return target, True
    return unique_folder(target), False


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
    saved: SplitPlan | None = None,
) -> tuple[list[str], CutPlan]:
    segs = plan.segments
    kept = exported(plan)
    number = {s.index: k for k, s in enumerate(kept, start=1)}
    # One pass over the source, cut at every segment (gapless); deleted ones aren't written.
    outputs = [
        None if s.skip else folder / track_name(number[s.index], s.title, len(kept), cut.ext)
        for s in segs
    ]
    how = "stream copy, no re-encode" if cut.mode == "copy" else f"encoding to {cut.encoder}"
    progress.step(f"Cutting {len(kept)} tracks from the source ({how})")
    try:
        cut = cut_tracks(assets.source_audio, cut, [s.start_s for s in segs[1:]],
                         outputs, segs[-1].end_s)  # fmt: skip
    except IngestError as e:
        raise ExportError(f"cutting failed: {e}") from e
    names = [out.name for out in outputs if out is not None]

    cover = _cover(plan, assets)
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
    # the plan as edited: re-split, it gives the same tracks, and the talk can still go back
    (folder / PLAN_FILE).write_text((saved or plan).model_dump_json(indent=2), encoding="utf-8")
    return names, cut


def stored_cover(job_dir: Path, stem: str) -> Path | None:
    """The cover saved as ``stem.<ext>`` in the job's work folder, if any."""
    found = sorted(p for p in job_dir.glob(f"{stem}.*") if p.suffix not in (".json", ".part"))
    return found[0] if found else None


def cover_source(plan: SplitPlan, assets: AudioAssets) -> Path | None:
    """The picture the plan's cover choice means (see ``models.CoverChoice``).

    An album cover or upload that isn't there (chosen through the API without fetching
    it, or the work folder was cleaned) falls back to the thumbnail, with a warning.
    """
    thumbnail = assets.source_meta.get("thumbnail")
    if plan.cover == "none":
        return None
    if plan.cover in ("album", "file"):
        stem = COVER_ALBUM if plan.cover == "album" else COVER_UPLOAD
        if (path := stored_cover(assets.analysis_wav.parent, stem)) is not None:
            return path
        log.warning("chosen cover art is missing, using the thumbnail",
                    extra={"cover": plan.cover, "job_id": plan.job_id})  # fmt: skip
    return Path(thumbnail) if thumbnail else None


def _cover(plan: SplitPlan, assets: AudioAssets) -> Cover | None:
    """The chosen cover art (default: the source's thumbnail, YouTube's converted to JPEG
    at download) as square album art (``"thumbnail_wide"``: as wide as it is), if any."""
    path = cover_source(plan, assets)
    if path is None:
        return None
    try:
        return make_cover(path, square=plan.cover != "thumbnail_wide")
    except OSError:
        log.warning("cover art unreadable, no cover art", extra={"path": str(path)})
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
