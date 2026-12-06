"""The ``cs`` command: split inline, re-split an exported album, or run the service."""

from __future__ import annotations

import datetime as dt
import json
import logging
import re
from pathlib import Path
from typing import Annotated

import typer

from livesplitter import pipeline
from livesplitter.config import Settings
from livesplitter.decide.segments import APPLAUSE_TITLE, BANTER_TITLE, INTRO_TITLE, OUTRO_TITLE
from livesplitter.export import PLAN_FILE
from livesplitter.ingest.detect import detect_kind, is_url
from livesplitter.ingest.tools import IngestError, duration_of, probe
from livesplitter.log import setup_logging
from livesplitter.models import (
    AudioAssets,
    Job,
    JobOverrides,
    Priors,
    Segment,
    SegmentKind,
    SplitPlan,
)
from livesplitter.service import prefs
from livesplitter.service.store import JobStore
from livesplitter.service.watch import DONE_DIR, FAILED_DIR
from livesplitter.service.worker import confident_enough
from livesplitter.signals import device as dev

app = typer.Typer(help="Split concert recordings into tagged songs.", no_args_is_help=True)
log = logging.getLogger(__name__)


def _settings(out: Path | None = None) -> Settings:
    settings = prefs.apply_saved(Settings())  # the UI's auto-export threshold applies here too
    return settings.model_copy(update={"output_dir": out}) if out else settings


def _print_plan(plan: SplitPlan) -> None:
    for s in plan.segments:
        flag = "" if s.confidence >= 0.5 else "  <- check"
        typer.echo(
            f"{s.index + 1:>3}  {_clock(s.start_s)}-{_clock(s.end_s)}  {s.kind:<6}  "
            f"{s.confidence:4.2f}  {s.title}{flag}"
        )


def _clock(seconds: float) -> str:
    m, s = divmod(round(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02d}:{s:02d}"


@app.command()
def split(
    source: Annotated[str, typer.Argument(help="URL, audio file or video file")],
    artist: Annotated[str | None, typer.Option(help="album artist")] = None,
    date: Annotated[str | None, typer.Option(help="concert date, YYYY-MM-DD")] = None,
    venue: Annotated[str | None, typer.Option()] = None,
    city: Annotated[str | None, typer.Option()] = None,
    auto: Annotated[bool, typer.Option("--auto", help="export without review")] = False,
    out: Annotated[Path | None, typer.Option(help="library folder (default: output_dir)")] = None,
) -> None:
    """Analyze SOURCE inline (no service) and export it if confident, or with --auto."""
    setup_logging()
    settings = _settings(out)
    if not is_url(source):
        source = str(Path(source).expanduser().resolve())
    try:
        kind = detect_kind(source)
        when = dt.date.fromisoformat(date) if date else None
    except (IngestError, ValueError) as e:
        raise typer.BadParameter(str(e)) from e
    overrides = JobOverrides(artist=artist, date=when, venue=venue, city=city)
    job = Job(source=source, kind=kind, overrides=overrides)
    plan, assets = pipeline.analyze(job, settings)
    _print_plan(plan)
    if auto or confident_enough(plan, settings.auto_export_min_confidence):
        for track in pipeline.export(plan, assets, settings):
            typer.echo(str(track))
        return
    saved = settings.work_dir / job.id / PLAN_FILE
    saved.parent.mkdir(parents=True, exist_ok=True)
    saved.write_text(plan.model_dump_json(indent=2), encoding="utf-8")
    typer.echo(
        f"\nNot exported (review needed). Plan saved to {saved}.\n"
        "Re-run with --auto to export as is, or use `cs serve` and review it there."
    )


@app.command()
def resplit(
    album_dir: Annotated[Path, typer.Argument(help="an exported album folder")],
    source: Annotated[Path | None, typer.Option(help="the original recording")] = None,
) -> None:
    """Re-export an album from its plan.json (or .cue), e.g. after editing titles or cuts."""
    setup_logging()
    settings = _settings()  # the export format chosen in the UI applies here too
    album_dir = album_dir.expanduser().resolve()
    plan_file = album_dir / PLAN_FILE
    cues = sorted(album_dir.glob("*.cue"))
    if plan_file.is_file():
        plan = SplitPlan.model_validate_json(plan_file.read_text(encoding="utf-8"))
        cue_name = _cue_file_name(cues[0]) if cues else None
    elif cues:
        plan, cue_name = None, _cue_file_name(cues[0])
    else:
        raise typer.BadParameter(f"no {PLAN_FILE} or .cue file in {album_dir}")

    assets = _find_source(plan.job_id if plan else None, cue_name, source, settings)
    if plan is None:
        plan = plan_from_cue(cues[0].read_text(encoding="utf-8"), assets.duration_s)
    # The album goes back where it was (<library>/<Artist>/<album>, or under a live folder).
    # It replaces this folder (a " (2)" copy too), never another album that has the name
    # the plan now gives.
    # The album's own cover.jpg is the art chosen at export, whatever it came from (the
    # job's work folder may be gone). No cover.jpg: the album had none.
    cover = album_dir / "cover.jpg"
    if cover.is_file():
        assets = assets.model_copy(
            update={"source_meta": {**assets.source_meta, "thumbnail": str(cover)}}
        )
        plan = plan.model_copy(update={"cover": "thumbnail"})
    elif plan.cover is not None:
        plan = plan.model_copy(update={"cover": "none"})
    for track in pipeline.export(plan, assets, settings, replace=album_dir, into=album_dir.parent):
        typer.echo(str(track))


@app.command()
def serve(
    host: Annotated[str | None, typer.Option(help="default: api_host")] = None,
    port: Annotated[int | None, typer.Option(help="default: api_port")] = None,
) -> None:
    """Run the worker, the watch folder and the API."""
    import uvicorn

    from livesplitter.service.api import create_app

    setup_logging()
    settings = Settings()
    try:  # "device=cuda" (or why not) in the log at every start
        log.info("compute", extra=dev.report(settings.device))
    except Exception:
        log.exception("could not check the compute device")
    uvicorn.run(
        create_app(settings),
        host=host or settings.api_host,
        port=port or settings.api_port,
        log_config=None,  # keep the JSON logging
    )


@app.command()
def check(
    build: Annotated[
        bool, typer.Option("--build", help="no GPU here: check the compiled architectures only")
    ] = False,
) -> None:
    """Check that torch (and faster-whisper) can run on the GTX 1080 (sm_61).

    Prints a JSON report. Fails when the build has no sm_61 kernels (``--build``), or
    when a GPU is present but can't be used.
    """
    if build:  # at image build time: no GPU, no settings
        archs = dev.build_archs()
        info: dict[str, object] = {
            "torch_archs": archs,
            "runs_on_sm_61": dev.runs_on(archs, dev.PASCAL),
        }
        try:
            import ctranslate2

            info["ctranslate2"] = ctranslate2.__version__
        except ImportError:
            info["ctranslate2"] = None
        ok = bool(info["runs_on_sm_61"])
    else:
        info = dev.report(Settings().device)
        gpu = info["cuda_problem"] != dev.NO_DEVICE
        ok = info["cuda_problem"] in (None, dev.NO_DEVICE) and not (
            gpu and info.get("ctranslate2") and info.get("whisper_problem")
        )
    typer.echo(json.dumps(info, indent=2))
    if not ok:
        raise typer.Exit(1)


# --- resplit helpers ---------------------------------------------------------------------


def _cue_file_name(cue: Path) -> str | None:
    m = re.search(r'^FILE\s+"([^"]+)"', cue.read_text(encoding="utf-8"), re.MULTILINE)
    return m.group(1) if m else None


def _find_source(
    job_id: str | None, cue_name: str | None, given: Path | None, settings: Settings
) -> AudioAssets:
    """The original recording: --source, the job store, or the input folders by name."""
    meta: dict[str, object] = {}
    duration: float | None = None
    path: Path | None = given.expanduser().resolve() if given else None
    if path is None and job_id:
        db = settings.config_dir / "jobs.db"
        record = JobStore(db).get(job_id) if db.is_file() else None
        if record and record.assets:
            meta = dict(record.assets.source_meta)
            if record.assets.source_audio.is_file():
                path = record.assets.source_audio
                # the decoded length the plan was made on: container durations can be
                # minutes off (VBR MP3 without a Xing header)
                duration = record.assets.duration_s
    if path is None and cue_name:
        for folder in (settings.input_dir, settings.input_dir / DONE_DIR,
                       settings.input_dir / FAILED_DIR):  # fmt: skip
            if (folder / cue_name).is_file():
                path = folder / cue_name
                break
    if path is None or not path.is_file():
        raise typer.BadParameter("the original recording was not found: pass --source")
    duration = duration or duration_of(probe(path))
    if duration is None:
        raise typer.BadParameter(f"could not read the duration of {path}")
    meta.setdefault("source", str(path))
    return AudioAssets(
        analysis_wav=path, source_audio=path, source_codec="", duration_s=duration,
        source_meta=meta,
    )  # fmt: skip


_CUE_INDEX = re.compile(r"^\s*INDEX\s+(00|01)\s+(\d+):(\d{2}):(\d{2})\s*$")
# what export writes after the last track when the end of the recording was deleted
_CUE_DELETED = re.compile(r"^\s*REM\s+DELETED_FROM\s+(\d+):(\d{2}):(\d{2})\s*$")
_CUE_FIELD = re.compile(r'^\s*(TITLE|PERFORMER|REM DATE|REM VENUE|REM CITY)\s+"?(.*?)"?\s*$')
_ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _intro_of(title: str, venue: str, city: str) -> str | None:
    """The intro an exported album's title starts with: "Live at" in "Live at <venue>" (or
    "<city>"), whatever the words were (the user's own too). None: the title is the place."""
    for place in (venue, city):
        if place and title.endswith(f" {place}") and (intro := title[: -len(place) - 1].strip()):
            return intro if len(intro) <= 40 else None
    return None


def plan_from_cue(text: str, duration_s: float) -> SplitPlan:
    """A plan from one of our cue sheets (the album's metadata and track starts)."""
    album: dict[str, str] = {}
    tracks: list[dict[str, object]] = []
    deleted_from: float | None = None
    for line in text.splitlines():
        if m := _CUE_DELETED.match(line):
            mm, ss, ff = (int(x) for x in m.groups())
            deleted_from = mm * 60 + ss + ff / 75
        elif line.strip().startswith("TRACK"):
            tracks.append({})
        elif m := _CUE_INDEX.match(line):
            mm, ss, ff = (int(x) for x in m.groups()[1:])
            if tracks:  # INDEX 00: a pregap, the stretch deleted before this track
                tracks[-1]["start" if m.group(1) == "01" else "pregap"] = mm * 60 + ss + ff / 75
        elif m := _CUE_FIELD.match(line):
            (tracks[-1] if tracks else album).setdefault(m.group(1), m.group(2))
    if not tracks or any("start" not in t for t in tracks):
        raise typer.BadParameter("the cue sheet has no usable tracks")
    starts = [float(t["start"]) for t in tracks]  # type: ignore[arg-type]
    if deleted_from is not None and not starts[-1] < deleted_from < duration_s:
        deleted_from = None  # not one of ours, or out of range: ignored
    ends = [*starts[1:], deleted_from or duration_s]
    date = None
    if raw := album.get("REM DATE"):
        try:
            date = dt.date.fromisoformat(raw[:10])
        except ValueError:
            date = None
    intro = None
    if "REM VENUE" in album or "REM CITY" in album:
        venue, city = album.get("REM VENUE", ""), album.get("REM CITY", "")
        intro = _intro_of(album.get("TITLE", ""), venue, city)
    else:  # older exports: the album title was "YYYY-MM-DD <en dash> Venue, City"
        head, sep, place = album.get("TITLE", "").partition("\u2013")
        if not (sep and _ISO_DATE.fullmatch(head.strip())):
            place = ""
        venue, _, city = place.partition(",")
    priors = Priors(artist=album.get("PERFORMER") or None, date=date,
                    venue=venue.strip() or None, city=city.strip() or None,
                    venue_intro=intro)  # fmt: skip
    pregaps = [float(t["pregap"]) if "pregap" in t else None for t in tracks]  # type: ignore[arg-type]
    segments: list[Segment] = []
    for k, (start, end, gap, t) in enumerate(zip(starts, ends, pregaps, tracks, strict=True)):
        title = str(t.get("TITLE") or f"Track {k + 1:02d}")
        kind: SegmentKind = (
            "banter" if title in (BANTER_TITLE, INTRO_TITLE, OUTRO_TITLE)
            else "applause" if title == APPLAUSE_TITLE else "song"
        )  # fmt: skip
        if gap is not None and gap < start:  # deleted in review: back in the plan, deleted
            if segments:
                segments[-1].end_s = gap
            segments.append(Segment(index=0, start_s=gap, end_s=start, title=BANTER_TITLE,
                                    kind="banter", confidence=1.0, skip=True))  # fmt: skip
        segments.append(Segment(index=0, start_s=start, end_s=end, title=title, kind=kind,
                                confidence=1.0))  # fmt: skip
    if deleted_from is not None:
        segments.append(Segment(index=0, start_s=deleted_from, end_s=duration_s, kind="banter",
                                title=OUTRO_TITLE, confidence=1.0, skip=True))  # fmt: skip
    for i, seg in enumerate(segments):
        seg.index = i
    # "Applause" tracks: the album had applause as tracks of its own, and keeps it so
    applause = "separate" if any(s.kind == "applause" for s in segments) else "in_songs"
    return SplitPlan(job_id="resplit", segments=segments, priors=priors, applause=applause)


if __name__ == "__main__":
    app()
