"""REST API (FastAPI). The worker and the watch folder run alongside it (``cs serve``).

No authentication: LAN or tailnet only, behind a reverse proxy (see docs/docker.md).
Local sources must be inside ``input_dir``, so the API can't be pointed at other files.
"""

from __future__ import annotations

import datetime as dt
import functools
import logging
import shutil
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import yt_dlp
from fastapi import FastAPI, HTTPException, Request, Response, status
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from livesplitter import __version__
from livesplitter.config import Settings
from livesplitter.export import (
    COVER_FILE,
    PLAN_FILE,
    ExportError,
    album_parent,
    check_plan,
    cover_source,
    destination,
)
from livesplitter.export.cut import plan_cut
from livesplitter.export.layout import (
    Album,
    as_exported,
    exported,
    mbid_for,
    track_groups,
    track_name,
)
from livesplitter.ingest.detect import VIDEO_EXTENSIONS, detect_kind, is_url
from livesplitter.ingest.tools import IngestError, audio_streams, has_video_stream, probe
from livesplitter.ingest.youtube import supported_sites
from livesplitter.models import (
    CoverChoice,
    Job,
    JobOverrides,
    JobStatus,
    Priors,
    SetlistEntry,
    SourceKind,
    SplitPlan,
    VenueIntro,
)
from livesplitter.progress import Progress
from livesplitter.service import fileinfo, joblog, prefs
from livesplitter.service.store import Conflict, JobRecord, JobStore, not_running
from livesplitter.service.watch import MEDIA_EXTENSIONS, Watcher, move_processed
from livesplitter.service.worker import Worker
from livesplitter.ui import routes as ui

log = logging.getLogger(__name__)

UPLOAD_DIR = ".uploads"  # inside input_dir (same filesystem: the final move is a rename)
# Uploads are written in pieces this big, off the event loop: a write to the media array
# can take a while, and the other requests (the review page, polling) mustn't wait on it.
UPLOAD_WRITE_BYTES = 8 << 20

# 422: Starlette renamed its constant (_ENTITY to _CONTENT) between versions
UNPROCESSABLE = 422


class JobRequest(BaseModel):
    source: str  # URL, or a file path inside input_dir (relative paths are resolved there)
    overrides: JobOverrides | None = None
    auto_export: bool = False


class NewFolder(BaseModel):
    parent: str
    name: str
    which: prefs.Which = "output"  # under input_root or output_root


class RerunRequest(BaseModel):
    """Album fields, and every song title in order (``None``: titles weren't edited)."""

    artist: str | None = None
    date: dt.date | None = None
    venue: str | None = None
    city: str | None = None
    venue_intro: VenueIntro | None = None
    titles: list[str] | None = None


def rerun_priors(base: Priors, req: RerunRequest) -> Priors:
    """``base`` with the edited album fields and setlist.

    Entries keep what is known about them (expected length, chapter start, MBID) when
    their title is unchanged; renamed or new titles start blank.
    """
    album = {"artist": req.artist, "date": req.date, "venue": req.venue, "city": req.city,
             "venue_intro": req.venue_intro}  # fmt: skip
    titles = [t.strip() for t in req.titles or [] if t.strip()]
    if titles == [e.title for e in base.entries]:
        return base.model_copy(update=album)
    known = {e.title.casefold(): e for e in reversed(base.entries)}  # first one wins
    entries = []
    for i, title in enumerate(titles, 1):
        old = known.pop(title.casefold(), None)
        entries.append(
            old.model_copy(update={"position": i, "title": title})
            if old
            else SetlistEntry(position=i, title=title)
        )
    complete = base.complete_timestamps and all(e.known_start_s is not None for e in entries)
    return base.model_copy(update={**album, "entries": entries, "complete_timestamps": complete})


def rerun_record(record: JobRecord, req: RerunRequest) -> JobRecord:
    """The job queued again for analysis.

    The album fields become the job's overrides. Without edited titles the priors
    stage runs again with them (a corrected artist or date can now find the setlist
    online); with edited titles those are the setlist (``analyze(priors=...)``).
    """
    overrides = JobOverrides(artist=req.artist, date=req.date, venue=req.venue, city=req.city,
                             venue_intro=req.venue_intro)  # fmt: skip
    job = record.job.model_copy(update={"overrides": overrides, "status": JobStatus.queued})
    priors = None
    if req.titles is not None:
        base = record.plan.priors if record.plan else record.priors or Priors()
        priors = rerun_priors(base, req)
    return record.model_copy(  # back to review, even if the job first asked for auto-export
        update={"job": job, "priors": priors, "auto_export": False, "export_requested": False,
                "error": None}
    )  # fmt: skip


class JobSummary(BaseModel):
    id: str
    source: str
    kind: SourceKind
    status: JobStatus
    pending: bool  # the worker has something to do (queued, or an export requested)
    created_at: dt.datetime
    updated_at: dt.datetime
    error: str | None
    artist: str | None
    date: dt.date | None
    n_segments: int
    min_confidence: float | None
    # the saved cover choice (None: the thumbnail, if any): the list preloads that picture
    cover: CoverChoice | None = None
    has_thumbnail: bool = False
    progress: Progress | None = None  # stages and the current step, while the worker runs it

    @classmethod
    def of(cls, r: JobRecord) -> JobSummary:
        plan = r.plan
        return cls(
            id=r.id, source=r.job.source, kind=r.job.kind, status=r.status, pending=r.pending,
            created_at=r.job.created_at, updated_at=r.updated_at, error=r.error,
            artist=plan.priors.artist if plan else None,
            date=plan.priors.date if plan else None,
            n_segments=len(plan.segments) if plan else 0,
            cover=plan.cover if plan else None,
            has_thumbnail=bool(r.assets and r.assets.source_meta.get("thumbnail")),
            min_confidence=min((b.confidence for b in plan.boundaries), default=None)
            if plan else None,
        )  # fmt: skip


class JobDetail(JobSummary):
    overrides: JobOverrides | None = None
    plan: SplitPlan | None = None
    tracks: list[str] = Field(default_factory=list)
    album_dir: str | None = None
    duration_s: float | None = None

    @classmethod
    def of(cls, r: JobRecord) -> JobDetail:
        return cls(
            **JobSummary.of(r).model_dump(), overrides=r.job.overrides, plan=r.plan,
            tracks=r.tracks, album_dir=r.album_dir,
            duration_s=r.assets.duration_s if r.assets else None,
        )  # fmt: skip


class PreviewTrack(BaseModel):
    number: int
    title: str
    start_s: float
    end_s: float
    file: str  # its file name in the album folder
    talk: bool  # banter, or a song with talk in it ("Talk in songs")
    applause: bool = False  # applause, or a song with its applause in it ("Applause in songs")
    mbid: str | None = None  # MusicBrainz recording ID it is tagged with


class Tracklist(BaseModel):
    """What export would write for a plan: the album's tags and folder, and its tracks."""

    artist: str
    album: str
    date: str | None
    genre: str
    folder: str  # where export puts it: output_dir/<Artist>/<album folder> (or " (2)")
    ext: str  # ".flac", ".opus" ...
    tracks: list[PreviewTrack]
    output_dir: str  # the folder view's root
    folder_state: Literal["new", "replace", "copy"]  # copy: the name was taken, " (2)"
    files: list[str]  # all export writes there: the tracks, cover.jpg, the cue sheet, plan.json
    leaving: list[str] = []  # replace: what is there now and goes (not written again)


@functools.lru_cache(maxsize=64)
def _extension(source: str, mtime_ns: int, duration_s: float, exact: bool, fmt: str,
               kbps: int | None) -> str:  # fmt: skip
    """The tracks' file extension (an ffprobe of the source): kept per source and format."""
    del mtime_ns  # part of the key: a changed source is probed again
    return plan_cut(Path(source), duration_s, exact, fmt, kbps).ext


def tracklist_for(plan: SplitPlan, record: JobRecord, settings: Settings) -> Tracklist:
    assets = record.assets
    assert assets is not None
    try:
        ext = _extension(str(assets.source_audio), assets.source_audio.stat().st_mtime_ns,
                         assets.duration_s, settings.exact_lossy_cuts, settings.export_format,
                         settings.export_bitrate_kbps)  # fmt: skip
    except (IngestError, OSError):
        ext = ""  # the source is gone: names without an extension
    album = Album.from_priors(plan.priors, fallback_title=assets.source_meta.get("title"))
    merged = as_exported(plan)
    kept = exported(merged)
    mbids = mbid_for(merged)
    groups = track_groups(plan)
    talky = [any(plan.segments[i].kind == "banter" for i in g) for g in groups]
    clappy = [any(plan.segments[i].kind == "applause" for i in g) for g in groups]
    target = album_parent(settings, album.artist) / album.folder
    previous = Path(record.album_dir) if record.album_dir else None
    folder, replaces = destination(target, previous, settings.overwrite)
    state = "replace" if replaces else ("copy" if folder != target else "new")
    tracks = [
        PreviewTrack(
            number=n,
            title=s.title,
            start_s=s.start_s,
            end_s=s.end_s,
            file=track_name(n, s.title, len(kept), ext),
            talk=talky[n - 1],
            applause=clappy[n - 1],
            mbid=mbids.get(s.index),
        )
        for n, s in enumerate(kept, start=1)
    ]
    files = [t.file for t in tracks]
    if cover_source(merged, assets) is not None:
        files.append(COVER_FILE)
    files += [f"{album.folder}.cue", PLAN_FILE]
    try:
        there = (
            sorted(p.name for p in folder.iterdir() if not p.name.startswith("."))
            if replaces
            else []
        )
    except OSError:
        there = []
    return Tracklist(
        output_dir=str(settings.output_dir), folder_state=state, files=files,
        leaving=[n for n in there if n not in set(files)],
        artist=album.artist, album=album.title, date=album.date, genre=settings.export_genre,
        folder=str(folder), ext=ext, tracks=tracks,
    )  # fmt: skip


class Service:
    """The store, the worker and the watch folder, started and stopped together."""

    def __init__(self, settings: Settings, store: JobStore | None = None) -> None:
        self.settings = prefs.apply_saved(settings)
        self.store = store or JobStore.for_config(settings.config_dir)
        # one shared Settings: a saved UI setting (prefs.save) reaches the worker at once
        self.worker = Worker(self.store, self.settings)
        self.watcher = Watcher(self.store, self.settings, on_job=self.worker.wake)

    def start(self) -> None:
        joblog.install(self.settings.config_dir)
        for record in self.store.fail_interrupted():
            log.warning("job interrupted by a restart", extra={"job_id": record.id})
            try:
                move_processed(record, self.store, self.settings, ok=False)
            except OSError:
                log.exception("could not move the interrupted job's file")
        self.worker.start()
        self.watcher.start()

    def stop(self) -> None:
        self.watcher.stop()
        self.worker.stop()


def create_app(settings: Settings | None = None, service: Service | None = None,
               background: bool = True) -> FastAPI:  # fmt: skip
    """The API app. ``background=False`` (tests) leaves the worker and watcher stopped."""
    svc = service or Service(settings or Settings())
    settings = svc.settings

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if background:
            svc.start()
        try:
            yield
        finally:
            if background:
                svc.stop()

    app = FastAPI(title="livesplitter", version=__version__, lifespan=lifespan)
    app.state.service = svc
    store = svc.store

    def get_record(job_id: str) -> JobRecord:
        record = store.get(job_id)
        if record is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, f"no job {job_id}")
        return record

    def conflict(e: Conflict) -> HTTPException:
        return HTTPException(status.HTTP_409_CONFLICT, str(e))

    @app.get("/health")
    def health() -> dict[str, object]:
        return {
            "status": "ok",
            "version": __version__,
            "worker": svc.worker.alive,
            "watcher": svc.watcher.alive,
            "pending": store.count_pending(),
            "current": svc.worker.current,
        }

    @app.post("/jobs", status_code=status.HTTP_201_CREATED)
    def create_job(req: JobRequest) -> JobDetail:
        source = req.source.strip()
        if not is_url(source):
            source = str(_inside_input_dir(source, settings.input_dir))
        try:
            kind = detect_kind(source)
        except IngestError as e:
            raise HTTPException(UNPROCESSABLE, str(e)) from e
        job = Job(source=source, kind=kind, overrides=req.overrides)
        record = store.add(JobRecord(job=job, auto_export=req.auto_export))
        log.info("job submitted", extra={"job_id": job.id, "source": source})
        svc.worker.wake()
        return JobDetail.of(record)

    @app.post("/jobs/upload", status_code=status.HTTP_201_CREATED)
    async def upload_job(request: Request, filename: str, auto_export: bool = False) -> JobDetail:
        """A recording sent as the raw request body: saved into ``input_dir``, then a job.

        Like a dropped file, it moves to ``.done/`` or ``.failed/`` when finished.
        """
        name = Path(filename).name.strip()
        if not name or name.startswith(".") or Path(name).suffix.lower() not in MEDIA_EXTENSIONS:
            raise HTTPException(UNPROCESSABLE, f"not an audio or video file name: {filename!r}")
        tmp_dir = settings.input_dir / UPLOAD_DIR  # hidden: the watcher skips it
        tmp_dir.mkdir(parents=True, exist_ok=True)
        tmp = tmp_dir / f"{uuid.uuid4().hex}{Path(name).suffix.lower()}"
        try:
            with tmp.open("wb") as f:
                buf = bytearray()
                async for chunk in request.stream():
                    buf += chunk
                    if len(buf) >= UPLOAD_WRITE_BYTES:
                        await run_in_threadpool(f.write, bytes(buf))
                        buf.clear()
                if buf:
                    await run_in_threadpool(f.write, bytes(buf))
            return await run_in_threadpool(_submit_upload, tmp, name, auto_export)
        finally:
            tmp.unlink(missing_ok=True)

    def _submit_upload(tmp: Path, name: str, auto_export: bool) -> JobDetail:
        if tmp.stat().st_size == 0:
            raise HTTPException(UNPROCESSABLE, f"{name} is empty")
        try:  # refuse what isn't media before it lands in the input folder
            info = probe(tmp)
        except IngestError:
            info = {"streams": []}
        # ffprobe trusts the extension: junk named .flac is a 0 Hz FLAC stream
        if not any(int(a.get("sample_rate") or 0) > 0 for a in audio_streams(info)):
            raise HTTPException(UNPROCESSABLE, f"{name}: not playable media (no audio stream)")
        video = tmp.suffix in VIDEO_EXTENSIONS or has_video_stream(info)  # as detect_kind
        kind = SourceKind.video_file if video else SourceKind.audio_file
        dst = _free_name(settings.input_dir.resolve(), name)
        tmp.rename(dst)
        job = Job(source=str(dst), kind=kind)
        record = store.add(JobRecord(job=job, watch_path=str(dst), auto_export=auto_export))
        log.info("job uploaded", extra={"job_id": job.id, "path": str(dst)})
        svc.worker.wake()
        return JobDetail.of(record)

    def live(job: JobSummary) -> JobSummary:
        if job.id == svc.worker.current:
            job.progress = svc.worker.progress_of(job.id)
        return job

    @app.get("/jobs")
    def list_jobs() -> list[JobSummary]:
        return [live(JobSummary.model_validate(row)) for row in store.summaries()]

    @app.get("/jobs/{job_id}")
    def get_job(job_id: str) -> JobDetail:
        detail = JobDetail.of(get_record(job_id))
        live(detail)
        return detail

    @app.get("/jobs/{job_id}/files")
    def job_files(job_id: str) -> fileinfo.JobFiles:
        """Size, type and bitrate of the imported file and of the exported tracks."""
        return fileinfo.job_files(get_record(job_id))

    @app.post("/jobs/{job_id}/plan")
    def save_plan(job_id: str, plan: SplitPlan) -> JobDetail:
        record = get_record(job_id)
        if plan.job_id != job_id:
            raise HTTPException(UNPROCESSABLE, "plan is for another job")
        if record.assets is None:
            raise HTTPException(status.HTTP_409_CONFLICT, "the job has not been analyzed yet")
        try:
            check_plan(plan, record.assets.duration_s)
        except ExportError as e:
            raise HTTPException(UNPROCESSABLE, str(e)) from e
        try:  # the running check happens inside the write: the worker can't sneak in
            record = store.update(
                job_id, JobStatus.awaiting_review, require=_not_queued_or_running, plan=plan,
                error=None,
            )  # fmt: skip
        except Conflict as e:
            raise conflict(e) from e
        return JobDetail.of(record)

    @app.post("/jobs/{job_id}/tracklist")
    def job_tracklist(job_id: str, plan: SplitPlan) -> Tracklist:
        """The tracks export would write for ``plan`` (the one being edited, saved or not)."""
        record = get_record(job_id)
        if record.assets is None:
            raise HTTPException(status.HTTP_409_CONFLICT, "the job has not been analyzed yet")
        return tracklist_for(plan, record, settings)

    @app.post("/jobs/{job_id}/export", status_code=status.HTTP_202_ACCEPTED)
    def export_job(job_id: str) -> JobDetail:
        record = get_record(job_id)
        if record.plan is None or record.assets is None:
            raise HTTPException(status.HTTP_409_CONFLICT, "the job has no plan to export yet")
        try:
            record = store.update(job_id, require=not_running, export_requested=True)
        except Conflict as e:
            raise conflict(e) from e
        svc.worker.wake()
        return JobDetail.of(record)

    @app.post("/jobs/{job_id}/rerun", status_code=status.HTTP_202_ACCEPTED)
    def rerun_job(job_id: str, req: RerunRequest) -> JobDetail:
        """Analyze again with these album fields and (if edited) song titles."""
        get_record(job_id)
        try:
            record = store.modify(job_id, lambda r: rerun_record(r, req), require=not_running)
        except Conflict as e:
            raise conflict(e) from e
        log.info(
            "job re-run",
            extra={"job_id": job_id, "titles": None if req.titles is None else len(req.titles)},
        )
        svc.worker.wake()
        return JobDetail.of(record)

    @app.get("/sources")
    def sources() -> dict[str, object]:
        """What links yt-dlp takes: its version and the sites it can download from."""
        return {"yt_dlp_version": yt_dlp.version.__version__, "sites": supported_sites()}

    @app.get("/settings")
    def get_settings() -> prefs.PrefsView:
        return prefs.current(settings)

    @app.put("/settings")
    def put_settings(new: prefs.Prefs) -> prefs.PrefsView:
        """Change the fields sent; the others keep their value. The setlist.fm key is
        checked with setlist.fm first (422 if refused) and never sent back."""
        try:
            return prefs.save(settings, new)
        except prefs.PrefsError as e:
            raise HTTPException(UNPROCESSABLE, str(e)) from e

    @app.get("/folders")
    def get_folders(path: str | None = None, which: prefs.Which = "output") -> prefs.Folders:
        """The subfolders of ``path`` (default: the root), for the input or output picker."""
        try:
            return prefs.list_folders(settings, path, which)
        except prefs.FolderError as e:
            raise HTTPException(UNPROCESSABLE, str(e)) from e

    @app.post("/folders", status_code=status.HTTP_201_CREATED)
    def post_folder(req: NewFolder) -> prefs.Folders:
        """Create ``req.parent/req.name`` under the input or output root and list it."""
        try:
            made = prefs.make_folder(settings, req.parent, req.name, req.which)
            return prefs.list_folders(settings, made, req.which)
        except prefs.FolderError as e:
            raise HTTPException(UNPROCESSABLE, str(e)) from e

    @app.delete("/jobs/{job_id}", status_code=status.HTTP_204_NO_CONTENT)
    def delete_job(job_id: str) -> Response:
        """Forget a job: its record, scratch files, log, and the plan.json its export left in
        the album folder. The album's tracks, cover and cue sheet, and the input, stay."""
        record = get_record(job_id)
        try:
            store.delete(job_id, require=not_running)
        except Conflict as e:
            raise conflict(e) from e
        shutil.rmtree(settings.work_dir / job_id, ignore_errors=True)
        joblog.log_path(settings.config_dir, job_id).unlink(missing_ok=True)
        plan_removed = _remove_exported_plan(record)
        log.info("job deleted", extra={"job_id": job_id, "status": record.status.value,
                                       "plan_json_removed": plan_removed})  # fmt: skip
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    @app.get("/jobs/{job_id}/log", response_class=PlainTextResponse)
    def job_log(job_id: str) -> str:
        get_record(job_id)
        try:
            return joblog.log_path(settings.config_dir, job_id).read_text(encoding="utf-8")
        except FileNotFoundError:
            return ""

    ui.mount(app, store, settings)
    return app


def _remove_exported_plan(record: JobRecord) -> bool:
    """Delete the plan.json in the job's exported album, if it is this job's (an album
    exported by another job into the same folder keeps its own)."""
    if not record.album_dir:
        return False
    path = Path(record.album_dir) / PLAN_FILE
    try:
        if SplitPlan.model_validate_json(path.read_text(encoding="utf-8")).job_id != record.id:
            return False
        path.unlink()
    except (OSError, ValueError):  # gone already, unreadable, not a plan
        return False
    return True


def _not_queued_or_running(record: JobRecord) -> str | None:
    """A saved plan would set a queued job back to review: its re-run silently dropped."""
    if record.status is JobStatus.queued:
        return "the job is queued to be analyzed again; its new plan replaces this one"
    return not_running(record)


def _free_name(folder: Path, name: str) -> Path:
    """``folder/name``, or ``name (2)``, ``(3)``... when taken."""
    path, n = folder / name, 2
    while path.exists():
        path = folder / f"{Path(name).stem} ({n}){Path(name).suffix}"
        n += 1
    return path


def _inside_input_dir(source: str, input_dir: Path) -> Path:
    path = Path(source)
    path = (input_dir / path if not path.is_absolute() else path).resolve()
    root = input_dir.resolve()
    if not path.is_relative_to(root):
        raise HTTPException(
            UNPROCESSABLE,
            f"local sources must be inside the input folder ({input_dir})",
        )
    return path
