"""REST API (FastAPI). The worker and the watch folder run alongside it (``cs serve``).

No authentication: LAN or tailnet only, behind a reverse proxy (see the README).
Local sources must be inside ``input_dir``, so the API can't be pointed at other files.
"""

from __future__ import annotations

import datetime as dt
import logging
import shutil
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Response, status
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from concert_splitter import __version__
from concert_splitter.config import Settings
from concert_splitter.export import ExportError, check_plan
from concert_splitter.ingest.detect import detect_kind, is_url
from concert_splitter.ingest.tools import IngestError
from concert_splitter.models import (
    Job,
    JobOverrides,
    JobStatus,
    Priors,
    SetlistEntry,
    SourceKind,
    SplitPlan,
)
from concert_splitter.service import joblog, prefs
from concert_splitter.service.store import Conflict, JobRecord, JobStore, not_running
from concert_splitter.service.watch import Watcher, move_processed
from concert_splitter.service.worker import Worker
from concert_splitter.ui import routes as ui

log = logging.getLogger(__name__)

# 422: Starlette renamed its constant (_ENTITY to _CONTENT) between versions
UNPROCESSABLE = 422


class JobRequest(BaseModel):
    source: str  # URL, or a file path inside input_dir (relative paths are resolved there)
    overrides: JobOverrides | None = None
    auto_export: bool = False


class RerunRequest(BaseModel):
    """Album fields, and every song title in order (``None``: titles weren't edited)."""

    artist: str | None = None
    date: dt.date | None = None
    venue: str | None = None
    city: str | None = None
    titles: list[str] | None = None


def rerun_priors(base: Priors, req: RerunRequest) -> Priors:
    """``base`` with the edited album fields and setlist.

    Entries keep what is known about them (expected length, chapter start, MBID) when
    their title is unchanged; renamed or new titles start blank.
    """
    album = {"artist": req.artist, "date": req.date, "venue": req.venue, "city": req.city}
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
    overrides = JobOverrides(artist=req.artist, date=req.date, venue=req.venue, city=req.city)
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

    @classmethod
    def of(cls, r: JobRecord) -> JobSummary:
        plan = r.plan
        return cls(
            id=r.id, source=r.job.source, kind=r.job.kind, status=r.status, pending=r.pending,
            created_at=r.job.created_at, updated_at=r.updated_at, error=r.error,
            artist=plan.priors.artist if plan else None,
            date=plan.priors.date if plan else None,
            n_segments=len(plan.segments) if plan else 0,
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

    app = FastAPI(title="Concert Splitter", version=__version__, lifespan=lifespan)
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

    @app.get("/jobs")
    def list_jobs() -> list[JobSummary]:
        return [JobSummary.model_validate(row) for row in store.summaries()]

    @app.get("/jobs/{job_id}")
    def get_job(job_id: str) -> JobDetail:
        return JobDetail.of(get_record(job_id))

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
                job_id, JobStatus.awaiting_review, require=not_running, plan=plan, error=None
            )
        except Conflict as e:
            raise conflict(e) from e
        return JobDetail.of(record)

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

    @app.get("/settings")
    def get_settings() -> prefs.Prefs:
        return prefs.current(settings)

    @app.put("/settings")
    def put_settings(new: prefs.Prefs) -> prefs.Prefs:
        return prefs.save(settings, new)

    @app.delete("/jobs/{job_id}", status_code=status.HTTP_204_NO_CONTENT)
    def delete_job(job_id: str) -> Response:
        """Forget a job and its scratch files. Exported albums and inputs stay."""
        record = get_record(job_id)
        try:
            store.delete(job_id, require=not_running)
        except Conflict as e:
            raise conflict(e) from e
        shutil.rmtree(settings.work_dir / job_id, ignore_errors=True)
        joblog.log_path(settings.config_dir, job_id).unlink(missing_ok=True)
        log.info("job deleted", extra={"job_id": job_id, "status": record.status.value})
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
