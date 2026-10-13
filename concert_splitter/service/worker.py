"""The single background worker: one job at a time, so the GPU is never shared.

``queued → ingesting → analyzing → awaiting_review → exporting → done | failed``. A job
is exported straight away when it asked for it (``auto_export``) or when every boundary
reaches ``auto_export_min_confidence``; otherwise it waits for review.
"""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path

from concert_splitter import pipeline, progress
from concert_splitter.config import Settings
from concert_splitter.log import stage_timer
from concert_splitter.models import JobStatus, SplitPlan
from concert_splitter.service.joblog import job_context
from concert_splitter.service.store import JobRecord, JobStore
from concert_splitter.service.watch import move_processed
from concert_splitter.ui import media

log = logging.getLogger(__name__)

IDLE_POLL_S = 5.0  # also re-checks the store when nobody calls wake()


def confident_enough(plan: SplitPlan, threshold: float | None) -> bool:
    """Every boundary at or above the auto-export threshold (unset: never).

    A plan without boundaries (the whole show as one track) always gets a human look.
    """
    return (
        threshold is not None
        and bool(plan.boundaries)
        and all(b.confidence >= threshold for b in plan.boundaries)
    )


class Worker:
    def __init__(self, store: JobStore, settings: Settings) -> None:
        self.store = store
        self.settings = settings
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.current: str | None = None  # job id being processed
        self._tracker: progress.Tracker | None = None

    # --- lifecycle --------------------------------------------------------------------

    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, name="worker", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        """Stop after the current job (a job cut off mid-run is failed at the next start)."""
        self._stop.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout)

    def wake(self) -> None:
        self._wake.set()

    @property
    def alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                worked = self.run_once()
            except Exception:  # never let the worker thread die
                log.exception("worker error")
                worked = False
            if not worked:
                self._wake.wait(IDLE_POLL_S)
                self._wake.clear()

    # --- jobs -------------------------------------------------------------------------

    def run_once(self) -> bool:
        """Process the next pending job, if any. Returns whether there was one."""
        record = self.store.claim_next()  # now ingesting or exporting: the API keeps off
        if record is None:
            return False
        if record.status is JobStatus.exporting:
            stages: tuple[str, ...] = ("export",)
        else:  # re-run with edited titles: no priors stage
            stages = tuple(s for s in progress.ANALYSIS_STAGES
                           if s != "priors" or record.priors is None)  # fmt: skip
            if self.settings.fingerprint_enabled:
                stages += ("fingerprint",)
        tracker = progress.Tracker(stages)
        self.current, self._tracker = record.id, tracker
        try:
            with job_context(record.id), progress.tracking(tracker):
                self._process(record)
        finally:
            self.current, self._tracker = None, None
        # nothing more to do: the models give their GPU memory back until the next job
        if not self.settings.keep_models_loaded and self.store.count_pending() == 0:
            try:
                pipeline.release_models()
            except Exception:
                log.exception("could not unload the models")
        return True

    def progress_of(self, job_id: str) -> progress.Progress | None:
        """What the worker is doing for ``job_id`` right now (None: not running it)."""
        tracker = self._tracker
        return tracker.snapshot() if tracker is not None and self.current == job_id else None

    def _process(self, record: JobRecord) -> None:
        t0 = time.perf_counter()
        try:
            if record.status is JobStatus.exporting:
                record = self._export(record)
            else:
                record = self._analyze(record)
        except Exception as e:
            log.exception("job failed", extra={"job_id": record.id})
            record = self.store.update(
                record.id, JobStatus.failed, error=f"{type(e).__name__}: {e}",
                export_requested=False,
            )  # fmt: skip
        log.info(
            "job processed",
            extra={"job_id": record.id, "status": record.status.value,
                   "elapsed_s": round(time.perf_counter() - t0, 2)},
        )  # fmt: skip
        if record.status in (JobStatus.done, JobStatus.failed):
            try:
                move_processed(record, self.store, self.settings, record.status is JobStatus.done)
            except OSError:
                log.exception("could not move the processed file", extra={"job_id": record.id})

    def _analyze(self, record: JobRecord) -> JobRecord:
        with stage_timer(log, "ingest", job_id=record.id):
            assets = pipeline.ingest(record.job, self.settings)  # claimed as ingesting
        record = self.store.update(record.id, JobStatus.analyzing, assets=assets)
        # analyze() re-runs ingest, which reuses the finished one (assets.json)
        plan, assets = pipeline.analyze(record.job, self.settings, priors=record.priors)
        auto = record.auto_export or confident_enough(
            plan, self.settings.auto_export_min_confidence
        )
        if not auto:
            try:  # the review page's audio and waveform, so it opens instantly
                with stage_timer(log, "preview", job_id=record.id):
                    media.prepare(assets, self.settings.work_dir / record.id)
            except Exception:  # the page makes them on demand too
                log.exception("could not prepare the review preview", extra={"job_id": record.id})
        record = self.store.update(
            record.id, JobStatus.awaiting_review, plan=plan, assets=assets, priors=None,
            tracks=[],
        )  # fmt: skip
        log.info(
            "plan ready",
            extra={"job_id": record.id, "segments": len(plan.segments), "auto_export": auto},
        )
        return self._export(record) if auto else record

    def _export(self, record: JobRecord) -> JobRecord:
        if record.plan is None or record.assets is None:
            raise RuntimeError("nothing to export: the job has no plan yet")
        if record.status is not JobStatus.exporting:  # straight after analysis (auto export)
            record = self.store.update(record.id, JobStatus.exporting)
        assert record.plan is not None and record.assets is not None
        # a re-export after an edit replaces this job's album instead of adding " (2)"
        previous = Path(record.album_dir) if record.album_dir else None
        tracks = pipeline.export(record.plan, record.assets, self.settings, replace=previous)
        return self.store.update(
            record.id, JobStatus.done, tracks=[str(t) for t in tracks], error=None,
            album_dir=str(tracks[0].parent) if tracks else None,
        )  # fmt: skip
