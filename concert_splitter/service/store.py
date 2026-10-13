"""SQLite job store at ``config_dir/jobs.db`` (SSD, never the media array).

One connection behind a lock is the single writer; WAL lets the review UI read while the
worker writes. Each job is one row: indexed columns for what queries filter on, and the
full record as JSON (plans are a few KB).
"""

from __future__ import annotations

import datetime as dt
import sqlite3
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from concert_splitter.models import AudioAssets, Job, JobStatus, Priors, SplitPlan

DB_FILE = "jobs.db"
RUNNING = frozenset({JobStatus.ingesting, JobStatus.analyzing, JobStatus.exporting})
FINISHED = frozenset({JobStatus.done, JobStatus.failed})

_SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    status TEXT NOT NULL,
    source TEXT NOT NULL,
    pending INTEGER NOT NULL,  -- 1: the worker has something to do for this job
    created_at TEXT NOT NULL,
    record TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS jobs_pending ON jobs (pending, created_at);
CREATE INDEX IF NOT EXISTS jobs_source ON jobs (source);
"""


_SUMMARY_SQL = """
SELECT id, status, source, pending, created_at,
       json_extract(record, '$.job.kind') AS kind,
       json_extract(record, '$.updated_at') AS updated_at,
       json_extract(record, '$.error') AS error,
       json_extract(record, '$.plan.priors.artist') AS artist,
       json_extract(record, '$.plan.priors.date') AS date,
       coalesce(json_array_length(record, '$.plan.segments'), 0) AS n_segments,
       json_extract(record, '$.plan.cover') AS cover,
       json_extract(record, '$.assets.source_meta.thumbnail') IS NOT NULL AS has_thumbnail,
       (SELECT min(json_extract(b.value, '$.confidence'))
          FROM json_each(record, '$.plan.boundaries') AS b) AS min_confidence
FROM jobs ORDER BY created_at DESC
"""


class Conflict(Exception):
    """A conditional write found the job in a state that forbids it (e.g. running)."""


Requirement = Callable[["JobRecord"], str | None]  # a message when the write must not happen


def not_running(record: JobRecord) -> str | None:
    return f"job is {record.status.value}" if record.status in RUNNING else None


def _now() -> dt.datetime:
    return dt.datetime.now(dt.UTC)


class JobRecord(BaseModel):
    """A job and everything the service knows about it."""

    job: Job
    updated_at: dt.datetime = Field(default_factory=_now)
    error: str | None = None
    assets: AudioAssets | None = None
    plan: SplitPlan | None = None
    priors: Priors | None = None  # re-run with these instead of building priors
    auto_export: bool = False  # export without review (``--auto``, or the API flag)
    export_requested: bool = False
    watch_path: str | None = None  # the input file, when the job came from the watch folder
    tracks: list[str] = Field(default_factory=list)
    album_dir: str | None = None  # where this job was last exported (kept across re-runs)

    @property
    def id(self) -> str:
        return self.job.id

    @property
    def status(self) -> JobStatus:
        return self.job.status

    @property
    def pending(self) -> bool:
        return self.status is JobStatus.queued or (
            self.export_requested and self.status not in RUNNING
        )


class JobStore:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._lock = threading.RLock()
        self._db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=NORMAL")
        self._db.execute("PRAGMA busy_timeout=5000")
        self._db.executescript(_SCHEMA)

    @classmethod
    def for_config(cls, config_dir: Path) -> JobStore:
        return cls(config_dir / DB_FILE)

    def close(self) -> None:
        with self._lock:
            self._db.close()

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            self._db.execute("BEGIN IMMEDIATE")
            try:
                yield self._db
            except BaseException:
                self._db.execute("ROLLBACK")
                raise
            self._db.execute("COMMIT")

    # --- reads --------------------------------------------------------------------

    def get(self, job_id: str) -> JobRecord | None:
        with self._lock:
            row = self._db.execute("SELECT record FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return JobRecord.model_validate_json(row[0]) if row else None

    def list(self) -> list[JobRecord]:
        """Newest first."""
        with self._lock:
            rows = self._db.execute("SELECT record FROM jobs ORDER BY created_at DESC").fetchall()
        return [JobRecord.model_validate_json(r[0]) for r in rows]

    def summaries(self) -> list[dict[str, Any]]:
        """Newest first: just what the job list shows, read with SQLite's JSON functions.

        The list page polls this; validating every full record (plans, and source
        metadata with up to hundreds of comments) each time would not scale.
        """
        with self._lock:
            cur = self._db.execute(_SUMMARY_SQL)
            names = [d[0] for d in cur.description]
            rows = cur.fetchall()
        return [dict(zip(names, row, strict=True)) for row in rows]

    def next_pending(self) -> JobRecord | None:
        """The oldest job the worker should run: queued, or with an export requested."""
        with self._lock:
            row = self._db.execute(
                "SELECT record FROM jobs WHERE pending = 1 ORDER BY created_at LIMIT 1"
            ).fetchone()
        return JobRecord.model_validate_json(row[0]) if row else None

    def has_job(self, source: str) -> bool:
        """Any job for ``source`` (the watch folder must not add another).

        Finished jobs count too: their file normally moved away (and the job's source
        with it), so a file still here under the same name means the move failed, and
        re-running it every 30 s would loop forever.
        """
        with self._lock:
            row = self._db.execute(
                "SELECT 1 FROM jobs WHERE source = ? LIMIT 1", (source,)
            ).fetchone()
        return row is not None

    def count_pending(self) -> int:
        with self._lock:
            return int(
                self._db.execute("SELECT COUNT(*) FROM jobs WHERE pending = 1").fetchone()[0]
            )

    # --- writes -------------------------------------------------------------------

    def add(self, record: JobRecord) -> JobRecord:
        with self._tx() as db:
            db.execute(
                "INSERT INTO jobs (id, status, source, pending, created_at, record)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (record.id, record.status.value, record.job.source, int(record.pending),
                 record.job.created_at.isoformat(), record.model_dump_json()),
            )  # fmt: skip
        return record

    def update(
        self,
        job_id: str,
        status: JobStatus | None = None,
        require: Requirement | None = None,
        **changes: Any,
    ) -> JobRecord:
        """Read-modify-write one record atomically; ``status`` sets ``job.status``.

        ``require`` is checked against the current record inside the same transaction
        (no check-then-write race with the worker): a message means ``Conflict``.
        """
        return self.modify(job_id, lambda r: self._changed(r, status, changes), require)

    def modify(
        self,
        job_id: str,
        edit: Callable[[JobRecord], JobRecord],
        require: Requirement | None = None,
    ) -> JobRecord:
        """Atomically replace a record with ``edit(current record)``.

        For changes derived from the record itself (e.g. a new ``job`` copy): a copy
        made outside the transaction could undo someone else's write in between.
        """
        with self._tx() as db:
            record = self._read(db, job_id)
            if require is not None and (problem := require(record)):
                raise Conflict(problem)
            record = self._stamped(edit(record))
            self._write(db, record)
        return record

    def claim_next(self) -> JobRecord | None:
        """Atomically take the oldest pending job and mark it running.

        ``exporting`` when an export was requested, ``ingesting`` otherwise: from this
        moment the API sees the job as running and won't change or delete it.
        """
        with self._tx() as db:
            row = db.execute(
                "SELECT record FROM jobs WHERE pending = 1 ORDER BY created_at LIMIT 1"
            ).fetchone()
            if row is None:
                return None
            record = JobRecord.model_validate_json(row[0])
            if record.export_requested:
                record = self._changed(record, JobStatus.exporting, {"export_requested": False})
            else:
                record = self._changed(record, JobStatus.ingesting, {"error": None})
            record = self._stamped(record)
            self._write(db, record)
        return record

    def delete(self, job_id: str, require: Requirement | None = None) -> bool:
        with self._tx() as db:
            if require is not None:
                row = db.execute("SELECT record FROM jobs WHERE id = ?", (job_id,)).fetchone()
                if row and (problem := require(JobRecord.model_validate_json(row[0]))):
                    raise Conflict(problem)
            return db.execute("DELETE FROM jobs WHERE id = ?", (job_id,)).rowcount > 0

    @staticmethod
    def _read(db: sqlite3.Connection, job_id: str) -> JobRecord:
        row = db.execute("SELECT record FROM jobs WHERE id = ?", (job_id,)).fetchone()
        if row is None:
            raise KeyError(job_id)
        return JobRecord.model_validate_json(row[0])

    @staticmethod
    def _changed(record: JobRecord, status: JobStatus | None, changes: dict[str, Any]) -> JobRecord:
        if status is not None:
            changes = {**changes, "job": record.job.model_copy(update={"status": status})}
        return record.model_copy(update=changes)

    @staticmethod
    def _stamped(record: JobRecord) -> JobRecord:
        """Re-validated (``model_copy`` doesn't) and with a new ``updated_at``."""
        return JobRecord.model_validate({**record.model_dump(), "updated_at": _now()})

    @staticmethod
    def _write(db: sqlite3.Connection, record: JobRecord) -> None:
        db.execute(
            "UPDATE jobs SET status = ?, source = ?, pending = ?, record = ? WHERE id = ?",
            (record.status.value, record.job.source, int(record.pending),
             record.model_dump_json(), record.id),
        )  # fmt: skip

    def fail_interrupted(self) -> list[JobRecord]:
        """At startup: jobs that were mid-run when the service stopped are failed."""
        out = []
        for record in self.list():
            if record.status in RUNNING:
                reason = f"interrupted while {record.status.value}: the service restarted"
                out.append(
                    self.update(record.id, JobStatus.failed, error=reason, export_requested=False)
                )
        return out
