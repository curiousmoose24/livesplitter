"""Per-job log files at ``config_dir/logs/<job_id>.log`` (JSON lines).

The worker sets the current job in a context variable; one handler on the root logger
copies that thread's records into the job's file. Everything still goes to the console.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import TextIO

from concert_splitter.log import JsonFormatter

_current_job: ContextVar[str | None] = ContextVar("current_job", default=None)
_SAFE_ID = re.compile(r"[A-Za-z0-9_-]+")


def log_path(config_dir: Path, job_id: str) -> Path:
    if not _SAFE_ID.fullmatch(job_id):  # ids come from URLs: never a path
        raise ValueError(f"invalid job id: {job_id!r}")
    return config_dir / "logs" / f"{job_id}.log"


@contextmanager
def job_context(job_id: str) -> Iterator[None]:
    token = _current_job.set(job_id)
    try:
        yield
    finally:
        _current_job.reset(token)


class JobLogHandler(logging.Handler):
    """Appends each record of the current job to its log file.

    The file stays open while its job logs (one job runs at a time), and is flushed after
    every record so the API's ``/jobs/{id}/log`` is always up to date. ``emit`` runs under
    the handler's lock.
    """

    def __init__(self, config_dir: Path) -> None:
        super().__init__()
        self.config_dir = config_dir
        self.setFormatter(JsonFormatter())
        self._open: tuple[str, TextIO] | None = None  # job id, its file

    def _file(self, job_id: str) -> TextIO:
        path = log_path(self.config_dir, job_id)
        if self._open is not None:
            open_id, f = self._open
            if open_id == job_id and path.exists():  # deleted: the job was, start over
                return f
            f.close()
            self._open = None
        path.parent.mkdir(parents=True, exist_ok=True)
        f = path.open("a", encoding="utf-8")
        self._open = (job_id, f)
        return f

    def emit(self, record: logging.LogRecord) -> None:
        job_id = _current_job.get()
        if job_id is None:
            return
        try:
            f = self._file(job_id)
            f.write(self.format(record) + "\n")
            f.flush()
        except Exception:
            self.handleError(record)

    def close(self) -> None:
        with self.lock:  # type: ignore[union-attr]
            if self._open is not None:
                self._open[1].close()
                self._open = None
        super().close()


def install(config_dir: Path) -> JobLogHandler:
    """Add the handler to the root logger once (idempotent)."""
    root = logging.getLogger()
    for h in root.handlers:
        if isinstance(h, JobLogHandler) and h.config_dir == config_dir:
            return h
    handler = JobLogHandler(config_dir)
    root.addHandler(handler)
    if root.level > logging.INFO or root.level == logging.NOTSET:
        root.setLevel(logging.INFO)
    return handler
