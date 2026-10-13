"""Watch folder: media files dropped into ``input_dir`` become jobs once fully written.

Plain polling (inotify misses changes on SMB/NFS shares). ``input_dir`` is read at every
scan: the UI's "Default input folder" takes effect at once. A file becomes a job after its
size and mtime have not changed for ``watch_stable_s``. Finished files move to
``input_dir/.done/`` or ``input_dir/.failed/``.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from concert_splitter.config import Settings
from concert_splitter.ingest import ASSETS_FILE, save_assets
from concert_splitter.ingest.detect import VIDEO_EXTENSIONS, detect_kind
from concert_splitter.ingest.tools import IngestError
from concert_splitter.models import Job, JobStatus, SourceKind
from concert_splitter.service.store import JobRecord, JobStore

log = logging.getLogger(__name__)

DONE_DIR, FAILED_DIR = ".done", ".failed"
AUDIO_EXTENSIONS = {
    ".mp3", ".flac", ".wav", ".m4a", ".aac", ".ogg", ".oga", ".opus", ".wv", ".ape",
    ".aif", ".aiff", ".wma", ".mka", ".alac", ".tta",
}  # fmt: skip
MEDIA_EXTENSIONS = AUDIO_EXTENSIONS | VIDEO_EXTENSIONS


@dataclass
class _Seen:
    size: int
    mtime_ns: int
    since: float  # when this size/mtime was first seen


class Watcher:
    def __init__(
        self,
        store: JobStore,
        settings: Settings,
        on_job: Callable[[], None] = lambda: None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.store = store
        self.settings = settings
        self.on_job = on_job
        self.clock = clock
        self._seen: dict[Path, _Seen] = {}
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # --- lifecycle --------------------------------------------------------------------

    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, name="watch", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout)

    @property
    def alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.scan_once()
            except Exception:
                log.exception("watch folder scan failed")
            self._stop.wait(self.settings.watch_interval_s)

    # --- scanning ---------------------------------------------------------------------

    def scan_once(self) -> list[JobRecord]:
        """Check ``input_dir`` once; returns the jobs created."""
        if not self.settings.input_dir.is_dir():
            return []
        # resolved, like the API's paths: a job submitted there must match this file
        folder = self.settings.input_dir.resolve()
        now = self.clock()
        present: set[Path] = set()
        created = []
        for path in sorted(folder.iterdir()):
            if path.name.startswith(".") or path.suffix.lower() not in MEDIA_EXTENSIONS:
                continue
            try:
                st = path.stat()
            except FileNotFoundError:
                continue
            if not path.is_file():
                continue
            present.add(path)
            seen = self._seen.get(path)
            if seen is None or (seen.size, seen.mtime_ns) != (st.st_size, st.st_mtime_ns):
                self._seen[path] = _Seen(st.st_size, st.st_mtime_ns, now)  # new or growing
                continue
            if now - seen.since < self.settings.watch_stable_s or st.st_size == 0:
                continue
            if self.store.has_job(str(path)):
                continue  # already a job (e.g. waiting for review): leave it alone
            created.append(self._submit(path))
        for gone in set(self._seen) - present:
            del self._seen[gone]
        return created

    def _submit(self, path: Path) -> JobRecord:
        try:
            kind = detect_kind(str(path))
        except IngestError as e:
            job = Job(source=str(path), kind=SourceKind.audio_file, status=JobStatus.failed)
            record = self.store.add(JobRecord(job=job, watch_path=str(path), error=str(e)))
            log.warning("watch folder: not playable media", extra={"path": str(path)})
            move_processed(record, self.store, self.settings, ok=False)
            return record
        job = Job(source=str(path), kind=kind)
        record = self.store.add(JobRecord(job=job, watch_path=str(path)))
        del self._seen[path]
        log.info("watch folder: new job", extra={"job_id": job.id, "path": str(path)})
        self.on_job()
        return record


def move_processed(record: JobRecord, store: JobStore, settings: Settings, ok: bool) -> Path | None:
    """Move a finished watch-folder file to ``.done/`` or ``.failed/``; repoint the job.

    The job's source and assets follow the file, so a later re-export still finds it.
    """
    if record.watch_path is None:
        return None
    src = Path(record.watch_path)
    if not src.exists():
        return None
    # next to where it was dropped: the input folder may have been changed since
    inbox = src.parent.parent if src.parent.name in (DONE_DIR, FAILED_DIR) else src.parent
    folder = inbox / (DONE_DIR if ok else FAILED_DIR)
    if src.parent.resolve() == folder.resolve():
        return None  # a re-run of a job that was already moved here
    folder.mkdir(parents=True, exist_ok=True)
    dst = folder / src.name
    n = 2
    while dst.exists():
        dst = folder / f"{src.stem} ({n}){src.suffix}"
        n += 1
    src.rename(dst)

    def repoint(r: JobRecord) -> JobRecord:  # on the current record, inside the write
        changes: dict[str, object] = {"watch_path": str(dst)}
        if r.job.source == str(src):
            changes["job"] = r.job.model_copy(update={"source": str(dst)})
        if r.assets is not None and r.assets.source_audio == src:
            changes["assets"] = r.assets.model_copy(update={"source_audio": dst})
        return r.model_copy(update=changes)

    record = store.modify(record.id, repoint)
    if record.assets is not None and (settings.work_dir / record.id / ASSETS_FILE).is_file():
        save_assets(record.job, settings.work_dir / record.id, record.assets)  # still reusable
    log.info("watch folder: file moved", extra={"job_id": record.id, "to": str(dst)})
    return dst
