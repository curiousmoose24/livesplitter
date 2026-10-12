"""Live progress of the running job: its stages, the current step, and how far it is.

Pipeline code calls ``step("what it is doing")`` and ``advance(done, total, unit)``; the
worker installs a ``Tracker`` for its job (a context variable, like the job log) and the
API shows a snapshot of it. Without a tracker (tests, ``cs split``) the calls do nothing.
Stage starts and ends come from ``log.stage_timer``.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Literal, TypeVar

from pydantic import BaseModel

T = TypeVar("T")

StageState = Literal["pending", "running", "done", "failed"]

# What each pipeline stage does, as the UI shows it.
STAGE_LABELS = {
    "ingest": "Get the audio",
    "priors": "Find the setlist",
    "signals": "Analyze the audio",
    "banter": "Listen to the stage talk",
    "decide": "Place the cuts",
    "fingerprint": "Identify the songs",
    "preview": "Prepare the review page",
    "export": "Cut and tag the tracks",
}
ANALYSIS_STAGES = ("ingest", "priors", "signals", "banter", "decide")


class Stage(BaseModel):
    name: str
    label: str
    state: StageState = "pending"
    elapsed_s: float | None = None  # so far while running; total once finished


class Step(BaseModel):
    text: str
    elapsed_s: float
    done: float | None = None
    total: float | None = None
    unit: str = ""  # "bytes", "s" (of audio), "windows", "songs"...
    eta_s: float | None = None  # from the average rate since the step began


class Progress(BaseModel):
    stages: list[Stage]
    step: Step | None = None
    elapsed_s: float


def _stage(name: str) -> Stage:
    return Stage(name=name, label=STAGE_LABELS.get(name, name))


class Tracker:
    """One job's progress; written by the worker thread, read by API threads."""

    def __init__(self, stages: Sequence[str] = (), clock=time.monotonic) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._t0 = clock()
        self._stages = {n: _stage(n) for n in stages}
        self._started: dict[str, float] = {}
        self._repeats: set[str] = set()
        self._step: tuple[str, float] | None = None  # text, when it began
        self._count: tuple[float, float | None, str] | None = None

    def stage_started(self, name: str) -> None:
        with self._lock:
            stage = self._stages.setdefault(name, _stage(name))
            if stage.state == "done":  # analyze() re-runs the worker's ingest: a cache hit
                self._repeats.add(name)
                return
            stage.state, stage.elapsed_s = "running", None
            self._started[name] = self._clock()
            self._step = self._count = None

    def stage_finished(self, name: str, ok: bool) -> None:
        with self._lock:
            stage = self._stages.get(name)
            if stage is None or name in self._repeats:
                self._repeats.discard(name)
                return
            stage.state = "done" if ok else "failed"
            stage.elapsed_s = round(self._clock() - self._started.pop(name, self._clock()), 1)
            self._step = self._count = None

    def step(self, text: str) -> None:
        with self._lock:
            if self._step is None or self._step[0] != text:  # the same step again: no reset
                self._step, self._count = (text, self._clock()), None

    def advance(self, done: float, total: float | None = None, unit: str = "") -> None:
        with self._lock:
            self._count = (done, total, unit)

    def snapshot(self) -> Progress:
        with self._lock:
            now = self._clock()
            stages = [
                s.model_copy(update={"elapsed_s": round(now - self._started[s.name], 1)})
                if s.name in self._started else s.model_copy()
                for s in self._stages.values()
            ]  # fmt: skip
            step = None
            if self._step is not None:
                text, since = self._step
                step = Step(text=text, elapsed_s=round(now - since, 1))
                if self._count is not None:
                    done, total, unit = self._count
                    step.done, step.total, step.unit = done, total, unit
                    if total and 0 < done < total and now > since:
                        step.eta_s = round((total - done) * (now - since) / done, 0)
            return Progress(stages=stages, step=step, elapsed_s=round(now - self._t0, 1))


_current: ContextVar[Tracker | None] = ContextVar("progress", default=None)


@contextmanager
def tracking(tracker: Tracker) -> Iterator[Tracker]:
    token = _current.set(tracker)
    try:
        yield tracker
    finally:
        _current.reset(token)


def current() -> Tracker | None:
    """The job's tracker, for callbacks that may run on another thread (pass it along)."""
    return _current.get()


def step(text: str) -> None:
    if (t := _current.get()) is not None:
        t.step(text)


def advance(done: float, total: float | None = None, unit: str = "") -> None:
    if (t := _current.get()) is not None:
        t.advance(done, total, unit)


def counted(
    items: Iterable[T], total: float | None, unit: str, size=lambda _x: 1, scale: float = 1.0
) -> Iterator[T]:
    """``items``, advancing by ``size(item) * scale`` each (e.g. samples → seconds)."""
    tracker, done = _current.get(), 0.0
    for item in items:
        yield item
        done += size(item) * scale
        if tracker is not None:
            tracker.advance(round(done, 1), total, unit)
