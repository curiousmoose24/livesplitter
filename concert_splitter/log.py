"""Structured JSON logging and per-stage timing."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from concert_splitter import progress

# Attributes every LogRecord has; anything else came from ``extra=`` and is emitted.
# ``color_message``: uvicorn's copy of its message with terminal colour codes.
_STANDARD_ATTRS = set(vars(logging.makeLogRecord({}))) | {
    "message",
    "asctime",
    "taskName",
    "color_message",
}


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S%z"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        payload.update({k: v for k, v in vars(record).items() if k not in _STANDARD_ATTRS})
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def setup_logging(level: int | str = logging.INFO) -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level)


@contextmanager
def stage_timer(logger: logging.Logger, stage: str, **fields: Any) -> Iterator[None]:
    """Log ``stage`` start and its wall-clock duration (also on failure); track it live."""
    logger.info("stage start", extra={"stage": stage, **fields})
    tracker = progress.current()
    if tracker is not None:
        tracker.stage_started(stage)
    t0 = time.perf_counter()
    ok = False
    try:
        yield
        ok = True
    finally:
        elapsed = round(time.perf_counter() - t0, 3)
        if tracker is not None:
            tracker.stage_finished(stage, ok)
        logger.log(
            logging.INFO if ok else logging.ERROR,
            "stage done" if ok else "stage failed",
            extra={"stage": stage, "elapsed_s": elapsed, **fields},
        )
