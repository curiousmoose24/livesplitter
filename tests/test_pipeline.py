import json
import logging

import pytest

from concert_splitter import pipeline
from concert_splitter.config import Settings
from concert_splitter.log import JsonFormatter
from concert_splitter.models import Job, SourceKind


def test_run_stubs_raise_not_implemented() -> None:
    job = Job(source="/input/show.flac", kind=SourceKind.audio_file)
    with pytest.raises(NotImplementedError):
        pipeline.run(job, Settings())


def test_json_formatter_includes_extra_fields() -> None:
    record = logging.makeLogRecord(
        {"name": "x", "levelname": "INFO", "msg": "stage done", "stage": "ingest", "elapsed_s": 1.5}
    )
    payload = json.loads(JsonFormatter().format(record))
    assert payload["msg"] == "stage done"
    assert payload["stage"] == "ingest"
    assert payload["elapsed_s"] == 1.5
