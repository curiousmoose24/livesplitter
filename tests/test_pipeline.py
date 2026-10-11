import json
import logging
from pathlib import Path

import pytest

from concert_splitter import pipeline
from concert_splitter.config import Settings
from concert_splitter.log import JsonFormatter
from concert_splitter.models import AudioAssets, Job, SourceKind


def test_run_unimplemented_stage_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    assets = AudioAssets(
        analysis_wav=Path("/w/analysis.wav"),
        source_audio=Path("/input/show.flac"),
        source_codec="flac",
        duration_s=60.0,
    )
    monkeypatch.setattr(pipeline, "ingest", lambda _job, _settings: assets)
    job = Job(source="/input/show.flac", kind=SourceKind.audio_file)
    with pytest.raises(NotImplementedError, match="task 04"):
        pipeline.run(job, Settings())


def test_json_formatter_includes_extra_fields() -> None:
    record = logging.makeLogRecord(
        {"name": "x", "levelname": "INFO", "msg": "stage done", "stage": "ingest", "elapsed_s": 1.5}
    )
    payload = json.loads(JsonFormatter().format(record))
    assert payload["msg"] == "stage done"
    assert payload["stage"] == "ingest"
    assert payload["elapsed_s"] == 1.5
