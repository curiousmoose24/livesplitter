import json
import logging
from pathlib import Path

import pytest

from concert_splitter import pipeline
from concert_splitter.config import Settings
from concert_splitter.log import JsonFormatter
from concert_splitter.models import AudioAssets, Job, Priors, SignalSet, SourceKind, SplitPlan


def test_run_builds_a_plan(monkeypatch: pytest.MonkeyPatch) -> None:
    assets = AudioAssets(
        analysis_wav=Path("/w/analysis.wav"),
        source_audio=Path("/input/show.flac"),
        source_codec="flac",
        duration_s=60.0,
    )
    monkeypatch.setattr(pipeline, "ingest", lambda _job, _settings: assets)
    monkeypatch.setattr(pipeline, "sound_event_signals", lambda *_a: SignalSet())
    monkeypatch.setattr(pipeline, "structure_signals", lambda *_a: SignalSet())
    job = Job(source="/input/show.flac", kind=SourceKind.audio_file)
    plan = pipeline.run(job, Settings())
    assert plan.job_id == job.id
    assert [(s.start_s, s.end_s, s.title) for s in plan.segments] == [(0.0, 60.0, "Track 01")]


def test_given_priors_skip_the_priors_stage(monkeypatch: pytest.MonkeyPatch) -> None:
    assets = AudioAssets(
        analysis_wav=Path("/w/analysis.wav"),
        source_audio=Path("/input/show.flac"),
        source_codec="flac",
        duration_s=60.0,
    )
    monkeypatch.setattr(pipeline, "ingest", lambda _job, _settings: assets)

    def no_priors(*_a: object) -> None:
        raise AssertionError("build_priors must not run")

    monkeypatch.setattr(pipeline, "build_priors", no_priors)
    seen: list[Priors] = []

    def align(priors: Priors, *_a: object) -> list[object]:
        seen.append(priors)
        return []

    monkeypatch.setattr(pipeline, "compute_signals", lambda *_a: SignalSet())
    monkeypatch.setattr(pipeline, "align_around_talk", align)
    monkeypatch.setattr(
        pipeline, "build_plan", lambda job, p, *_a, **_k: SplitPlan(job_id=job.id, priors=p)
    )
    edited = Priors(artist="Edited")
    job = Job(source="/input/show.flac", kind=SourceKind.audio_file)
    plan = pipeline.run(job, Settings(), priors=edited)
    assert seen == [edited]
    assert plan.priors == edited


def test_json_formatter_includes_extra_fields() -> None:
    record = logging.makeLogRecord(
        {"name": "x", "levelname": "INFO", "msg": "stage done", "stage": "ingest", "elapsed_s": 1.5}
    )
    payload = json.loads(JsonFormatter().format(record))
    assert payload["msg"] == "stage done"
    assert payload["stage"] == "ingest"
    assert payload["elapsed_s"] == 1.5


def test_json_formatter_drops_uvicorn_color_copies() -> None:
    record = logging.makeLogRecord(
        {"name": "uvicorn.error", "levelname": "INFO", "msg": "Started server process [%d]",
         "args": (1,), "color_message": "Started server process [\x1b[36m%d\x1b[0m]"}
    )  # fmt: skip
    payload = json.loads(JsonFormatter().format(record))
    assert payload["msg"] == "Started server process [1]" and "color_message" not in payload


@pytest.mark.parametrize("enabled", [False, True])
def test_fingerprints_vote_only_if_enabled(enabled: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    assets = AudioAssets(
        analysis_wav=Path("/w/analysis.wav"),
        source_audio=Path("/input/show.flac"),
        source_codec="flac",
        duration_s=60.0,
    )
    monkeypatch.setattr(pipeline, "ingest", lambda _job, _settings: assets)
    monkeypatch.setattr(pipeline, "sound_event_signals", lambda *_a: SignalSet())
    monkeypatch.setattr(pipeline, "structure_signals", lambda *_a: SignalSet())
    seen: list[SplitPlan] = []
    monkeypatch.setattr(pipeline, "identify", lambda plan, *_a: seen.append(plan) or plan)
    job = Job(source="/input/show.flac", kind=SourceKind.audio_file)
    plan = pipeline.run(job, Settings(fingerprint_enabled=enabled))
    assert seen == ([plan] if enabled else [])
