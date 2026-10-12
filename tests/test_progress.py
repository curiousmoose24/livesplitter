"""Live job progress: the tracker, stage_timer, ffmpeg's position, and the API."""

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from concert_splitter import pipeline, progress
from concert_splitter.ingest.tools import IngestError, run_cmd, silencedetect_cmd
from concert_splitter.log import stage_timer
from concert_splitter.models import Job, JobStatus, SourceKind
from concert_splitter.service.store import JobRecord, JobStore
from tests.service.conftest import client, fake, settings, store  # noqa: F401
from tests.synth import have_ffmpeg, write_wav

log = logging.getLogger(__name__)


class Clock:
    def __init__(self) -> None:
        self.t = 100.0

    def __call__(self) -> float:
        return self.t


def test_stages_steps_and_counts() -> None:
    clock = Clock()
    t = progress.Tracker(("ingest", "signals"), clock=clock)
    assert [s.state for s in t.snapshot().stages] == ["pending", "pending"]
    with progress.tracking(t):
        with stage_timer(log, "ingest"):
            progress.step("Downloading the audio")
            clock.t += 10
            progress.advance(25, 100, "bytes")
            snap = t.snapshot()
            assert snap.stages[0].state == "running" and snap.stages[0].elapsed_s == 10
            assert snap.step is not None and snap.step.text == "Downloading the audio"
            assert (snap.step.done, snap.step.total, snap.step.unit) == (25, 100, "bytes")
            assert snap.step.eta_s == 30  # 25 in 10 s: 75 more take 30 s
            progress.step("Downloading the audio")  # again: the count and clock carry on
            assert t.snapshot().step.done == 25
        with stage_timer(log, "ingest"):  # analyze() re-runs it as a cache hit
            clock.t += 1
        with pytest.raises(RuntimeError), stage_timer(log, "signals"):
            raise RuntimeError("boom")
    snap = t.snapshot()
    assert [(s.state, s.elapsed_s) for s in snap.stages] == [("done", 10), ("failed", 0)]
    assert snap.step is None and snap.elapsed_s == 11


def test_without_a_tracker_nothing_happens() -> None:
    progress.step("x")
    progress.advance(1, 2)
    assert list(progress.counted([b"ab", b"c"], 3, "bytes", size=len)) == [b"ab", b"c"]


def test_counted_reports_as_items_are_consumed() -> None:
    t = progress.Tracker()
    with progress.tracking(t):
        progress.step("Reading")
        seen = []
        for _chunk in progress.counted([np.zeros(22050), np.zeros(11025)], 1.5, "s",
                                      size=len, scale=1 / 22050):  # fmt: skip
            seen.append(t.snapshot().step.done)
    assert seen == [None, 1.0] and t.snapshot().step.done == 1.5


@pytest.mark.skipif(not have_ffmpeg(), reason="ffmpeg not installed")
def test_ffmpeg_reports_its_position(tmp_path: Path) -> None:
    sr = 22050
    x = np.r_[np.full(sr * 20, 0.3), np.zeros(sr * 2), np.full(sr * 8, 0.3)]
    wav = write_wav(tmp_path / "a.wav", np.sin(np.arange(len(x))) * x, sr)
    t = progress.Tracker()
    seen: list[float] = []
    advance = t.advance
    t.advance = lambda done, total=None, unit="": (seen.append(done), advance(done, total, unit))
    with progress.tracking(t):
        proc = run_cmd(silencedetect_cmd(wav, -35, 0.5), progress_s=30.0)
    assert "silence_start: 20" in proc.stderr  # stderr still comes back (silencedetect)
    assert seen and seen == sorted(seen) and seen[-1] == pytest.approx(30.0, abs=0.5)
    with progress.tracking(t), pytest.raises(IngestError, match="exited with"):
        run_cmd(["ffmpeg", "-nostdin", "-i", str(tmp_path / "missing.wav"), "-f", "null", "-"],
                progress_s=1.0)  # fmt: skip


def test_the_api_shows_the_running_job_and_only_it(
    client: TestClient,  # noqa: F811
    store: JobStore,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    job = Job(source="https://example.com/show", kind=SourceKind.youtube)
    store.add(JobRecord(job=job))
    seen: dict[str, Any] = {}
    analyze = pipeline.analyze

    def spy(job: Job, cfg: Any, priors: Any = None) -> Any:
        with stage_timer(log, "priors"):
            progress.step("Looking up studio song lengths on MusicBrainz")
            progress.advance(3, 12, "songs")
            seen["detail"] = client.get(f"/jobs/{job.id}").json()["progress"]
            seen["list"] = client.get("/jobs").json()[0]["progress"]
        return analyze(job, cfg, priors)

    monkeypatch.setattr(pipeline, "analyze", spy)
    assert client.service.worker.run_once()
    detail = seen["detail"]
    assert detail == seen["list"]
    assert [(s["name"], s["state"]) for s in detail["stages"]] == [
        ("ingest", "done"), ("priors", "running"), ("signals", "pending"),
        ("banter", "pending"), ("decide", "pending"),
    ]  # fmt: skip
    assert detail["step"]["text"].startswith("Looking up") and detail["step"]["done"] == 3
    after = client.get(f"/jobs/{job.id}").json()
    assert after["status"] == JobStatus.awaiting_review and after["progress"] is None
