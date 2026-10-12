"""Service test fixtures: temp folders, a store, and a fake pipeline."""

from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from concert_splitter import pipeline
from concert_splitter.config import Settings
from concert_splitter.models import (
    AudioAssets,
    Boundary,
    Job,
    JobStatus,
    Priors,
    Segment,
    SplitPlan,
)
from concert_splitter.service import joblog
from concert_splitter.service.api import Service, create_app
from concert_splitter.service.store import JobStore
from tests.synth import write_wav


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    for d in ("input", "output", "config", "work"):
        (tmp_path / d).mkdir()
    return Settings(
        input_dir=tmp_path / "input", output_dir=tmp_path / "output",
        config_dir=tmp_path / "config", work_dir=tmp_path / "work",
        watch_stable_s=30.0, watch_interval_s=0.05,
    )  # fmt: skip


@pytest.fixture
def store(settings: Settings) -> Iterator[JobStore]:
    s = JobStore.for_config(settings.config_dir)
    yield s
    s.close()


def media(folder: Path, name: str = "show.wav", seconds: float = 1.0) -> Path:
    """A tiny real WAV (ffprobe must accept it)."""
    return write_wav(folder / name, np.zeros(int(22050 * seconds)))


def plan_for(job: Job, confidence: float = 0.9) -> SplitPlan:
    segs = [
        Segment(index=0, start_s=0.0, end_s=40.0, title="One", confidence=confidence),
        Segment(index=1, start_s=40.0, end_s=100.0, title="Two", confidence=confidence),
    ]
    return SplitPlan(
        job_id=job.id, segments=segs,
        boundaries=[Boundary(time_s=40.0, confidence=confidence)],
        priors=Priors(artist="The Band"),
    )  # fmt: skip


@dataclass
class FakePipeline:
    """Stands in for ingest/analyze/export and records what the store said meanwhile."""

    store: JobStore
    confidence: float = 0.9
    fail_in: str | None = None  # "ingest" | "analyze" | "export"
    seen: list[tuple[str, JobStatus]] = field(default_factory=list)
    exports: list[tuple[SplitPlan, Path | None]] = field(default_factory=list)

    def _check(self, stage: str, job_id: str) -> None:
        record = self.store.get(job_id)
        assert record is not None
        self.seen.append((stage, record.status))
        if self.fail_in == stage:
            raise RuntimeError(f"{stage} broke")

    def ingest(self, job: Job, settings: Settings) -> AudioAssets:
        self._check("ingest", job.id)
        src = Path(job.source) if not job.source.startswith("http") else Path("/x/a.opus")
        return AudioAssets(analysis_wav=src, source_audio=src, source_codec="pcm_s16le",
                           duration_s=100.0)  # fmt: skip

    def analyze(self, job: Job, settings: Settings, priors: Priors | None = None):
        self._check("analyze", job.id)
        plan = plan_for(job, self.confidence)
        if priors is not None:
            plan = plan.model_copy(update={"priors": priors})
        return plan, self.ingest(job, settings)

    def export(self, plan: SplitPlan, assets: AudioAssets, settings: Settings,
               replace: Path | None = None) -> list[Path]:  # fmt: skip
        self._check("export", plan.job_id)
        self.exports.append((plan, replace))
        folder = replace or settings.output_dir / "The Band" / "album"
        return [folder / f"{s.index + 1:02d} - {s.title}.flac" for s in plan.segments]


@pytest.fixture
def fake(store: JobStore, monkeypatch: pytest.MonkeyPatch) -> FakePipeline:
    f = FakePipeline(store)
    monkeypatch.setattr(pipeline, "ingest", f.ingest)
    monkeypatch.setattr(pipeline, "analyze", f.analyze)
    monkeypatch.setattr(pipeline, "export", f.export)
    return f


@pytest.fixture
def client(settings: Settings, store: JobStore, fake: FakePipeline) -> Iterator[TestClient]:
    """The API with its worker stopped: tests call ``client.service.worker.run_once()``."""
    service = Service(settings, store)
    joblog.install(settings.config_dir)
    with TestClient(create_app(settings, service, background=False)) as c:
        c.service = service  # type: ignore[attr-defined]
        yield c
