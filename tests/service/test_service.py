"""Task 10: job store, worker, watch folder, API and restart behavior."""

import json
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from livesplitter.config import Settings
from livesplitter.models import Job, JobStatus, Priors, SourceKind
from livesplitter.service import joblog
from livesplitter.service.api import Service, create_app
from livesplitter.service.store import JobRecord, JobStore
from livesplitter.service.watch import Watcher
from livesplitter.service.worker import Worker, confident_enough
from tests.service.conftest import FakePipeline, media, plan_for
from tests.synth import have_ffmpeg

needs_ffmpeg = pytest.mark.skipif(not have_ffmpeg(), reason="ffmpeg not installed")


def _job(source: str = "/input/a.flac") -> Job:
    return Job(source=source, kind=SourceKind.audio_file)


# --- store --------------------------------------------------------------------------


def test_store_is_sqlite_wal_on_the_config_volume(settings: Settings, store: JobStore) -> None:
    assert store.path == settings.config_dir / "jobs.db"
    mode = store._db.execute("PRAGMA journal_mode").fetchone()[0]
    assert mode == "wal"


def test_store_round_trip_and_queue_order(store: JobStore) -> None:
    first, second = _job("/i/1.flac"), _job("/i/2.flac")
    store.add(JobRecord(job=first))
    store.add(JobRecord(job=second))
    assert store.next_pending().id == first.id
    store.update(first.id, JobStatus.awaiting_review, plan=plan_for(first))
    assert store.next_pending().id == second.id
    claimed = store.claim_next()
    assert claimed.id == second.id and claimed.status is JobStatus.ingesting
    assert store.claim_next() is None
    store.update(second.id, JobStatus.queued)
    got = store.get(first.id)
    assert got.status is JobStatus.awaiting_review and got.plan.segments[1].title == "Two"
    assert [r.id for r in store.list()] == [second.id, first.id]  # newest first
    assert store.has_job("/i/1.flac") and not store.has_job("/i/other.flac")
    store.update(first.id, export_requested=True)
    assert store.next_pending() is not None and store.count_pending() == 2
    assert store.delete(second.id) and store.get(second.id) is None
    with pytest.raises(KeyError):
        store.update("nope", JobStatus.done)


def test_list_summaries_from_sql_match_the_records(store: JobStore) -> None:
    import datetime as dt

    from livesplitter.service.api import JobSummary

    jobs = [_job(f"/i/{n}.flac") for n in range(4)]
    for job in jobs:
        store.add(JobRecord(job=job))
    plan = plan_for(jobs[1]).model_copy(
        update={"priors": Priors(artist="Them", date=dt.date(2024, 5, 17))}
    )
    store.update(jobs[1].id, JobStatus.awaiting_review, plan=plan, export_requested=True)
    store.update(jobs[2].id, JobStatus.failed, error="ffmpeg exited with 1")
    no_cuts = plan_for(jobs[3]).model_copy(update={"boundaries": []})
    store.update(jobs[3].id, JobStatus.done, plan=no_cuts)
    from_sql = [JobSummary.model_validate(row) for row in store.summaries()]
    assert from_sql == [JobSummary.of(r) for r in store.list()]
    assert {s.min_confidence for s in from_sql} == {None, 0.9}


def test_store_survives_reopening(settings: Settings) -> None:
    a = JobStore.for_config(settings.config_dir)
    job = _job()
    a.add(JobRecord(job=job, auto_export=True))
    a.close()
    b = JobStore.for_config(settings.config_dir)
    assert b.get(job.id).auto_export is True
    b.close()


# --- worker -------------------------------------------------------------------------


def test_worker_runs_a_job_to_review(store: JobStore, settings: Settings,
                                     fake: FakePipeline) -> None:  # fmt: skip
    job = _job()
    store.add(JobRecord(job=job))
    worker = Worker(store, settings)
    assert worker.run_once() is True
    assert worker.run_once() is False  # nothing left
    record = store.get(job.id)
    assert record.status is JobStatus.awaiting_review
    assert record.plan.job_id == job.id and record.assets.duration_s == 100.0
    assert fake.seen == [("ingest", JobStatus.ingesting), ("analyze", JobStatus.analyzing),
                         ("ingest", JobStatus.analyzing)]  # fmt: skip
    assert record.error is None


@pytest.mark.parametrize(
    ("threshold", "confidence", "auto", "expected"),
    [
        (None, 0.99, False, JobStatus.awaiting_review),  # no threshold: always review
        (0.8, 0.9, False, JobStatus.done),  # every boundary above it
        (0.8, 0.7, False, JobStatus.awaiting_review),
        (None, 0.1, True, JobStatus.done),  # --auto forces it
    ],
)
def test_auto_export(store: JobStore, settings: Settings, fake: FakePipeline,
                     threshold, confidence, auto, expected) -> None:  # fmt: skip
    fake.confidence = confidence
    s = settings.model_copy(update={"auto_export_min_confidence": threshold})
    job = _job()
    store.add(JobRecord(job=job, auto_export=auto))
    Worker(store, s).run_once()
    record = store.get(job.id)
    assert record.status is expected
    if expected is JobStatus.done:
        assert ("export", JobStatus.exporting) in fake.seen
        assert record.tracks[0].endswith("01 - One.flac")


def test_requested_export_and_failures(store: JobStore, settings: Settings,
                                       fake: FakePipeline) -> None:  # fmt: skip
    job = _job()
    store.add(JobRecord(job=job))
    worker = Worker(store, settings)
    worker.run_once()
    store.update(job.id, export_requested=True)
    fake.fail_in = "export"
    worker.run_once()
    record = store.get(job.id)
    assert record.status is JobStatus.failed
    assert record.error == "RuntimeError: export broke"
    assert record.export_requested is False and store.next_pending() is None
    fake.fail_in = None
    store.update(job.id, export_requested=True)  # retry from the failed state
    worker.run_once()
    assert store.get(job.id).status is JobStatus.done


def test_rerun_with_priors_uses_them_once(store: JobStore, settings: Settings,
                                          fake: FakePipeline) -> None:  # fmt: skip
    job = _job()
    store.add(JobRecord(job=job, priors=Priors(artist="Someone Else")))
    Worker(store, settings).run_once()
    record = store.get(job.id)
    assert record.plan.priors.artist == "Someone Else" and record.priors is None


def test_confident_enough() -> None:
    plan = plan_for(_job(), 0.75)
    assert confident_enough(plan, 0.7) and not confident_enough(plan, 0.8)
    assert not confident_enough(plan, None)


# --- watch folder -----------------------------------------------------------------------


class Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


@needs_ffmpeg
def test_a_file_being_written_is_not_picked_up(store: JobStore, settings: Settings) -> None:
    clock = Clock()
    watcher = Watcher(store, settings, clock=clock)
    path = media(settings.input_dir, seconds=1.0)
    assert watcher.scan_once() == []  # first sight
    for _ in range(4):  # still growing every 20 s: never stable for 30 s
        clock.t += 20
        media(settings.input_dir, seconds=1.0 + clock.t % 7)
        assert watcher.scan_once() == []
    clock.t += 20
    assert watcher.scan_once() == []  # unchanged for 20 s only
    clock.t += 15
    created = watcher.scan_once()
    assert [r.job.source for r in created] == [str(path)]
    assert created[0].watch_path == str(path) and created[0].job.kind is SourceKind.audio_file
    clock.t += 60
    assert watcher.scan_once() == []  # the job is active: no duplicate


@needs_ffmpeg
def test_watch_ignores_hidden_and_non_media_and_rejects_broken_media(
    store: JobStore, settings: Settings
) -> None:
    clock = Clock()
    watcher = Watcher(store, settings, clock=clock)
    (settings.input_dir / "notes.txt").write_text("setlist")
    (settings.input_dir / ".partial.flac").write_bytes(b"x" * 100)
    (settings.input_dir / "broken.mp3").write_bytes(b"not audio" * 100)
    (settings.input_dir / "sub").mkdir()
    watcher.scan_once()
    clock.t += 31
    created = watcher.scan_once()
    assert [Path(r.job.source).name for r in created] == ["broken.mp3"]
    assert created[0].status is JobStatus.failed and created[0].error
    assert (settings.input_dir / ".failed" / "broken.mp3").is_file()
    assert store.get(created[0].id).job.source.endswith(".failed/broken.mp3")


@needs_ffmpeg
def test_finished_files_move_to_done_or_failed(store: JobStore, settings: Settings,
                                               fake: FakePipeline) -> None:  # fmt: skip
    clock = Clock()
    s = settings.model_copy(update={"auto_export_min_confidence": 0.5})
    watcher, worker = Watcher(store, s, clock=clock), Worker(store, s)
    media(s.input_dir, "a_good.wav")
    media(s.input_dir, "b_bad.wav")
    watcher.scan_once()
    clock.t += 31
    jobs = {Path(r.job.source).name: r.id for r in watcher.scan_once()}
    worker.run_once()  # a_good.wav (queued first: the scan is alphabetical)
    fake.fail_in = "analyze"
    worker.run_once()  # b_bad.wav
    good, bad = store.get(jobs["a_good.wav"]), store.get(jobs["b_bad.wav"])
    assert good.status is JobStatus.done and bad.status is JobStatus.failed
    assert good.job.source == str(s.input_dir / ".done" / "a_good.wav")
    assert good.assets.source_audio == s.input_dir / ".done" / "a_good.wav"  # re-export finds it
    assert (s.input_dir / ".failed" / "b_bad.wav").is_file()
    assert sorted(p.name for p in s.input_dir.iterdir()) == [".done", ".failed"]


# --- API --------------------------------------------------------------------------------


@needs_ffmpeg
def test_api_runs_a_job_end_to_end(client: TestClient, settings: Settings) -> None:
    media(settings.input_dir, "show.wav")
    r = client.post("/jobs", json={"source": "show.wav", "overrides": {"artist": "Them"}})
    assert r.status_code == 201, r.text
    job_id = r.json()["id"]
    assert r.json()["status"] == "queued" and r.json()["source"] == str(
        settings.input_dir / "show.wav"
    )
    assert client.get("/health").json()["pending"] == 1

    assert client.service.worker.run_once()
    detail = client.get(f"/jobs/{job_id}").json()
    assert detail["status"] == "awaiting_review"
    assert detail["overrides"]["artist"] == "Them" and detail["duration_s"] == 100.0
    plan = detail["plan"]
    assert [s["title"] for s in plan["segments"]] == ["One", "Two"]
    listed = client.get("/jobs").json()
    assert listed[0]["n_segments"] == 2 and listed[0]["min_confidence"] == 0.9

    plan["segments"][0]["title"] = "Edited"
    plan["segments"][0]["end_s"] = plan["segments"][1]["start_s"] = 45.0
    r = client.post(f"/jobs/{job_id}/plan", json=plan)
    assert r.status_code == 200, r.text
    assert r.json()["plan"]["segments"][0]["title"] == "Edited"

    r = client.post(f"/jobs/{job_id}/export")
    assert r.status_code == 202
    assert client.service.worker.run_once()
    done = client.get(f"/jobs/{job_id}").json()
    assert done["status"] == "done" and done["tracks"][0].endswith("01 - Edited.flac")

    log = client.get(f"/jobs/{job_id}/log").text
    assert '"msg": "plan ready"' in log and '"msg": "job processed"' in log

    assert client.delete(f"/jobs/{job_id}").status_code == 204
    assert client.get(f"/jobs/{job_id}").status_code == 404
    assert not joblog.log_path(settings.config_dir, job_id).exists()


@needs_ffmpeg
def test_uploads_land_in_the_input_folder_as_jobs(
    client: TestClient, settings: Settings, store: JobStore, tmp_path: Path
) -> None:
    body = media(tmp_path, "src.wav").read_bytes()
    media(settings.input_dir, "show.wav")  # the name is taken: the upload gets "show (2)"
    r = client.post("/jobs/upload?filename=show.wav&auto_export=true", content=body)
    assert r.status_code == 201, r.text
    dst = settings.input_dir.resolve() / "show (2).wav"
    assert r.json()["source"] == str(dst) and dst.read_bytes() == body
    record = store.get(r.json()["id"])
    assert record is not None and record.watch_path == str(dst) and record.auto_export
    watcher = Watcher(store, settings.model_copy(update={"watch_stable_s": 0}))
    watcher.scan_once()
    assert [Path(r.job.source).name for r in watcher.scan_once()] == ["show.wav"]  # not again

    client.service.worker.run_once()  # auto-exported, so the file moves on like a dropped one
    assert (settings.input_dir / ".done" / "show (2).wav").is_file()
    assert list((settings.input_dir / ".uploads").iterdir()) == []


@needs_ffmpeg
@pytest.mark.parametrize(
    ("filename", "body", "why"),
    [("notes.txt", b"x", "not an audio or video"), (".hidden.wav", b"x", "not an audio"),
     ("show.flac", b"", "is empty"), ("show.flac", b"not audio at all", "not playable")],
)  # fmt: skip
def test_bad_uploads_leave_nothing_behind(
    client: TestClient, settings: Settings, filename: str, body: bytes, why: str
) -> None:
    r = client.post(f"/jobs/upload?filename={filename}", content=body)
    assert r.status_code == 422 and why in r.json()["detail"]
    assert [p.name for p in settings.input_dir.rglob("*") if p.is_file()] == []
    assert client.get("/jobs").json() == []


@needs_ffmpeg
def test_api_rejects_bad_requests(client: TestClient, settings: Settings,
                                  store: JobStore, tmp_path: Path) -> None:  # fmt: skip
    outside = media(tmp_path, "elsewhere.wav")
    assert client.post("/jobs", json={"source": str(outside)}).status_code == 422
    assert client.post("/jobs", json={"source": "../elsewhere.wav"}).status_code == 422
    assert client.post("/jobs", json={"source": "missing.flac"}).status_code == 422
    url = client.post("/jobs", json={"source": "https://www.youtube.com/watch?v=abc"})
    assert url.status_code == 201 and url.json()["kind"] == "youtube"

    job_id = url.json()["id"]
    assert client.post(f"/jobs/{job_id}/export").status_code == 409  # nothing to export
    assert client.get("/jobs/nope").status_code == 404
    client.service.worker.run_once()
    plan = client.get(f"/jobs/{job_id}").json()["plan"]
    gap = {**plan, "segments": [plan["segments"][0], {**plan["segments"][1], "start_s": 50.0}]}
    r = client.post(f"/jobs/{job_id}/plan", json=gap)
    assert r.status_code == 422 and "not contiguous" in r.text
    assert client.post(f"/jobs/{job_id}/plan", json={**plan, "job_id": "other"}).status_code == 422
    store.update(job_id, JobStatus.analyzing)  # pretend it's running
    assert client.delete(f"/jobs/{job_id}").status_code == 409
    assert client.post(f"/jobs/{job_id}/export").status_code == 409


def test_health(client: TestClient) -> None:
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["worker"] is False  # background off in tests


# --- restart ----------------------------------------------------------------------------


def test_restart_resumes_queued_and_fails_interrupted_jobs(
    settings: Settings, store: JobStore, fake: FakePipeline
) -> None:
    stuck_file = media(settings.input_dir, "stuck.wav")
    stuck = _job(str(stuck_file))
    store.add(JobRecord(job=stuck, watch_path=str(stuck_file)))
    store.update(stuck.id, JobStatus.analyzing)  # the service died mid-analysis
    waiting = _job("/i/waiting.flac")
    store.add(JobRecord(job=waiting))

    service = Service(settings, store)
    service.start()
    try:
        deadline = time.monotonic() + 10
        while store.get(waiting.id).status is JobStatus.queued and time.monotonic() < deadline:
            time.sleep(0.05)
    finally:
        service.stop()
    failed = store.get(stuck.id)
    assert failed.status is JobStatus.failed
    assert failed.error == "interrupted while analyzing: the service restarted"
    assert (settings.input_dir / ".failed" / "stuck.wav").is_file()
    assert store.get(waiting.id).status is JobStatus.awaiting_review


@needs_ffmpeg
def test_a_job_claimed_by_the_worker_is_off_limits_to_the_api(
    client: TestClient, settings: Settings, store: JobStore
) -> None:
    """The race: Export clicked, then the plan edited while the worker starts exporting."""
    url = client.post("/jobs", json={"source": "https://youtu.be/abc"}).json()["id"]
    client.service.worker.run_once()
    plan = client.get(f"/jobs/{url}").json()["plan"]
    assert client.post(f"/jobs/{url}/export").status_code == 202
    claimed = store.claim_next()  # the worker picks it up
    assert claimed.status is JobStatus.exporting and claimed.export_requested is False
    r = client.post(f"/jobs/{url}/plan", json=plan)
    assert r.status_code == 409 and "exporting" in r.text
    assert client.delete(f"/jobs/{url}").status_code == 409
    assert store.get(url).status is JobStatus.exporting  # untouched


@needs_ffmpeg
def test_a_finished_file_that_could_not_be_moved_is_not_run_again(
    store: JobStore, settings: Settings
) -> None:
    clock = Clock()
    watcher = Watcher(store, settings, clock=clock)
    path = media(settings.input_dir)
    watcher.scan_once()
    clock.t += 31
    (record,) = watcher.scan_once()
    store.update(record.id, JobStatus.done)  # finished, but the move to .done/ failed
    for _ in range(3):
        clock.t += 31
        assert watcher.scan_once() == []
    assert path.exists() and len(store.list()) == 1


def test_a_plan_without_boundaries_is_never_auto_exported() -> None:
    plan = plan_for(_job(), 0.99).model_copy(update={"boundaries": []})
    assert not confident_enough(plan, 0.0)


@needs_ffmpeg
def test_a_file_submitted_through_the_api_is_not_taken_again_by_the_watcher(
    client: TestClient, settings: Settings, store: JobStore, tmp_path: Path
) -> None:
    real = settings.input_dir
    link = tmp_path / "inbox-link"
    link.symlink_to(real)  # input_dir configured through a symlink
    s = settings.model_copy(update={"input_dir": link})
    media(real, "show.wav")
    created = create_app(s, Service(s, store), background=False)
    with TestClient(created) as c:
        assert c.post("/jobs", json={"source": "show.wav"}).status_code == 201
    clock = Clock()
    watcher = Watcher(store, s, clock=clock)
    watcher.scan_once()
    clock.t += 31
    assert watcher.scan_once() == []
    assert len(store.list()) == 1


def test_saving_a_plan_does_not_drop_a_queued_rerun(client: TestClient) -> None:
    job_id = client.post("/jobs", json={"source": "https://youtu.be/abc"}).json()["id"]
    client.service.worker.run_once()
    plan = client.get(f"/jobs/{job_id}").json()["plan"]
    assert client.post(f"/jobs/{job_id}/rerun", json={}).json()["status"] == "queued"
    r = client.post(f"/jobs/{job_id}/plan", json=plan)
    assert r.status_code == 409 and "queued" in r.text
    assert client.get(f"/jobs/{job_id}").json()["status"] == "queued"


def test_the_job_log_follows_the_current_job(settings: Settings) -> None:
    import logging

    handler = joblog.JobLogHandler(settings.config_dir)
    logger = logging.getLogger("tests.joblog")
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    try:
        for job_id, text in [("a", "one"), ("b", "two"), ("a", "three")]:
            with joblog.job_context(job_id):
                logger.info(text)
        logger.info("no job: nowhere")
        path = joblog.log_path(settings.config_dir, "a")
        assert [json.loads(x)["msg"] for x in path.read_text().splitlines()] == ["one", "three"]
        path.unlink()  # the job was deleted, and its id comes back (it never does, but still)
        with joblog.job_context("a"):
            logger.info("four")
        assert json.loads(path.read_text())["msg"] == "four"
    finally:
        logger.removeHandler(handler)
        handler.close()


def test_models_are_unloaded_when_the_queue_runs_empty(
    store: JobStore, settings: Settings, fake: FakePipeline, monkeypatch: pytest.MonkeyPatch
) -> None:
    from livesplitter import pipeline

    released = []
    monkeypatch.setattr(pipeline, "release_models", lambda: released.append(store.count_pending()))
    for name in ("a.flac", "b.flac"):
        store.add(JobRecord(job=_job(f"/input/{name}")))
    worker = Worker(store, settings)
    assert worker.run_once() and released == []  # another job waits: the models stay
    assert worker.run_once() and released == [0]  # the last one: unloaded
    assert not worker.run_once() and released == [0]  # nothing ran: nothing to unload

    keep = Worker(store, settings.model_copy(update={"keep_models_loaded": True}))
    store.add(JobRecord(job=_job("/input/c.flac")))
    assert keep.run_once() and released == [0]


def test_release_models_empties_the_model_caches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from livesplitter import pipeline
    from livesplitter.signals import events, panns

    monkeypatch.setattr(panns, "ensure_weights", lambda d: d / "w.pth")
    monkeypatch.setattr(panns, "load_model", lambda w, device: object())
    events._load.cache_clear()
    assert pipeline.release_models() is False  # nothing loaded
    events._load(tmp_path, "cpu")
    assert events._load.cache_info().currsize == 1
    assert pipeline.release_models() is True
    assert events._load.cache_info().currsize == 0


def test_deleting_a_job_removes_its_plan_json_from_the_album(
    client: TestClient, store: JobStore, settings: Settings
) -> None:
    job_id = client.post("/jobs", json={"source": "https://youtu.be/abc"}).json()["id"]
    client.service.worker.run_once()  # type: ignore[attr-defined]
    album = settings.output_dir / "album"
    album.mkdir()
    (album / "01 - One.flac").write_bytes(b"")
    plan = store.get(job_id).plan
    (album / "plan.json").write_text(plan.model_dump_json())
    store.update(job_id, album_dir=str(album))
    assert client.delete(f"/jobs/{job_id}").status_code == 204
    assert not (album / "plan.json").exists()
    assert (album / "01 - One.flac").exists()  # the album stays

    other = client.post("/jobs", json={"source": "https://youtu.be/def"}).json()["id"]
    client.service.worker.run_once()  # type: ignore[attr-defined]
    theirs = plan.model_copy(update={"job_id": "someone-else"})
    (album / "plan.json").write_text(theirs.model_dump_json())  # another job's export there now
    store.update(other, album_dir=str(album))
    assert client.delete(f"/jobs/{other}").status_code == 204
    assert (album / "plan.json").exists()  # not this job's: kept
