"""Task 11: the review UI's pages, media, re-run and settings, and an edit round trip."""

import datetime as dt
import gzip
import json
import logging
import os
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from livesplitter.config import Settings
from livesplitter.models import (
    AudioAssets,
    Job,
    JobStatus,
    Priors,
    SetlistEntry,
    SourceKind,
)
from livesplitter.service import prefs
from livesplitter.service.api import RerunRequest, Service, rerun_priors
from livesplitter.service.store import JobRecord, JobStore
from livesplitter.service.watch import move_processed
from livesplitter.service.worker import Worker
from livesplitter.ui import media
from tests.service.conftest import FakePipeline, plan_for
from tests.synth import have_ffmpeg, write_wav

ROOT = Path(__file__).resolve().parents[2]
needs_ffmpeg = pytest.mark.skipif(not have_ffmpeg(), reason="ffmpeg not installed")


def test_plan_editing_js() -> None:
    """The browser-side edits (drag, split, merge) keep plans contiguous: node's tests."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("node not installed")
    names = (
        "plan.test.mjs",
        "progress.test.mjs",
        "files.test.mjs",
        "sources.test.mjs",
        "apikey.test.mjs",
    )
    tests = [str(ROOT / "tests/ui" / name) for name in names]
    proc = subprocess.run([node, "--test", *tests],
                          capture_output=True, text=True, check=False)  # fmt: skip
    assert proc.returncode == 0, proc.stdout + proc.stderr


# --- pages and static files -----------------------------------------------------------


def test_pages_and_scripts_are_served(client: TestClient) -> None:
    page = client.get("/")
    assert page.status_code == 200 and "text/html" in page.headers["content-type"]
    assert "/static/list.js" in page.text
    assert 'class="logo"' in page.text and "/static/favicon.svg" in page.text  # mic / disk
    review = client.get("/review/anything")
    assert review.status_code == 200 and "/static/review.js" in review.text
    assert 'id="choose-output"' in review.text  # next to Export
    embedded = client.get("/review/anything", params={"embed": ""})  # in a job's row on the list
    assert embedded.status_code == 200 and 'classList.add("embed")' in embedded.text
    for name in (
        "plan.js",
        "review.js",
        "list.js",
        "add.js",
        "progress.js",
        "folders.js",
        "api.js",
        "style.css",
        "report.js",
        "sources.js",
        "apikey.js",
        "copy.js",
        "wave.js",
        "favicon.svg",
    ):
        r = client.get(f"/static/{name}")
        assert r.status_code == 200, name
        # revalidated before each use: an upgrade never mixes old and new modules
        assert r.headers["cache-control"] == "no-cache", name
        assert client.get(f"/static/{name}", headers={"if-none-match": r.headers["etag"]}
                          ).status_code == 304  # fmt: skip
    script = (ROOT / "livesplitter/ui/static/wave.js").read_text()  # the waveform: both pages
    for imported in ("./vendor/wavesurfer-7.12.12/wavesurfer.esm.js",
                     "./vendor/wavesurfer-7.12.12/regions.esm.js"):  # fmt: skip
        assert imported in script
        assert client.get(f"/static/{imported.removeprefix('./')}").status_code == 200
    assert client.get("/static/../service/api.py").status_code == 404


# --- peaks and preview ----------------------------------------------------------------


def _analyzed(store: JobStore, settings: Settings, seconds: float = 3.0) -> JobRecord:
    """A job waiting for review, with a real analysis WAV in its work folder."""
    job = Job(source="/input/show.flac", kind=SourceKind.audio_file,
              status=JobStatus.awaiting_review)  # fmt: skip
    folder = settings.work_dir / job.id
    folder.mkdir(parents=True)
    t = np.arange(int(22050 * seconds)) / 22050
    wav = write_wav(folder / "analysis.wav", 0.5 * np.sin(2 * np.pi * 440 * t) * (t < 1))
    assets = AudioAssets(analysis_wav=wav, source_audio=wav, source_codec="pcm_s16le",
                         duration_s=seconds)  # fmt: skip
    return store.add(JobRecord(job=job, assets=assets, plan=plan_for(job)))


def test_peaks_are_max_per_bucket(tmp_path: Path) -> None:
    x = np.zeros(22050 * 2)
    x[100] = 0.5  # first bucket
    x[22050 + 5] = -1.0  # bucket 20 (of 20 per second)
    peaks, duration = media.compute_peaks(write_wav(tmp_path / "a.wav", x))
    assert duration == 2.0 and len(peaks) == 2 * media.PEAKS_PER_S + 1  # 1102-sample buckets
    assert peaks[0] == 50 and peaks[20] == 100 and sum(peaks) == 150


def test_peaks_endpoint_gzips_and_caches(client: TestClient, store: JobStore,
                                         settings: Settings) -> None:  # fmt: skip
    record = _analyzed(store, settings)
    r = client.get(f"/jobs/{record.id}/peaks")  # httpx accepts gzip and decodes it
    assert r.status_code == 200 and r.headers["content-encoding"] == "gzip"
    data = r.json()
    assert data["duration"] == 3.0 and data["scale"] == 100
    assert len(data["peaks"]) == 61 and max(data["peaks"][:20]) == 50 and data["peaks"][-1] == 0
    cached = settings.work_dir / record.id / media.PEAKS_FILE
    assert json.loads(gzip.decompress(cached.read_bytes())) == data
    plain = client.get(f"/jobs/{record.id}/peaks", headers={"Accept-Encoding": "identity"})
    assert "content-encoding" not in plain.headers and plain.json() == data


@needs_ffmpeg
def test_preview_is_a_seekable_mp3_made_once(client: TestClient, store: JobStore,
                                             settings: Settings) -> None:  # fmt: skip
    record = _analyzed(store, settings)
    r = client.get(f"/jobs/{record.id}/preview.mp3")
    assert r.status_code == 200 and r.headers["content-type"] == "audio/mpeg"
    assert r.headers["accept-ranges"] == "bytes" and len(r.content) > 1000
    part = client.get(f"/jobs/{record.id}/preview.mp3", headers={"Range": "bytes=100-199"})
    assert part.status_code == 206 and part.content == r.content[100:200]
    preview = settings.work_dir / record.id / media.PREVIEW_FILE
    stamp = preview.stat().st_mtime_ns
    client.get(f"/jobs/{record.id}/preview.mp3")
    assert preview.stat().st_mtime_ns == stamp  # not encoded again


def test_media_needs_an_analyzed_job(client: TestClient, store: JobStore) -> None:
    assert client.get("/jobs/nope/peaks").status_code == 404
    queued = store.add(JobRecord(job=Job(source="/input/x.flac", kind=SourceKind.audio_file)))
    assert client.get(f"/jobs/{queued.id}/peaks").status_code == 409
    assert client.get(f"/jobs/{queued.id}/preview.mp3").status_code == 409


@needs_ffmpeg
def test_the_worker_prepares_the_review_media(client: TestClient, settings: Settings) -> None:
    write_wav(settings.input_dir / "show.wav", np.zeros(22050))
    job_id = client.post("/jobs", json={"source": "show.wav"}).json()["id"]
    assert client.service.worker.run_once()  # type: ignore[attr-defined]
    folder = settings.work_dir / job_id
    assert (folder / media.PEAKS_FILE).is_file() and (folder / media.PREVIEW_FILE).is_file()
    assert not list(settings.input_dir.glob("*.mp3"))  # nothing written next to the input


# --- re-run with these priors ---------------------------------------------------------

BASE = Priors(
    artist="Band", venue="Old Venue", source="chapters", complete_timestamps=True,
    entries=[
        SetlistEntry(position=1, title="One", known_start_s=0.0, expected_duration_s=200,
                     mbid="m1"),
        SetlistEntry(position=2, title="Two", known_start_s=200.0),
        SetlistEntry(position=3, title="Three", known_start_s=400.0),
    ],
)  # fmt: skip


def test_rerun_priors_keep_the_setlist_when_titles_are_unchanged() -> None:
    req = RerunRequest(artist="New", date=dt.date(2024, 5, 17), venue_intro="Live on",
                       titles=["One", "Two", "Three"])  # fmt: skip
    same = rerun_priors(BASE, req)
    assert same.entries == BASE.entries and same.complete_timestamps
    assert (same.artist, same.date, same.venue) == ("New", dt.date(2024, 5, 17), None)
    assert same.venue_intro == "Live on"


def test_rerun_priors_rebuild_the_setlist_from_edited_titles() -> None:
    p = rerun_priors(BASE, RerunRequest(titles=["two", " New Song ", "One", ""]))
    assert [(e.position, e.title) for e in p.entries] == [(1, "two"), (2, "New Song"), (3, "One")]
    assert p.entries[0].known_start_s == 200.0  # matched case-insensitively
    assert p.entries[1].known_start_s is None and p.entries[1].mbid is None
    assert p.entries[2].mbid == "m1" and p.entries[2].expected_duration_s == 200
    assert not p.complete_timestamps  # a title without a known start
    assert p.source == "chapters"


def _record_analyze_calls(fake: FakePipeline, monkeypatch) -> list:
    """(job.overrides, priors) of each analyze call."""
    from livesplitter import pipeline

    seen = []

    def analyze(job, s, priors=None):
        seen.append((job.overrides, priors))
        return fake.analyze(job, s, priors)

    monkeypatch.setattr(pipeline, "analyze", analyze)
    return seen


def test_rerun_with_edited_titles_uses_them_as_the_priors(
    client: TestClient, store: JobStore, fake: FakePipeline, monkeypatch
) -> None:
    seen = _record_analyze_calls(fake, monkeypatch)
    record = _analyzed(store, client.service.settings)  # type: ignore[attr-defined]
    r = client.post(f"/jobs/{record.id}/rerun",
                    json={"artist": "Edited", "titles": ["A", "Track 02"]})  # fmt: skip
    assert r.status_code == 202 and r.json()["status"] == "queued"
    queued = store.get(record.id)
    assert queued.priors.artist == "Edited" and queued.job.overrides.artist == "Edited"
    assert [e.title for e in queued.priors.entries] == ["A", "Track 02"]

    assert client.service.worker.run_once()  # type: ignore[attr-defined]
    done = client.get(f"/jobs/{record.id}").json()
    assert done["status"] == "awaiting_review" and done["plan"]["priors"]["artist"] == "Edited"
    assert [e.title for e in seen[-1][1].entries] == ["A", "Track 02"]
    assert store.get(record.id).priors is None  # used up
    assert ("ingest", JobStatus.ingesting) in fake.seen


def test_rerun_without_titles_builds_the_priors_again_from_the_album_fields(
    client: TestClient, store: JobStore, fake: FakePipeline, monkeypatch
) -> None:
    seen = _record_analyze_calls(fake, monkeypatch)
    record = _analyzed(store, client.service.settings)  # type: ignore[attr-defined]
    r = client.post(f"/jobs/{record.id}/rerun", json={"artist": "Fixed", "date": "2024-05-17"})
    assert r.status_code == 202
    assert client.service.worker.run_once()  # type: ignore[attr-defined]
    overrides, priors = seen[-1]
    assert priors is None  # the priors stage runs (setlist.fm with the fixed artist)
    assert (overrides.artist, overrides.date) == ("Fixed", dt.date(2024, 5, 17))


def test_rerun_is_refused_while_running(client: TestClient, store: JobStore) -> None:
    record = _analyzed(store, client.service.settings)  # type: ignore[attr-defined]
    store.update(record.id, JobStatus.exporting)
    assert client.post(f"/jobs/{record.id}/rerun", json={}).status_code == 409
    assert client.post("/jobs/nope/rerun", json={}).status_code == 404


def test_a_rerun_job_from_the_watch_folder_stays_in_done(settings: Settings,
                                                         store: JobStore) -> None:  # fmt: skip
    done_dir = settings.input_dir / ".done"
    done_dir.mkdir()
    src = write_wav(done_dir / "show.wav", np.zeros(100))
    job = Job(source=str(src), kind=SourceKind.audio_file, status=JobStatus.done)
    record = store.add(JobRecord(job=job, watch_path=str(src)))
    assert move_processed(record, store, settings, ok=True) is None
    assert [p.name for p in done_dir.iterdir()] == ["show.wav"]  # no "show (2).wav"


@needs_ffmpeg
def test_moving_a_processed_file_keeps_the_ingest_reusable(settings: Settings,
                                                           store: JobStore) -> None:  # fmt: skip
    from livesplitter.ingest import ingest

    src = write_wav(settings.input_dir / "show.wav", np.zeros(22050))
    job = Job(source=str(src), kind=SourceKind.audio_file)
    assets = ingest(job, settings)
    record = store.add(JobRecord(job=job, assets=assets, watch_path=str(src)))
    moved = move_processed(record, store, settings, ok=True)
    again = ingest(store.get(record.id).job, settings)
    assert again.source_audio == moved
    assert again.analysis_wav.stat().st_mtime_ns == assets.analysis_wav.stat().st_mtime_ns


# --- the auto-export setting ----------------------------------------------------------


def test_threshold_setting_is_saved_and_used_by_the_worker(client: TestClient,
                                                           settings: Settings) -> None:  # fmt: skip
    assert client.get("/settings").json() == {
        "auto_export_min_confidence": None, "input_dir": str(settings.input_dir),
        "output_dir": str(settings.output_dir),
        "export_format": "original", "export_bitrate_kbps": None,
        "live_folder": False, "live_folder_name": "Live",
        "setlistfm_api_key": {"source": None, "hint": None, "check": None},
    }  # fmt: skip
    r = client.put("/settings", json={"auto_export_min_confidence": 0.85})
    assert r.status_code == 200 and r.json()["auto_export_min_confidence"] == 0.85
    assert client.service.worker.settings.auto_export_min_confidence == 0.85  # type: ignore[attr-defined]
    saved = json.loads(prefs.prefs_path(settings).read_text())
    assert saved == {"auto_export_min_confidence": 0.85}
    assert client.put("/settings", json={"auto_export_min_confidence": 1.5}).status_code == 422

    restarted = Settings(**{k: getattr(settings, k) for k in
                            ("input_dir", "output_dir", "config_dir", "work_dir")})  # fmt: skip
    assert restarted.auto_export_min_confidence is None
    Service(restarted, client.service.store)  # type: ignore[attr-defined]
    assert restarted.auto_export_min_confidence == 0.85  # the saved value wins

    client.put("/settings", json={"auto_export_min_confidence": None})
    assert client.service.worker.settings.auto_export_min_confidence is None  # type: ignore[attr-defined]


# --- the setlist.fm API key -----------------------------------------------------------

KEY = "0123456789abcdef-test-key-ab12"


class FakeKeyCheck:
    """setlist.fm's answer to a key check: True, False (refused) or None (no answer)."""

    def __init__(self) -> None:
        self.answer: bool | None = True
        self.asked: list[str] = []

    def __call__(self, key: str) -> bool | None:
        self.asked.append(key)
        return self.answer


@pytest.fixture
def key_check(monkeypatch: pytest.MonkeyPatch) -> FakeKeyCheck:
    check = FakeKeyCheck()
    monkeypatch.setattr(prefs.online, "check_key", check)
    return check


def test_a_setlistfm_key_saved_in_the_ui_is_used_and_never_shown(
    client: TestClient,
    settings: Settings,
    key_check: FakeKeyCheck,
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.INFO):
        r = client.put("/settings", json={"setlistfm_api_key": f"  {KEY} \n"})
    assert r.status_code == 200, r.text
    assert r.json()["setlistfm_api_key"] == {"source": "ui", "hint": "…ab12", "check": "accepted"}
    assert key_check.asked == [KEY]  # trimmed, then checked with setlist.fm
    worker = client.service.worker.settings  # type: ignore[attr-defined]
    assert worker.setlistfm_api_key.get_secret_value() == KEY
    got = client.get("/settings")
    assert KEY not in got.text and got.json()["setlistfm_api_key"]["source"] == "ui"
    assert KEY not in caplog.text and "saved" in caplog.text
    path = prefs.prefs_path(settings)
    assert json.loads(path.read_text()) == {"setlistfm_api_key": KEY}
    assert path.stat().st_mode & 0o077 == 0  # the service's user only

    restarted = Settings(**{k: getattr(settings, k) for k in
                            ("input_dir", "output_dir", "config_dir", "work_dir")})  # fmt: skip
    Service(restarted, client.service.store)  # type: ignore[attr-defined]
    assert restarted.setlistfm_api_key.get_secret_value() == KEY


def test_a_refused_setlistfm_key_is_not_saved(client: TestClient, settings: Settings,
                                              key_check: FakeKeyCheck) -> None:  # fmt: skip
    key_check.answer = False
    r = client.put("/settings", json={"setlistfm_api_key": KEY})
    assert r.status_code == 422 and "refused" in r.text
    assert not prefs.prefs_path(settings).exists()
    assert client.service.worker.settings.setlistfm_api_key is None  # type: ignore[attr-defined]


def test_a_setlistfm_key_is_saved_when_setlistfm_cant_be_reached(
    client: TestClient, key_check: FakeKeyCheck
) -> None:
    key_check.answer = None
    r = client.put("/settings", json={"setlistfm_api_key": KEY})
    assert r.status_code == 200 and r.json()["setlistfm_api_key"]["check"] == "unreachable"


def test_removing_the_ui_key_goes_back_to_the_environments(
    client: TestClient, settings: Settings, key_check: FakeKeyCheck, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CS_SETLISTFM_API_KEY", "from-the-env-file-zz99")
    client.put("/settings", json={"setlistfm_api_key": KEY, "export_format": "flac"})
    r = client.put("/settings", json={"setlistfm_api_key": None})
    assert r.json()["setlistfm_api_key"] == {"source": "environment", "hint": "…zz99",
                                             "check": None}  # fmt: skip
    worker = client.service.worker.settings  # type: ignore[attr-defined]
    assert worker.setlistfm_api_key.get_secret_value() == "from-the-env-file-zz99"
    path = prefs.prefs_path(settings)
    assert json.loads(path.read_text()) == {"export_format": "flac"}  # no key left in it
    assert path.stat().st_mode & 0o044  # readable again: nothing secret
    assert key_check.asked == [KEY]  # removing asks setlist.fm nothing


def test_the_key_check_reads_setlistfms_answer() -> None:
    import requests

    from livesplitter.priors import online

    class Answer:
        def __init__(self, status: int) -> None:
            self.status_code = status

    seen = {}

    def get(url, **kw):
        seen.update(kw)
        return Answer(status)

    for status, want in [(200, True), (404, True), (401, False), (403, False),
                         (429, None), (503, None)]:  # fmt: skip
        assert online.check_key("k", get=get) is want, status
    assert seen["headers"]["x-api-key"] == "k"

    def offline(url, **kw):
        raise requests.ConnectionError("no network")

    assert online.check_key("k", get=offline) is None


# --- the job's files ------------------------------------------------------------------


@needs_ffmpeg
def test_files_show_the_import_and_the_export(
    client: TestClient, store: JobStore, settings: Settings, tmp_path: Path
) -> None:
    from livesplitter.service import fileinfo

    src = write_wav(settings.input_dir / "show.wav", np.zeros(22050 * 2))
    flac = tmp_path / "01 - One.flac"
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(src), "-ac", "2", "-ar", "48000",
                    str(flac)], check=True)  # fmt: skip
    job = Job(source=str(src), kind=SourceKind.audio_file, status=JobStatus.done)
    record = store.add(JobRecord(job=job, tracks=[str(flac), str(tmp_path / "gone.flac")]))
    files = client.get(f"/jobs/{record.id}/files").json()
    assert files["audio"] is None  # no assets yet: nothing extracted
    s = files["source"]
    assert (s["name"], s["exists"], s["codec"], s["size_bytes"]) == (
        "show.wav",
        True,
        "pcm_s16le",
        src.stat().st_size,
    )
    assert (s["sample_rate_hz"], s["bit_depth"], s["channels"]) == (22050, 16, 1)
    assert s["bitrate_kbps"] == pytest.approx(352.8) and s["duration_s"] == pytest.approx(2.0)
    one, gone = files["tracks"]
    assert (one["codec"], one["sample_rate_hz"], one["channels"]) == ("flac", 48000, 2)
    assert one["bitrate_kbps"] is not None and not one["has_video"]  # FLAC: the file's average
    assert gone == {**fileinfo.FileInfo(name="gone.flac", path=str(tmp_path / "gone.flac"),
                                        exists=False).model_dump()}  # fmt: skip
    assert client.get("/jobs/nope/files").status_code == 404


# --- the output folder ----------------------------------------------------------------


def test_choosing_the_output_folder(client: TestClient, settings: Settings) -> None:
    root = settings.output_dir.resolve()
    (root / "Live").mkdir()
    (root / ".hidden").mkdir()
    (root / "a.flac").write_bytes(b"")
    top = client.get("/folders").json()
    assert top == {"path": str(root), "root": str(root), "parent": None,
                   "folders": ["Live"], "writable": True}  # fmt: skip
    r = client.post("/folders", json={"parent": str(root / "Live"), "name": " Bootlegs "})
    assert r.status_code == 201 and r.json()["path"] == str(root / "Live" / "Bootlegs")
    assert r.json()["parent"] == str(root / "Live") and r.json()["folders"] == []
    assert client.get("/folders", params={"path": "Live"}).json()["folders"] == ["Bootlegs"]

    r = client.put("/settings", json={"output_dir": str(root / "Live" / "Bootlegs")})
    assert r.status_code == 200 and r.json()["output_dir"] == str(root / "Live" / "Bootlegs")
    assert client.service.worker.settings.output_dir == root / "Live" / "Bootlegs"  # type: ignore[attr-defined]
    client.put("/settings", json={"auto_export_min_confidence": 0.7})  # leaves the folder be
    assert json.loads(prefs.prefs_path(settings).read_text()) == {
        "output_dir": str(root / "Live" / "Bootlegs"), "auto_export_min_confidence": 0.7,
    }  # fmt: skip

    restarted = Settings(**{k: getattr(settings, k) for k in
                            ("input_dir", "config_dir", "work_dir")}, output_dir=root)  # fmt: skip
    Service(restarted, client.service.store)  # type: ignore[attr-defined]
    assert restarted.output_dir == root / "Live" / "Bootlegs"  # the saved folder wins
    assert restarted.output_root == root  # and the picker still starts at the env's folder


@pytest.mark.parametrize(
    "path",
    ["..", "/etc", "missing", "Live/../../input", None],
)
def test_the_output_folder_stays_under_the_root(client: TestClient, settings: Settings,
                                                path: str | None) -> None:  # fmt: skip
    (settings.output_dir / "Live").mkdir()
    before = client.get("/settings").json()
    assert client.put("/settings", json={"output_dir": path}).status_code == 422
    assert client.get("/settings").json() == before
    if path is not None:
        assert client.get("/folders", params={"path": path}).status_code == 422


def test_the_picker_hides_and_refuses_the_service_folders(tmp_path: Path) -> None:
    for d in ("input", "config", "work", "music"):
        (tmp_path / d).mkdir()
    s = Settings(input_dir=tmp_path / "input", config_dir=tmp_path / "config",
                 work_dir=tmp_path / "work", output_dir=tmp_path / "music",
                 output_root=tmp_path)  # fmt: skip
    assert prefs.list_folders(s).folders == ["music"]
    with pytest.raises(prefs.FolderError, match="uses itself"):
        prefs.save(s, prefs.Prefs(output_dir=tmp_path / "input"))
    with pytest.raises(prefs.FolderError, match="uses itself"):
        prefs.make_folder(s, tmp_path / "input", "albums")  # into the watch folder
    (tmp_path / "inbox").symlink_to(tmp_path / "input")  # another way in: still refused
    with pytest.raises(prefs.FolderError, match="uses itself"):
        prefs.list_folders(s, tmp_path / "inbox")
    for bad in ("", ".hidden", "a/b", ".."):
        with pytest.raises(prefs.FolderError, match="not a usable"):
            prefs.make_folder(s, tmp_path, bad)


def test_a_saved_output_folder_that_is_gone_is_ignored(settings: Settings) -> None:
    gone = settings.output_dir / "gone"
    prefs.prefs_path(settings).write_text(json.dumps({"output_dir": str(gone)}))
    assert prefs.apply_saved(settings).output_dir == settings.output_dir


def _library(tmp_path: Path) -> Settings:
    """The container's layout: /input, and /music holding the staging and another inbox."""
    tmp_path = tmp_path / "lib"  # (the store fixture has made tmp_path/input already)
    for d in ("input", "config", "work", "music/staging", "music/inbox2"):
        (tmp_path / d).mkdir(parents=True)
    return Settings(input_dir=tmp_path / "input", input_root=tmp_path / "music",
                    output_dir=tmp_path / "music/staging", output_root=tmp_path / "music",
                    config_dir=tmp_path / "config", work_dir=tmp_path / "work",
                    watch_stable_s=0.0)  # fmt: skip


def test_choosing_the_input_folder(tmp_path: Path, store: JobStore) -> None:
    from livesplitter.service.watch import Watcher

    s = _library(tmp_path)
    tmp_path = tmp_path / "lib"
    music = (tmp_path / "music").resolve()
    listing = prefs.list_folders(s, which="input")
    assert (listing.root, listing.folders) == (music, ["inbox2", "staging"])
    saved = prefs.save(s, prefs.Prefs(input_dir=music / "inbox2"))
    assert saved.input_dir == s.input_dir == music / "inbox2"

    watcher = Watcher(store, s)  # reads input_dir at every scan: no restart
    write_wav(music / "inbox2" / "show.wav", np.zeros(22050))
    watcher.scan_once()
    (record,) = watcher.scan_once()
    assert record.job.source == str(music / "inbox2" / "show.wav")

    s.input_dir = tmp_path / "input"  # changed again before the job finished
    moved = move_processed(record, store, s, ok=True)
    assert moved == music / "inbox2" / ".done" / "show.wav"  # next to where it was dropped

    restarted = Settings(**{k: getattr(s, k) for k in ("config_dir", "work_dir", "input_root",
                                                       "output_dir", "output_root")},
                         input_dir=tmp_path / "input")  # fmt: skip
    assert prefs.apply_saved(restarted).input_dir == music / "inbox2"  # the saved one wins


def test_albums_never_land_in_the_input_folder(tmp_path: Path) -> None:
    s = _library(tmp_path)
    tmp_path = tmp_path / "lib"
    music = (tmp_path / "music").resolve()
    for bad in ({"input_dir": music / "staging"},  # the output folder itself
                {"input_dir": music},  # the output folder would be inside it
                {"input_dir": music / "inbox2", "output_dir": music / "inbox2"}):  # fmt: skip
        with pytest.raises(prefs.FolderError, match="split again"):
            prefs.save(s, prefs.Prefs(**bad))
    assert s.input_dir == tmp_path / "input"  # nothing changed
    prefs.save(s, prefs.Prefs(input_dir=music / "inbox2"))
    with pytest.raises(prefs.FolderError, match="uses itself"):  # the output picker: not in it
        prefs.save(s, prefs.Prefs(output_dir=music / "inbox2"))
    assert "inbox2" not in prefs.list_folders(s).folders  # nor offered
    with pytest.raises(prefs.FolderError, match="can't be empty"):
        prefs.save(s, prefs.Prefs(input_dir=None))


def test_a_saved_input_folder_that_is_gone_leaves_the_output_folder_be(tmp_path: Path) -> None:
    s = _library(tmp_path)
    tmp_path = tmp_path / "lib"
    music = (tmp_path / "music").resolve()
    (music / "Live").mkdir()
    prefs.save(s, prefs.Prefs(input_dir=music / "inbox2", output_dir=music / "Live"))
    (music / "inbox2").rmdir()
    restarted = Settings(**{k: getattr(s, k) for k in ("config_dir", "work_dir", "input_root",
                                                       "output_root")},
                         input_dir=tmp_path / "input", output_dir=music / "staging")  # fmt: skip
    prefs.apply_saved(restarted)
    assert (restarted.input_dir, restarted.output_dir) == (tmp_path / "input", music / "Live")


def test_the_folder_api_browses_either_root(client: TestClient, settings: Settings) -> None:
    (settings.input_dir / "sub").mkdir()
    r = client.get("/folders", params={"which": "input"})
    assert r.status_code == 200 and r.json()["root"] == str(settings.input_dir.resolve())
    assert r.json()["folders"] == ["sub"]
    r = client.post("/folders", json={"parent": str(settings.input_dir), "name": "new",
                                      "which": "input"})  # fmt: skip
    assert r.status_code == 201 and (settings.input_dir / "new").is_dir()
    assert client.get("/folders", params={"which": "sideways"}).status_code == 422
    sub = (settings.input_dir / "sub").resolve()  # (settings is the app's own: it changes)
    r = client.put("/settings", json={"input_dir": str(sub)})
    assert r.status_code == 200 and r.json()["input_dir"] == str(sub)
    up = client.post("/jobs/upload", params={"filename": "drop.wav"},
                     content=_wav_bytes())  # fmt: skip
    assert up.status_code == 201, up.text
    assert up.json()["source"] == str(sub / "drop.wav")  # uploads land there too


def _wav_bytes() -> bytes:
    import io
    import wave

    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(22050)
        w.writeframes(b"\0\0" * 22050)
    return buf.getvalue()


def test_export_format_setting(client: TestClient, settings: Settings) -> None:
    r = client.put("/settings", json={"export_format": "mp3", "export_bitrate_kbps": 320})
    assert r.status_code == 200
    worker = client.service.worker.settings  # type: ignore[attr-defined]
    assert (worker.export_format, worker.export_bitrate_kbps) == ("mp3", 320)
    assert client.put("/settings", json={"export_format": "wma"}).status_code == 422
    assert client.put("/settings", json={"export_bitrate_kbps": 5000}).status_code == 422
    client.put("/settings", json={"export_bitrate_kbps": None})  # back to the default
    assert (worker.export_format, worker.export_bitrate_kbps) == ("mp3", None)


def test_unreadable_settings_file_is_ignored(settings: Settings) -> None:
    prefs.prefs_path(settings).write_text('{"auto_export_min_confidence": "lots"}')
    assert prefs.apply_saved(settings).auto_export_min_confidence is None


# --- acceptance: an edited plan round-trips and the export reflects it ----------------


@pytest.mark.slow
@needs_ffmpeg
def test_edited_plan_round_trips_into_the_export(client: TestClient, settings: Settings,
                                                 store: JobStore, monkeypatch) -> None:  # fmt: skip
    from livesplitter import pipeline
    from livesplitter.export import export as real_export
    from tests.export.test_export import assets_for, probe_json, source

    monkeypatch.setattr(pipeline, "export", lambda plan, assets, s, replace=None:
                        real_export(plan, assets, s, replace=replace))  # fmt: skip
    src = source(settings.input_dir, "show.flac", "-c:a", "flac")
    assets = assets_for(src)
    job = Job(source=str(src), kind=SourceKind.audio_file, status=JobStatus.awaiting_review)
    record = store.add(JobRecord(job=job, assets=assets, plan=plan_for(job)))
    plan = client.get(f"/jobs/{record.id}").json()["plan"]

    # what the review page sends: plan_for has cuts at 40 s of a 30 s file; rebuild it
    # as three songs, then move a cut, rename, merge and fill in the album
    d = assets.duration_s
    plan["segments"] = [
        {"index": 0, "start_s": 0.0, "end_s": 10.0, "kind": "song", "title": "A",
         "confidence": 0.9, "reasons": []},
        {"index": 1, "start_s": 10.0, "end_s": 12.5, "kind": "banter", "title": "Talk",
         "confidence": 0.9, "reasons": []},
        {"index": 2, "start_s": 12.5, "end_s": d, "kind": "song", "title": "Track 03",
         "confidence": 0.45, "reasons": ["unlabeled"]},
    ]  # fmt: skip
    plan["boundaries"] = [
        {"time_s": 10.0, "confidence": 1, "reasons": ["set by hand"]},
        {"time_s": 12.5, "confidence": 1, "reasons": ["set by hand"]},
    ]
    plan["priors"].update(artist="Edited Band", date="2024-05-17", venue="The Hall")
    r = client.post(f"/jobs/{record.id}/plan", json=plan)
    assert r.status_code == 200, r.text
    assert client.get(f"/jobs/{record.id}").json()["plan"] == r.json()["plan"]  # round trip

    assert client.post(f"/jobs/{record.id}/export").status_code == 202
    assert client.service.worker.run_once()  # type: ignore[attr-defined]
    done = client.get(f"/jobs/{record.id}").json()
    assert done["status"] == "done", done["error"]
    album = settings.output_dir / "Edited Band" / "2024-05-17 - The Hall"
    assert done["album_dir"] == str(album)
    names = sorted(p.name for p in album.glob("*.flac"))
    assert names == ["01 - A.flac", "02 - Talk.flac", "03 - Track 03.flac"]
    lengths = [float(probe_json(album / n, "format=duration")["format"]["duration"])
               for n in names]  # fmt: skip
    assert lengths == pytest.approx([10.0, 2.5, d - 12.5], abs=0.01)

    # a second edit and export replaces this album instead of adding " (2)"
    edited = done["plan"]
    edited["segments"][0]["title"] = "A (fixed)"
    assert client.post(f"/jobs/{record.id}/plan", json=edited).status_code == 200
    assert client.post(f"/jobs/{record.id}/export").status_code == 202
    assert client.service.worker.run_once()  # type: ignore[attr-defined]
    assert [p.name for p in album.parent.iterdir()] == [album.name]
    assert (album / "01 - A (fixed).flac").is_file() and not (album / "01 - A.flac").exists()


def test_invalid_edited_plans_are_rejected(client: TestClient, store: JobStore,
                                           settings: Settings) -> None:  # fmt: skip
    record = _analyzed(store, settings, seconds=100.0)
    plan = client.get(f"/jobs/{record.id}").json()["plan"]
    gap = json.loads(json.dumps(plan))
    gap["segments"][1]["start_s"] = 41.0
    assert client.post(f"/jobs/{record.id}/plan", json=gap).status_code == 422
    short = json.loads(json.dumps(plan))
    short["segments"][-1]["end_s"] = 80.0
    assert client.post(f"/jobs/{record.id}/plan", json=short).status_code == 422


@pytest.mark.slow
@needs_ffmpeg
def test_reexport_after_the_old_album_was_deleted_uses_the_plain_name(tmp_path: Path) -> None:
    from livesplitter.export import export
    from tests.export.test_export import assets_for, plan_for, source

    src = source(tmp_path, "show.flac", "-c:a", "flac", seconds=10.0)
    a = assets_for(src)
    lib = Settings(output_dir=tmp_path / "lib")
    plan = plan_for(a.duration_s, [5.0], ["One", "Two"])
    album = export(plan, a, lib)[0].parent
    gone = album.with_name(f"{album.name} (2)")  # last export was a copy, deleted by hand
    shutil.rmtree(album)
    assert export(plan, a, lib, replace=gone)[0].parent == album  # not "(2)" again


def test_reexport_only_replaces_this_jobs_album(tmp_path: Path) -> None:
    from livesplitter.export import _same_album

    target = tmp_path / "Band" / "2024-05-17 - Hall"
    assert _same_album(target, target)
    assert _same_album(target.with_name("2024-05-17 - Hall (2)"), target)
    assert not _same_album(target.with_name("2024-05-17 - Hall (live)"), target)
    assert not _same_album(tmp_path / "Other" / target.name, target)


def test_worker_passes_the_previous_album(store: JobStore, settings: Settings,
                                          fake: FakePipeline) -> None:  # fmt: skip
    record = _analyzed(store, settings)
    store.update(record.id, export_requested=True)
    worker = Worker(store, settings)
    assert worker.run_once()
    first = store.get(record.id)
    assert fake.exports[-1][1] is None and first.album_dir is not None
    store.update(record.id, JobStatus.awaiting_review, export_requested=True)
    assert worker.run_once()
    assert fake.exports[-1][1] == Path(first.album_dir)


def test_review_media_is_remade_after_a_new_ingest(store: JobStore, settings: Settings) -> None:
    record = _analyzed(store, settings)
    folder = settings.work_dir / record.id
    before = json.loads(gzip.decompress(media.peaks_gz(record.assets, folder)))
    wav = write_wav(record.assets.analysis_wav, np.zeros(22050 * 3))  # a new ingest
    later = (folder / media.PEAKS_FILE).stat().st_mtime_ns + 1_000_000
    os.utime(wav, ns=(later, later))
    after = json.loads(gzip.decompress(media.peaks_gz(record.assets, folder)))
    assert max(before["peaks"]) == 50 and max(after["peaks"]) == 0


def test_rerun_goes_back_to_review_for_an_auto_job(client: TestClient, store: JobStore) -> None:
    record = _analyzed(store, client.service.settings)  # type: ignore[attr-defined]
    store.update(record.id, auto_export=True)
    client.post(f"/jobs/{record.id}/rerun", json={})
    assert not store.get(record.id).auto_export
    assert client.service.worker.run_once()  # type: ignore[attr-defined]
    assert store.get(record.id).status is JobStatus.awaiting_review


def test_every_theme_has_its_colours_and_applies_before_the_page_draws(client: TestClient) -> None:
    static = ROOT / "livesplitter/ui/static"
    listed = r'\["([a-z-]+)", "[^"]+", (?:null|"(?:light|dark)")\]'
    ids = re.findall(listed, (static / "theme.js").read_text())
    css = (static / "style.css").read_text()
    assert {"system", "light", "dark", "catppuccin-mocha", "nord"} <= set(ids)
    tokens = ("--bg", "--panel", "--chip", "--line", "--text", "--muted", "--accent",
              "--accent-text", "--high", "--mid", "--low", "--wave", "--progress",
              "color-scheme")  # fmt: skip
    for theme in set(ids) - {"system", "light", "dark"}:  # those three: :root and data-scheme
        block = css.split(f':root[data-theme="{theme}"] {{', 1)[1].split("}", 1)[0]
        assert all(f"{t}:" in block for t in tokens), theme
    for page in ("/", "/review/x"):  # in the head, before the stylesheet's colours are drawn
        html = client.get(page).text
        assert html.index("/static/theme.js") < html.index("<body")
        assert html.index("/static/theme.js") < html.index('type="module"')


def test_browser_errors_reach_the_server_log(
    client: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    for page in ("/", "/review/x"):  # loaded before the modules, to catch theirs too
        html = client.get(page).text
        assert html.index("/static/report.js") < html.index('type="module"')
    clicked = 'click on button.danger (row 3) "Delete"'
    report = {"kind": "error", "message": "boom", "stack": "at commit (review.js:97)",
              "page": "/review/x", "last_input": clicked}  # fmt: skip
    with caplog.at_level(logging.WARNING, logger="livesplitter.ui.routes"):
        assert client.post("/ui/errors", json=report).status_code == 204
    rec = next(r for r in caplog.records if r.getMessage() == "browser error")
    got = (rec.kind, rec.error, rec.last_input)  # type: ignore[attr-defined]
    assert got == ("error", "boom", clicked)
    assert client.post("/ui/errors", json={**report, "kind": "other"}).status_code == 422
    assert client.post("/ui/errors", json={**report, "message": "x" * 3000}).status_code == 422

    # a freeze comes with its story: the steps before it, the page's state, the long scripts
    freeze = {"kind": "blocked", "message": "the page was blocked for 11.7 s", "page": "/",
              "recent": ["-2.4 s job opened 5203f586", "-0.3 s change on select#theme → nord"],
              "context": {"theme": "nord", "lite": False, "window": "1600x1000", "elements": 912},
              "scripts": ["11650 ms user-callback list.js setSplit"]}  # fmt: skip
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="livesplitter.ui.routes"):
        assert client.post("/ui/errors", json=freeze).status_code == 204
    rec = next(r for r in caplog.records if r.getMessage() == "browser error")
    assert rec.recent[-1].endswith("→ nord") and rec.context["theme"] == "nord"  # type: ignore[attr-defined]
    assert rec.scripts == freeze["scripts"]  # type: ignore[attr-defined]
    too_many = {**freeze, "recent": ["x"] * 21}
    assert client.post("/ui/errors", json=too_many).status_code == 422


def test_sources_lists_the_sites_yt_dlp_supports(client: TestClient) -> None:
    from livesplitter.ingest.youtube import supported_sites

    data = client.get("/sources").json()
    sites = data["sites"]
    assert data["yt_dlp_version"] and sites == supported_sites()
    assert len(sites) > 500  # yt-dlp has ~1,600 extractors over ~800 sites
    assert {"YouTube", "Bandcamp"} <= set(sites) and "generic" not in sites
    assert sites == sorted(sites, key=str.casefold) and len(set(sites)) == len(sites)
    assert not [s for s in sites if s.lower().startswith("youtube:")]  # one per site
    assert "sources-summary" in client.get("/").text


# --- cover art ------------------------------------------------------------------------


def _image(path: Path, color: str = "red", size: str = "40x20") -> bytes:
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"color={color}:s={size}",
                    "-frames:v", "1", str(path)], check=True)  # fmt: skip
    return path.read_bytes()


@needs_ffmpeg
def test_cover_choices_upload_and_preview(client: TestClient, store: JobStore,
                                          settings: Settings, tmp_path: Path) -> None:  # fmt: skip
    record = _analyzed(store, settings)
    url = f"/jobs/{record.id}"
    assert client.get(f"{url}/covers").json() == {"thumbnail": False, "album": None, "file": False}
    assert client.get(f"{url}/cover/file.jpg").status_code == 404

    png = _image(tmp_path / "mine.png")
    r = client.put(f"{url}/cover/file", content=png)
    assert r.status_code == 200 and r.json()["file"] is True
    assert (settings.work_dir / record.id / "cover-file.png").read_bytes() == png
    preview = client.get(f"{url}/cover/file.jpg")
    assert preview.headers["content-type"] == "image/jpeg" and preview.content[:2] == b"\xff\xd8"
    size = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=width,height",
                           "-of", "csv=p=0", "-"], input=preview.content, capture_output=True,
                          check=True).stdout.decode().strip()  # fmt: skip
    assert size == "40,40"  # squared, as export embeds it

    again = _image(tmp_path / "again.jpg", "blue")
    client.put(f"{url}/cover/file", content=again)  # replaces it
    assert [p.name for p in (settings.work_dir / record.id).glob("cover-file.*")] == [
        "cover-file.jpg"
    ]
    for junk in (b"", b"not a picture at all"):
        r = client.put(f"{url}/cover/file", content=junk)
        assert r.status_code == 422, junk
    assert (settings.work_dir / record.id / "cover-file.jpg").read_bytes() == again  # kept
    assert not list((settings.work_dir / record.id).glob("*.part"))


def test_album_cover_lookup_is_kept_with_the_job(
    client: TestClient, store: JobStore, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    from livesplitter.priors import coverart

    record = _analyzed(store, settings)
    url = f"/jobs/{record.id}"
    seen = {}

    def find(priors, settings_):
        seen["artist"] = priors.artist
        if priors.artist == "Nobody":
            return None
        info = coverart.AlbumCover(
            kind="studio", title="First Album", date="2010-03-01", mbid="rg-1",
            url="https://caa.example/x", songs=2, of=3,
        )  # fmt: skip
        return info, b"\x89PNG fake"

    monkeypatch.setattr(coverart, "find_album_cover", find)
    r = client.post(f"{url}/cover/album")  # the plan's priors
    assert r.status_code == 200 and r.json()["title"] == "First Album"
    assert seen["artist"] == "The Band"
    assert (settings.work_dir / record.id / "cover-album.png").read_bytes() == b"\x89PNG fake"
    assert client.get(f"{url}/covers").json()["album"]["mbid"] == "rg-1"
    r = client.post(f"{url}/cover/album", json={"artist": "Nobody"})  # as edited on the page
    assert r.status_code == 404 and seen["artist"] == "Nobody"
    assert client.get(f"{url}/covers").json()["album"]["mbid"] == "rg-1"  # the old one stays


def test_the_cover_choice_is_saved_with_the_plan(client: TestClient, store: JobStore,
                                                 settings: Settings) -> None:  # fmt: skip
    record = _analyzed(store, settings, seconds=100.0)  # as long as the plan
    plan = client.get(f"/jobs/{record.id}").json()["plan"]
    assert plan["cover"] is None  # the thumbnail, if any
    r = client.post(f"/jobs/{record.id}/plan", json={**plan, "cover": "none"})
    assert r.status_code == 200 and r.json()["plan"]["cover"] == "none"
    assert (
        client.post(f"/jobs/{record.id}/plan", json={**plan, "cover": "poster"}).status_code == 422
    )


@needs_ffmpeg
def test_a_squared_cover_is_made_once_and_again_when_its_picture_changes(tmp_path: Path) -> None:
    pic = tmp_path / "thumbnail.jpg"
    _image(pic, "red", "64x36")
    made = media.cover_preview(pic, tmp_path, "thumbnail")
    assert made.name == "cover-preview-thumbnail.jpg"
    first = made.stat().st_mtime_ns
    assert media.cover_preview(pic, tmp_path, "thumbnail").stat().st_mtime_ns == first  # kept
    os.utime(pic, ns=(first + 10**9, first + 10**9))  # the picture changed
    assert media.cover_preview(pic, tmp_path, "thumbnail").stat().st_mtime_ns > first
    wide = media.cover_preview(pic, tmp_path, "thumbnail_wide")  # its own shape: kept 64x36
    assert wide.name == "cover-preview-thumbnail_wide.jpg" and wide.read_bytes() == pic.read_bytes()


def test_job_summaries_carry_the_cover_choice(client: TestClient, store: JobStore,
                                               settings: Settings) -> None:  # fmt: skip
    record = _analyzed(store, settings)
    listed = next(j for j in client.get("/jobs").json() if j["id"] == record.id)
    assert (listed["cover"], listed["has_thumbnail"]) == (None, False)
    store.update(record.id, plan=record.plan.model_copy(update={"cover": "album"}))
    listed = next(j for j in client.get("/jobs").json() if j["id"] == record.id)
    assert listed["cover"] == "album"


@needs_ffmpeg
def test_the_tracklist_is_what_export_would_write(client: TestClient, store: JobStore,
                                                  settings: Settings) -> None:  # fmt: skip
    record = _analyzed(store, settings, seconds=100.0)  # plan_for: One 0-40, Two 40-100
    plan = client.get(f"/jobs/{record.id}").json()["plan"]
    t = client.post(f"/jobs/{record.id}/tracklist", json=plan).json()
    assert (t["artist"], t["ext"], t["genre"]) == ("The Band", ".flac", "Live")  # a WAV: FLAC
    got = [(x["number"], x["title"], x["file"], x["start_s"], x["end_s"]) for x in t["tracks"]]
    assert got == [(1, "One", "01 - One.flac", 0.0, 40.0), (2, "Two", "02 - Two.flac", 40.0, 100.0)]
    assert t["folder"].startswith(str(settings.output_dir / "The Band"))
    # an unsaved edit: the second one deleted, the first renamed
    plan["segments"][0]["title"] = "Renamed"
    plan["segments"][1]["skip"] = True
    t = client.post(f"/jobs/{record.id}/tracklist", json=plan).json()
    assert [x["file"] for x in t["tracks"]] == ["01 - Renamed.flac"]
    assert (
        client.get(f"/jobs/{record.id}").json()["plan"]["segments"][0]["title"] == "One"
    )  # not saved


@needs_ffmpeg
def test_the_output_folder_is_where_export_would_put_it(client: TestClient, store: JobStore,
                                                        settings: Settings) -> None:  # fmt: skip
    record = _analyzed(store, settings, seconds=100.0)
    plan = client.get(f"/jobs/{record.id}").json()["plan"]
    url = f"/jobs/{record.id}/tracklist"
    t = client.post(url, json=plan).json()
    assert t["folder_state"] == "new" and t["output_dir"] == str(settings.output_dir)
    assert t["files"] == ["01 - One.flac", "02 - Two.flac", f"{Path(t['folder']).name}.cue",
                          "plan.json"]  # no cover: none chosen, no thumbnail  # fmt: skip
    taken = Path(t["folder"])
    taken.mkdir(parents=True)  # another album already has the name
    t = client.post(url, json=plan).json()
    assert (t["folder_state"], t["folder"]) == ("copy", f"{taken} (2)")
    (taken / "01 - Old.flac").write_bytes(b"")  # this job's export, as it was
    store.update(record.id, album_dir=str(taken))
    t = client.post(url, json=plan).json()
    assert (t["folder_state"], t["folder"], t["leaving"]) == (
        "replace",
        str(taken),
        ["01 - Old.flac"],
    )


def test_live_albums_can_have_a_folder_of_their_own(client: TestClient, settings: Settings) -> None:
    r = client.put("/settings", json={"live_folder": True, "live_folder_name": "  Live Sets "})
    assert r.status_code == 200 and (r.json()["live_folder"], r.json()["live_folder_name"]) == (
        True, "Live Sets")  # fmt: skip
    worker = client.service.worker.settings  # type: ignore[attr-defined]
    from livesplitter.export import album_parent

    assert album_parent(worker, "The Band") == settings.output_dir / "The Band" / "Live Sets"
    for bad in ("a/b", ".hidden", "   ", "x:y"):
        assert client.put("/settings", json={"live_folder_name": bad}).status_code == 422, bad
    assert worker.live_folder_name == "Live Sets"
    client.put("/settings", json={"live_folder": False})
    assert album_parent(worker, "The Band") == settings.output_dir / "The Band"
