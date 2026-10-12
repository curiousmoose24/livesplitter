"""Ingest unit tests. subprocess, ffprobe and yt-dlp are mocked; no media is touched."""

import subprocess
import sys
from pathlib import Path
from typing import Any, ClassVar

import pytest
import yt_dlp

from concert_splitter.config import Settings
from concert_splitter.ingest import detect, ingest, local, tools, youtube
from concert_splitter.ingest.tools import IngestError
from concert_splitter.models import Job, SourceKind


def _audio(index: int, codec: str, **kw: Any) -> dict[str, Any]:
    return {"index": index, "codec_type": "audio", "codec_name": codec, **kw}


def _info(*streams: dict[str, Any], duration: str | None = "60.0", **fmt: Any) -> dict[str, Any]:
    return {
        "streams": list(streams),
        "chapters": [],
        "format": {"duration": duration, **fmt} if duration else dict(fmt),
    }


COVER_ART = {
    "index": 1,
    "codec_type": "video",
    "codec_name": "mjpeg",
    "disposition": {"attached_pic": 1},
}
REAL_VIDEO = {"index": 0, "codec_type": "video", "codec_name": "h264", "disposition": {}}


# --- source detection -------------------------------------------------------------


@pytest.mark.parametrize(
    "source",
    [
        "https://www.youtube.com/watch?v=abc",
        "http://youtu.be/abc",
        "https://vimeo.com/123",
    ],
)
def test_detect_url(source: str) -> None:
    assert detect.detect_kind(source) is SourceKind.youtube


@pytest.mark.parametrize(
    ("name", "info", "expected"),
    [
        ("show.mkv", _info(REAL_VIDEO, _audio(1, "aac")), SourceKind.video_file),
        # real video stream wins even with an audio-looking extension
        ("show.bin", _info(REAL_VIDEO, _audio(1, "aac")), SourceKind.video_file),
        # video container with no video stream: still extracted
        ("show.mp4", _info(_audio(0, "aac")), SourceKind.video_file),
        ("show.flac", _info(_audio(0, "flac")), SourceKind.audio_file),
        # embedded cover art is not video
        ("show.flac", _info(_audio(0, "flac"), COVER_ART), SourceKind.audio_file),
        ("show.mp3", _info(_audio(0, "mp3"), COVER_ART), SourceKind.audio_file),
    ],
)
def test_detect_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    info: dict[str, Any],
    expected: SourceKind,
) -> None:
    path = tmp_path / name
    path.write_bytes(b"x")
    monkeypatch.setattr(detect, "probe", lambda _p: info)
    assert detect.detect_kind(str(path)) is expected


@pytest.mark.parametrize("source", ["/nonexistent/show.flac", "ftp://host/show.flac"])
def test_detect_rejects_missing(source: str) -> None:
    with pytest.raises(IngestError):
        detect.detect_kind(source)


# --- command helper ---------------------------------------------------------------


def test_run_cmd_failure_includes_stderr(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run(args: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args, 1, stdout="", stderr="moov atom not found")

    monkeypatch.setattr(tools.subprocess, "run", fake_run)
    with pytest.raises(IngestError, match="ffmpeg exited with 1: moov atom not found"):
        tools.run_cmd(["ffmpeg", "-i", "x"])


def test_run_cmd_missing_binary(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run(*_a: Any, **_kw: Any) -> None:
        raise FileNotFoundError

    monkeypatch.setattr(tools.subprocess, "run", fake_run)
    with pytest.raises(IngestError, match="not found on PATH"):
        tools.run_cmd(["ffprobe"])


def test_probe_invalid_json(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        tools, "run_cmd", lambda args: subprocess.CompletedProcess(args, 0, "not json", "")
    )
    with pytest.raises(IngestError, match="invalid JSON"):
        tools.probe(Path("x"))


# --- command construction ---------------------------------------------------------


def test_extract_copy_cmd() -> None:
    cmd = tools.extract_copy_cmd(Path("/in/a.mp4"), 1, Path("/w/source.m4a"))
    assert cmd == [
        "ffmpeg", "-nostdin", "-hide_banner", "-nostats", "-y", "-i", "/in/a.mp4",
        "-map", "0:1", "-vn", "-sn", "-dn", "-c:a", "copy", "-map_metadata", "0",
        "/w/source.m4a",
    ]  # fmt: skip


def test_extract_flac_cmd_transcodes_to_flac() -> None:
    cmd = tools.extract_flac_cmd(Path("/in/a.mp4"), 2, Path("/w/source.flac"))
    assert cmd[cmd.index("-c:a") + 1] == "flac"
    assert cmd[cmd.index("-map") + 1] == "0:2"


def test_analysis_wav_cmd() -> None:
    cmd = tools.analysis_wav_cmd(Path("/in/a.flac"), 0, Path("/w/analysis.wav.part"))
    assert cmd == [
        "ffmpeg", "-nostdin", "-hide_banner", "-nostats", "-y", "-i", "/in/a.flac",
        "-map", "0:0", "-vn", "-sn", "-dn",
        "-ac", "1", "-ar", "22050", "-c:a", "pcm_s16le",
        "-map_metadata", "-1", "-f", "wav", "/w/analysis.wav.part",
    ]  # fmt: skip


def test_ffprobe_cmd() -> None:
    cmd = tools.ffprobe_cmd(Path("/in/a.flac"))
    assert cmd[0] == "ffprobe"
    assert {"-show_format", "-show_streams", "-show_chapters"} <= set(cmd)
    assert cmd[-1] == "/in/a.flac"


@pytest.mark.parametrize(
    ("codec", "ext"),
    [("aac", ".m4a"), ("alac", ".m4a"), ("opus", ".opus"), ("flac", ".flac"),
     ("mp3", ".mp3"), ("ac3", ".mka"), ("pcm_s24le", ".mka")],
)  # fmt: skip
def test_container_for_codec(codec: str, ext: str) -> None:
    assert tools.container_for_codec(codec) == ext


def test_pick_audio_stream() -> None:
    info = _info(
        REAL_VIDEO,
        _audio(1, "aac", bit_rate="128000", channels=2),
        _audio(2, "ac3", bit_rate="448000", channels=6, disposition={"default": 1}),
        _audio(3, "flac", channels=2),
    )
    assert tools.pick_audio_stream(info)["index"] == 3  # lossless first
    info["streams"].pop()
    assert tools.pick_audio_stream(info)["index"] == 2  # then the default track
    with pytest.raises(IngestError, match="no audio stream"):
        tools.pick_audio_stream(_info(REAL_VIDEO))


def test_duration_falls_back_to_stream() -> None:
    assert tools.duration_of(_info(_audio(0, "aac", duration="12.5"), duration=None)) == 12.5
    assert tools.duration_of(_info(_audio(0, "aac"), duration="N/A")) is None


# --- local files ------------------------------------------------------------------


class CmdRecorder:
    """Stands in for ``run_cmd``: records calls, creates output files, can fail."""

    def __init__(self, fail_when: str | None = None) -> None:
        self.calls: list[list[str]] = []
        self.fail_when = fail_when

    def __call__(self, args: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        self.calls.append(args)
        if self.fail_when and self.fail_when in args:
            raise IngestError("ffmpeg exited with 1: codec not supported in container")
        Path(args[-1]).write_bytes(b"out")
        return subprocess.CompletedProcess(args, 0, "", "")


def test_extract_audio_prefers_stream_copy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rec = CmdRecorder()
    monkeypatch.setattr(local, "run_cmd", rec)
    out = local.extract_audio(Path("/in/a.mp4"), _info(REAL_VIDEO, _audio(1, "aac")), tmp_path)
    assert out == tmp_path / "source.m4a"
    assert len(rec.calls) == 1
    assert "copy" in rec.calls[0]


def test_extract_audio_falls_back_to_flac(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rec = CmdRecorder(fail_when="copy")
    monkeypatch.setattr(local, "run_cmd", rec)
    out = local.extract_audio(Path("/in/a.mkv"), _info(REAL_VIDEO, _audio(1, "ac3")), tmp_path)
    assert out == tmp_path / "source.flac"
    assert [c[c.index("-c:a") + 1] for c in rec.calls] == ["copy", "flac"]
    assert not (tmp_path / "source.mka").exists()  # failed partial output removed


@pytest.mark.parametrize("codec", ["pcm_s16le", "pcm_s24be", "truehd", "wavpack"])
def test_extract_audio_lossless_goes_straight_to_flac(
    codec: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rec = CmdRecorder()
    monkeypatch.setattr(local, "run_cmd", rec)
    out = local.extract_audio(Path("/in/a.mov"), _info(REAL_VIDEO, _audio(1, codec)), tmp_path)
    assert out == tmp_path / "source.flac"
    assert [c[c.index("-c:a") + 1] for c in rec.calls] == ["flac"]


def test_file_meta_normalizes_chapters() -> None:
    info = _info(_audio(0, "flac"), tags={"TITLE": "Live at X", "COMMENT": "1. Song 0:00"})
    info["chapters"] = [
        {"start_time": "0.000000", "end_time": "200.5", "tags": {"title": "Song A"}},
        {"start_time": "200.5", "end_time": "400.0", "tags": {}},
    ]
    meta = local.file_meta(Path("/in/show.flac"), info)
    assert meta["title"] == "Live at X"
    assert meta["description"] == "1. Song 0:00"
    assert meta["chapters"] == [
        {"start_time": 0.0, "end_time": 200.5, "title": "Song A"},
        {"start_time": 200.5, "end_time": 400.0, "title": ""},
    ]


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(work_dir=tmp_path / "work", input_dir=tmp_path / "input")


def test_ingest_audio_file_in_place(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    settings.input_dir.mkdir()
    src = settings.input_dir / "show.flac"
    src.write_bytes(b"original")
    rec = CmdRecorder()
    monkeypatch.setattr("concert_splitter.ingest.run_cmd", rec)
    monkeypatch.setattr(
        "concert_splitter.ingest.probe", lambda _p: _info(_audio(0, "flac"), COVER_ART)
    )

    job = Job(source=str(src), kind=SourceKind.audio_file)
    assets = ingest(job, settings)

    assert assets.source_audio == src
    assert assets.source_codec == "flac"
    assert assets.duration_s == 60.0
    assert assets.analysis_wav == settings.work_dir / job.id / "analysis.wav"
    assert assets.analysis_wav.is_file()
    assert not (settings.work_dir / job.id / "analysis.wav.part").exists()
    assert assets.source_meta["source"] == str(src)
    assert src.read_bytes() == b"original"
    assert len(rec.calls) == 1  # only the analysis WAV


def test_ingest_failed_analysis_leaves_no_partial(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = tmp_path / "show.flac"
    src.write_bytes(b"x")
    monkeypatch.setattr("concert_splitter.ingest.run_cmd", CmdRecorder(fail_when="pcm_s16le"))
    monkeypatch.setattr("concert_splitter.ingest.probe", lambda _p: _info(_audio(0, "flac")))
    job = Job(source=str(src), kind=SourceKind.audio_file)
    with pytest.raises(IngestError):
        ingest(job, settings)
    assert list((settings.work_dir / job.id).iterdir()) == []


# --- YouTube ----------------------------------------------------------------------


class FakeYDL:
    """Minimal stand-in for ``yt_dlp.YoutubeDL``."""

    last_opts: ClassVar[dict[str, Any]] = {}
    error: Exception | None = None
    n_comments = 3

    def __init__(self, opts: dict[str, Any]) -> None:
        FakeYDL.last_opts = opts

    def __enter__(self) -> "FakeYDL":
        return self

    def __exit__(self, *_exc: object) -> None:
        return None

    def extract_info(self, url: str, download: bool) -> dict[str, Any]:
        if FakeYDL.error:
            raise FakeYDL.error
        assert download
        default = Path(self.last_opts["outtmpl"]["default"])
        media = default.with_name("source.webm")
        media.write_bytes(b"opus")
        Path(self.last_opts["outtmpl"]["thumbnail"]).with_suffix(".jpg").write_bytes(b"jpg")
        return {
            "title": "Band - Live at The Venue (2023)",
            "description": "0:00 Intro\n3:10 Song",
            "chapters": [{"start_time": 0.0, "end_time": 190.0, "title": "Intro"}],
            "comments": [
                {
                    "id": str(i),
                    "parent": "root",
                    "author": "a",
                    "text": f"c{i}",
                    "like_count": i,
                    "author_thumbnail": "drop me",
                }
                for i in range(FakeYDL.n_comments)
            ],
            "upload_date": "20230102",
            "uploader": "Uploader",
            "webpage_url": url,
            "format_id": "251",
            "requested_downloads": [{"filepath": str(media)}],
        }


@pytest.fixture
def fake_ydl(monkeypatch: pytest.MonkeyPatch) -> type[FakeYDL]:
    FakeYDL.error = None
    FakeYDL.n_comments = 3
    monkeypatch.setattr(youtube.yt_dlp, "YoutubeDL", FakeYDL)
    return FakeYDL


def test_ydl_options(tmp_path: Path) -> None:
    opts = youtube.ydl_options(tmp_path, Settings())
    assert opts["format"] == "bestaudio/best"
    assert opts["writeinfojson"] and opts["writethumbnail"]
    assert opts["postprocessors"][0]["key"] == "FFmpegThumbnailsConvertor"
    assert opts["postprocessors"][0]["format"] == "jpg"
    assert opts["getcomments"] is False
    assert opts["noplaylist"] is True
    assert opts["outtmpl"]["default"].startswith(str(tmp_path))


def test_ydl_options_comments_opt_in(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CS_FETCH_COMMENTS", "true")
    monkeypatch.setenv("CS_MAX_COMMENTS", "50")
    opts = youtube.ydl_options(tmp_path, Settings())
    assert opts["getcomments"] is True
    # 50 comments, any number of top-level threads, no replies
    assert opts["extractor_args"]["youtube"]["max_comments"] == ["50", "all", "0"]


def test_download_metadata(tmp_path: Path, fake_ydl: type[FakeYDL]) -> None:
    fake_ydl.n_comments = 600
    media, meta = youtube.download("https://youtu.be/x", tmp_path, Settings(fetch_comments=True))
    assert media == tmp_path / "source.webm"
    assert meta["title"] == "Band - Live at The Venue (2023)"
    assert meta["chapters"][0]["title"] == "Intro"
    assert meta["upload_date"] == "20230102"
    assert meta["uploader"] == "Uploader"
    assert meta["thumbnail"] == str(tmp_path / "thumbnail.jpg")
    assert len(meta["comments"]) == 500  # capped at max_comments
    assert "author_thumbnail" not in meta["comments"][0]
    assert meta["comments"][2]["like_count"] == 2


def test_download_error_becomes_ingest_error(tmp_path: Path, fake_ydl: type[FakeYDL]) -> None:
    fake_ydl.error = yt_dlp.utils.DownloadError("ERROR: Video unavailable")
    with pytest.raises(IngestError, match="Video unavailable"):
        youtube.download("https://youtu.be/x", tmp_path, Settings())


def test_ingest_youtube(
    settings: Settings, fake_ydl: type[FakeYDL], monkeypatch: pytest.MonkeyPatch
) -> None:
    rec = CmdRecorder()
    monkeypatch.setattr("concert_splitter.ingest.run_cmd", rec)
    monkeypatch.setattr("concert_splitter.ingest.probe", lambda _p: _info(_audio(0, "opus")))
    job = Job(source="https://youtu.be/x", kind=SourceKind.youtube)
    assets = ingest(job, settings)
    assert assets.source_audio == settings.work_dir / job.id / "source.webm"
    assert assets.source_codec == "opus"
    assert assets.source_meta["webpage_url"] == "https://youtu.be/x"
    assert assets.source_meta["source"] == "https://youtu.be/x"


def test_ingest_youtube_muxed_fallback_extracts_audio(
    settings: Settings, fake_ydl: type[FakeYDL], monkeypatch: pytest.MonkeyPatch
) -> None:
    probes = iter([_info(REAL_VIDEO, _audio(1, "aac")), _info(_audio(0, "aac"))])
    wav = _info(_audio(0, "pcm_s16le"))
    monkeypatch.setattr(
        "concert_splitter.ingest.probe",
        lambda p: wav if p.name == "analysis.wav" else next(probes),
    )
    monkeypatch.setattr("concert_splitter.ingest.run_cmd", CmdRecorder())
    monkeypatch.setattr(local, "run_cmd", CmdRecorder())
    job = Job(source="https://youtu.be/x", kind=SourceKind.youtube)
    assets = ingest(job, settings)
    assert assets.source_audio.name == "source.m4a"
    assert assets.source_codec == "aac"


# --- reuse and duration -----------------------------------------------------------


def _audio_job(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> tuple[Job, CmdRecorder]:
    settings.input_dir.mkdir()
    src = settings.input_dir / "show.mp3"
    src.write_bytes(b"original")
    rec = CmdRecorder()
    monkeypatch.setattr("concert_splitter.ingest.run_cmd", rec)
    return Job(source=str(src), kind=SourceKind.audio_file), rec


def test_duration_comes_from_decoded_wav(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    # VBR MP3 without a Xing header: the container duration is a bitrate guess.
    job, _ = _audio_job(settings, monkeypatch)
    monkeypatch.setattr(
        "concert_splitter.ingest.probe",
        lambda p: (
            _info(_audio(0, "pcm_s16le"), duration="7203.5")
            if p.name == "analysis.wav"
            else _info(_audio(0, "mp3"), duration="6890.0")
        ),
    )
    assert ingest(job, settings).duration_s == 7203.5


def test_second_ingest_reuses_first(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    job, rec = _audio_job(settings, monkeypatch)
    monkeypatch.setattr("concert_splitter.ingest.probe", lambda _p: _info(_audio(0, "mp3")))
    first = ingest(job, settings)
    second = ingest(job, settings)
    assert second == first
    assert len(rec.calls) == 1


def test_changed_source_is_ingested_again(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    job, rec = _audio_job(settings, monkeypatch)
    monkeypatch.setattr("concert_splitter.ingest.probe", lambda _p: _info(_audio(0, "mp3")))
    ingest(job, settings)
    Path(job.source).write_bytes(b"replaced with a different recording")
    ingest(job, settings)
    assert len(rec.calls) == 2


def test_missing_work_files_are_ingested_again(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    job, rec = _audio_job(settings, monkeypatch)
    monkeypatch.setattr("concert_splitter.ingest.probe", lambda _p: _info(_audio(0, "mp3")))
    ingest(job, settings).analysis_wav.unlink()
    ingest(job, settings)
    assert len(rec.calls) == 2


def test_youtube_is_not_downloaded_twice(
    settings: Settings, fake_ydl: type[FakeYDL], monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = []
    real = youtube.download
    monkeypatch.setattr(youtube, "download", lambda *a: calls.append(a) or real(*a))
    monkeypatch.setattr("concert_splitter.ingest.run_cmd", CmdRecorder())
    monkeypatch.setattr("concert_splitter.ingest.probe", lambda _p: _info(_audio(0, "opus")))
    job = Job(source="https://youtu.be/x", kind=SourceKind.youtube)
    ingest(job, settings)
    ingest(job, settings)
    assert len(calls) == 1


def test_run_cmd_tolerates_undecodable_stderr() -> None:
    # ffmpeg echoes tags in whatever encoding the file used (here latin-1 "café").
    script = "import sys; sys.stderr.buffer.write(b'title: caf\\xe9'); sys.exit(1)"
    with pytest.raises(IngestError, match="title: caf"):
        tools.run_cmd([sys.executable, "-c", script])
