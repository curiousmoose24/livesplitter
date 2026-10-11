"""Ingest against real ffmpeg on generated media."""

import hashlib
import shutil
import subprocess
from pathlib import Path

import pytest

from concert_splitter.config import Settings
from concert_splitter.ingest import detect_kind, ingest
from concert_splitter.ingest.tools import probe
from concert_splitter.models import Job, SourceKind

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed"),
]

DURATION_S = 60


def _ffmpeg(*args: str) -> None:
    subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", *args],
                   check=True)  # fmt: skip


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _audio_packet_md5(path: Path) -> str:
    """MD5 over the first audio stream's packets (stream copy, no decode)."""
    out = subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(path),
         "-map", "0:a:0", "-c", "copy", "-f", "md5", "-"],
        check=True, capture_output=True, text=True,
    )  # fmt: skip
    return out.stdout.strip()


@pytest.fixture(scope="module")
def media(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    d = tmp_path_factory.mktemp("input")
    flac = d / "show.flac"
    _ffmpeg(
        "-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=44100:duration={DURATION_S}",
        "-ac", "2", "-c:a", "flac", "-metadata", "title=Synthetic Show", str(flac),
    )  # fmt: skip
    mp4 = d / "show.mp4"
    _ffmpeg(
        "-f", "lavfi", "-i", f"testsrc=size=160x120:rate=10:duration={DURATION_S}",
        "-f", "lavfi", "-i", f"sine=frequency=330:sample_rate=48000:duration={DURATION_S}",
        "-c:v", "mpeg4", "-c:a", "aac", "-b:a", "128k", "-shortest", str(mp4),
    )  # fmt: skip
    return {"flac": flac, "mp4": mp4}


@pytest.fixture
def settings(tmp_path: Path, media: dict[str, Path]) -> Settings:
    return Settings(work_dir=tmp_path / "work", input_dir=media["flac"].parent)


def _assert_analysis_wav(path: Path) -> None:
    info = probe(path)
    (stream,) = info["streams"]
    assert stream["codec_name"] == "pcm_s16le"
    assert stream["channels"] == 1
    assert int(stream["sample_rate"]) == 22050
    assert float(info["format"]["duration"]) == pytest.approx(DURATION_S, abs=0.1)


def test_flac_used_in_place(media: dict[str, Path], settings: Settings) -> None:
    src = media["flac"]
    before = (_sha256(src), src.stat().st_mtime_ns)
    assert detect_kind(str(src)) is SourceKind.audio_file

    assets = ingest(Job(source=str(src), kind=SourceKind.audio_file), settings)

    assert assets.source_audio == src
    assert assets.source_codec == "flac"
    assert assets.duration_s == pytest.approx(DURATION_S, abs=0.05)
    assert assets.source_meta["title"] == "Synthetic Show"
    _assert_analysis_wav(assets.analysis_wav)
    assert (_sha256(src), src.stat().st_mtime_ns) == before  # input untouched


def test_mp4_audio_stream_copied(media: dict[str, Path], settings: Settings) -> None:
    src = media["mp4"]
    before = _sha256(src)
    assert detect_kind(str(src)) is SourceKind.video_file

    job = Job(source=str(src), kind=SourceKind.video_file)
    assets = ingest(job, settings)

    assert assets.source_audio == settings.work_dir / job.id / "source.m4a"
    out = probe(assets.source_audio)
    assert [s["codec_type"] for s in out["streams"]] == ["audio"]
    assert out["streams"][0]["codec_name"] == "aac"
    assert assets.source_codec == "aac"
    # identical compressed packets → the audio was not re-encoded
    assert _audio_packet_md5(assets.source_audio) == _audio_packet_md5(src)
    assert assets.duration_s == pytest.approx(DURATION_S, abs=0.1)
    _assert_analysis_wav(assets.analysis_wav)
    assert _sha256(src) == before
    assert sorted(p.name for p in assets.analysis_wav.parent.iterdir()) == [
        "analysis.wav",
        "assets.json",
        "source.m4a",
    ]
