"""Task 14c: fingerprint votes (AcoustID and Shazam themselves are faked here)."""

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from concert_splitter.config import Settings
from concert_splitter.models import AudioAssets, Priors, Segment, SetlistEntry, SplitPlan
from concert_splitter.signals import fingerprint as fp
from concert_splitter.signals.fingerprint import Match
from tests.synth import have_ffmpeg, tone_music, write_wav


def _settings(tmp_path: Path, **kw: Any) -> Settings:
    return Settings(config_dir=tmp_path / "config", fingerprint_enabled=True, **kw)


def _seg(i: int, start: float, end: float, title: str, conf: float = 0.6, **kw: Any) -> Segment:
    return Segment(index=i, start_s=start, end_s=end, title=title, confidence=conf, **kw)


def _plan(*segments: Segment, artist: str | None = "The Band") -> SplitPlan:
    entries = [
        SetlistEntry(position=1, title="Blue Lights"),
        SetlistEntry(position=2, title="Red Skies"),
    ]
    return SplitPlan(
        job_id="j", segments=list(segments), priors=Priors(artist=artist, entries=entries)
    )


def _acoustid(title: str, score: float, artist: str | None = "The Band") -> Match:
    return Match(service="acoustid", title=title, artist=artist, score=score)


def _shazam(title: str, artist: str | None = "The Band") -> Match:
    return Match(service="shazam", title=title, artist=artist)


# --- windows and titles ----------------------------------------------------------------------


def test_the_window_is_the_middle_on_whole_seconds() -> None:
    s = Settings()
    assert fp.window(_seg(0, 100.3, 300.0, "x"), s) == (188.0, 25.0)
    assert fp.window(_seg(0, 10.0, 22.0, "x"), s) == (10.0, 12.0)  # shorter than the window


@pytest.mark.parametrize(
    ("a", "b", "same"),
    [("Blue Lights", "Blue Lights (Live)", True),
     ("Blue Lights - 2011 Remaster", "blue lights", True),
     ("Blue Lights [Demo]", "Blue Light", True),
     ("Blue Lights", "Red Skies", False), ("(Intro)", "(Intro)", True)],
)  # fmt: skip
def test_same_title_ignores_version_tags(a: str, b: str, same: bool) -> None:
    assert fp.same_title(a, b, Settings()) is same


# --- votes -----------------------------------------------------------------------------------


def test_agreement_raises_confidence_disagreement_lowers_it(tmp_path: Path) -> None:
    plan = _plan(_seg(0, 0, 200, "Blue Lights"), _seg(1, 200, 400, "Red Skies"),
                 _seg(2, 400, 600, "Blue Lights"))  # fmt: skip
    out = fp.apply_votes(plan, {
        0: [_acoustid("Blue Lights (Live)", 0.8), _acoustid("Something Else", 0.9)],
        1: [_acoustid("Blue Lights", 0.8)],
        2: [_shazam("Green Fields", artist="Someone Else")],
    }, _settings(tmp_path))  # fmt: skip
    a, b, c = out.segments
    assert a.title == "Blue Lights" and a.confidence == pytest.approx(0.6 + 0.4 * 0.5 * 0.8)
    assert a.reasons == ["title confirmed by fingerprint (acoustid 0.80)"]
    assert b.title == "Red Skies" and b.confidence == pytest.approx(0.6 * (1 - 0.4 * 0.8))
    assert b.reasons == ["fingerprint (acoustid 0.80) hears setlist entry 1 ('Blue Lights')"]
    assert c.title == "Blue Lights"  # never replaced; another artist's match counts half
    assert c.confidence == pytest.approx(0.6 * (1 - 0.4 * 0.7 * 0.5))
    assert c.reasons == ["fingerprint (shazam) hears 'Green Fields' by Someone Else"]


def test_weak_matches_and_banter_count_for_nothing(tmp_path: Path) -> None:
    plan = _plan(_seg(0, 0, 200, "Blue Lights"), _seg(1, 200, 300, "Banter", kind="banter"))
    matches = {0: [_acoustid("Red Skies", 0.3)], 1: [_acoustid("Red Skies", 0.9)]}
    assert fp.apply_votes(plan, matches, _settings(tmp_path)) == plan


def test_an_unlabeled_song_takes_a_strong_matchs_title(tmp_path: Path) -> None:
    plan = _plan(
        _seg(0, 0, 200, "Track 01", 0.3, reasons=["unlabeled"]),
        _seg(1, 200, 400, "Track 02", 0.3, reasons=["unlabeled"]),
        _seg(2, 400, 600, "Track 03", 0.3, reasons=["unlabeled"]),
    )
    out = fp.apply_votes(plan, {
        0: [_acoustid("Green Fields - Live at the BBC", 0.9), _shazam("Green Fields")],
        1: [_acoustid("Green Fields", 0.9, artist="Someone Else")],  # 0.45: too weak to name it
    }, _settings(tmp_path))  # fmt: skip
    a, b, c = out.segments
    assert a.title == "Green Fields"
    assert a.reasons == ["title from fingerprint (acoustid 0.90)",
                         "title confirmed by fingerprint (shazam)"]  # fmt: skip
    assert a.confidence == pytest.approx(0.45 + 0.55 * 0.5 * 0.7)
    assert (b.title, b.confidence) == ("Track 02", 0.3)
    assert b.reasons == [
        "unlabeled",
        "fingerprint (acoustid 0.90) hears 'Green Fields' by Someone Else",
    ]
    assert c == plan.segments[2]


def test_without_the_artist_one_service_alone_names_nothing(tmp_path: Path) -> None:
    unlabeled = {"conf": 0.3, "reasons": ["unlabeled"]}
    a, b = _seg(0, 0, 200, "Track 01", **unlabeled), _seg(1, 200, 400, "Track 02", **unlabeled)
    plan = _plan(a, b, artist=None)
    out = fp.apply_votes(plan, {
        0: [_shazam("Fotonovela (Chapter 1)", artist="Ivan")],  # what a synthetic chord got
        1: [_shazam("Green Fields", artist="Ivan"), _acoustid("Green Fields", 0.6, artist="Ivan")],
    }, _settings(tmp_path))  # fmt: skip
    a, b = out.segments
    assert (a.title, a.confidence) == ("Track 01", 0.3)
    assert a.reasons == ["unlabeled", "fingerprint (shazam) hears 'Fotonovela (Chapter 1)' by Ivan"]
    assert b.title == "Green Fields" and b.reasons == [
        "title from fingerprint (shazam)", "title confirmed by fingerprint (acoustid 0.60)"
    ]  # fmt: skip


def test_parse_acoustid() -> None:
    body = {"status": "ok", "results": [
        {"id": "a", "score": 0.83, "recordings": [
            {"id": "mb1", "title": "Blue Lights", "artists": [{"name": "The Band"}, {"name": "X"}]},
            {"id": "mb2"},  # no metadata
        ]},
        {"id": "b", "score": 0.4},
    ]}  # fmt: skip
    assert fp.parse_acoustid(body) == [
        Match(service="acoustid", title="Blue Lights", artist="The Band, X", score=0.83, mbid="mb1")
    ]


# --- services --------------------------------------------------------------------------------


class _Resp:
    def __init__(self, status: int, body: Any) -> None:
        self.status_code, self._body = status, body

    def json(self) -> Any:
        return self._body


def test_acoustid_posts_the_key_and_fails_softly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(fp, "fpcalc", lambda _clip: (25, "AQAAfp"))
    s = _settings(tmp_path, acoustid_api_key="sekrit")
    sent: list[tuple[str, dict]] = []

    def post(url: str, data: dict, timeout: float) -> _Resp:
        sent.append((url, data))
        return _Resp(200, {"status": "ok", "results": []})

    assert fp.acoustid_matches(tmp_path / "c.wav", s, post=post) == []
    assert sent == [(fp.ACOUSTID_LOOKUP, {"client": "sekrit", "meta": "recordings",
                                          "duration": 25, "fingerprint": "AQAAfp"})]  # fmt: skip
    bad = _Resp(400, {"status": "error", "error": {"code": 4, "message": "invalid API key"}})
    assert fp.acoustid_matches(tmp_path / "c.wav", s, post=lambda *_a, **_k: bad) is None


def test_shazam_runs_apart_and_fails_softly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    s = _settings(tmp_path, fingerprint_shazam=True, fingerprint_shazam_interval_s=0)
    answers = iter([
        subprocess.CompletedProcess([], 0, '{"title": "Blue Lights", "artist": "The Band"}', ""),
        subprocess.CompletedProcess([], 0, "{}", ""),
        subprocess.CompletedProcess([], -11, "", ""),  # segfault
        subprocess.CompletedProcess([], 3, "", "shazamio is not installed"),
    ])  # fmt: skip
    monkeypatch.setattr(fp.subprocess, "run", lambda *_a, **_k: next(answers))
    assert fp.shazam_matches(tmp_path / "c.wav", s) == [_shazam("Blue Lights")]
    assert fp.shazam_matches(tmp_path / "c.wav", s) == []
    assert fp.shazam_matches(tmp_path / "c.wav", s) is None
    assert fp.shazam_matches(tmp_path / "c.wav", s) is None


def test_the_shazam_probe_reports_a_missing_shazamio(tmp_path: Path) -> None:
    try:
        import shazamio  # noqa: F401
    except ImportError:
        proc = subprocess.run(
            [sys.executable, "-m", "concert_splitter.signals.shazam_probe", "x.wav"],
            capture_output=True, text=True, check=False,
        )  # fmt: skip
        assert proc.returncode == 3 and "not installed" in proc.stderr
    else:
        pytest.skip("shazamio is installed")


# --- the stage -------------------------------------------------------------------------------


@pytest.fixture
def assets(tmp_path: Path) -> AudioAssets:
    (tmp_path / "work").mkdir()
    wav = write_wav(tmp_path / "work" / "analysis.wav", tone_music(60.0))
    return AudioAssets(
        analysis_wav=wav, source_audio=wav, source_codec="pcm_s16le", duration_s=60.0
    )


@pytest.mark.skipif(not have_ffmpeg(), reason="ffmpeg not installed")
def test_the_stage_asks_once_caches_and_gives_up_on_a_failing_service(
    assets: AudioAssets, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clips: list[float] = []
    asked = {"acoustid": 0, "shazam": 0}

    def acoustid(clip: Path) -> list[Match]:
        asked["acoustid"] += 1
        clips.append(round(clip.stat().st_size / 2 / 22050, 1))  # mono 16-bit: seconds
        return [_acoustid("Blue Lights", 0.8)]

    def shazam(_clip: Path) -> None:
        asked["shazam"] += 1
        return None

    monkeypatch.setattr(
        fp, "available_services", lambda _s: {"acoustid": acoustid, "shazam": shazam}
    )
    s = _settings(tmp_path)
    plan = _plan(_seg(0, 0, 30, "Blue Lights"), _seg(1, 30, 60, "Red Skies"))
    out = fp.identify(plan, assets, s)
    assert asked == {"acoustid": 2, "shazam": 1} and clips == pytest.approx([25.0, 25.0], abs=0.2)
    assert [round(x.confidence, 2) for x in out.segments] == [0.76, 0.41]
    assert fp.identify(plan, assets, s) == out and asked["acoustid"] == 2  # from the cache
    assert not list((assets.analysis_wav.parent).glob("tmp*"))  # clips cleaned up


def test_a_crash_leaves_the_plan_alone(
    assets: AudioAssets, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(_clip: Path) -> None:
        raise RuntimeError("boom")

    monkeypatch.setattr(fp, "available_services", lambda _s: {"acoustid": broken})
    plan = _plan(_seg(0, 0, 60, "Blue Lights"))
    assert fp.identify(plan, assets, _settings(tmp_path)) is plan


def test_disabled_or_nothing_to_ask_leaves_the_plan_alone(
    assets: AudioAssets, tmp_path: Path
) -> None:
    plan = _plan(_seg(0, 0, 60, "Blue Lights"))
    assert fp.identify(plan, assets, Settings(acoustid_api_key="k")) is plan  # disabled
    assert fp.identify(plan, assets, _settings(tmp_path)) is plan  # no key, no Shazam


@pytest.mark.skipif(not have_ffmpeg() or not shutil.which("fpcalc"), reason="no fpcalc")
def test_fpcalc_fingerprints_a_clip(assets: AudioAssets) -> None:
    duration, fingerprint = fp.fpcalc(assets.analysis_wav)
    assert duration == 60 and len(fingerprint) > 100
    assert fp.fpcalc(assets.analysis_wav.with_name("missing.wav")) is None


def test_a_cached_answer_survives_json(tmp_path: Path) -> None:
    m = _acoustid("Blue Lights", 0.8)
    assert Match.model_validate(json.loads(json.dumps(m.model_dump()))) == m
    assert np.isclose(fp.weight(m, "the band", Settings()), 0.8)
