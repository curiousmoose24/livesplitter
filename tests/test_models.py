import datetime as dt
from pathlib import Path

import numpy as np
import pytest
from pydantic import BaseModel, ValidationError

from livesplitter.config import FRAME_HOP_S
from livesplitter.models import (
    AudioAssets,
    Boundary,
    Job,
    JobOverrides,
    JobStatus,
    Priors,
    Segment,
    SetlistEntry,
    SignalSet,
    SourceKind,
    SplitPlan,
    frame_count,
)


def _priors() -> Priors:
    return Priors(
        artist="Band",
        date=dt.date(2024, 5, 17),
        venue="The Fillmore",
        city="San Francisco",
        entries=[
            SetlistEntry(position=1, title="Opener", expected_duration_s=241.5, mbid="abc"),
            SetlistEntry(position=2, title="Closer", known_start_s=250.0),
        ],
        source="chapters",
        complete_timestamps=False,
    )


def _signals(n: int = 50) -> SignalSet:
    rng = np.random.default_rng(0)
    return SignalSet(
        signals={
            "gap_score": rng.random(n, dtype=np.float32),
            "silence": (rng.random(n) > 0.8).astype(np.float32),
        }
    )


MODELS: list[BaseModel] = [
    Job(
        source="https://youtube.com/watch?v=x",
        kind=SourceKind.youtube,
        overrides=JobOverrides(artist="Band", date=dt.date(2024, 5, 17), city="SF"),
    ),
    Job(source="/input/show.flac", kind=SourceKind.audio_file, status=JobStatus.failed),
    AudioAssets(
        analysis_wav=Path("/work/j/analysis.wav"),
        source_audio=Path("/input/show.flac"),
        source_codec="flac",
        duration_s=7200.25,
        source_meta={"title": "t", "chapters": [{"start_time": 0.0, "title": "a"}]},
    ),
    SetlistEntry(position=3, title="Song"),
    _priors(),
    Priors(),
    _signals(),
    SignalSet(),
    Boundary(time_s=250.3, confidence=0.91, reasons=["applause 0.91", "matches chapter 2"]),
    Segment(index=0, start_s=0.0, end_s=250.3, title="Opener", confidence=0.9),
    SplitPlan(
        job_id="j1",
        segments=[
            Segment(index=0, start_s=0.0, end_s=250.3, title="Opener", confidence=0.9),
            Segment(
                index=1, start_s=250.3, end_s=300.0, kind="banter", title="Banter", confidence=0.5
            ),
        ],
        boundaries=[Boundary(time_s=250.3, confidence=0.9)],
        priors=_priors(),
    ),
]


@pytest.mark.parametrize("model", MODELS, ids=lambda m: type(m).__name__)
def test_json_round_trip(model: BaseModel) -> None:
    restored = type(model).model_validate_json(model.model_dump_json())
    assert restored == model


def test_signalset_npz_round_trip(tmp_path: Path) -> None:
    original = SignalSet(frame_hop_s=FRAME_HOP_S, signals=_signals(72_000).signals)
    path = tmp_path / "signals.npz"
    original.save(path)
    loaded = SignalSet.load(path)
    assert loaded == original
    assert loaded.frame_hop_s == FRAME_HOP_S
    for name, arr in original.signals.items():
        assert loaded[name].dtype == arr.dtype
        assert loaded[name].tobytes() == arr.tobytes()


def test_signalset_rejects_misaligned_and_non_1d() -> None:
    with pytest.raises(ValidationError, match="same frame grid"):
        SignalSet(signals={"a": np.zeros(10), "b": np.zeros(11)})
    with pytest.raises(ValidationError, match="1-D"):
        SignalSet(signals={"a": np.zeros((2, 5))})


def test_signalset_merge() -> None:
    a = SignalSet(signals={"x": np.zeros(5)})
    b = SignalSet(signals={"y": np.ones(5)})
    merged = a.merge(b)
    assert set(merged.signals) == {"x", "y"}
    assert merged.n_frames == 5
    np.testing.assert_allclose(merged.times(), [0.0, 0.1, 0.2, 0.3, 0.4])
    with pytest.raises(ValueError, match="hop"):
        a.merge(SignalSet(frame_hop_s=0.5, signals={"z": np.ones(5)}))


def test_frame_count() -> None:
    assert frame_count(10.0) == 100
    assert frame_count(10.05) == 101
    assert frame_count(0.3) == 3  # no float drift: 0.3 / 0.1 == 2.9999999999999996


def test_validation_bounds() -> None:
    with pytest.raises(ValidationError):
        Boundary(time_s=1.0, confidence=1.5)
    with pytest.raises(ValidationError):
        Segment(index=0, start_s=10.0, end_s=10.0, title="x", confidence=0.5)


def test_signalset_cache_key_roundtrip(tmp_path: Path) -> None:
    ss = SignalSet(signals={"gap_score": np.linspace(0, 1, 50)})
    path = tmp_path / "signals_events.npz"
    ss.save(path, cache_key="abc123")
    assert SignalSet.load_cached(path, "abc123") == ss
    assert SignalSet.load_cached(path, "other") is None
    assert SignalSet.load(path) == ss  # key is not a signal
    assert not list(tmp_path.glob("*.part"))


def test_signalset_load_cached_missing_or_corrupt(tmp_path: Path) -> None:
    path = tmp_path / "s.npz"
    assert SignalSet.load_cached(path, "k") is None
    path.write_bytes(b"PK\x03\x04 truncated")
    assert SignalSet.load_cached(path, "k") is None
    SignalSet(signals={"a": [1.0]}).save(path)  # saved without a key
    assert SignalSet.load_cached(path, "k") is None


def test_signalset_reserved_names(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="reserved"):
        SignalSet(signals={"__cache_key__": [1.0]}).save(tmp_path / "s.npz")


def test_blank_overrides_become_none() -> None:
    o = JobOverrides.model_validate({"artist": " ", "date": "", "venue": " Venue ", "city": None})
    assert (o.artist, o.date, o.venue, o.city) == (None, None, "Venue", None)


def test_the_intro_is_a_known_phrase_or_the_users_own() -> None:
    assert JobOverrides(venue_intro=" Recorded at ").venue_intro == "Recorded at"
    assert Priors(venue_intro="Live on").venue_intro == "Live on"
    with pytest.raises(ValidationError):
        Priors(venue_intro="x" * 41)  # a few words, not a title
