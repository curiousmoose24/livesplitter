"""Task 13: banter regions, cue phrases and title hints (Whisper itself is faked here)."""

from pathlib import Path

import numpy as np
import pytest

from concert_splitter.config import FRAME_HOP_S, Settings
from concert_splitter.models import AudioAssets, Priors, SetlistEntry, SignalSet
from concert_splitter.signals import banter as bt
from concert_splitter.signals.banter import Utterance, Word

HOP = FRAME_HOP_S


def _speech(n: int, *spans: tuple[float, float], value: float = 0.9) -> SignalSet:
    x = np.zeros(n)
    for a, b in spans:
        x[round(a / HOP) : round(b / HOP)] = value
    return SignalSet(signals={"speech": x, "music": np.zeros(n)})


def _utt(text: str, start: float, step: float = 0.3, p: float = 0.9) -> Utterance:
    words = [
        Word(text=w, start_s=start + i * step, end_s=start + (i + 1) * step - 0.05, probability=p)
        for i, w in enumerate(text.split())
    ]
    return Utterance(start_s=start, end_s=words[-1].end_s, text=text, words=words, confident=True)


def _entries(*titles: str) -> Priors:
    return Priors(entries=[SetlistEntry(position=i + 1, title=t) for i, t in enumerate(titles)])


# --- regions ---------------------------------------------------------------------------------


def test_speech_regions_are_long_enough_padded_and_merged() -> None:
    events = _speech(1000, (10, 11.5), (20, 23), (24.5, 27), (90, 99.95))
    regions = bt.speech_regions(events, 100.0, Settings())
    # 1.5 s is too short; 20-23 and 24.5-27 touch once padded; the last one is clipped
    assert regions == [(19.0, 28.0), (89.0, 100.0)]


def test_no_speech_signal_means_nothing_to_transcribe() -> None:
    assert bt.speech_regions(SignalSet(), 100.0, Settings()) == []
    assert bt.speech_regions(_speech(1000), 100.0, Settings()) == []


# --- phrases and signals ---------------------------------------------------------------------


def test_phrases_match_whole_words_whatever_the_punctuation() -> None:
    utts = [_utt("Thank you! This one\u2019s called Blue Lights.", 10.0), _utt("1-2-3-4!", 20.0)]
    found = bt.find_phrases(utts, ["thank you", "this one's called", "1 2 3 4", "thanks"])
    assert [(text, [w.text for w in words]) for text, words in found] == [
        ("thank you", ["Thank", "you!"]),
        ("this one's called", ["This", "one\u2019s", "called"]),
        ("1 2 3 4", ["1-2-3-4!"]),
    ]
    assert bt.find_phrases([_utt("thankful you", 0.0)], ["thank you"]) == []


def test_cue_bumps_where_songs_end_and_where_the_talk_ends() -> None:
    utts = [_utt("thank you so much", 100.0), _utt("this next one is fast", 102.0)]
    cue = bt.cue_signal(utts, 2000, HOP, None, Settings())
    peaks = np.flatnonzero(bt._peaks(cue)) * HOP
    talk_end = utts[-1].words[-1].end_s  # "next one" peaks where the talk ends, not where said
    assert peaks.tolist() == pytest.approx([100.0, round(talk_end, 1)], abs=0.11)
    assert cue.max() == pytest.approx(0.9, abs=0.01)  # the words' probability


def test_cues_under_music_count_little() -> None:
    utts = [_utt("thank you", 100.0)]
    music = np.zeros(2000)
    music[990:1020] = 0.9  # sung, not said
    assert bt.cue_signal(utts, 2000, HOP, music, Settings()).max() == pytest.approx(0.09, abs=0.01)


def test_banter_mask_covers_the_words() -> None:
    mask = bt.banter_mask([_utt("hello there everyone", 10.0)], 200, HOP)
    assert np.flatnonzero(mask)[[0, -1]].tolist() == [100, 108]


# --- titles ----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "title"),
    [("Blue Lights.", "Blue Lights"), ("blue lights, and it's about", "Blue Lights"),
     ("\u201cRed Skies\u201d", "Red Skies"), ("MMMBop", "MMMBop"), ("...", None),
     ("a b c d e f g h i j", "A B C D E F G H")],
)  # fmt: skip
def test_clean_title(raw: str, title: str | None) -> None:
    assert bt.clean_title(raw) == title


def test_named_titles_ignore_chatter_after_them_loose_ones_must_match_whole() -> None:
    priors = _entries("One", "Blue Lights")
    assert bt.match_entry("Blue Lights and it's about my dog", priors) == (2, 100.0)
    assert bt.match_entry("one more song for you", priors, prefix=False)[1] < 85
    assert bt.match_entry("Blue Light", priors, prefix=False) == (2, pytest.approx(95.2, abs=0.1))


def test_title_hints_with_and_without_a_setlist() -> None:
    utts = [
        _utt("this one's called Blue Lights.", 100.0),
        _utt("this is Red Skies", 200.0),
        _utt("this is great", 300.0),
    ]
    hints = bt.title_hints(utts, Priors(), Settings())
    assert [(h.text, h.named, h.entry_position) for h in hints] == [("Blue Lights", True, None)]

    hints = bt.title_hints(utts, _entries("Red Skies", "Blue Lights"), Settings())
    assert [(h.text, h.named, h.entry_position) for h in hints] == [
        ("Blue Lights", True, 2), ("Red Skies", False, 1)
    ]  # fmt: skip
    assert hints[0].time_s == utts[0].end_s


# --- the stage -------------------------------------------------------------------------------


@pytest.fixture
def assets(tmp_path: Path) -> AudioAssets:
    wav = tmp_path / "analysis.wav"
    wav.touch()
    return AudioAssets(analysis_wav=wav, source_audio=wav, source_codec="pcm_s16le",
                       duration_s=200.0)  # fmt: skip


def test_the_stage_emits_signals_and_hints(
    assets: AudioAssets, monkeypatch: pytest.MonkeyPatch
) -> None:
    doubtful = _utt("thank you", 150.0).model_copy(update={"confident": False})
    utts = [_utt("thank you this one's called Blue Lights", 100.0), doubtful]
    seen: list[list[tuple[float, float]]] = []
    monkeypatch.setattr(bt, "transcribe", lambda _a, regions, _s: seen.append(regions) or utts)
    events = _speech(2000, (100, 103))
    events = events.merge(SignalSet(signals={"gap_score": np.full(2000, 0.3)}))
    out = bt.banter_signals(assets, events, Priors(), Settings())
    assert seen == [[(99.0, 104.0)]]
    assert set(out.signals.signals) == {"banter", "cue_phrase", "gap_score"}
    talk, gap = out.signals["banter"] > 0, out.signals["gap_score"]
    assert (gap[talk] == 1).all() and np.allclose(gap[~talk], 0.3)
    assert out.signals.n_frames == 2000
    assert out.signals["banter"][1500:].max() == 0  # the doubtful one counts for nothing
    assert [h.text for h in out.hints] == ["Blue Lights"]


def test_talk_over_the_band_does_not_open_a_gap(
    assets: AudioAssets, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(bt, "transcribe", lambda *_a: [_utt("everybody sing it with me", 100.0)])
    events = SignalSet(signals={"speech": np.full(2000, 0.9), "music": np.full(2000, 0.9),
                                "gap_score": np.zeros(2000)})  # fmt: skip
    out = bt.banter_signals(assets, events, Priors(), Settings())
    assert out.signals["banter"].max() == 1
    assert out.signals["gap_score"].max() == pytest.approx(0.1)


@pytest.mark.parametrize("why", ["disabled", "no speech", "no whisper"])
def test_the_stage_adds_nothing_when_it_cannot_help(
    why: str, assets: AudioAssets, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(bt, "transcribe", lambda *_a: None)
    events = _speech(2000) if why == "no speech" else _speech(2000, (100, 103))
    out = bt.banter_signals(assets, events, Priors(), Settings(banter_enabled=why != "disabled"))
    assert out.signals.signals == {} and out.hints == []


def test_whisper_failing_to_load_skips_the_stage(
    assets: AudioAssets, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def broken(*_a: object) -> None:
        raise RuntimeError("no network")

    monkeypatch.setattr(bt, "_model", broken)
    settings = Settings(config_dir=tmp_path, device="cpu")
    assert bt.transcribe(assets, [(1.0, 4.0)], settings) is None


def test_the_transcript_cache_is_keyed(tmp_path: Path) -> None:
    path = tmp_path / bt.CACHE_FILE
    utts = [_utt("thank you", 1.0)]
    bt._save_cache(path, "k1", utts)
    assert bt._load_cache(path, "k1") == utts
    assert bt._load_cache(path, "k2") is None
    path.write_text("{not json")
    assert bt._load_cache(path, "k1") is None
