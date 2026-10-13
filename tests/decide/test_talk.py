"""Long talk taken out before alignment: an interview becomes banter, not half a song."""

import numpy as np
import pytest

from concert_splitter.config import FRAME_HOP_S, Settings
from concert_splitter.decide import segments as sg
from concert_splitter.decide.align import align
from concert_splitter.decide.talk import STUB_S, Excision, align_around_talk, talk_blocks
from concert_splitter.models import Boundary, Job, Priors, SetlistEntry, SignalSet, SourceKind

HOP = FRAME_HOP_S
JOB = Job(source="https://youtu.be/x", kind=SourceKind.youtube)
SETTINGS = Settings(gap_policy="separate_if_long")
# A radio session: four songs, an 11-minute interview after the second, a minute of talk
# after the third. The songs' studio lengths are unknown.
SONGS = [(15.0, 224.0), (230.0, 488.0), (1155.0, 1347.0), (1406.0, 1748.0)]
TALK = [(0.0, 15.0), (224.0, 230.0), (488.0, 1155.0), (1347.0, 1406.0), (1748.0, 1781.0)]
DURATION_S = 1781.0
PRIORS = Priors(entries=[SetlistEntry(position=i, title=f"Song {i}") for i in range(1, 5)])


def _f(t: float) -> int:
    return round(t / HOP)


def session(sentence_pause_s: float = 3.0, music_in_talk: float = 0.0) -> SignalSet:
    """Talk is transcribed in sentences of 12 s with pauses between them: each pause
    dips the gap score (it is a gap of its own) and the transcript."""
    n = _f(DURATION_S)
    gap, banter = np.zeros(n), np.zeros(n)
    rms, music = np.full(n, -18.0), np.zeros(n)
    for a, b in SONGS:
        music[_f(a) : _f(b)] = 1.0
    for a, b in TALK:
        music[_f(a) : _f(b)] = music_in_talk
        rms[_f(a) : _f(b)] = -32.0
        t = a
        while t < b:
            end = min(b, t + 12.0)
            gap[_f(t) : _f(end)] = 0.9
            banter[_f(t) : _f(end)] = 1.0
            t = end + sentence_pause_s
    return SignalSet(signals={"gap_score": gap, "rms_db": rms, "music": music, "banter": banter})


def _plan(signals: SignalSet, boundaries: list) -> list[tuple[str, float, float]]:
    plan = sg.build_plan(JOB, PRIORS, signals, boundaries, DURATION_S, SETTINGS)
    return [(s.kind, s.start_s, s.end_s) for s in plan.segments]


def test_only_long_talk_without_music_is_a_block() -> None:
    blocks = talk_blocks(session(), SETTINGS.banter_separate_min_s)
    got = [t for b in blocks for t in (b.lo * HOP, b.hi * HOP)]
    assert got == pytest.approx([488.0, 1155.0, 1347.0, 1404.0], abs=0.2)  # last words: 1404
    # sung words Whisper transcribed: talk, but over music
    assert talk_blocks(session(music_in_talk=1.0), SETTINGS.banter_separate_min_s) == []


def test_excision_maps_times_back() -> None:
    blocks = talk_blocks(session(), SETTINGS.banter_separate_min_s)
    cut = Excision(blocks, _f(DURATION_S), HOP)
    assert cut.removed_s == pytest.approx((667.0 - 2 * STUB_S) + (57.0 - 2 * STUB_S), abs=0.3)
    for t in (100.0, 487.0, 1200.0, 1500.0):  # outside the blocks: there and back
        assert cut.outward(cut.inward(t)) == pytest.approx(t, abs=1e-6)
    # a cut in a block's stubs goes to the block's middle
    assert cut.outward(cut.inward(490.0)) == pytest.approx((488.0 + 1155.0) / 2, abs=0.2)
    assert cut.outward(cut.inward(1150.0)) == pytest.approx((488.0 + 1155.0) / 2, abs=0.2)


def test_an_interview_becomes_banter_between_the_songs() -> None:
    signals = session()
    got = _plan(signals, align_around_talk(PRIORS, signals, DURATION_S, SETTINGS))
    kinds = [k for k, _, _ in got]
    # the 6 s "it's ..., live on KEXP" after the first song is banter too (it is talk)
    assert kinds == ["banter", "song", "banter", "song", "banter", "song", "banter", "song",
                     "banter"]  # fmt: skip
    cuts = [start for _, start, _ in got[1:]]  # intro, songs and talk, outro
    assert cuts == pytest.approx([15.0, 224.0, 230.0, 488.0, 1155.0, 1347.0, 1406.0, 1748.0],
                                 abs=3.5)  # fmt: skip


def test_without_the_excision_the_cuts_land_inside_the_interview() -> None:
    """What this fixes: equal-length songs put a cut minutes into the talk."""
    signals = session()
    cuts = [b.time_s for b in align(PRIORS, signals, DURATION_S, SETTINGS)]
    assert any(500.0 < t < 1140.0 for t in cuts)
    got = _plan(signals, align(PRIORS, signals, DURATION_S, SETTINGS))
    # the cut spent in the interview is missing later: a song short, the talk at 1347 s lost
    assert sum(k == "song" for k, _, _ in got) < len(PRIORS.entries)
    assert not any(k == "banter" and abs(a - 1347.0) < 5.0 for k, a, _ in got)


def test_an_interview_stays_with_the_song_under_to_previous() -> None:
    signals = session()
    settings = Settings(gap_policy="to_previous")
    boundaries = align_around_talk(PRIORS, signals, DURATION_S, settings)
    plan = sg.build_plan(JOB, PRIORS, signals, boundaries, DURATION_S, settings)
    got = [(s.kind, s.end_s) for s in plan.segments]
    assert [k for k, _ in got] == ["banter", *["song"] * 4, "banter"]  # intro, outro: their own
    assert [e for _, e in got[1:4]] == pytest.approx([230.0, 1155.0, 1406.0], abs=3.5)


def test_no_long_talk_aligns_as_before() -> None:
    signals = session(sentence_pause_s=3.0)
    quiet = SignalSet(signals={k: v for k, v in signals.signals.items() if k != "banter"})
    assert align_around_talk(PRIORS, quiet, DURATION_S, SETTINGS) == align(
        PRIORS, quiet, DURATION_S, SETTINGS
    )


def test_known_starts_move_with_the_excision() -> None:
    """Chapter timestamps after the interview still pin the cuts after it."""
    signals = session()
    starts = [None, 230.0, 1155.0, 1406.0]
    priors = PRIORS.model_copy(
        update={
            "entries": [
                e.model_copy(update={"known_start_s": s})
                for e, s in zip(PRIORS.entries, starts, strict=True)
            ]
        }
    )
    cuts = [b.time_s for b in align_around_talk(priors, signals, DURATION_S, SETTINGS)]
    assert cuts[0] == pytest.approx(227.0, abs=3.5)
    assert 488.0 < cuts[1] < 1155.0 and 1347.0 < cuts[2] < 1406.0  # in the blocks


def test_a_spoken_intro_is_its_own_track() -> None:
    """ "You're listening to KEXP ...": 15 s of talk, then the first song."""
    signals = session()
    plan = sg.build_plan(JOB, PRIORS, signals, align_around_talk(PRIORS, signals, DURATION_S,
                         SETTINGS), DURATION_S, SETTINGS)  # fmt: skip
    intro, first = plan.segments[:2]
    assert (intro.kind, intro.title, first.title) == ("banter", "Intro", "Song 1")
    assert 15.0 - 0.1 <= intro.end_s <= 15.0 + SETTINGS.snap_window_s  # after the last word
    assert "music starts after a spoken intro" in plan.boundaries[0].reasons


def test_a_count_in_or_applause_before_the_first_song_stays_with_it() -> None:
    n = _f(DURATION_S)
    for talk_s in (0.0, 3.0):  # applause only; "one, two, three, four"
        signals = session()
        sig = dict(signals.signals)
        banter, gap = sig["banter"].copy(), sig["gap_score"].copy()
        banter[: _f(15.0)] = 0.0
        banter[_f(15.0 - talk_s) : _f(15.0)] = 1.0
        gap[: _f(15.0)] = 0.9  # applause
        sig.update(banter=banter, gap_score=gap)
        signals = SignalSet(signals=sig)
        assert len(sig["banter"]) == n
        plan = sg.build_plan(JOB, PRIORS, signals, align_around_talk(PRIORS, signals,
                             DURATION_S, SETTINGS), DURATION_S, SETTINGS)  # fmt: skip
        assert (plan.segments[0].kind, plan.segments[0].start_s) == ("song", 0.0), talk_s
        assert plan.segments[0].title == "Song 1"


def test_a_spoken_outro_is_its_own_track() -> None:
    """ "... live on KEXP. Thank you all so much": 33 s of talk after the last song."""
    signals = session()
    plan = sg.build_plan(JOB, PRIORS, signals, align_around_talk(PRIORS, signals, DURATION_S,
                         SETTINGS), DURATION_S, SETTINGS)  # fmt: skip
    last, outro = plan.segments[-2:]
    assert (outro.kind, outro.title, last.title) == ("banter", "Outro", "Song 4")
    assert 1748.0 - SETTINGS.snap_window_s <= outro.start_s <= 1748.0 + 0.1  # before a word
    assert "music ends before a spoken outro" in plan.boundaries[-1].reasons


def test_applause_after_the_last_song_stays_with_it() -> None:
    signals = session()
    sig = dict(signals.signals)
    banter = sig["banter"].copy()
    banter[_f(1748.0) :] = 0.0  # applause, no talk
    sig["banter"] = banter
    signals = SignalSet(signals=sig)
    plan = sg.build_plan(JOB, PRIORS, signals, align_around_talk(PRIORS, signals, DURATION_S,
                         SETTINGS), DURATION_S, SETTINGS)  # fmt: skip
    assert (plan.segments[-1].kind, plan.segments[-1].end_s) == ("song", DURATION_S)


def test_talk_that_began_before_the_last_cut_is_no_outro() -> None:
    """The singer talks over the last song and on past its end: cuts stay in order."""
    n = _f(400.0)
    music, banter = np.zeros(n), np.zeros(n)
    music[: _f(380.0)] = 1.0
    banter[_f(250.0) : _f(395.0)] = 1.0
    signals = SignalSet(signals={"music": music, "banter": banter, "rms_db": np.full(n, -20.0)})
    edges = [sg.Edge(100.0, 0.9), sg.Edge(300.0, 0.9)]  # the last one inside that talk
    edges, kinds = sg._trim_ends(edges, ["song"] * 3, sg.music_mask(signals), signals,
                                 signals["rms_db"].astype(float), 400.0, SETTINGS,
                                 sg.talk_mask(signals))  # fmt: skip
    times = [e.time_s for e in edges]
    assert times == sorted(times) and times[-1] > 300.0
    assert kinds[-1] == "banter" and "music ends" in edges[-1].reasons


def _gap_with_talk(talk_s: float, quiet_after_s: float = 0.0) -> tuple:
    """Music to 100 s, a gap with ``talk_s`` of talk from 101 s, then quiet, then music."""
    n = _f(300.0)
    music, banter, gap = np.ones(n), np.zeros(n), np.zeros(n)
    rms = np.full(n, -20.0)
    talk_end = 101.0 + talk_s
    back = talk_end + quiet_after_s + 1.0
    music[_f(100.0) : _f(back)] = 0.0
    gap[_f(100.5) : _f(talk_end + 0.5)] = 0.9
    banter[_f(101.0) : _f(talk_end)] = 1.0
    rms[_f(100.0) : _f(back)] = -55.0
    signals = SignalSet(signals={"music": music, "banter": banter, "gap_score": gap, "rms_db": rms})
    return signals, back


def _cuts(signals: SignalSet) -> list:
    b = Boundary(time_s=103.0, confidence=0.9)
    return sg.place(b, sg.gap_mask(signals), signals["rms_db"].astype(float), HOP, 300.0, SETTINGS,
                    sg.talk_mask(signals), sg.music_mask(signals))  # fmt: skip


def test_a_short_gap_with_talk_in_it_is_banter_up_to_the_music() -> None:
    """ "That sounds so good, it's ..., live on KEXP": 6 s, then 3 s quiet, then the song."""
    signals, back = _gap_with_talk(6.0, quiet_after_s=3.0)
    start, end = _cuts(signals)
    assert start.banter_after and start.time_s <= 101.0  # before the first word
    assert back - 1.5 - 0.1 <= end.time_s <= back  # the quiet before the song is banter too
    assert any("of talk" in r for r in start.reasons)


def test_a_quick_thank_you_stays_with_its_song() -> None:
    signals, _ = _gap_with_talk(2.0)
    (cut,) = _cuts(signals)  # one cut: no banter segment
    assert not cut.banter_after and cut.time_s >= 103.0  # after the talk, as before
    off = Settings(gap_policy="separate_if_long", banter_separate_talk_s=0)
    signals, _ = _gap_with_talk(10.0)
    b = Boundary(time_s=103.0, confidence=0.9)
    assert len(sg.place(b, sg.gap_mask(signals), signals["rms_db"].astype(float), HOP, 300.0, off,
                        sg.talk_mask(signals), sg.music_mask(signals))) == 1  # fmt: skip


def test_noise_before_the_first_word_is_banter_not_song() -> None:
    """KEXP: the song ends, a moment of silence, then mouth noise Whisper didn't transcribe,
    then the announcer. The cut goes in the silence, before the noise."""
    signals, _ = _gap_with_talk(6.0, quiet_after_s=3.0)
    rms = signals["rms_db"].copy()
    rms[_f(100.0) : _f(100.4)] = -62.0  # the song's last echo dies away
    rms[_f(100.4) : _f(101.0)] = -50.0  # mouth noise, then the first word at 101 s
    signals = SignalSet(signals={**signals.signals, "rms_db": rms})
    start, _ = _cuts(signals)
    assert 100.0 <= start.time_s <= 100.4


def test_banter_ends_in_the_silence_before_the_song() -> None:
    """KEXP at 19:15: a laugh after the last word (no transcript), silence, and the song
    rising out of it before the tagger calls it music. The cut is in the silence."""
    signals, back = _gap_with_talk(6.0, quiet_after_s=5.0)  # talk 101-107 s, music at 113 s
    rms = signals["rms_db"].copy()
    rms[_f(107.0) : _f(108.0)] = -30.0  # the laugh
    rms[_f(108.0) : _f(109.5)] = -62.0  # silence
    rms[_f(109.5) : _f(back)] = np.linspace(-50.0, -25.0, _f(back) - _f(109.5))  # the song rising
    signals = SignalSet(signals={**signals.signals, "rms_db": rms})
    _, end = _cuts(signals)
    assert 108.0 <= end.time_s <= 109.5


def test_a_songs_last_note_stays_and_a_later_click_goes_to_the_banter() -> None:
    """KEXP at 8:07: the music fades, a last note 0.8 s later, quiet, then mouth noise and
    a click the tagger half hears as music, then the announcer. The cut is in the quiet."""
    n = _f(300.0)
    music, banter, gap = np.ones(n), np.zeros(n), np.zeros(n)
    level = np.full(n, -20.0)
    music[_f(100.0) :] = 0.05
    music[_f(140.0) :] = 1.0  # the next song
    level[_f(100.0) : _f(140.0)] = -58.0
    level[_f(100.8) : _f(101.0)] = -32.0  # the last note, after a pause
    music[_f(100.8) : _f(101.0)] = 0.15
    level[_f(101.3) : _f(102.0)] = -53.0  # mouth noise
    level[_f(102.2) : _f(102.3)] = -45.0  # a click
    music[_f(102.2) : _f(102.3)] = 0.18
    banter[_f(102.5) : _f(110.0)] = 1.0  # the announcer
    gap[_f(102.5) : _f(110.0)] = 0.9
    level[_f(102.5) : _f(110.0)] = -20.0
    signals = SignalSet(signals={"music": music, "banter": banter, "gap_score": gap,
                                 "rms_db": level.copy(), "level_db": level})  # fmt: skip
    tail = (signals["level_db"].astype(float), signals["music"].astype(float), np.zeros(n))
    b = Boundary(time_s=105.0, confidence=0.9)
    start, _ = sg.place(b, sg.gap_mask(signals), signals["rms_db"].astype(float), HOP, 300.0,
                        SETTINGS, sg.talk_mask(signals), sg.music_mask(signals), tail)  # fmt: skip
    assert 101.0 <= start.time_s <= 101.3  # after the last note, before the noise


def test_the_applause_stays_with_the_song_and_the_setting_up_goes_to_the_banter() -> None:
    """Tiny Desk at 3:25: the song, its applause, then the band getting settled (shuffles,
    a tuning note) for 18 s, then talk. The song ends after its applause."""
    n = _f(300.0)
    music, banter, gap, applause = np.ones(n), np.zeros(n), np.zeros(n), np.zeros(n)
    level = np.full(n, -20.0)
    music[_f(100.0) : _f(150.0)] = 0.04
    applause[_f(100.5) : _f(108.0)] = 0.85
    gap[_f(100.5) : _f(108.0)] = 0.85
    level[_f(108.0) : _f(150.0)] = -55.0
    level[_f(115.0) : _f(116.0)] = -31.0  # chairs, a cable
    level[_f(121.0) : _f(121.5)] = -27.0  # a tuning note
    music[_f(121.0) : _f(121.5)] = 0.78
    for a, b in ((126.0, 128.5), (132.0, 138.0)):  # "we're going to sit ...", the band introduced
        banter[_f(a) : _f(b)] = 1.0
        gap[_f(a) : _f(b)] = 0.95  # banter_signals: talk without music is gap
        level[_f(a) : _f(b)] = -21.0
    sig = {"music": music, "banter": banter, "gap_score": gap, "applause": applause,
           "rms_db": level.copy(), "level_db": level}  # fmt: skip
    signals = SignalSet(signals=sig)
    tail = tuple(signals[k].astype(float) for k in ("level_db", "music", "applause"))
    b = Boundary(time_s=134.0, confidence=0.9)
    start, _ = sg.place(b, sg.gap_mask(signals), signals["rms_db"].astype(float), HOP, 300.0,
                        SETTINGS, sg.talk_mask(signals), sg.music_mask(signals), tail)  # fmt: skip
    assert 108.0 <= start.time_s <= 109.0  # right after the applause
