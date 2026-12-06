"""Task 08: gap policy, snapping, intro/outro, contiguity and titles."""

import itertools
import os

import numpy as np
import pytest

from livesplitter.config import FRAME_HOP_S, Settings
from livesplitter.decide import segments as sg
from livesplitter.models import Boundary, Job, Priors, SetlistEntry, SignalSet, SourceKind
from livesplitter.signals.banter import TitleHint

HOP = FRAME_HOP_S
# More seeds for a stress run: CS_PROP_SEEDS=10000 pytest -k random
PROPERTY_SEEDS = int(os.environ.get("CS_PROP_SEEDS", "40"))
JOB = Job(source="/input/show.flac", kind=SourceKind.audio_file)


def _f(t: float) -> int:
    return round(t / HOP)


class Fixture:
    """Signals on the 0.1 s grid: music at -20 dB unless a span is set otherwise."""

    def __init__(self, duration_s: float) -> None:
        self.duration_s = duration_s
        n = _f(duration_s)
        self.gap = np.zeros(n)
        self.rms = np.full(n, -20.0)
        self.music = np.ones(n)

    def gap_span(self, a: float, b: float, rms: float = -30.0) -> "Fixture":
        self.gap[_f(a) : _f(b)] = 0.9
        self.rms[_f(a) : _f(b)] = rms
        self.music[_f(a) : _f(b)] = 0.05
        return self

    def quiet(self, t: float, db: float) -> "Fixture":
        self.rms[_f(t)] = db
        return self

    def no_music(self, a: float, b: float) -> "Fixture":
        self.music[_f(a) : _f(b)] = 0.0
        return self

    @property
    def signals(self) -> SignalSet:
        return SignalSet(signals={"gap_score": self.gap, "rms_db": self.rms, "music": self.music})


def _three_songs() -> Fixture:
    """A 0-100 | gap 100-112 | B 112-250 | 60 s banter gap 250-310 | C 310-450."""
    fx = Fixture(450.0).gap_span(100, 112).gap_span(250, 310)
    fx.quiet(102.5, -45).quiet(110.5, -40)  # quietest early in the gap, quiet near its end
    fx.quiet(251.0, -50).quiet(308.0, -44)
    return fx


def _plan(fx: Fixture, cuts: list[float], priors: Priors | None = None, **settings: object):
    bounds = [Boundary(time_s=t, confidence=0.9, reasons=["test"]) for t in cuts]
    return sg.build_plan(
        JOB, priors or Priors(), fx.signals, bounds, fx.duration_s, Settings(**settings)
    )


def _edges(plan) -> list[float]:
    return [s.end_s for s in plan.segments[:-1]]


# --- gap policies and snapping --------------------------------------------------------


def test_to_previous_cuts_at_the_quietest_point_near_the_end_of_the_gap() -> None:
    plan = _plan(_three_songs(), [106.0, 280.0], gap_policy="to_previous")
    assert _edges(plan) == pytest.approx([110.55, 308.05])
    assert [s.kind for s in plan.segments] == ["song"] * 3
    assert "gap 12 s: cut at its end" in plan.boundaries[0].reasons
    assert "test" in plan.boundaries[0].reasons


def test_to_next_cuts_near_the_start_of_the_gap() -> None:
    plan = _plan(_three_songs(), [106.0, 280.0], gap_policy="to_next")
    assert _edges(plan) == pytest.approx([102.55, 251.05])


def test_separate_if_long_makes_long_gaps_banter() -> None:
    plan = _plan(_three_songs(), [106.0, 280.0], gap_policy="separate_if_long")
    assert _edges(plan) == pytest.approx([110.55, 251.05, 308.05])  # 12 s gap: to_previous
    assert [s.kind for s in plan.segments] == ["song", "song", "banter", "song"]
    assert plan.segments[2].title == "Banter"
    assert len(plan.boundaries) == 3


def test_separate_if_long_threshold_is_configurable() -> None:
    plan = _plan(_three_songs(), [106.0, 280.0], gap_policy="separate_if_long",
                 banter_separate_min_s=90.0)  # fmt: skip
    assert [s.kind for s in plan.segments] == ["song"] * 3


def test_cut_never_leaves_its_gap() -> None:
    fx = _three_songs().quiet(113.0, -70)  # quieter, but already in the next song
    plan = _plan(fx, [106.0, 280.0])
    assert 100.0 <= _edges(plan)[0] <= 112.0


def test_boundary_just_outside_a_gap_finds_it() -> None:
    plan = _plan(_three_songs(), [98.0, 280.0])  # alignment cut on the novelty edge
    assert _edges(plan)[0] == pytest.approx(110.55)


def test_without_a_gap_snap_to_the_nearest_energy_minimum() -> None:
    fx = Fixture(400.0).quiet(201.5, -35).quiet(196.0, -30).quiet(205.0, -60)  # 205: too far
    plan = _plan(fx, [200.0])
    assert _edges(plan) == pytest.approx([201.55])
    assert "nearest energy minimum" in plan.boundaries[0].reasons
    assert "moved +1.6 s" in plan.boundaries[0].reasons


def test_without_rms_or_gaps_cuts_stay_put() -> None:
    plan = sg.build_plan(JOB, Priors(), SignalSet(), [Boundary(time_s=200.0, confidence=0.5)],
                         400.0, Settings())  # fmt: skip
    assert _edges(plan) == [200.0]


# --- intro and outro ------------------------------------------------------------------


def test_long_pre_show_becomes_banter_and_short_one_stays() -> None:
    fx = Fixture(500.0).gap_span(0, 90).gap_span(250, 258)
    plan = _plan(fx, [254.0])
    assert [s.kind for s in plan.segments] == ["banter", "song", "song"]
    assert plan.segments[0].end_s == pytest.approx(89.95, abs=0.2)
    assert "music starts" in plan.boundaries[0].reasons
    assert plan.boundaries[0].confidence > 0.8

    fx = Fixture(500.0).gap_span(0, 40).gap_span(250, 258)
    plan = _plan(fx, [254.0])
    assert [s.kind for s in plan.segments] == ["song", "song"]
    assert plan.segments[0].start_s == 0.0


def test_a_cut_inside_a_short_music_less_intro_is_dropped() -> None:
    fx = Fixture(500.0).gap_span(0, 50).gap_span(250, 258)
    plan = _plan(fx, [45.0, 254.0])  # alignment cut the 50 s pre-show off
    assert [s.kind for s in plan.segments] == ["song", "song"]


def test_long_post_show_becomes_banter() -> None:
    fx = Fixture(600.0).gap_span(200, 208).gap_span(480, 600)
    plan = _plan(fx, [204.0])
    assert [s.kind for s in plan.segments] == ["song", "song", "banter"]
    assert plan.segments[-1].start_s == pytest.approx(480.05, abs=0.2)
    assert "music ends" in plan.boundaries[-1].reasons


def test_whole_music_less_first_segment_is_banter_when_long() -> None:
    fx = Fixture(600.0).no_music(0, 150).gap_span(150, 158).gap_span(380, 388)
    plan = _plan(fx, [154.0, 384.0])
    assert [s.kind for s in plan.segments] == ["banter", "song", "song"]


# --- titles, confidence, short songs ----------------------------------------------------


def _entries(*titles: str) -> list[SetlistEntry]:
    return [SetlistEntry(position=i + 1, title=t) for i, t in enumerate(titles)]


def test_titles_from_the_setlist_and_unlabeled_extras() -> None:
    fx = _three_songs()
    plan = _plan(fx, [106.0, 280.0], Priors(entries=_entries("One", "Two", "Three")))
    assert [s.title for s in plan.segments] == ["One", "Two", "Three"]
    assert all(s.reasons == [] for s in plan.segments)

    plan = _plan(fx, [106.0, 280.0], Priors(entries=_entries("One")))
    assert [s.title for s in plan.segments] == ["One", "Track 02", "Track 03"]
    assert plan.segments[1].reasons == ["unlabeled"]
    assert plan.segments[1].confidence == pytest.approx(0.45)  # 0.9 halved

    plan = _plan(fx, [106.0, 280.0], gap_policy="separate_if_long")  # no setlist
    assert [s.title for s in plan.segments] == ["Track 01", "Track 02", "Banter", "Track 03"]


def test_segment_confidence_is_the_weaker_boundary() -> None:
    fx = _three_songs()
    bounds = [Boundary(time_s=106.0, confidence=0.9), Boundary(time_s=280.0, confidence=0.3)]
    plan = sg.build_plan(JOB, Priors(entries=_entries("a", "b", "c")), fx.signals, bounds,
                         fx.duration_s, Settings())  # fmt: skip
    assert [round(s.confidence, 2) for s in plan.segments] == [0.9, 0.3, 0.3]


def test_short_songs_merge_across_the_weaker_boundary() -> None:
    fx = Fixture(600.0).gap_span(200, 205).gap_span(260, 265).gap_span(400, 405)
    bounds = [
        Boundary(time_s=202.0, confidence=0.4),  # song 2 (205-265) is 60 s: too short
        Boundary(time_s=262.0, confidence=0.8),
        Boundary(time_s=402.0, confidence=0.9),
    ]
    plan = sg.build_plan(JOB, Priors(), fx.signals, bounds, 600.0, Settings())
    assert [round(s.end_s) for s in plan.segments] == [265, 405, 600]  # the 0.4 cut is gone
    assert all(s.end_s - s.start_s >= 90 for s in plan.segments)


# --- properties ---------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(PROPERTY_SEEDS))
def test_random_boundaries_always_give_a_contiguous_cover(seed: int) -> None:
    rng = np.random.default_rng(seed)
    duration = float(rng.uniform(30, 3000))
    n = round(duration / HOP)
    gap = (rng.random(n) < 0.02).astype(float)
    gap = np.convolve(gap, np.ones(int(rng.integers(1, min(400, n)))), mode="same").clip(0, 1)
    fx_signals = SignalSet(signals={
        "gap_score": gap,
        "rms_db": rng.uniform(-60, -10, n),
        "music": (rng.random() < 0.8) * (1 - gap),
    })  # fmt: skip
    times = list(rng.uniform(-50, duration + 50, int(rng.integers(0, 30))))
    times += times[: int(rng.integers(0, 3))]  # duplicates
    bounds = [Boundary(time_s=max(0.0, t), confidence=float(rng.random())) for t in times]
    settings = Settings(
        gap_policy=rng.choice(["to_previous", "to_next", "separate_if_long"]),
        banter_separate_min_s=float(rng.uniform(5, 60)),
        min_song_s=float(rng.uniform(10, 200)),
    )
    priors = Priors(entries=_entries(*(f"S{i}" for i in range(int(rng.integers(0, 20))))))

    plan = sg.build_plan(JOB, priors, fx_signals, bounds, duration, settings)

    segs = plan.segments
    assert segs[0].start_s == 0.0 and segs[-1].end_s == duration
    assert all(a.end_s == b.start_s for a, b in itertools.pairwise(segs))
    assert all(s.end_s > s.start_s for s in segs)
    assert [s.index for s in segs] == list(range(len(segs)))
    assert [b.time_s for b in plan.boundaries] == [s.end_s for s in segs[:-1]]
    assert all(0.0 <= s.confidence <= 1.0 for s in segs)
    if len(segs) > 1:
        assert all(s.end_s - s.start_s >= settings.min_song_s for s in segs if s.kind == "song")


@pytest.mark.parametrize("seed", range(4))
def test_aligned_show_becomes_titled_songs_cut_at_the_end_of_each_gap(seed: int) -> None:
    from livesplitter.decide.align import align
    from tests.decide.showsim import make_show

    rng = np.random.default_rng(seed)
    show = make_show(list(rng.uniform(150, 420, 10)), seed=seed, segues=(5,))
    entries = [
        SetlistEntry(position=i + 1, title=f"Song {i + 1}", expected_duration_s=length)
        for i, length in enumerate(show.song_lengths)
    ]
    priors = Priors(entries=entries)
    settings = Settings()
    boundaries = align(priors, show.signals, show.duration_s, settings)
    plan = sg.build_plan(JOB, priors, show.signals, boundaries, show.duration_s, settings)

    assert [s.title for s in plan.segments] == [f"Song {i + 1}" for i in range(10)]
    for i, (cut, (a, b)) in enumerate(zip(_edges(plan), show.gaps, strict=True)):
        if i == 5:  # the segue: no gap, stays at the join
            assert cut == pytest.approx(a, abs=3.0)
        else:  # to_previous: the applause stays with the song before
            assert b - 0.5 <= cut <= b + 0.2


def test_music_span_when_the_last_sustained_window_ends_off_music() -> None:
    music = np.zeros(400, dtype=bool)
    music[100:185] = True  # 8.5 s: one 10 s window from frame 100 is 85% music
    assert sg.music_span(music, HOP) == pytest.approx((10.0, 18.5))
    assert sg.music_span(np.zeros(400, dtype=bool), HOP) is None


def test_silent_pre_show_is_banter_without_a_music_signal() -> None:
    n = 6000
    rms, silence = np.full(n, -20.0), np.zeros(n)
    rms[:900], silence[:900] = -90.0, 1.0
    signals = SignalSet(signals={"gap_score": np.zeros(n), "rms_db": rms, "silence": silence})
    bounds = [Boundary(time_s=300.0, confidence=0.9)]
    plan = sg.build_plan(JOB, Priors(), signals, bounds, 600.0, Settings())
    assert [s.kind for s in plan.segments] == ["banter", "song", "song"]
    assert plan.segments[0].end_s == pytest.approx(90.0, abs=0.2)


def test_a_boundary_beyond_the_signals_stays_put() -> None:
    gap = np.r_[np.zeros(1000), np.full(10, 0.9)]  # signals end at 101 s
    plan = sg.build_plan(JOB, Priors(), SignalSet(signals={"gap_score": gap}),
                         [Boundary(time_s=300.0, confidence=0.9)], 600.0, Settings())  # fmt: skip
    assert _edges(plan) == [300.0]


def test_a_segue_cut_moves_only_to_the_nearest_dip() -> None:
    fx = Fixture(400.0)
    rng = np.random.default_rng(0)
    fx.rms = -20.0 + rng.normal(0, 1.0, len(fx.rms))  # music: small dips everywhere
    fx.quiet(202.5, -60)  # the quietest point in the window is 2.5 s away
    plan = _plan(fx, [200.0])
    assert abs(_edges(plan)[0] - 200.0) <= 0.3


# ---------------------------------------------------------------------------
# Banter (task 13)
# ---------------------------------------------------------------------------


def _with_talk(fx: Fixture, *spans: tuple[float, float]) -> SignalSet:
    """Talk as the banter stage leaves it: ``banter`` set and ``gap_score`` raised."""
    banter = np.zeros(len(fx.gap))
    for a, b in spans:
        banter[_f(a) : _f(b)] = 1.0
    gap = np.maximum(fx.gap, banter)
    return fx.signals.merge(SignalSet(signals={"banter": banter, "gap_score": gap}))


def _talk_plan(signals: SignalSet, cuts: list[float], priors: Priors | None = None,
               hints: list[TitleHint] | None = None, **settings: object):  # fmt: skip
    bounds = [Boundary(time_s=t, confidence=0.9, reasons=["test"]) for t in cuts]
    duration = signals.n_frames * HOP
    return sg.build_plan(JOB, priors or Priors(), signals, bounds, duration, Settings(**settings),
                         hints=hints or [])  # fmt: skip


def _talk_after_applause() -> tuple[Fixture, SignalSet]:
    """Applause 100-106, then talk 106-111 (gap_score too low for task 08's gap) with a
    quiet pause at 108.5, then music from 111.5."""
    fx = Fixture(300.0).gap_span(100, 106)
    fx.rms[_f(106) : _f(111.5)] = -32.0
    fx.music[_f(106) : _f(111.5)] = 0.05
    fx.quiet(108.5, -60)  # the pause between two sentences: the quietest frame around
    return fx, _with_talk(fx, (106, 108.3), (108.7, 111))


def test_talk_after_the_applause_is_one_gap_with_it() -> None:
    fx, signals = _talk_after_applause()
    assert sg.gap_region(sg.gap_mask(fx.signals), 103.0, HOP, 3.0) == (_f(100), _f(106))
    assert sg.gap_region(sg.gap_mask(signals), 103.0, HOP, 3.0) == (_f(100), _f(111))


@pytest.mark.parametrize("policy", ["to_previous", "separate_if_long"])
def test_a_cut_after_the_gap_never_splits_the_talk(policy: str) -> None:
    _fx, signals = _talk_after_applause()
    plan = _talk_plan(signals, [103.0], gap_policy=policy, banter_separate_min_s=5.0)
    assert 111.0 <= _edges(plan)[-1] <= 111.5  # after the talk, not in its pause at 108.5


def test_a_cut_at_the_gap_start_stays_before_the_talk() -> None:
    fx = Fixture(300.0).gap_span(100, 112)
    fx.quiet(101.0, -50).quiet(102.5, -60)  # quietest frame is inside the talk
    signals = _with_talk(fx, (102.0, 108.0))
    assert _edges(_talk_plan(signals, [105.0], gap_policy="to_next")) == [pytest.approx(101.05)]


def test_clear_of_talk_moves_the_window_off_the_talk() -> None:
    talk = np.zeros(200, dtype=bool)
    talk[50:80] = True  # 5.0-8.0 s
    assert sg.clear_of_talk(None, 6.0, 9.0, HOP, after=True) == (6.0, 9.0)
    assert sg.clear_of_talk(talk, 9.0, 12.0, HOP, after=True) == (9.0, 12.0)
    assert sg.clear_of_talk(talk, 6.0, 9.0, HOP, after=True) == pytest.approx((8.0, 9.0))
    assert sg.clear_of_talk(talk, 6.0, 7.0, HOP, after=True) == pytest.approx((8.0, 8.1))
    assert sg.clear_of_talk(talk, 4.0, 7.0, HOP, after=False) == pytest.approx((4.0, 5.0))
    assert sg.clear_of_talk(talk, 6.0, 7.0, HOP, after=False) == pytest.approx((4.9, 5.0))


def _hint(t: float, text: str, position: int | None = None, named: bool = True) -> TitleHint:
    return TitleHint(time_s=t, text=text, named=named, entry_position=position,
                     score=100.0 if position else 0.0)  # fmt: skip


def test_an_announced_title_names_the_song_after_it_without_a_setlist() -> None:
    _fx, signals = _talk_after_applause()
    plan = _talk_plan(signals, [103.0], hints=[_hint(110.8, "Blue Lights")])
    first, second = plan.segments
    assert (first.title, second.title) == ("Track 01", "Blue Lights")
    assert second.reasons == ["title from banter"]
    assert second.confidence == pytest.approx(0.9 * sg.BANTER_TITLE_FACTOR)


def test_a_loose_hint_without_an_entry_is_not_a_title() -> None:
    _fx, signals = _talk_after_applause()
    plan = _talk_plan(signals, [103.0], hints=[_hint(110.8, "great to be here", named=False)])
    assert plan.segments[1].title == "Track 02"


def test_an_announcement_of_the_planned_entry_confirms_it() -> None:
    _fx, signals = _talk_after_applause()
    priors = Priors(entries=_entries("Red Skies", "Blue Lights"))
    plan = _talk_plan(signals, [103.0], priors, hints=[_hint(110.8, "Blue Lights", 2)])
    assert plan.segments[1].title == "Blue Lights"
    assert plan.segments[1].reasons == ["title confirmed by banter"]
    assert plan.boundaries[0].confidence == pytest.approx(0.9)


def test_an_announcement_of_another_entry_questions_the_cut() -> None:
    _fx, signals = _talk_after_applause()
    priors = Priors(entries=_entries("Red Skies", "Green Fields", "Blue Lights"))
    plan = _talk_plan(signals, [103.0], priors, hints=[_hint(110.8, "Blue Lights", 3)])
    assert plan.segments[1].title == "Green Fields"  # titles stay in setlist order
    cut = plan.boundaries[0]
    assert cut.confidence == pytest.approx(0.9 * sg.HINT_MISMATCH_FACTOR)
    assert "banter announces entry 3 ('Blue Lights') before entry 2" in cut.reasons
    assert plan.segments[1].confidence == pytest.approx(0.9 * sg.HINT_MISMATCH_FACTOR)


def test_a_hint_goes_to_the_song_where_the_music_starts_under_every_policy() -> None:
    for policy in ("to_previous", "to_next", "separate_if_long"):
        _fx, signals = _talk_after_applause()
        plan = _talk_plan(signals, [103.0], hints=[_hint(110.8, "Blue Lights")],
                          gap_policy=policy, banter_separate_min_s=5.0)  # fmt: skip
        songs = [s for s in plan.segments if s.kind == "song"]
        assert [s.title for s in songs] == ["Track 01", "Blue Lights"], policy


# --- applause told apart ----------------------------------------------------------------


def _clap_signals(
    duration_s: float, *claps: tuple[float, float], music_off: tuple = ()
) -> SignalSet:
    """Music throughout but where it is off; applause in ``claps`` (start, end) spans."""
    n = _f(duration_s)
    applause, music = np.zeros(n), np.ones(n)
    for a, b in claps:
        applause[_f(a) : _f(b)] = 0.9
    for a, b in music_off:
        music[_f(a) : _f(b)] = 0.0
    return SignalSet(signals={"applause": applause, "music": music})


def _songs(*bounds: float) -> tuple[list, list]:
    segs = [sg.Segment(index=i, start_s=a, end_s=b, title=f"S{i}", confidence=0.9)
            for i, (a, b) in enumerate(itertools.pairwise(bounds))]  # fmt: skip
    cuts = [Boundary(time_s=t, confidence=0.8, reasons=["gap"]) for t in bounds[1:-1]]
    return segs, cuts


def test_the_applause_after_a_song_is_its_own_segment() -> None:
    # the song's last chord rings to 191 under the clapping (188-199); the cut was at 200
    segs, cuts = _songs(0.0, 200.0, 400.0)
    signals = _clap_signals(400.0, (188.0, 199.0), music_off=((191.0, 200.0),))
    out, out_cuts = sg.split_applause(segs, cuts, signals, Settings())
    got = [(s.kind, s.title, round(s.start_s), round(s.end_s)) for s in out]
    want = [("song", "S0", 0, 191), ("applause", "Applause", 191, 200), ("song", "S1", 200, 400)]
    assert got == want
    assert [round(c.time_s) for c in out_cuts] == [191, 200]  # in order, the old one kept
    assert out_cuts[0].reasons[0] == "applause 0.88 for 8 s"  # how sure, how long
    assert [s.index for s in out] == [0, 1, 2]


def test_applause_before_the_first_song_and_what_stays_in_the_song() -> None:
    settings = Settings()
    # the band walks on to applause (0-12), the music starts at 12
    segs, cuts = _songs(0.0, 300.0)
    out, out_cuts = sg.split_applause(
        segs, cuts, _clap_signals(300.0, (0.0, 12.5), music_off=((0.0, 12.0),)), settings
    )
    assert [(s.kind, round(s.start_s), round(s.end_s)) for s in out] == [
        ("applause", 0, 12),
        ("song", 12, 300),
    ]
    assert out_cuts[0].reasons[-1] == "the music starts after the applause"
    # a smattering (2 s) is no applause track; nor is a song left too short by it
    segs, cuts = _songs(0.0, 200.0, 400.0)
    assert sg.split_applause(segs, cuts, _clap_signals(400.0, (197.0, 199.0)), settings)[0] == segs
    short = settings.min_song_s
    segs, cuts = _songs(0.0, short + 5.0, 400.0)
    claps = _clap_signals(
        400.0, (short - 10.0, short + 4.0), music_off=((short - 10.0, short + 5.0),)
    )
    assert sg.split_applause(segs, cuts, claps, settings)[0] == segs
    # no applause signal (older analyses): nothing changes
    assert sg.split_applause(
        segs, cuts, SignalSet(signals={"music": np.ones(_f(400.0))}), settings
    ) == (segs, cuts)


def test_applause_that_dips_or_is_followed_by_quiet_talk_is_still_found() -> None:
    """Death Cab for Cutie, Tiny Desk: applause dipping under 0.5 for 2 s, then tuning and
    a few words much quieter than the song, before the song's cut."""
    n = _f(300.0)
    applause, music, level = np.zeros(n), np.ones(n), np.full(n, -18.0)
    applause[_f(250) : _f(255)] = 0.8
    applause[_f(255) : _f(257)] = 0.45  # a dip: still the same applause
    applause[_f(257) : _f(259)] = 0.6
    music[_f(250) : _f(251)] = 0.0  # the song's last chord is over
    music[_f(251) : _f(259)] = 0.0
    level[_f(259) : _f(270)] = -40.0  # tuning, quietly, after it
    signals = SignalSet(signals={"applause": applause, "music": music, "level_db": level})
    segs, cuts = _songs(0.0, 270.0, 300.0)  # the song's cut came after the tuning
    out, _ = sg.split_applause(segs, cuts, signals, Settings())
    assert [(s.kind, round(s.start_s)) for s in out] == [
        ("song", 0),
        ("applause", 250),
        ("song", 270),
    ]
    # the same applause with the song going on loud after it: cheering, not the end
    loud = SignalSet(signals={"applause": applause, "music": music, "level_db": np.full(n, -18.0)})
    assert sg.split_applause(segs, cuts, loud, Settings())[0] == segs


def test_banter_ends_where_the_music_keeps_going_not_at_a_strum() -> None:
    hop = HOP
    music = np.zeros(_f(60.0), dtype=bool)
    music[_f(10) : _f(11)] = True  # a strum while talking
    music[_f(14) : _f(15)] = True
    music[_f(18) :] = True  # the song (within the 20 s look-ahead)
    assert sg.music_back(music, 0, hop) == pytest.approx(18.0)


def test_patchy_applause_starts_where_the_music_stops() -> None:
    """Death Cab for Cutie, "Soul Meets Body": the music stops at 15:41.5, a few cheers,
    then clapping with dips of a second or two (to 0.1) for 30 s: all of it applause."""
    n = _f(300.0)
    applause, music = np.zeros(n), np.ones(n)
    music[_f(240) :] = 0.0  # the song's last note
    applause[_f(240) : _f(243)] = 0.15  # cheers before the clapping takes off
    applause[_f(243) : _f(275)] = 0.85
    for dip in (252.0, 260.0, 268.0):
        applause[_f(dip) : _f(dip + 1.5)] = 0.1
    segs, cuts = _songs(0.0, 278.0, 300.0)
    out, _ = sg.split_applause(
        segs, cuts, SignalSet(signals={"applause": applause, "music": music}), Settings()
    )
    assert [(s.kind, round(s.start_s)) for s in out] == [
        ("song", 0),
        ("applause", 240),
        ("song", 278),
    ]


def test_applause_heard_as_music_is_cut_at_the_quiet_before_its_attack() -> None:
    """Better Oblivion Community Center, Tiny Desk, "Dylan Thomas": the last note dies away
    to -35 dB at 3:13.7, the room erupts at 3:14.0 (-17 dB), and the tagger hears music
    until 3:15.0: the cut goes back to the quiet, not where the music fades."""
    n = _f(300.0)
    applause, music, level = np.zeros(n), np.ones(n), np.full(n, -20.0)
    music[_f(195.0) :] = 0.0
    applause[_f(194.0) : _f(204.0)] = 0.8
    level[_f(193.0) : _f(194.0)] = -32.0  # the last note dying away
    level[_f(193.7)] = -36.0  # its quietest
    level[_f(194.0) : _f(204.0)] = -17.0  # the clapping
    level[_f(204.0) : _f(208.0)] = -25.0  # dying down (below the cut's level)
    signals = SignalSet(signals={"applause": applause, "music": music, "level_db": level})
    segs, cuts = _songs(0.0, 205.0, 300.0)
    out, _ = sg.split_applause(segs, cuts, signals, Settings())
    assert out[1].kind == "applause" and out[1].start_s == pytest.approx(193.7)
    # the cut still quieter than the applause (the attack under way, not over): it stays
    level[_f(194.0) : _f(196.0)] = -30.0
    signals = SignalSet(signals={"applause": applause, "music": music, "level_db": level})
    out, _ = sg.split_applause(segs, cuts, signals, Settings())
    assert out[1].start_s == pytest.approx(195.0, abs=0.2)  # where the music fades


def test_talk_between_songs_is_one_banter_however_long_its_pauses() -> None:
    """Action Bronson, Tiny Desk, after "Live From The Moon": the band introduced one by
    one (40 s), a cheer and a drum hit after each name, so pauses of 3-4 s between the
    sentences; no music from the song's end until the next song."""
    fx = Fixture(400.0).no_music(100.0, 145.0)
    words = np.zeros(_f(400.0))
    for a, b in ((102.0, 106.0), (110.0, 114.0), (118.0, 122.0), (126.0, 130.0),
                 (134.0, 141.0)):  # fmt: skip
        words[_f(a) : _f(b)] = 1.0
        fx.gap[_f(a) : _f(b)] = 0.9
    signals = SignalSet(signals={**fx.signals.signals, "banter": words})
    plan = sg.build_plan(JOB, Priors(), signals, [Boundary(time_s=140.0, confidence=0.9,
                         reasons=["test"])], fx.duration_s,
                         Settings(gap_policy="separate_if_long"))  # fmt: skip
    kinds = [(s.kind, round(s.start_s)) for s in plan.segments]
    assert [k for k, _ in kinds] == ["song", "banter", "song"]
    assert kinds[1][1] <= 102 and plan.segments[2].start_s >= 141.0
    # talk in the middle of a song, between its verses (music around it): no gap joins them
    assert sg.spoken_stretches(words > 0.5, np.ones(_f(400.0), dtype=bool), 5.0, HOP) == []
