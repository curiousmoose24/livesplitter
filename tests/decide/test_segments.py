"""Task 08: gap policy, snapping, intro/outro, contiguity and titles."""

import itertools
import os

import numpy as np
import pytest

from concert_splitter.config import FRAME_HOP_S, Settings
from concert_splitter.decide import segments as sg
from concert_splitter.models import Boundary, Job, Priors, SetlistEntry, SignalSet, SourceKind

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
    from concert_splitter.decide.align import align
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
