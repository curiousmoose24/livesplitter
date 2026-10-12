"""Task 07: boundary alignment (evidence curve, candidates, DP in both modes, confidence)."""

import itertools
import time
from pathlib import Path

import numpy as np
import pytest

from concert_splitter.config import FRAME_HOP_S, Settings
from concert_splitter.decide import align as al
from concert_splitter.models import AudioAssets, Boundary, Priors, SetlistEntry, SignalSet
from tests.decide.showsim import Show, make_show
from tests.synth import ANALYSIS_SR, have_ffmpeg, tone_music, write_wav

SEEDS = range(6)


def _show(seed: int, n: int = 10, **kw: object) -> Show:
    rng = np.random.default_rng(100 + seed)
    return make_show(list(rng.uniform(150, 420, n)), seed=seed, **kw)  # type: ignore[arg-type]


def _entries(show: Show, factors: list[float] | None = None, **kw: object) -> list[SetlistEntry]:
    factors = factors or [1.0] * len(show.song_lengths)
    return [
        SetlistEntry(position=i + 1, title=f"Song {i + 1}", expected_duration_s=length * f, **kw)  # type: ignore[arg-type]
        for i, (length, f) in enumerate(zip(show.song_lengths, factors, strict=True))
    ]


def _hits(show: Show, cuts: list[Boundary], tol: float = 3.0) -> int:
    """Boundaries with a cut inside their gap (± tol); at a segue, within ± tol of the join."""
    return sum(any(a - tol <= c.time_s <= b + tol for c in cuts) for a, b in show.gaps)


def _align(show: Show, priors: Priors, settings: Settings | None = None) -> list[Boundary]:
    return al.align(priors, show.signals, show.duration_s, settings or Settings())


# --- evidence and candidates ---------------------------------------------------------


def test_evidence_is_the_weighted_mean_of_present_signals() -> None:
    s = SignalSet(signals={"gap_score": [1.0, 0.0], "novelty": [0.0, 1.0], "rms_db": [-20, -30]})
    b = al.evidence(s, {"gap_score": 0.4, "novelty": 0.2, "silence": 0.1})
    np.testing.assert_allclose(b, [0.4 / 0.6, 0.2 / 0.6])  # silence missing: not counted
    assert al.evidence(s, {"silence": 1.0}).tolist() == [0.0, 0.0]
    clipped = SignalSet(signals={"novelty": [1.7, -0.2]})
    np.testing.assert_allclose(al.evidence(clipped, {"novelty": 1.0}), [1.0, 0.0])


def test_cue_phrases_add_to_the_evidence_without_diluting_it() -> None:
    s = SignalSet(signals={"gap_score": [0.8, 0.8, 0.9], "cue_phrase": [0.0, 1.0, 1.0]})
    b = al.evidence(s, {"gap_score": 0.4, "cue_phrase": 0.15})
    np.testing.assert_allclose(b, [0.8, 0.95, 1.0])  # nothing said: as without cues


def test_peak_candidates_keep_the_top_k_peaks_apart() -> None:
    b = np.zeros(1000)
    for i, h in ((100, 0.5), (150, 0.9), (600, 0.3), (900, 0.7)):
        b[i] = h
    got = al.peak_candidates(b, hop=0.1, k=2, distance_s=20.0)
    np.testing.assert_allclose(got, [15.05, 90.05])  # 100 is within 20 s of the higher 150
    assert len(al.peak_candidates(b, hop=0.1, k=10, distance_s=1.0)) == 4


def test_length_penalty_is_soft_inside_the_tolerance_and_steep_outside() -> None:
    lengths = np.array([200.0, 240.0, 280.0, 400.0, 600.0])
    pen = al.length_penalty(lengths, 200.0, tolerance=0.4)
    assert pen[0] == 0.0
    assert pen[1] == pytest.approx(np.log(1.2) ** 2)  # inside: plain squared log-ratio
    assert pen[3] > np.log(2) ** 2 * 1.5  # outside: more than that
    assert np.all(np.diff(pen) > 0)
    np.testing.assert_allclose(  # symmetric in log space
        al.length_penalty(np.array([100.0]), 200.0, 0.4),
        al.length_penalty(np.array([400.0]), 200.0, 0.4),
    )


def test_expected_lengths_are_rescaled_to_fill_the_recording() -> None:
    entries = [
        SetlistEntry(position=1, title="a", expected_duration_s=200),
        SetlistEntry(position=2, title="b", expected_duration_s=None),
        SetlistEntry(position=3, title="c", expected_duration_s=400),
    ]
    lengths, scale = al.expected_lengths(entries, duration_s=1350.0)  # 200 + 300 (median) + 400
    assert scale == pytest.approx(1.5)
    assert lengths == [pytest.approx(300.0), None, pytest.approx(600.0)]
    _, scale = al.expected_lengths(entries, duration_s=100_000.0)
    assert scale == al.LENGTH_SCALE_RANGE[1]
    few = [entries[0], entries[1], entries[1]]  # 1 of 3 known: not trusted for the total
    assert al.expected_lengths(few, 5000.0) == ([200, None, None], 1.0)


# --- mode A: the setlist is known -----------------------------------------------------


@pytest.mark.parametrize("seed", SEEDS)
def test_ten_songs_with_gaps_all_found(seed: int) -> None:
    show = _show(seed)
    rng = np.random.default_rng(seed)
    cuts = _align(show, Priors(entries=_entries(show, list(rng.uniform(0.85, 1.15, 10)))))
    assert len(cuts) == 9
    assert _hits(show, cuts) == 9
    assert [c.time_s for c in cuts] == sorted(c.time_s for c in cuts)


@pytest.mark.parametrize("seed", SEEDS)
def test_wrong_durations_do_not_override_strong_signals(seed: int) -> None:
    show = _show(seed)
    rng = np.random.default_rng(seed)
    random = list(rng.uniform(0.5, 1.5, 10))  # every song off by up to ±50%
    assert _hits(show, _align(show, Priors(entries=_entries(show, random)))) == 9
    systematic = [1.5] * 10  # studio lengths vs. a show that stretches every song
    assert _hits(show, _align(show, Priors(entries=_entries(show, systematic)))) == 9


@pytest.mark.parametrize("seed", SEEDS)
def test_segue_found_from_novelty_tempo_and_key(seed: int) -> None:
    show = _show(seed, segues=(3, 6))
    cuts = _align(show, Priors(entries=_entries(show)))
    assert _hits(show, cuts) == 9
    segue = next(c for c in cuts if abs(c.time_s - show.gaps[3][0]) <= 3)
    assert not any(r.startswith("gap") for r in segue.reasons)
    assert any(r.startswith(("novelty", "tempo", "key")) for r in segue.reasons)


def test_the_length_prior_rejects_a_mid_song_cheer() -> None:
    """A weak segue against a cheer + section change in the middle of an earlier song."""
    from tests.decide.showsim import _bump

    show = _show(1, segues=(4,))
    s, n = show.signals.signals, show.signals.n_frames
    join = show.gaps[4][0]
    for k in ("novelty", "tempo_change", "key_change"):
        s[k] = np.clip(s[k] - _bump(n, join, 0.2, 4.0), 0, 1).astype(np.float32)
    mid = (show.gaps[1][1] + show.gaps[2][0]) / 2
    s["gap_score"][round(mid / FRAME_HOP_S) : round((mid + 6) / FRAME_HOP_S)] = 0.85
    s["novelty"] = np.clip(
        s["novelty"] + _bump(n, mid, 0.7, 1.5) + _bump(n, mid + 6, 0.7, 1.5), 0, 1
    ).astype(np.float32)
    priors = Priors(entries=_entries(show))
    cuts = _align(show, priors)
    assert not any(mid - 3 <= c.time_s <= mid + 9 for c in cuts)
    no_prior = _align(show, priors, Settings(align_lambda_len=0.0))
    assert any(mid - 3 <= c.time_s <= mid + 9 for c in no_prior)  # the prior did that


def test_known_starts_pull_cuts_and_are_reported() -> None:
    show = _show(2)
    # the comments' timestamps sit 4 s after each gap's middle
    entries = [
        e.model_copy(update={"known_start_s": show.truth[i - 1] + 4 if i else 0.0})
        for i, e in enumerate(_entries(show))
    ]
    cuts = _align(show, Priors(entries=entries, source="comments"))
    assert _hits(show, cuts) == 9
    assert any(r.endswith("timestamp 2") for r in cuts[0].reasons)
    assert all(c.confidence > 0.8 for c in cuts)


def test_complete_timestamps_only_refine() -> None:
    show = _show(3)
    off = [6.0, -8.0, 12.0, -4.0, 9.0, -11.0, 5.0, 7.0, -6.0]
    entries = [
        e.model_copy(update={"known_start_s": show.truth[i - 1] + off[i - 1] if i else 0.0})
        for i, e in enumerate(_entries(show))
    ]
    priors = Priors(entries=entries, source="chapters", complete_timestamps=True)
    cuts = _align(show, priors)
    assert _hits(show, cuts) == 9  # snapped onto the gaps
    for c, t in zip(cuts, (e.known_start_s for e in entries[1:]), strict=True):
        assert abs(c.time_s - t) <= 15.0 + 1e-6  # never searched beyond the window
    # a chapter 40 s away from any gap still keeps its cut within the window
    entries[5] = entries[5].model_copy(update={"known_start_s": show.truth[4] + 40})
    cuts = _align(show, priors.model_copy(update={"entries": entries}))
    assert abs(cuts[4].time_s - entries[5].known_start_s) <= 15.0 + 1e-6
    assert cuts[4].confidence < 0.5
    assert any("s off chapter 6" in r for r in cuts[4].reasons)


def test_two_hour_show_with_twenty_songs_is_fast() -> None:
    rng = np.random.default_rng(7)
    show = make_show(list(rng.uniform(250, 450, 20)), seed=7, intro_s=40)
    assert show.duration_s > 7000
    for priors in (Priors(entries=_entries(show)), Priors()):
        t = time.perf_counter()
        cuts = _align(show, priors)
        assert time.perf_counter() - t < 10.0
        assert _hits(show, cuts) >= 18


# --- mode B: nothing known ------------------------------------------------------------


@pytest.mark.parametrize("seed", SEEDS)
def test_unknown_song_count_finds_most_boundaries(seed: int) -> None:
    show = _show(seed, segues=(4,) if seed % 2 else ())
    cuts = _align(show, Priors())
    assert _hits(show, cuts) >= 8
    assert len(cuts) - _hits(show, cuts) <= 1  # at most one cut that isn't a boundary


@pytest.mark.parametrize("seed", range(4))
def test_unknown_song_count_on_a_two_hour_show(seed: int) -> None:
    rng = np.random.default_rng(seed)
    show = make_show(list(rng.uniform(180, 480, 20)), seed=seed, segues=(3, 11), intro_s=40)
    cuts = _align(show, Priors())
    assert 15 <= len(cuts) <= 25
    assert all(b.time_s - a.time_s >= 90 for a, b in itertools.pairwise(cuts))


def test_beta_controls_the_number_of_cuts() -> None:
    show = _show(0, segues=(2, 5))
    counts = [len(_align(show, Priors(), Settings(align_beta=b))) for b in (1.0, -0.5, -2.0)]
    assert counts[0] <= counts[1] <= counts[2]
    assert counts[0] < counts[2]


# --- edge cases -----------------------------------------------------------------------


def test_one_song_or_short_audio_has_no_cuts() -> None:
    show = _show(0, n=3)
    one = Priors(entries=[SetlistEntry(position=1, title="Only")])
    assert _align(show, one) == []
    assert al.align(Priors(), show.signals, 100.0, Settings()) == []


def test_without_any_evidence_the_lengths_place_the_cuts() -> None:
    n = 6000  # 600 s, no signals at all
    flat = SignalSet(signals={"gap_score": np.zeros(n)})
    entries = [
        SetlistEntry(position=i + 1, title=str(i), expected_duration_s=200) for i in range(3)
    ]
    cuts = al.align(Priors(entries=entries), flat, 600.0, Settings())
    assert [round(c.time_s) for c in cuts] == [200, 400]
    assert all(c.confidence < 0.2 and "weak evidence" in c.reasons for c in cuts)
    assert al.align(Priors(entries=entries), SignalSet(), 600.0, Settings())  # no signals


def test_more_songs_than_peaks_still_gives_every_cut() -> None:
    show = _show(4, n=4)
    entries = [SetlistEntry(position=i + 1, title=str(i)) for i in range(12)]
    cuts = _align(show, Priors(entries=entries))
    assert len(cuts) == 11
    assert all(b.time_s > a.time_s for a, b in itertools.pairwise(cuts))


def test_confidence_and_reasons() -> None:
    show = _show(5)
    cuts = _align(show, Priors(entries=_entries(show)))
    strong = cuts[0]
    assert strong.confidence > 0.8
    assert any(r.startswith("gap 0.9") for r in strong.reasons)
    # erase the evidence around one boundary: low confidence, and it says why
    s = show.signals.signals
    a, b = show.gaps[2]
    for k in s:
        s[k][round((a - 30) / FRAME_HOP_S) : round((b + 30) / FRAME_HOP_S)] = 0.02
    weak = _align(show, Priors(entries=_entries(show)))[2]
    assert weak.confidence < 0.3
    assert "weak evidence" in weak.reasons


def test_weights_come_from_config() -> None:
    show = _show(0, segues=(2,))
    only_gaps = Settings(align_weights={"gap_score": 1.0})
    cuts = _align(show, Priors(entries=_entries(show)), only_gaps)
    assert len(cuts) == 9
    segue = min(cuts, key=lambda c: abs(c.time_s - show.gaps[2][0]))
    assert not any(r.startswith(("novelty", "key", "tempo")) for r in segue.reasons)


# --- with real signals from audio -----------------------------------------------------


@pytest.mark.skipif(not have_ffmpeg(), reason="ffmpeg not installed")
def test_segue_in_real_audio_through_structure_signals(tmp_path: Path) -> None:
    from concert_splitter.signals.structure import structure_signals

    sr = ANALYSIS_SR
    songs = [
        tone_music(100.0, root_hz=220.0, bpm=120),
        tone_music(100.0, root_hz=220.0 * 2 ** (6 / 12), bpm=90),
        tone_music(100.0, root_hz=220.0 * 2 ** (3 / 12), bpm=140),
    ]
    x = np.concatenate(songs)
    wav = write_wav(tmp_path / "analysis.wav", x)
    assets = AudioAssets(
        analysis_wav=wav, source_audio=wav, source_codec="pcm_s16le", duration_s=len(x) / sr
    )
    signals = structure_signals(assets, Settings(config_dir=tmp_path))
    signals = signals.merge(SignalSet(signals={"gap_score": np.zeros(signals.n_frames)}))
    entries = [
        SetlistEntry(position=i + 1, title=str(i), expected_duration_s=100) for i in range(3)
    ]
    cuts = al.align(Priors(entries=entries), signals, assets.duration_s, Settings())
    assert [round(c.time_s) for c in cuts] == pytest.approx([100, 200], abs=3)


def test_a_short_recording_with_a_setlist_is_still_cut() -> None:
    gap = np.zeros(1500)
    gap[700:740] = 0.9
    two = [SetlistEntry(position=i, title=str(i), expected_duration_s=70.0) for i in (1, 2)]
    cuts = al.align(Priors(entries=two), SignalSet(signals={"gap_score": gap}), 150.0, Settings())
    assert [round(c.time_s) for c in cuts] == [72]


def test_a_chapter_past_the_end_frees_only_its_own_cut() -> None:
    gap = np.zeros(6000)
    gap[1990:2010] = gap[3990:4010] = 0.9
    entries = [
        SetlistEntry(position=i + 1, title=str(i), known_start_s=t)
        for i, t in enumerate((0.0, 203.0, 650.0))  # the last chapter is past the end
    ]
    priors = Priors(entries=entries, source="chapters", complete_timestamps=True)
    cuts = al.align(priors, SignalSet(signals={"gap_score": gap}), 600.0, Settings())
    assert [round(c.time_s) for c in cuts] == [200, 400]
    assert "matches chapter 2" in cuts[0].reasons
    assert any("s off chapter 3" in r for r in cuts[1].reasons)
