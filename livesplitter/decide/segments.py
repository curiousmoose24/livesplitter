"""Cut snapping, gap policy and segment assembly (task 08).

The boundaries from alignment become final cut points:

1. Each boundary's gap is the contiguous stretch around it where ``gap_score > 0.5``
   (applause and/or banter; dips under 1 s are bridged).
2. The gap policy picks the cut inside it: its end (``to_previous``: the applause stays
   with the song that earned it), its start (``to_next``), or both with a banter segment
   between (``separate_if_long``, for gaps of at least ``banter_separate_min_s``, or with
   at least ``banter_separate_talk_s`` of transcribed talk in them).
3. Snapping moves the cut to the quietest frame (lowest ``rms_db``) within
   ``±snap_window_s``, never out of the gap; without a gap, to the nearest local minimum.
4. A pre-show or post-show stretch without music becomes banter if longer than 60 s
   and otherwise stays with its song; song segments shorter than ``min_song_s`` are merged
   across their weaker boundary. Segments always tile ``[0, duration]`` exactly.
5. Songs get the setlist titles in order; extras are ``Track NN`` ("unlabeled").
6. Banter (task 13): no cut inside transcribed talk. A title the band announces belongs
   to the song where the music next starts. Without a setlist entry for that song, a
   named title ("this one's called X") becomes its title ("title from banter"). When the
   announcement matches a different entry than the one in that place, the cut before
   the song loses confidence.
"""

from __future__ import annotations

import logging
import time
from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from scipy.ndimage import binary_closing, label, uniform_filter1d
from scipy.signal import find_peaks

from livesplitter.config import Settings
from livesplitter.models import Boundary, Job, Priors, Segment, SignalSet, SplitPlan
from livesplitter.signals.banter import TitleHint

log = logging.getLogger(__name__)

GAP_THRESHOLD = 0.5
GAP_BRIDGE_S = 1.0  # dips in gap_score shorter than this don't split a gap
EDGE_TAIL_MAX_S = 60.0  # longer music-less intros/outros become their own banter segment
INTRO_MIN_TALK_S = 5.0  # ... and so does a spoken intro or outro with this much talk
OUTRO_LEAD_S = 1.0  # a spoken outro's cut: the quietest point this close before its first word
MUSIC_THRESHOLD = 0.5
MUSIC_SMOOTH_S = 3.0
MUSIC_SUSTAIN_S = 10.0  # music "starts" where the next 10 s are mostly music
MUSIC_FRACTION = 0.8
MUSIC_BACK_FRACTION = 0.65  # music_back: the song is back when this much of the next 10 s is music
MUSIC_BACK_RUN_S = 3.0  # ... and the music it starts with lasts this long (a strum: ~1 s)
UNLABELED_FACTOR = 0.5  # confidence multiplier for "Track NN" songs
BANTER_TITLE_FACTOR = 0.75  # ... for songs titled from banter
HINT_MISMATCH_FACTOR = 0.6  # ... for a cut before a song announced as another entry
TALK_BRIDGE_S = 2.0  # pauses shorter than this don't end a run of talk (no cut inside)
LONG_TALK_BRIDGE_S = 5.0  # nor an interviewer's pause the talk of long_talk()
HINT_INTO_SONG_S = 5.0  # a hint's song: the one playing this long after the music starts
MIN_SPACING_S = 0.5  # cuts closer than this collapse into one
# A banter runs on to where the music comes back, if it does this soon after the gap
# (quiet, more talk, a laugh); its end is the quietest point between its last word and it.
SPOKEN_LOOKAHEAD_S = 20.0
# A banter after a song starts in the first quiet after the song's last sound. The song's
# sound runs on past where the music stops (the smoothed mask) while the tagger still hears
# some music (MUSIC_TAIL_PROB) or the applause it earned (APPLAUSE_TAIL_PROB) in a frame
# this far above the quiet (TAIL_ABOVE_FLOOR_DB), with pauses shorter than TAIL_GAP_S (a
# last note after a breath); a lone click later is not the song. Then the first frame
# within QUIET_MARGIN_DB of the quietest one before the first word: a breath, mouth noise,
# the band getting settled after it are the banter's. The music is looked for up to
# TAIL_LOOKBACK_S before the first word.
MUSIC_TAIL_PROB = 0.1
APPLAUSE_TAIL_PROB = 0.5
TAIL_LOOKBACK_S = 60.0
TAIL_ABOVE_FLOOR_DB = 10.0
TAIL_GAP_S = 1.0
QUIET_MARGIN_DB = 3.0
# Applause told apart (split_applause): where the tagger hears applause (APPLAUSE_PROB,
# over APPLAUSE_SMOOTH_S; dips under APPLAUSE_BRIDGE_S bridged) for at least APPLAUSE_MIN_S
# at a song's end (ending within APPLAUSE_END_SLACK_S of the song's cut, which lands in
# the quiet after it), or at the recording's start before the first song's music. The cut
# is where the applause has taken over from the music (MUSIC_THRESHOLD).
APPLAUSE_PROB = 0.5
APPLAUSE_KEEP_PROB = 0.35  # once applause, it stays applause down to this (it fades unevenly)
APPLAUSE_SMOOTH_S = 1.0
APPLAUSE_BRIDGE_S = 1.0
APPLAUSE_MIN_S = 3.0
APPLAUSE_END_SLACK_S = 4.0
# ... or further before it (up to APPLAUSE_QUIET_TAIL_S), when what follows the applause
# is much quieter than the song (APPLAUSE_QUIET_DB under its median level): tuning, a few
# words, the room, not more of the song
APPLAUSE_QUIET_TAIL_S = 15.0
# Walking back from its end, the applause runs on through dips (and the cheers before the
# clapping takes off) up to APPLAUSE_DIP_S long, while there is no music: it starts where
# the song's music stops.
APPLAUSE_DIP_S = 4.0
APPLAUSE_QUIET_DB = 10.0
# The clapping's attack: a cut already as loud as the applause (its median level) with a
# moment APPLAUSE_QUIET_DB quieter up to APPLAUSE_ATTACK_S before it (the song's last note
# died away, then the room erupted) is late, the tagger hearing the first claps as music:
# it moves to that moment's quietest frame.
APPLAUSE_ATTACK_S = 1.5
APPLAUSE_TITLE = "Applause"
BANTER_TITLE = "Banter"
INTRO_TITLE = "Intro"  # banter before the first song
OUTRO_TITLE = "Outro"  # ... and after the last one

Kind = Literal["song", "banter"]


@dataclass
class Edge:
    """A cut between two segments; ``banter_after`` marks the segment that follows it."""

    time_s: float
    confidence: float
    reasons: list[str] = field(default_factory=list)
    banter_after: bool = False


def build_plan(
    job: Job,
    priors: Priors,
    signals: SignalSet,
    boundaries: list[Boundary],
    duration_s: float,
    settings: Settings,
    hints: Sequence[TitleHint] = (),
) -> SplitPlan:
    """Contiguous segments covering ``[0, duration_s]``, titled, with their final cuts."""
    t0 = time.perf_counter()
    hop = signals.frame_hop_s
    gaps = gap_mask(signals)
    talk = talk_mask(signals)
    music = music_mask(signals)
    if gaps is not None:  # an interview is one gap, however its sentences pause
        for lo, hi in long_talk(signals, settings.banter_separate_min_s):
            gaps[lo:hi] = True
        # so is talk between songs, however long its pauses (introducing the band, a cheer
        # and a drum hit for each), from its first word to its last while no music plays
        for lo, hi in spoken_stretches(talk, music, settings.banter_separate_talk_s, hop):
            gaps[lo:hi] = True
        if talk is not None:  # talk is between songs, though the tagger hear tuning under it
            gaps |= talk
    rms = signals["rms_db"].astype(np.float64) if "rms_db" in signals else None
    tail = None
    if "level_db" in signals and "music" in signals:  # (applause: none from older signal sets)
        applause = signals["applause"] if "applause" in signals else np.zeros(signals.n_frames)
        tail = tuple(np.asarray(x, dtype=np.float64)
                     for x in (signals["level_db"], signals["music"], applause))  # fmt: skip

    edges: list[Edge] = []
    for b in sorted(boundaries, key=lambda x: x.time_s):
        if 0.0 < b.time_s < duration_s:
            edges.extend(place(b, gaps, rms, hop, duration_s, settings, talk, music, tail))
    edges = _dedupe(edges)
    kinds = _kinds(edges)

    if music is not None:
        edges, kinds = _trim_ends(edges, kinds, music, signals, rms, duration_s, settings, talk)
    edges, kinds, merged = _merge_short(edges, kinds, duration_s, settings.min_song_s)

    bounds = [0.0, *(e.time_s for e in edges), duration_s]
    hint_for = hint_songs(hints, bounds, kinds, music, hop)
    segments = _segments(edges, kinds, priors, duration_s, hint_for)
    cuts = [Boundary(time_s=e.time_s, confidence=e.confidence, reasons=e.reasons) for e in edges]
    segments, cuts = split_applause(segments, cuts, signals, settings)
    plan = SplitPlan(job_id=job.id, segments=segments, boundaries=cuts, priors=priors)
    songs = [s for s in segments if s.kind == "song"]
    log.info(
        "plan built",
        extra={
            "policy": settings.gap_policy,
            "n_segments": len(segments),
            "n_songs": len(songs),
            "n_banter": sum(s.kind == "banter" for s in segments),
            "n_applause": sum(s.kind == "applause" for s in segments),
            "n_entries": len(priors.entries),
            "n_unlabeled": sum("unlabeled" in s.reasons for s in songs),
            "n_banter_titles": sum("title from banter" in s.reasons for s in songs),
            "merged_short": merged,
            "min_confidence": round(min((s.confidence for s in segments), default=1.0), 3),
            "elapsed_s": round(time.perf_counter() - t0, 3),
        },
    )
    if priors.entries and len(songs) != len(priors.entries):
        log.warning(
            "song count differs from the setlist",
            extra={"songs": len(songs), "entries": len(priors.entries)},
        )
    return plan


# ---------------------------------------------------------------------------
# Gaps and snapping
# ---------------------------------------------------------------------------


def gap_mask(signals: SignalSet) -> np.ndarray | None:
    """Frames inside an applause/banter gap, with dips shorter than 1 s bridged."""
    if "gap_score" not in signals or signals.n_frames == 0:
        return None
    return bridge(signals["gap_score"] > GAP_THRESHOLD, GAP_BRIDGE_S, signals.frame_hop_s)


def talk_mask(signals: SignalSet) -> np.ndarray | None:
    """Runs of transcribed talk (task 13), pauses under 2 s bridged: no cut goes inside."""
    if "banter" not in signals or signals.n_frames == 0:
        return None
    return bridge(signals["banter"] > 0.5, TALK_BRIDGE_S, signals.frame_hop_s)


def long_talk(signals: SignalSet, min_s: float) -> list[tuple[int, int]]:
    """Frames ``[lo, hi)`` of transcribed talk without music, at least ``min_s`` long:
    an interview or long banter. No song is in there (see ``decide.talk``)."""
    talk = talk_mask(signals)
    if talk is None:
        return []
    hop = signals.frame_hop_s
    music = music_mask(signals)
    mask = bridge(talk if music is None else talk & ~music, LONG_TALK_BRIDGE_S, hop)
    edges = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(np.int8), [0]])))
    return [
        (int(lo), int(hi))
        for lo, hi in zip(edges[::2], edges[1::2], strict=True)
        if (hi - lo) * hop >= min_s
    ]


def spoken_stretches(
    talk: np.ndarray | None, music: np.ndarray | None, min_s: float, hop: float
) -> list[tuple[int, int]]:
    """Frames ``[lo, hi)`` from the first word to the last in each stretch without music
    that has at least ``min_s`` of talk (``min_s`` 0: none)."""
    if talk is None or music is None or min_s <= 0:
        return []
    edges = np.flatnonzero(np.diff(np.concatenate([[0], (~music).astype(np.int8), [0]])))
    out = []
    for lo, hi in zip(edges[::2], edges[1::2], strict=True):
        words = np.flatnonzero(talk[lo:hi])
        if len(words) * hop >= min_s:
            out.append((int(lo + words[0]), int(lo + words[-1] + 1)))
    return out


def bridge(mask: np.ndarray, bridge_s: float, hop: float) -> np.ndarray:
    """``mask`` with its gaps shorter than ``bridge_s`` filled."""
    bridge = max(1, round(bridge_s / hop))
    closed = binary_closing(np.pad(mask, bridge), structure=np.ones(bridge + 1, dtype=bool))
    return closed[bridge:-bridge] | mask


def clear_of_talk(
    talk: np.ndarray | None, lo_s: float, hi_s: float, hop: float, after: bool
) -> tuple[float, float]:
    """A snap window moved off the talk in it: past its end (``after``) or before its start."""
    if talk is None:
        return lo_s, hi_s
    lo, hi = max(0, int(np.floor(lo_s / hop))), min(len(talk), int(np.ceil(hi_s / hop)))
    inside = np.flatnonzero(talk[lo:hi]) + lo
    if not len(inside):
        return lo_s, hi_s
    if after:
        quiet = np.flatnonzero(~talk[inside[-1] :])
        end = (inside[-1] + (quiet[0] if len(quiet) else len(talk) - inside[-1])) * hop
        return max(lo_s, end), max(hi_s, end + hop)
    quiet = np.flatnonzero(~talk[: inside[0]])
    start = (quiet[-1] + 1 if len(quiet) else 0) * hop
    return min(lo_s, start - hop), min(hi_s, start)


def gap_region(mask: np.ndarray, t: float, hop: float, search_s: float) -> tuple[int, int] | None:
    """Frames ``[lo, hi)`` of the gap at ``t``, or of the nearest one within ``search_s``."""
    n = len(mask)
    i = int(t / hop)
    if not 0 <= i < n:  # outside the signals: nothing to go by
        return None
    if not mask[i]:
        r = round(search_s / hop)
        near = np.flatnonzero(mask[max(0, i - r) : i + r + 1]) + max(0, i - r)
        if not len(near):
            return None
        i = int(near[np.argmin(np.abs(near - i))])
    outside = np.flatnonzero(~mask)
    lo = int(outside[outside < i].max(initial=-1)) + 1
    hi = int(outside[outside > i].min(initial=n))
    return lo, hi


def snap(rms: np.ndarray | None, lo_s: float, hi_s: float, anchor_s: float, hop: float) -> float:
    """The quietest frame center in ``[lo_s, hi_s]``; ties go to the one nearest ``anchor_s``."""
    if rms is None or not len(rms):
        return anchor_s
    lo = max(0, int(np.floor(lo_s / hop)))
    hi = min(len(rms), int(np.ceil(hi_s / hop)))
    if hi <= lo:
        return anchor_s
    centers = (np.arange(lo, hi) + 0.5) * hop
    inside = (centers >= lo_s - 1e-9) & (centers <= hi_s + 1e-9)
    if not inside.any():
        return anchor_s
    score = rms[lo:hi] + 1e-3 * np.abs(centers - anchor_s)  # distance only breaks ties
    score[~inside] = np.inf
    return float(centers[int(np.argmin(score))])


def nearest_minimum(rms: np.ndarray | None, t: float, window_s: float, hop: float) -> float:
    """The local ``rms_db`` minimum nearest ``t`` within ``±window_s`` (no gap to aim for).

    Not the lowest point: inside music that is anywhere, and would pull the cut away
    from where the evidence put it.
    """
    if rms is None or not len(rms):
        return t
    lo = max(0, int(np.floor((t - window_s) / hop)))
    hi = min(len(rms), int(np.ceil((t + window_s) / hop)))
    if hi - lo < 3:
        return t
    minima, _ = find_peaks(-rms[lo:hi])
    if not len(minima):
        return t
    centers = (lo + minima + 0.5) * hop
    return float(centers[np.argmin(np.abs(centers - t))])


def place(
    b: Boundary,
    gaps: np.ndarray | None,
    rms: np.ndarray | None,
    hop: float,
    duration_s: float,
    settings: Settings,
    talk: np.ndarray | None = None,
    music: np.ndarray | None = None,
    tail: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> list[Edge]:
    """The cut(s) for one boundary under the gap policy (two around a separate banter).

    A cut never goes inside a run of talk: "... this next one is called X" stays whole.
    A separate banter starts in the first quiet after the song's last sound or its applause
    (``tail``: the unsmoothed level, the tagger's music and applause, per frame), and ends
    where the music comes back.
    """
    w = settings.snap_window_s
    region = gap_region(gaps, b.time_s, hop, w) if gaps is not None else None

    def edge(t: float, why: str, banter_after: bool = False) -> Edge:
        t = round(min(max(t, hop / 2), duration_s - hop / 2), 3)
        moved = t - b.time_s
        extra = [why] if abs(moved) < 0.05 else [why, f"moved {moved:+.1f} s"]
        return Edge(t, b.confidence, [*b.reasons, *extra], banter_after)

    if region is None:
        return [edge(nearest_minimum(rms, b.time_s, w, hop), "nearest energy minimum")]
    a, z = region[0] * hop, region[1] * hop
    gap = f"gap {z - a:.0f} s"
    policy = settings.gap_policy
    spoken_s = float(talk[region[0] : region[1]].sum()) * hop if talk is not None else 0.0
    long_enough = z - a >= settings.banter_separate_min_s
    spoken = spoken_s >= settings.banter_separate_talk_s > 0  # talk between songs: banter
    if policy == "separate_if_long" and (long_enough or spoken):
        if not long_enough:
            gap = f"gap {z - a:.0f} s with {spoken_s:.0f} s of talk"
        start = snap(rms, *clear_of_talk(talk, a, min(z, a + w), hop, after=False), a, hop)
        # the song's last sound, then whatever comes before the first word (an announcer's
        # breath, mouth noise: under Whisper's radar): cut in the first quiet between
        quiet = first_quiet(tail, music, start, hop) if tail is not None else None
        if quiet is not None:
            start = quiet
        elif (
            not long_enough
            and (ended := music_ended(music, region[0], hop)) is not None
            and ended < start
        ):  # older signals without level_db: the quietest point between
            start = snap(rms, ended, start, ended, hop)
        lo, hi = clear_of_talk(talk, max(start + hop, z - w), z, hop, after=True)
        # long or short, banter ends where the music comes back: a laugh or a breath after
        # the last word (no transcript) and the quiet before the song are banter, not song
        back = music_back(music, region[1], hop)
        if back is not None and back > hi:  # the quiet (and any talk) before the song: banter
            # the quietest point from the last word to the music: a song can rise out of the
            # quiet before the tagger calls it music, so not just the moment before it
            lo, hi = clear_of_talk(talk, hi, back, hop, after=True)
            end = snap(rms, lo, min(hi, back), back, hop)
        else:
            end = snap(rms, lo, hi, z, hop)
        return [
            edge(start, f"{gap}: banter starts", banter_after=True),
            edge(end, f"{gap}: banter ends"),
        ]
    if policy == "to_next":
        lo, hi = clear_of_talk(talk, a, min(z, a + w), hop, after=False)
        return [edge(snap(rms, lo, hi, a, hop), f"{gap}: cut at its start")]
    lo, hi = clear_of_talk(talk, max(a, z - w), z, hop, after=True)
    return [edge(snap(rms, lo, hi, z, hop), f"{gap}: cut at its end")]


def music_back(music: np.ndarray | None, i: int, hop: float) -> float | None:
    """Where the music comes back at or after frame ``i`` (within SPOKEN_LOOKAHEAD_S): the
    first music frame of a stretch that stays music (``MUSIC_BACK_FRACTION`` of the next
    ``MUSIC_SUSTAIN_S``, its first ``MUSIC_BACK_RUN_S`` unbroken), so tuning or a strum
    between words isn't the song yet; a song that starts, stops and starts again is (70-85 %
    of the 10 s; a strum or tuning: 20-40 %)."""
    if music is None or i >= len(music):
        return None
    w = max(1, round(MUSIC_SUSTAIN_S / hop))
    on = music.astype(np.float64)
    csum = np.concatenate([[0.0], np.cumsum(on)])
    run = round(MUSIC_BACK_RUN_S / hop)
    for k in np.flatnonzero(music[i : i + round(SPOKEN_LOOKAHEAD_S / hop)]) + i:
        end = min(len(music), k + w)
        if (csum[end] - csum[k]) / (end - k) < MUSIC_BACK_FRACTION:
            continue
        if music[k : min(len(music), k + run)].all():  # not a strum that the song follows
            return float(k * hop)
    return None


def first_quiet(
    tail: tuple[np.ndarray, np.ndarray, np.ndarray],
    mask: np.ndarray | None,
    before_s: float,
    hop: float,
) -> float | None:
    """The centre of the first quiet frame after the song's last sound, before ``before_s``
    (see MUSIC_TAIL_PROB and the rest). ``tail``: the unsmoothed level, the tagger's music
    and applause per frame; ``mask``: where the music is (music_mask)."""
    level, music, applause = tail
    end = min(len(level), round(before_s / hop))
    lo = max(0, end - round(TAIL_LOOKBACK_S / hop))
    if mask is None:
        return None
    on = np.flatnonzero(mask[lo:end])
    if not len(on):
        return None
    last = lo + int(on[-1])  # the music's last frame, as the mask has it
    if last + 1 >= end:
        return None
    floor = float(level[last + 1 : end].min())
    heard = (music >= MUSIC_TAIL_PROB) | (applause >= APPLAUSE_TAIL_PROB)  # the song, its applause
    sounding = heard & (level >= floor + TAIL_ABOVE_FLOOR_DB)
    gap = round(TAIL_GAP_S / hop)
    for k in range(last + 1, end):  # its sound runs on, through short pauses
        if sounding[k]:
            if k - last > gap:
                break
            last = k
    first = last + 1
    if first >= end:
        return None
    seg = level[first:end]
    k = int(np.flatnonzero(seg <= seg.min() + QUIET_MARGIN_DB)[0])
    return float((first + k + 0.5) * hop)


def music_ended(music: np.ndarray | None, i: int, hop: float) -> float | None:
    """Where the music before frame ``i`` stopped (within SPOKEN_LOOKAHEAD_S of it)."""
    if music is None or i <= 0:
        return None
    lo = max(0, i - round(SPOKEN_LOOKAHEAD_S / hop))
    before = np.flatnonzero(music[lo:i])
    return float((lo + before[-1] + 1) * hop) if len(before) else None


def _dedupe(edges: list[Edge]) -> list[Edge]:
    """Strictly increasing cuts: of two closer than ``MIN_SPACING_S``, keep the surer one."""
    out: list[Edge] = []
    for e in sorted(edges, key=lambda x: x.time_s):
        if out and e.time_s - out[-1].time_s < MIN_SPACING_S:
            if e.confidence > out[-1].confidence:
                out[-1] = e
            continue
        out.append(e)
    return out


def _kinds(edges: list[Edge]) -> list[Kind]:
    """Segment kinds: segment i + 1 follows edge i."""
    return ["song", *("banter" if e.banter_after else "song" for e in edges)]


# ---------------------------------------------------------------------------
# Intro and outro
# ---------------------------------------------------------------------------


def music_mask(signals: SignalSet) -> np.ndarray | None:
    """Frames with music: the tagger's ``music`` (smoothed), else outside gaps and silence."""
    hop = signals.frame_hop_s
    if "music" in signals and signals.n_frames:
        size = max(1, round(MUSIC_SMOOTH_S / hop))
        smooth = uniform_filter1d(signals["music"].astype(np.float64), size, mode="nearest")
        return smooth > MUSIC_THRESHOLD
    gaps = gap_mask(signals)
    if gaps is None:
        return None
    return ~gaps & ~(signals["silence"] > 0.5) if "silence" in signals else ~gaps


def music_span(music: np.ndarray, hop: float) -> tuple[float, float] | None:
    """Where sustained music starts and ends (``MUSIC_FRACTION`` of ``MUSIC_SUSTAIN_S``)."""
    w = max(1, round(MUSIC_SUSTAIN_S / hop))
    if len(music) < w:
        return None
    csum = np.concatenate([[0], np.cumsum(music)])
    windows = np.flatnonzero((csum[w:] - csum[:-w]) / w >= MUSIC_FRACTION)  # [i, i + w)
    if not len(windows):
        return None
    first, last = int(windows[0]), int(windows[-1])
    start = first + int(np.argmax(music[first : first + w]))  # its first music frame
    end = last + w - int(np.argmax(music[last : last + w][::-1]))  # after its last one
    return float(start * hop), float(end * hop)


def _trim_ends(
    edges: list[Edge],
    kinds: list[Kind],
    music: np.ndarray,
    signals: SignalSet,
    rms: np.ndarray | None,
    duration_s: float,
    settings: Settings,
    talk: np.ndarray | None = None,
) -> tuple[list[Edge], list[Kind]]:
    """Pre-show / post-show without music: own banter segment if > 60 s, else merged.

    A spoken intro is its own segment however short (an announcer: "You're listening to
    KEXP ..."): ``INTRO_MIN_TALK_S`` of transcribed talk before the music. Less (a count-in
    alone, applause, tuning) stays with the first song. The same goes for a spoken outro
    after the music ("... live on KEXP. Thank you all so much"), and the last song.
    """
    hop = signals.frame_hop_s
    span = music_span(music, hop)
    if span is None:
        return edges, kinds
    start, end = span
    w = settings.snap_window_s
    prob = signals["music"] if "music" in signals else music.astype(np.float64)

    spoke = talk.astype(np.float64) if talk is not None else None

    def change(x: np.ndarray, i: int, k: int) -> float:
        before = float(np.mean(x[max(0, i - k) : i])) if i > 0 else 0.0
        after = float(np.mean(x[i : i + k])) if i < len(x) else 0.0
        return float(np.clip(abs(after - before), 0.0, 1.0))

    def contrast(t: float) -> float:
        """How clearly the music, or the talk, changes at ``t``: |mean before - mean after|
        over 10 s. Talk counts too: an announcer stopping is as clear as the band starting."""
        i, k = round(t / hop), round(MUSIC_SUSTAIN_S / hop)
        return max(change(prob, i, k), change(spoke, i, k) if spoke is not None else 0.0)

    def spoken(a: float, b: float) -> bool:
        if talk is None:
            return False
        return float(talk[round(a / hop) : round(b / hop)].sum()) * hop >= INTRO_MIN_TALK_S

    # intro: segment 0 is [0, first cut)
    first = edges[0].time_s if edges else duration_s
    if start >= first:  # no music before the first cut at all
        if first > EDGE_TAIL_MAX_S or spoken(0.0, first):
            kinds[0] = "banter"
        elif edges:
            edges, kinds = edges[1:], kinds[1:]
    elif start > EDGE_TAIL_MAX_S or spoken(0.0, start):
        lo, hi = clear_of_talk(talk, max(0.0, start - w), start, hop, after=True)
        t = round(snap(rms, lo, min(hi, first - hop), start, hop), 3)
        why = "music starts" if start > EDGE_TAIL_MAX_S else "music starts after a spoken intro"
        edges, kinds = [Edge(t, contrast(t), [why]), *edges], ["banter", *kinds]

    # outro: the last segment is [last cut, duration)
    last = edges[-1].time_s if edges else 0.0
    if end <= last:  # no music after the last cut at all
        if duration_s - last > EDGE_TAIL_MAX_S or spoken(last, duration_s):
            kinds[-1] = "banter"
        elif edges:
            edges, kinds = edges[:-1], kinds[:-1]
    elif duration_s - end > EDGE_TAIL_MAX_S or spoken(end, duration_s):
        word = first_word(talk, end, hop) if spoken(end, duration_s) else None
        # talk that began before the last cut (over the last song) has no outro to cut off
        if word is not None and last + hop < word <= end + EDGE_TAIL_MAX_S:
            # the applause stays with the song that earned it: cut just before the talk
            t = round(snap(rms, max(last + hop, word - OUTRO_LEAD_S), word, word, hop), 3)
            why = "music ends before a spoken outro"
        else:
            lo, hi = clear_of_talk(talk, end, min(duration_s, end + w), hop, after=False)
            t = round(snap(rms, max(lo, last + hop), hi, end, hop), 3)
            why = "music ends"
        edges, kinds = [*edges, Edge(t, contrast(t), [why], True)], [*kinds, "banter"]
    return edges, kinds


def first_word(talk: np.ndarray | None, t: float, hop: float) -> float | None:
    """Where the talk running at ``t`` started, else the next talk after it."""
    if talk is None:
        return None
    i = min(len(talk) - 1, max(0, round(t / hop)))
    if talk[i]:
        quiet = np.flatnonzero(~talk[: i + 1])
        return float((quiet[-1] + 1 if len(quiet) else 0) * hop)
    after = np.flatnonzero(talk[i:])
    return float((i + after[0]) * hop) if len(after) else None


# ---------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------


def _merge_short(
    edges: list[Edge], kinds: list[Kind], duration_s: float, min_song_s: float
) -> tuple[list[Edge], list[Kind], int]:
    """Merge song segments shorter than ``min_song_s`` across their weaker boundary."""
    edges, kinds = list(edges), list(kinds)
    merged = 0
    while edges:
        bounds = [0.0, *(e.time_s for e in edges), duration_s]
        lengths = np.diff(bounds)
        short = [i for i, k in enumerate(kinds) if k == "song" and lengths[i] < min_song_s]
        if not short:
            break
        i = min(short, key=lambda s: lengths[s])
        # edge i - 1 is on its left, edge i on its right; prefer merging into a song
        options = [j for j in (i - 1, i) if 0 <= j < len(edges)]
        into_song = [j for j in options if kinds[j if j == i - 1 else j + 1] == "song"]
        j = min(into_song or options, key=lambda x: edges[x].confidence)
        del edges[j]
        kinds[j : j + 2] = ["song"]
        merged += 1
    return edges, kinds, merged


def hint_songs(
    hints: Sequence[TitleHint],
    bounds: list[float],
    kinds: list[Kind],
    music: np.ndarray | None,
    hop: float,
) -> dict[int, TitleHint]:
    """Segment index → the announcement for that song (best one if several)."""
    out: dict[int, TitleHint] = {}
    for h in hints:
        t = h.time_s
        if music is not None:
            after = np.flatnonzero(music[min(len(music), round(t / hop)) :])
            t += after[0] * hop if len(after) else 0.0
        i = min(bisect_right(bounds, t + HINT_INTO_SONG_S) - 1, len(kinds) - 1)
        while i < len(kinds) and kinds[i] != "song":
            i += 1
        if i == len(kinds):
            continue
        rank = (h.entry_position is not None, h.named, h.score)
        best = out.get(i)  # ties: the later one, said closer to the music
        if best is None or rank >= (best.entry_position is not None, best.named, best.score):
            out[i] = h
    return out


def applause_mask(signals: SignalSet) -> np.ndarray | None:
    """Frames of applause (smoothed, short dips bridged); None without the tagger's."""
    if "applause" not in signals or signals.n_frames == 0:
        return None
    hop = signals.frame_hop_s
    size = max(1, round(APPLAUSE_SMOOTH_S / hop))
    smooth = uniform_filter1d(signals["applause"].astype(np.float64), size, mode="nearest")
    # hysteresis: stretches over APPLAUSE_KEEP_PROB that reach APPLAUSE_PROB somewhere
    runs, n = label(smooth >= APPLAUSE_KEEP_PROB)
    loud = np.unique(runs[(smooth >= APPLAUSE_PROB) & (runs > 0)])
    return bridge(np.isin(runs, loud) if n else runs > 0, APPLAUSE_BRIDGE_S, hop)


def split_applause(
    segments: list[Segment], cuts: list[Boundary], signals: SignalSet, settings: Settings
) -> tuple[list[Segment], list[Boundary]]:
    """The applause at each song's end, and before the first song, as segments of its own
    (``kind="applause"``): the song keeps its music, the applause becomes "Applause". How
    it is exported (in its song or a track of its own) is the plan's ``applause``. A song
    left shorter than ``min_song_s`` keeps its applause. ``cuts[i]`` is between segments
    ``i`` and ``i + 1``; the new cuts go in between."""
    mask = applause_mask(signals)
    if mask is None or "music" not in signals:
        return segments, cuts
    hop = signals.frame_hop_s
    n = len(mask)
    size = max(1, round(APPLAUSE_SMOOTH_S / hop))
    music = (
        uniform_filter1d(signals["music"].astype(np.float64), size, mode="nearest")
        >= MUSIC_THRESHOLD
    )
    clap = uniform_filter1d(signals["applause"].astype(np.float64), size, mode="nearest")
    slack = round(APPLAUSE_END_SLACK_S / hop)
    far = round(APPLAUSE_QUIET_TAIL_S / hop)
    dip_max = round(APPLAUSE_DIP_S / hop)
    level = next(
        (signals[k].astype(np.float64) for k in ("level_db", "rms_db") if k in signals), None
    )
    rms = signals["rms_db"].astype(np.float64) if "rms_db" in signals else level
    attack = round(APPLAUSE_ATTACK_S / hop)

    def quiet_after(lo: int, a: int, b: int) -> bool:
        """Whether ``[a, b)`` (after the applause) is much quieter than the song ``[lo, a)``."""
        if level is None or b <= a:
            return b <= a
        song = level[lo:a][music[lo:a]] if music[lo:a].any() else level[lo:a]
        return float(np.median(level[a:b])) <= float(np.median(song)) - APPLAUSE_QUIET_DB

    def frame(t: float) -> int:
        return min(max(round(t / hop), 0), n)

    def tail(seg: Segment) -> tuple[float, Boundary] | None:
        lo, hi = frame(seg.start_s), frame(seg.end_s)
        hits = np.flatnonzero(mask[max(lo, hi - far) : hi])
        if not len(hits):
            return None
        last = max(lo, hi - far) + int(hits[-1])
        if hi - (last + 1) > slack and not quiet_after(lo, last + 1, hi):
            return None  # the song went on after it: cheering during the song
        # back through the applause and its dips, up to where the music stops
        first, k, dip, by_music = last, last, 0, False
        while k > lo:
            j = k - 1
            if music[j] and not mask[j]:
                by_music = True  # the song's last notes
                break
            if mask[j]:
                dip, first = 0, j
            else:
                dip += 1
                if dip > dip_max:
                    break
            k = j
        # from the song's end (through the cheers before the clapping), or from the first
        # clap; either way only where the music has stopped (its last chord under the clapping)
        start = k if by_music else first
        quiet = np.flatnonzero(~music[start : last + 1])
        onset = start + (int(quiet[0]) if len(quiet) else 0)
        a = max(lo, onset - attack)
        if level is not None and rms is not None and a < onset < n:
            cut = level[onset]
            if cut >= np.median(level[onset : last + 1]) and (
                cut - level[a:onset].min() >= APPLAUSE_QUIET_DB
            ):
                onset = a + int(np.argmin(rms[a:onset]))
        clap_s = (last + 1 - onset) * hop
        t = onset * hop
        if clap_s < APPLAUSE_MIN_S or t - seg.start_s < settings.min_song_s:
            return None
        loud = float(np.mean(clap[onset : last + 1]))
        why = [f"applause {loud:.2f} for {clap_s:.0f} s", "the song's applause starts"]
        return t, Boundary(time_s=round(t, 2), confidence=round(min(1.0, loud), 3), reasons=why)

    def head(seg: Segment) -> tuple[float, Boundary] | None:
        lo, hi = frame(seg.start_s), frame(seg.end_s)
        hits = np.flatnonzero(mask[lo : min(hi, lo + slack)])
        if not len(hits):
            return None
        end = lo + int(hits[0])
        while end < hi and mask[end]:
            end += 1
        played = np.flatnonzero(music[lo:end])  # the music starts: the song does
        last = lo + int(played[0]) if len(played) else end
        t = last * hop
        clap_s = t - seg.start_s
        if clap_s < APPLAUSE_MIN_S or seg.end_s - t < settings.min_song_s:
            return None
        level = float(np.mean(clap[lo:last]))
        why = [f"applause {level:.2f} for {clap_s:.0f} s", "the music starts after the applause"]
        return t, Boundary(time_s=round(t, 2), confidence=round(min(1.0, level), 3), reasons=why)

    out: list[Segment] = []
    out_cuts: list[Boundary] = []
    for i, seg in enumerate(segments):
        if i > 0:
            out_cuts.append(cuts[i - 1])
        pieces = [seg]
        if seg.kind == "song":
            if i == 0 and (h := head(seg)) is not None:
                t, cut = h
                conf = min(seg.confidence, cut.confidence)
                clapping = {"kind": "applause", "title": APPLAUSE_TITLE, "reasons": []}
                pieces = [
                    seg.model_copy(update={"end_s": t, "confidence": conf, **clapping}),
                    seg.model_copy(update={"start_s": t, "confidence": conf}),
                ]
                out_cuts.append(cut)
            if (tl := tail(pieces[-1])) is not None:
                t, cut = tl
                song = pieces[-1]
                conf = min(song.confidence, cut.confidence)
                clapping = {"kind": "applause", "title": APPLAUSE_TITLE, "reasons": []}
                pieces[-1:] = [
                    song.model_copy(update={"end_s": t, "confidence": conf}),
                    song.model_copy(update={"start_s": t, "confidence": conf, **clapping}),
                ]
                out_cuts.append(cut)
        out.extend(pieces)
    if len(out) == len(segments):
        return segments, cuts
    out = [s.model_copy(update={"index": k}) for k, s in enumerate(out)]
    return out, out_cuts


def _segments(
    edges: list[Edge],
    kinds: list[Kind],
    priors: Priors,
    duration_s: float,
    hint_for: dict[int, TitleHint] | None = None,
) -> list[Segment]:
    hint_for = hint_for or {}
    bounds = [0.0, *(e.time_s for e in edges), duration_s]
    titles = iter(priors.entries)
    out: list[Segment] = []
    n_song = 0
    plans: list[tuple[str, float, list[str]]] = []  # title, confidence factor, reasons
    for i, kind in enumerate(kinds):
        if kind == "banter":
            title = BANTER_TITLE
            if "song" in kinds:  # before the first song / after the last one
                title = INTRO_TITLE if i < kinds.index("song") else title
                title = OUTRO_TITLE if i > len(kinds) - 1 - kinds[::-1].index("song") else title
            plans.append((title, 1.0, []))
            continue
        n_song += 1
        entry = next(titles, None)
        hint = hint_for.get(i)
        if entry is not None:
            reasons: list[str] = []
            if hint is not None and hint.entry_position is not None:
                if hint.entry_position == entry.position:
                    reasons.append("title confirmed by banter")
                elif i > 0:  # the cut before it is probably off by a song
                    e = edges[i - 1]
                    e.confidence *= HINT_MISMATCH_FACTOR
                    e.reasons.append(
                        f"banter announces entry {hint.entry_position} ({hint.text!r}) "
                        f"before entry {entry.position}"
                    )
            plans.append((entry.title, 1.0, reasons))
        elif hint is not None and (hint.named or hint.entry_position is not None):
            plans.append((hint.text, BANTER_TITLE_FACTOR, ["title from banter"]))
        else:
            plans.append((f"Track {n_song:02d}", UNLABELED_FACTOR, ["unlabeled"]))
    conf = [1.0, *(e.confidence for e in edges), 1.0]  # after the hints lowered some
    for i, (kind, (title, factor, reasons)) in enumerate(zip(kinds, plans, strict=True)):
        out.append(
            Segment(
                index=i,
                start_s=bounds[i],
                end_s=bounds[i + 1],
                kind=kind,
                title=title,
                confidence=min(conf[i], conf[i + 1]) * factor,
                reasons=reasons,
            )
        )
    return out
