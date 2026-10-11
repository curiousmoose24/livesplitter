"""Cut snapping, gap policy and segment assembly (task 08).

The boundaries from alignment become final cut points:

1. Each boundary's gap is the contiguous stretch around it where ``gap_score > 0.5``
   (applause and/or banter; dips under 1 s are bridged).
2. The gap policy picks the cut inside it: its end (``to_previous``: the applause stays
   with the song that earned it), its start (``to_next``), or both with a banter segment
   between (``separate_if_long``, for gaps of at least ``banter_separate_min_s``).
3. Snapping moves the cut to the quietest frame (lowest ``rms_db``) within
   ``±snap_window_s``, never out of the gap; without a gap, to the nearest local minimum.
4. A pre-show or post-show stretch without music becomes banter if longer than 60 s
   and otherwise stays with its song; song segments shorter than ``min_song_s`` are merged
   across their weaker boundary. Segments always tile ``[0, duration]`` exactly.
5. Songs get the setlist titles in order; extras are ``Track NN`` ("unlabeled").
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from scipy.ndimage import binary_closing, uniform_filter1d
from scipy.signal import find_peaks

from concert_splitter.config import Settings
from concert_splitter.models import Boundary, Job, Priors, Segment, SignalSet, SplitPlan

log = logging.getLogger(__name__)

GAP_THRESHOLD = 0.5
GAP_BRIDGE_S = 1.0  # dips in gap_score shorter than this don't split a gap
EDGE_TAIL_MAX_S = 60.0  # longer music-less intros/outros become their own banter segment
MUSIC_THRESHOLD = 0.5
MUSIC_SMOOTH_S = 3.0
MUSIC_SUSTAIN_S = 10.0  # music "starts" where the next 10 s are mostly music
MUSIC_FRACTION = 0.8
UNLABELED_FACTOR = 0.5  # confidence multiplier for "Track NN" songs
MIN_SPACING_S = 0.5  # cuts closer than this collapse into one
BANTER_TITLE = "Banter"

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
) -> SplitPlan:
    """Contiguous segments covering ``[0, duration_s]``, titled, with their final cuts."""
    t0 = time.perf_counter()
    hop = signals.frame_hop_s
    gaps = gap_mask(signals)
    rms = signals["rms_db"].astype(np.float64) if "rms_db" in signals else None

    edges: list[Edge] = []
    for b in sorted(boundaries, key=lambda x: x.time_s):
        if 0.0 < b.time_s < duration_s:
            edges.extend(place(b, gaps, rms, hop, duration_s, settings))
    edges = _dedupe(edges)
    kinds = _kinds(edges)

    music = music_mask(signals)
    if music is not None:
        edges, kinds = _trim_ends(edges, kinds, music, signals, rms, duration_s, settings)
    edges, kinds, merged = _merge_short(edges, kinds, duration_s, settings.min_song_s)

    segments = _segments(edges, kinds, priors, duration_s)
    plan = SplitPlan(
        job_id=job.id,
        segments=segments,
        boundaries=[
            Boundary(time_s=e.time_s, confidence=e.confidence, reasons=e.reasons) for e in edges
        ],
        priors=priors,
    )
    songs = [s for s in segments if s.kind == "song"]
    log.info(
        "plan built",
        extra={
            "policy": settings.gap_policy,
            "n_segments": len(segments),
            "n_songs": len(songs),
            "n_banter": len(segments) - len(songs),
            "n_entries": len(priors.entries),
            "n_unlabeled": sum("unlabeled" in s.reasons for s in songs),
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
    mask = signals["gap_score"] > GAP_THRESHOLD
    bridge = max(1, round(GAP_BRIDGE_S / signals.frame_hop_s))
    closed = binary_closing(np.pad(mask, bridge), structure=np.ones(bridge + 1, dtype=bool))
    return closed[bridge:-bridge] | mask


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
) -> list[Edge]:
    """The cut(s) for one boundary under the gap policy (two around a separate banter)."""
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
    if policy == "separate_if_long" and z - a >= settings.banter_separate_min_s:
        start = snap(rms, a, min(z, a + w), a, hop)
        end = snap(rms, max(start + hop, z - w), z, z, hop)
        return [
            edge(start, f"{gap}: banter starts", banter_after=True),
            edge(end, f"{gap}: banter ends"),
        ]
    if policy == "to_next":
        return [edge(snap(rms, a, min(z, a + w), a, hop), f"{gap}: cut at its start")]
    return [edge(snap(rms, max(a, z - w), z, z, hop), f"{gap}: cut at its end")]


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
) -> tuple[list[Edge], list[Kind]]:
    """Pre-show / post-show without music: own banter segment if > 60 s, else merged."""
    hop = signals.frame_hop_s
    span = music_span(music, hop)
    if span is None:
        return edges, kinds
    start, end = span
    w = settings.snap_window_s
    prob = signals["music"] if "music" in signals else music.astype(np.float64)

    def contrast(t: float) -> float:
        """How clearly the music changes at ``t``: |mean before - mean after| over 10 s."""
        i, k = round(t / hop), round(MUSIC_SUSTAIN_S / hop)
        before = float(np.mean(prob[max(0, i - k) : i])) if i > 0 else 0.0
        after = float(np.mean(prob[i : i + k])) if i < len(prob) else 0.0
        return float(np.clip(abs(after - before), 0.0, 1.0))

    # intro: segment 0 is [0, first cut)
    first = edges[0].time_s if edges else duration_s
    if start >= first:  # no music before the first cut at all
        if first > EDGE_TAIL_MAX_S:
            kinds[0] = "banter"
        elif edges:
            edges, kinds = edges[1:], kinds[1:]
    elif start > EDGE_TAIL_MAX_S:
        t = round(snap(rms, max(0.0, start - w), start, start, hop), 3)
        edges, kinds = [Edge(t, contrast(t), ["music starts"]), *edges], ["banter", *kinds]

    # outro: the last segment is [last cut, duration)
    last = edges[-1].time_s if edges else 0.0
    if end <= last:  # no music after the last cut at all
        if duration_s - last > EDGE_TAIL_MAX_S:
            kinds[-1] = "banter"
        elif edges:
            edges, kinds = edges[:-1], kinds[:-1]
    elif duration_s - end > EDGE_TAIL_MAX_S:
        t = round(snap(rms, end, min(duration_s, end + w), end, hop), 3)
        edges, kinds = [*edges, Edge(t, contrast(t), ["music ends"], True)], [*kinds, "banter"]
    return edges, kinds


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


def _segments(
    edges: list[Edge], kinds: list[Kind], priors: Priors, duration_s: float
) -> list[Segment]:
    bounds = [0.0, *(e.time_s for e in edges), duration_s]
    conf = [1.0, *(e.confidence for e in edges), 1.0]
    titles = iter(priors.entries)
    out: list[Segment] = []
    n_song = 0
    for i, kind in enumerate(kinds):
        confidence = min(conf[i], conf[i + 1])
        reasons: list[str] = []
        if kind == "banter":
            title = BANTER_TITLE
        else:
            n_song += 1
            entry = next(titles, None)
            if entry is not None:
                title = entry.title
            else:
                title = f"Track {n_song:02d}"
                confidence *= UNLABELED_FACTOR
                reasons.append("unlabeled")
        out.append(
            Segment(
                index=i,
                start_s=bounds[i],
                end_s=bounds[i + 1],
                kind=kind,
                title=title,
                confidence=confidence,
                reasons=reasons,
            )
        )
    return out
