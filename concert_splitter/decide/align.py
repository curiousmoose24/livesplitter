"""Boundary alignment: choose song boundaries by aligning the priors with the signals (task 07).

1. Evidence: ``b(t)`` in 0-1, the weighted mean of the boundary signals, plus the sparse
   ones (``cue_phrase``, task 13) times their weight.
2. Candidates: the top-K peaks of ``b`` at least 20 s apart, plus known starts (and a
   coarse grid if the evidence is too sparse to place every cut).
3. Mode A, N songs known: dynamic programming picks exactly N-1 cuts, minimizing
   ``-log(eps + b)`` per cut + a song-length prior + distance to known starts. With
   complete timestamps each cut may only move within ±15 s of its timestamp.
4. Mode B, no setlist: penalized change points over the same candidates. Every
   candidate either is a cut (``-log(eps + b) + beta``) or is not (``-log(eps + 1 - b)``),
   segments must be at least ``min_song_s`` long, and very long ones pay a penalty.
5. Confidence: a logistic of the peak height, its margin over the best rival within
   ±30 s, and agreement with a known start.

Returns the interior cuts only; 0 and the duration are implied (task 08 builds segments).
"""

from __future__ import annotations

import logging
import math
import statistics
import time
from dataclasses import dataclass

import numpy as np
from scipy.signal import find_peaks

from concert_splitter.config import Settings
from concert_splitter.models import Boundary, Priors, SetlistEntry, SignalSet

log = logging.getLogger(__name__)

EPS = 0.01
CANDIDATES_PER_SONG = 3
MIN_CANDIDATES = 60
STEEPNESS = 2.0  # extra length penalty per squared log-ratio beyond the tolerance
SHORT_PENALTY = 20.0  # a segment shorter than min_song_s (finite: always a solution)
LONG_SONG_S = 600.0  # Mode B: longer segments pay the length penalty
LENGTH_SCALE_RANGE = (0.5, 2.0)  # expected lengths are rescaled to fill the recording
REFINE_PEAKS = 5  # complete timestamps: local peaks kept per window
REFINE_PEAK_DISTANCE_S = 1.0
GRID_S = 30.0  # fallback candidates when there are too few peaks
MARGIN_WINDOW_S = 30.0
MARGIN_EXCLUDE_S = 5.0  # around the cut itself: the same peak, not a rival
RIVAL_FLOOR = 0.5  # ... nor is anything connected to it above this fraction of its height
AGREE_S, DISAGREE_S = 5.0, 15.0  # off a known start: agrees ... disagrees
CONF_BIAS, CONF_PEAK, CONF_MARGIN, CONF_KNOWN = -2.0, 4.0, 4.0, 1.5
REASON_MIN = 0.3  # signals at least this high near a cut are listed as reasons
REASON_WINDOW_S = 2.0
# Sparse signals: 0 almost everywhere, meaning "nothing said here" rather than "no cut
# here". Averaged in, they would dilute the dense ones (and every cut's confidence) by
# their weight wherever they are 0, so they are added on top instead.
ADDITIVE = frozenset({"cue_phrase"})

_LABELS = {
    "applause": "applause",
    "gap_score": "gap",
    "novelty": "novelty",
    "tempo_change": "tempo change",
    "key_change": "key change",
    "energy_dip": "energy dip",
    "silence": "silence",
    "cue_phrase": "cue phrase",
}
_SOURCE_LABELS = {
    "chapters": "chapter",
    "description": "timestamp",
    "comments": "timestamp",
    "setlistfm": "setlist entry",
    "none": "entry",
}


def align(
    priors: Priors, signals: SignalSet, duration_s: float, settings: Settings
) -> list[Boundary]:
    """Interior song boundaries (sorted), each with a confidence and its reasons."""
    t0 = time.perf_counter()
    hop = signals.frame_hop_s
    b = evidence(signals, settings.align_weights)
    entries = priors.entries
    n_songs = len(entries)
    # With a setlist, even a short recording is cut (short songs pay a finite penalty).
    if n_songs == 1 or (n_songs == 0 and duration_s < 2 * settings.min_song_s):
        log.info("align: no cuts", extra={"n_songs": n_songs, "duration_s": duration_s})
        return []

    refine = priors.complete_timestamps and n_songs > 1
    known = [e.known_start_s for e in entries[1:]] if n_songs else []
    k = max(CANDIDATES_PER_SONG * n_songs, MIN_CANDIDATES)
    # Global peaks even when refining: windows constrain the cuts, and a cut whose
    # timestamp can't be honored needs somewhere to go.
    times = [peak_candidates(b, hop, k, settings.align_min_peak_distance_s)]
    if refine:
        times.append(refine_candidates(b, hop, known, settings.align_refine_window_s))
    times.append(np.array([t for t in known if t is not None], dtype=np.float64))
    lengths, scale = expected_lengths(entries, duration_s) if n_songs else ([], 1.0)
    times.append(_expected_starts(lengths, duration_s))  # where the lengths alone cut
    cand = _clean(np.concatenate(times), duration_s)
    if n_songs and len(cand) < 2 * (n_songs - 1):
        spacing = min(GRID_S, duration_s / (2 * n_songs))
        grid = np.arange(1, math.ceil(duration_s / spacing)) * spacing
        cand = _clean(np.concatenate([cand, grid]), duration_s)
    nodes = np.concatenate([[0.0], cand, [duration_s]])
    b_at = b[_frame(nodes, hop, len(b))] if len(b) else np.zeros(len(nodes))

    if n_songs:
        mode = "refine" if refine else "setlist"
        allowed = None
        if refine:
            allowed = [
                None if t is None else np.abs(nodes - t) <= settings.align_refine_window_s
                for t in known
            ]
        chosen = dp_fixed(nodes, b_at, lengths, known, allowed, settings)
        if chosen is None and allowed is not None:
            # A timestamp past the end (no candidate in its window): free just those cuts.
            usable = [w if w is not None and w[1:-1].any() else None for w in allowed]
            log.warning(
                "align: some timestamps can't be honored",
                extra={"freed": [j + 2 for j, w in enumerate(usable) if w is None]},
            )
            chosen = dp_fixed(nodes, b_at, lengths, known, usable, settings)
        if chosen is None:  # windows out of order: search without them
            mode = "setlist"
            chosen = dp_fixed(nodes, b_at, lengths, known, None, settings)
        assert chosen is not None  # ≥ 2(N-1) interior nodes, all penalties finite
    else:
        chosen = dp_free(nodes, b_at, settings)
        mode = "free"

    cuts = nodes[chosen]
    boundaries = [
        _boundary(j, float(t), b, signals, priors, known, lengths, cuts, settings)
        for j, t in enumerate(cuts)
    ]
    log.info(
        "boundaries aligned",
        extra={
            "mode": mode,
            "n_songs": n_songs,
            "n_candidates": len(cand),
            "n_cuts": len(boundaries),
            "length_scale": round(scale, 3),
            "cuts_s": [round(x.time_s, 1) for x in boundaries],
            "min_confidence": round(min((x.confidence for x in boundaries), default=1.0), 3),
            "elapsed_s": round(time.perf_counter() - t0, 3),
        },
    )
    return boundaries


# ---------------------------------------------------------------------------
# Evidence and candidates
# ---------------------------------------------------------------------------


def evidence(signals: SignalSet, weights: dict[str, float]) -> np.ndarray:
    """Weighted mean of the dense signals present, plus each sparse one times its weight, in 0-1."""
    used = {name: w for name, w in weights.items() if w > 0 and name in signals}
    b = np.zeros(signals.n_frames)
    dense = {name: w for name, w in used.items() if name not in ADDITIVE}
    if dense:
        b += sum(w * np.clip(signals[name], 0.0, 1.0) for name, w in dense.items())
        b /= sum(dense.values())
    for name in used.keys() & ADDITIVE:
        b += used[name] * np.clip(signals[name], 0.0, 1.0)
    return np.clip(b, 0.0, 1.0)


def _clean(t: np.ndarray, duration_s: float) -> np.ndarray:
    """Sorted, de-duplicated candidate times strictly inside the recording."""
    t = np.unique(np.round(t, 3))
    return t[(t > 0) & (t < duration_s)]


def _frame(t: np.ndarray, hop: float, n: int) -> np.ndarray:
    return np.clip(np.floor(t / hop).astype(np.int64), 0, max(0, n - 1))


def _times(idx: np.ndarray, hop: float) -> np.ndarray:
    return (idx + 0.5) * hop


def peak_candidates(b: np.ndarray, hop: float, k: int, distance_s: float) -> np.ndarray:
    """Times of the ``k`` highest peaks of ``b`` that are at least ``distance_s`` apart."""
    if len(b) < 3:
        return np.zeros(0)
    peaks, _ = find_peaks(b, distance=max(1, round(distance_s / hop)))
    top = peaks[np.argsort(b[peaks], kind="stable")[::-1][:k]]
    return _times(np.sort(top), hop)


def refine_candidates(
    b: np.ndarray, hop: float, known: list[float | None], window_s: float
) -> np.ndarray:
    """The highest local peaks of ``b`` within ±window of each known start."""
    out: list[float] = []
    for t in known:
        if t is None:
            continue
        lo = max(0, math.floor((t - window_s) / hop))
        hi = min(len(b), math.ceil((t + window_s) / hop) + 1)
        if hi - lo < 1:
            continue
        local = b[lo:hi]
        peaks, _ = find_peaks(local, distance=max(1, round(REFINE_PEAK_DISTANCE_S / hop)))
        best = peaks[np.argsort(local[peaks], kind="stable")[::-1][:REFINE_PEAKS]]
        out.extend(_times(lo + np.append(best, np.argmax(local)), hop))
    return np.array(out, dtype=np.float64)


# ---------------------------------------------------------------------------
# Costs
# ---------------------------------------------------------------------------


def expected_lengths(
    entries: list[SetlistEntry], duration_s: float
) -> tuple[list[float | None], float]:
    """Expected segment lengths, rescaled so that together they fill the recording.

    Live versions run longer than studio ones and segments also hold the applause, so
    only the relative lengths are trusted. Rescaled only if at least half are known.
    """
    known = [e.expected_duration_s for e in entries if e.expected_duration_s]
    if not known or 2 * len(known) < len(entries):
        return [e.expected_duration_s for e in entries], 1.0
    fill = statistics.median(known)
    total = sum(e.expected_duration_s or fill for e in entries)
    scale = float(np.clip(duration_s / total, *LENGTH_SCALE_RANGE))
    return [
        e.expected_duration_s * scale if e.expected_duration_s else None for e in entries
    ], scale


def _expected_starts(lengths: list[float | None], duration_s: float) -> np.ndarray:
    """Song starts if every song had its expected length (unknown: the median)."""
    known = [x for x in lengths if x]
    if not known:
        return np.zeros(0)
    fill = statistics.median(known)
    starts = np.cumsum([x or fill for x in lengths[:-1]])
    return starts[starts < duration_s]


def length_penalty(length: np.ndarray, expected: float, tolerance: float) -> np.ndarray:
    """Squared log-ratio; beyond ±tolerance (as a ratio) it grows ``STEEPNESS`` times faster."""
    r = np.abs(np.log(np.maximum(length, 1e-6) / expected))
    tol = math.log1p(tolerance)
    return r**2 + STEEPNESS * np.maximum(0.0, r - tol) ** 2


def short_penalty(length: np.ndarray, min_s: float) -> np.ndarray:
    return np.where(length < min_s, SHORT_PENALTY * (2.0 - length / min_s), 0.0)


def cut_cost(b: np.ndarray) -> np.ndarray:
    return -np.log(EPS + b)


def _spans(nodes: np.ndarray) -> np.ndarray:
    """``L[i, j]`` = length of a segment from node i to node j (≤ 0 where j ≤ i)."""
    return nodes[None, :] - nodes[:, None]


def dp_fixed(
    nodes: np.ndarray,
    b_at: np.ndarray,
    lengths: list[float | None],
    known: list[float | None],
    allowed: list[np.ndarray | None] | None,
    settings: Settings,
) -> np.ndarray | None:
    """Mode A: exactly ``len(lengths) - 1`` interior nodes, in order. O(N·M²).

    None if no placement satisfies ``allowed`` (or there are too few nodes).
    """
    m = len(nodes)
    spans = _spans(nodes)
    invalid = spans <= 0
    base = short_penalty(spans, settings.min_song_s)

    def seg_cost(expected: float | None) -> np.ndarray:
        cost = base.copy()
        if expected:
            cost += settings.align_lambda_len * length_penalty(
                spans, expected, settings.duration_tolerance
            )
        cost[invalid] = np.inf
        return cost

    per_cut = cut_cost(b_at)
    cost = np.full(m, np.inf)
    cost[0] = 0.0
    back = np.zeros((len(lengths), m), dtype=np.int64)
    for j in range(1, len(lengths)):  # cut j ends song j - 1 and starts song j
        total = cost[:, None] + seg_cost(lengths[j - 1])
        back[j] = np.argmin(total, axis=0)
        cost = total[back[j], np.arange(m)] + per_cut
        if known[j - 1] is not None:
            cost += settings.align_lambda_known * np.abs(nodes - known[j - 1])
        if allowed is not None and allowed[j - 1] is not None:
            cost[~allowed[j - 1]] = np.inf
        cost[0] = cost[-1] = np.inf  # the ends are not cuts
    final = cost + seg_cost(lengths[-1])[:, -1]
    last = int(np.argmin(final))
    if not np.isfinite(final[last]):
        return None
    chosen = [last]
    for j in range(len(lengths) - 1, 1, -1):
        chosen.append(int(back[j][chosen[-1]]))
    return np.array(chosen[::-1], dtype=np.int64)


def dp_free(nodes: np.ndarray, b_at: np.ndarray, settings: Settings) -> np.ndarray:
    """Mode B: any number of cuts; returns the chosen interior node indices. O(M²)."""
    m = len(nodes)
    # cut instead of not cutting: -log(eps + b) + log(eps + 1 - b) + beta
    relative = cut_cost(b_at) - cut_cost(1.0 - b_at) + settings.align_beta
    relative[-1] = 0.0
    best = np.full(m, np.inf)
    best[0] = 0.0
    back = np.zeros(m, dtype=np.int64)
    for i in range(1, m):
        length = nodes[i] - nodes[:i]
        seg = short_penalty(length, settings.min_song_s) + settings.align_lambda_len * (
            np.maximum(0.0, np.log(length / LONG_SONG_S)) ** 2
        )
        total = best[:i] + seg
        back[i] = int(np.argmin(total))
        best[i] = total[back[i]] + relative[i]
    chosen: list[int] = []
    i = int(back[-1])
    while i > 0:
        chosen.append(i)
        i = int(back[i])
    return np.array(chosen[::-1], dtype=np.int64)


# ---------------------------------------------------------------------------
# Confidence and reasons
# ---------------------------------------------------------------------------


@dataclass
class _Local:
    peak: float
    margin: float
    rival_dt: float | None


def _local(b: np.ndarray, t: float, hop: float) -> _Local:
    """Evidence at the cut, and its margin over the best rival within ±30 s."""
    if not len(b):
        return _Local(0.0, 0.0, None)
    i = int(_frame(np.array([t]), hop, len(b))[0])
    lo = max(0, i - round(MARGIN_WINDOW_S / hop))
    hi = min(len(b), i + round(MARGIN_WINDOW_S / hop) + 1)
    near = np.abs(np.arange(lo, hi) - i) <= round(MARGIN_EXCLUDE_S / hop)
    peak = float(b[lo:hi][near].max())
    # The cut's own bump (e.g. the rest of a long applause gap) is not a rival: exclude the
    # contiguous stretch around the cut where b stays above half the peak.
    below = np.flatnonzero(b[lo:hi] < RIVAL_FLOOR * peak) + lo
    left = below[below < i].max(initial=lo - 1) + 1
    right = below[below > i].min(initial=hi)
    near[left - lo : right - lo] = True
    rivals = np.where(near, -np.inf, b[lo:hi])
    if not np.isfinite(rivals.max()):
        return _Local(peak, peak, None)
    r = int(np.argmax(rivals))
    return _Local(peak, peak - float(rivals[r]), (lo + r - i) * hop)


def _boundary(
    j: int,
    t: float,
    b: np.ndarray,
    signals: SignalSet,
    priors: Priors,
    known: list[float | None],
    lengths: list[float | None],
    cuts: np.ndarray,
    settings: Settings,
) -> Boundary:
    loc = _local(b, t, signals.frame_hop_s)
    reasons = signal_reasons(signals, t, settings.align_weights)
    agree = 0.0
    if j < len(known) and known[j] is not None:
        off = abs(t - known[j])
        agree = float(np.clip((DISAGREE_S - off) / (DISAGREE_S - AGREE_S) * 2 - 1, -1, 1))
        label = f"{_SOURCE_LABELS[priors.source]} {j + 2}"
        reasons.append(
            f"matches {label}" if off <= AGREE_S else f"{t - known[j]:+.0f} s off {label}"
        )
    if loc.peak < 0.2:
        reasons.append("weak evidence")
    if loc.rival_dt is not None and loc.margin < 0.1:
        reasons.append(f"rival peak at {loc.rival_dt:+.0f} s")
    if lengths and j < len(lengths) and lengths[j]:
        start = cuts[j - 1] if j else 0.0
        ratio = (t - start) / lengths[j]
        if abs(math.log(ratio)) > math.log1p(settings.duration_tolerance):
            reasons.append(f"song {j + 1} is {ratio:.1f}x its expected length")
    z = CONF_BIAS + CONF_PEAK * loc.peak + CONF_MARGIN * loc.margin + CONF_KNOWN * agree
    return Boundary(time_s=round(t, 3), confidence=1 / (1 + math.exp(-z)), reasons=reasons)


def signal_reasons(signals: SignalSet, t: float, weights: dict[str, float]) -> list[str]:
    """``"applause 0.91"``-style reasons: signals that are high within ±2 s of the cut."""
    out: list[str] = []
    hop = signals.frame_hop_s
    i = int(_frame(np.array([t]), hop, max(1, signals.n_frames))[0])
    w = round(REASON_WINDOW_S / hop)
    for name, label in _LABELS.items():
        if name not in signals or (name != "applause" and weights.get(name, 0) <= 0):
            continue
        v = float(signals[name][max(0, i - w) : i + w + 1].max(initial=0.0))
        if v >= REASON_MIN:
            out.append(f"{label} {v:.2f}")
    return out
