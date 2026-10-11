"""Simulated signal sets for whole shows: the boundary evidence, without the audio.

Songs are separated by applause gaps (or run together at segues). Inside songs there
are distractors like the real thing has: crowd cheers, section changes (novelty, key),
quiet breakdowns (energy dips).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from concert_splitter.config import FRAME_HOP_S
from concert_splitter.models import SignalSet

HOP = FRAME_HOP_S


@dataclass
class Show:
    signals: SignalSet
    duration_s: float
    song_lengths: list[float]  # each song including the gap after it
    gaps: list[tuple[float, float]] = field(default_factory=list)  # (start, end) per boundary

    @property
    def truth(self) -> list[float]:
        """Middle of each boundary's gap (the join itself at a segue)."""
        return [(a + b) / 2 for a, b in self.gaps]


def _bump(n: int, center_s: float, height: float, width_s: float) -> np.ndarray:
    t = (np.arange(n) + 0.5) * HOP
    return height * np.exp(-0.5 * ((t - center_s) / width_s) ** 2)


def make_show(
    music_s: list[float],
    *,
    seed: int = 0,
    gap_range_s: tuple[float, float] = (4.0, 12.0),
    segues: tuple[int, ...] = (),
    intro_s: float = 0.0,
    distractors: bool = True,
) -> Show:
    """``music_s``: the music length of each song; ``segues``: boundary indices with no gap."""
    rng = np.random.default_rng(seed)
    gaps: list[tuple[float, float]] = []
    t = intro_s
    starts = []
    for i, length in enumerate(music_s):
        starts.append(t)
        t += length
        if i < len(music_s) - 1:
            g = 0.0 if i in segues else float(rng.uniform(*gap_range_s))
            gaps.append((t, t + g))
            t += g
    duration = t + 5.0
    n = round(duration / HOP)
    names = ("gap_score", "novelty", "tempo_change", "key_change", "energy_dip", "silence")
    sig = {k: np.zeros(n) for k in names}

    def span(a: float, b: float) -> slice:
        return slice(round(a / HOP), round(b / HOP))

    if intro_s:
        sig["gap_score"][span(0, intro_s)] = 0.8
    for i, (a, b) in enumerate(gaps):
        if i in segues:
            sig["novelty"] += _bump(n, a, rng.uniform(0.7, 0.9), 2.0)
            sig["tempo_change"] += _bump(n, a, rng.uniform(0.6, 1.0), 3.0)
            sig["key_change"] += _bump(n, a, rng.uniform(0.6, 1.0), 4.0)
            continue
        sig["gap_score"][span(a, b)] = 0.9
        sig["energy_dip"][span(a, b)] = rng.uniform(0.3, 0.6)
        for edge in (a, b):
            sig["novelty"] += _bump(n, edge, rng.uniform(0.6, 0.9), 1.5)
        sig["tempo_change"] += _bump(n, (a + b) / 2, rng.uniform(0.0, 0.8), 3.0)
        sig["key_change"] += _bump(n, (a + b) / 2, rng.uniform(0.0, 0.8), 4.0)
    if distractors:
        for s, length in zip(starts, music_s, strict=True):
            for _ in range(int(length // 30)):  # section changes
                c = s + rng.uniform(10, length - 10)
                sig["novelty"] += _bump(n, c, rng.uniform(0.3, 0.8), 1.5)
                sig["key_change"] += _bump(n, c, rng.uniform(0.0, 0.4), 4.0)
            if rng.random() < 0.4:  # the crowd cheers a solo
                c = s + rng.uniform(20, length - 20)
                sig["gap_score"][span(c, c + rng.uniform(1.5, 4))] = rng.uniform(0.4, 0.7)
            if rng.random() < 0.3:  # quiet breakdown
                c = s + rng.uniform(20, length - 20)
                sig["energy_dip"][span(c, c + 6)] = rng.uniform(0.4, 0.8)
    for k, v in sig.items():
        if k != "silence":
            sig[k] = np.clip(v + rng.normal(0, 0.03, n), 0, 1)
    lengths = [
        (gaps[i][1] if i < len(gaps) else duration) - (starts[i] if i else 0.0)
        for i in range(len(music_s))
    ]
    return Show(SignalSet(frame_hop_s=HOP, signals=sig), duration, lengths, gaps)
