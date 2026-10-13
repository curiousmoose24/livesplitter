"""Long talk taken out of the timeline before alignment (task 13 addendum).

An interview or a long stretch of stage banter is not part of any song: Whisper heard
confident speech there and the tagger heard no music. Left in, it breaks alignment.
Without studio lengths the songs are assumed similar in length, the cut evidence is high
all through the talk, and the cut lands wherever it best evens the lengths out: minutes
into the interview, with the rest of it inside the next song.

So each such block is cut out of the signals (``Excision``) except a short stub at either
edge, which keeps it a visible gap. The setlist is aligned over the music, and the cuts
are mapped back: one in a stub goes to the middle of its block. Task 08 then sees the
whole block as the gap and applies the gap policy (``separate_if_long``: a banter
segment).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from concert_splitter.config import Settings
from concert_splitter.decide.align import align
from concert_splitter.decide.segments import long_talk
from concert_splitter.models import Boundary, Priors, SignalSet

log = logging.getLogger(__name__)

STUB_S = 5.0  # of each block's edges kept for alignment: the gap stays visible


@dataclass(frozen=True)
class Block:
    """Frames ``[lo, hi)`` of long talk; ``[cut_lo, cut_hi)`` of it are cut out."""

    lo: int
    hi: int
    cut_lo: int
    cut_hi: int


def talk_blocks(signals: SignalSet, min_s: float) -> list[Block]:
    """The long talk (``segments.long_talk``), each with its middle to cut out."""
    stub = round(STUB_S / signals.frame_hop_s)
    return [Block(lo, hi, lo + stub, hi - stub) for lo, hi in long_talk(signals, min_s)
            if hi - lo > 2 * stub]  # fmt: skip


class Excision:
    """The timeline without the blocks' middles, and the way back."""

    def __init__(self, blocks: list[Block], n_frames: int, hop: float) -> None:
        self.blocks = blocks
        self.hop = hop
        self.keep = np.ones(n_frames, dtype=bool)
        for b in blocks:
            self.keep[b.cut_lo : b.cut_hi] = False
        self.removed_s = float((~self.keep).sum()) * hop

    def signals(self, signals: SignalSet) -> SignalSet:
        return SignalSet(
            frame_hop_s=signals.frame_hop_s,
            signals={k: v[self.keep] for k, v in signals.signals.items()},
        )

    def inward(self, t: float) -> float:
        """Original time to excised time (inside a cut-out middle: where it was cut)."""
        removed = 0.0
        for b in self.blocks:
            lo, hi = b.cut_lo * self.hop, b.cut_hi * self.hop
            if t < lo:
                break
            if t < hi:
                return lo - removed
            removed += hi - lo
        return t - removed

    def outward(self, t: float) -> float:
        """Excised time to original time; inside a block's stubs: the block's middle."""
        removed = 0.0
        for b in self.blocks:
            lo = b.lo * self.hop - removed  # the block's first stub, in excised time
            hi = lo + (b.hi - b.lo) * self.hop - (b.cut_hi - b.cut_lo) * self.hop
            if t < lo:
                break
            if t < hi:
                return (b.lo + b.hi) / 2 * self.hop
            removed += (b.cut_hi - b.cut_lo) * self.hop
        return t + removed


def align_around_talk(
    priors: Priors, signals: SignalSet, duration_s: float, settings: Settings
) -> list[Boundary]:
    """``align`` with the long talk blocks taken out (see the module docstring)."""
    hop = signals.frame_hop_s
    blocks = talk_blocks(signals, settings.banter_separate_min_s)
    if not blocks:
        return align(priors, signals, duration_s, settings)
    cut = Excision(blocks, signals.n_frames, hop)
    entries = [
        e.model_copy(update={"known_start_s": cut.inward(e.known_start_s)})
        if e.known_start_s is not None else e
        for e in priors.entries
    ]  # fmt: skip
    inner = align(
        priors.model_copy(update={"entries": entries}),
        cut.signals(signals),
        duration_s - cut.removed_s,
        settings,
    )
    out = [b.model_copy(update={"time_s": round(cut.outward(b.time_s), 3)}) for b in inner]
    times = [b.time_s for b in out]
    inside = [any(blk.lo * hop < t < blk.hi * hop for t in times) for blk in blocks]
    log.info(
        "long talk taken out for alignment",
        extra={
            "blocks_s": [[round(b.lo * hop, 1), round(b.hi * hop, 1)] for b in blocks],
            "removed_s": round(cut.removed_s, 1),
            "cuts_s": [round(t, 1) for t in times],
            "blocks_without_cut": sum(not x for x in inside),
        },
    )
    return out
