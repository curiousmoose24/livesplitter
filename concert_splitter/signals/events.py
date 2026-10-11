"""Sound-event signals: applause / speech / music / gap_score (task 05)."""

from __future__ import annotations

from concert_splitter.config import Settings
from concert_splitter.models import AudioAssets, SignalSet


def sound_event_signals(assets: AudioAssets, settings: Settings) -> SignalSet:
    raise NotImplementedError("task 05")
