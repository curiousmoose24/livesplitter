"""Boundary alignment of priors against signals via DP (task 07)."""

from __future__ import annotations

from concert_splitter.config import Settings
from concert_splitter.models import Boundary, Priors, SignalSet


def align(
    priors: Priors, signals: SignalSet, duration_s: float, settings: Settings
) -> list[Boundary]:
    raise NotImplementedError("task 07")
