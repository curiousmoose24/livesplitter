"""Cut snapping, gap policy and segment assembly (task 08)."""

from __future__ import annotations

from concert_splitter.config import Settings
from concert_splitter.models import Boundary, Job, Priors, SignalSet, SplitPlan


def build_plan(
    job: Job,
    priors: Priors,
    signals: SignalSet,
    boundaries: list[Boundary],
    duration_s: float,
    settings: Settings,
) -> SplitPlan:
    raise NotImplementedError("task 08")
