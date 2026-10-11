"""Export: cut from the original stream, tag, write cue sheet (task 09)."""

from __future__ import annotations

from pathlib import Path

from concert_splitter.config import Settings
from concert_splitter.models import AudioAssets, SplitPlan


def export(plan: SplitPlan, assets: AudioAssets, settings: Settings) -> list[Path]:
    raise NotImplementedError("task 09")
