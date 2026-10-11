"""Ingest: turn a job source into analysis WAV + untouched source audio (task 02)."""

from __future__ import annotations

from concert_splitter.config import Settings
from concert_splitter.models import AudioAssets, Job


def ingest(job: Job, settings: Settings) -> AudioAssets:
    raise NotImplementedError("task 02")
