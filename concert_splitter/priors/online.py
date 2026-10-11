"""Priors from setlist.fm and MusicBrainz, merged with source timestamps (task 04)."""

from __future__ import annotations

from concert_splitter.config import Settings
from concert_splitter.models import AudioAssets, Job, Priors


def build_priors(assets: AudioAssets, job: Job, settings: Settings) -> Priors:
    raise NotImplementedError("task 04")
