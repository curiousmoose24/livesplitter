"""Runtime settings, read from environment variables prefixed with ``CS_``."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

# Fixed hop of the shared frame grid (10 frames/s). Deliberately a constant, not a
# setting: cached signal files and every frame-indexed computation depend on it.
FRAME_HOP_S: float = 0.1

GapPolicy = Literal["to_previous", "to_next", "separate_if_long"]
Device = Literal["auto", "cuda", "cpu"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="CS_", extra="ignore")

    # Paths (defaults match the container volumes from task 12).
    input_dir: Path = Path("/input")
    output_dir: Path = Path("/output")
    config_dir: Path = Path("/config")  # SSD: SQLite, model weights, cache, logs
    work_dir: Path = Path("/work")

    # Timing
    min_song_s: float = 90.0
    duration_tolerance: float = 0.4
    snap_window_s: float = 3.0

    # Gap policy
    gap_policy: GapPolicy = "to_previous"

    # Banter
    banter_separate_min_s: float = 45.0

    # Export
    auto_export_min_confidence: float | None = None

    # Ingest (YouTube comments are slow to fetch, so they are opt-in and capped)
    fetch_comments: bool = False
    max_comments: int = 500

    # External services
    setlistfm_api_key: SecretStr | None = None
    musicbrainz_user_agent: str = "concert-splitter/0.1"

    # Hardware
    device: Device = "auto"

    @property
    def frame_hop_s(self) -> float:
        return FRAME_HOP_S
