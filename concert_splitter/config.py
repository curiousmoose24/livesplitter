"""Runtime settings, read from environment variables prefixed with ``CS_``."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import Field, SecretStr, field_validator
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
    # Lossy sources are stream-copied (cuts on codec frames, within ~26 ms). True:
    # re-encode each track with the source codec and bitrate for sample-exact cuts.
    exact_lossy_cuts: bool = False
    overwrite: bool = False  # replace an existing album folder instead of adding " (2)"
    export_genre: str = "Live"

    # Ingest (YouTube comments are slow to fetch, so they are opt-in and capped)
    fetch_comments: bool = False
    max_comments: int = 500

    # Source timestamps (regexes, matched case-insensitively against entry titles).
    # Entries whose title matches a non-song pattern are dropped from the setlist.
    nonsong_title_patterns: list[str] = Field(
        default_factory=lambda: [
            r"^\s*(intro(duction)?|outro)\b",
            r"\b(encore|set)\s*break\b",
            r"\bintermission\b",
            r"\bcrowd\b",
            r"\bapplause\b",
            r"\btuning\b",
            r"\bbanter\b",
            r"\bsound\s*check\b",
            r"\bpre-?show\b",
            r"^\s*(start|end|credits|countdown)\s*$",
        ]
    )
    # Trailing leftovers stripped from titles, applied until none match. Empty list = keep all.
    title_strip_patterns: list[str] = Field(
        default_factory=lambda: [
            r"\s*[(\[][^)\]]*\bcover\b[^)\]]*[)\]]\s*$",
            r"\s*[(\[]\s*live\b[^)\]]*[)\]]\s*$",
            r"\s*[(\[]\s*(new song|debut|world premiere|first time live|unreleased)"
            r"[^)\]]*[)\]]\s*$",
        ]
    )

    # External services
    setlistfm_api_key: SecretStr | None = None
    # MusicBrainz asks for contact info: "app/version ( url-or-email )".
    musicbrainz_user_agent: str = "concert-splitter/0.1"
    setlistfm_include_tapes: bool = False  # keep tape/intro entries from setlist.fm

    # Sound events (task 05). Windows of ``events_window_s`` every ``events_hop_s``;
    # a hop coarser than the 0.1 s grid is interpolated onto it.
    events_model: Literal["panns_cnn14_16k"] = "panns_cnn14_16k"
    events_window_s: float = Field(default=1.0, ge=0.32, le=10.0)
    # None = auto: 0.1 s on CUDA; 0.5 s on CPU (2 h show: ~3 min instead of ~16 min).
    events_hop_s: float | None = Field(default=None, ge=0.01, le=2.0)
    events_batch_size: int = Field(default=128, ge=1)  # GTX 1080: ~45 s per 2 h show

    # Silence (task 06): ffmpeg silencedetect, i.e. every sample below the threshold
    # for at least ``silence_min_s``.
    silence_threshold_db: float = Field(default=-35.0, le=0.0)
    silence_min_s: float = Field(default=0.5, gt=0.0)

    # Boundary alignment (task 07). Evidence curve b(t) = Σ weight·signal / Σ weight, over
    # the signals present; keys are signal names (task 13 adds "cue_phrase").
    align_weights: dict[str, float] = Field(
        default_factory=lambda: {
            "gap_score": 0.4,
            "novelty": 0.2,
            "tempo_change": 0.1,
            "key_change": 0.1,
            "energy_dip": 0.1,
            "silence": 0.1,
        }
    )
    align_lambda_len: float = Field(default=0.6, ge=0.0)  # weight of the song-length prior
    align_lambda_known: float = Field(default=0.1, ge=0.0)  # per second off a known start
    # No setlist: per-cut penalty (nats). 0 cuts where b ≈ 0.5; lower means more cuts.
    align_beta: float = -0.5
    align_min_peak_distance_s: float = Field(default=20.0, gt=0.0)
    align_refine_window_s: float = Field(default=15.0, gt=0.0)  # complete timestamps: ± this

    # Service (task 10)
    api_host: str = "0.0.0.0"
    api_port: int = Field(default=8765, ge=1, le=65535)
    watch_interval_s: float = Field(default=10.0, gt=0)  # poll input_dir this often
    watch_stable_s: float = Field(default=30.0, ge=0)  # unchanged this long = fully written

    # Hardware
    device: Device = "auto"

    @field_validator("setlistfm_api_key", mode="before")
    @classmethod
    def _blank_key_is_unset(cls, value: Any) -> Any:
        # Compose passes an unset ${SETLISTFM_API_KEY} as "": that means no key.
        return None if isinstance(value, str) and not value.strip() else value

    @property
    def frame_hop_s(self) -> float:
        return FRAME_HOP_S
