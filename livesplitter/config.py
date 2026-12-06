"""Runtime settings, read from environment variables prefixed with ``CS_``."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Fixed hop of the shared frame grid (10 frames/s). Deliberately a constant, not a
# setting: cached signal files and every frame-indexed computation depend on it.
FRAME_HOP_S: float = 0.1

GapPolicy = Literal["to_previous", "to_next", "separate_if_long"]
Device = Literal["auto", "cuda", "cpu"]
# "original": cut the source as it is (stream copy for lossy, FLAC for lossless)
ExportFormat = Literal["original", "flac", "mp3", "opus", "aac", "vorbis"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="CS_", extra="ignore")

    # Paths (defaults match the container volumes from task 12).
    input_dir: Path = Path("/input")  # watched; uploads land here
    # The UI's "Default input folder" picker browses under this one (default: input_dir).
    input_root: Path | None = None
    output_dir: Path = Path("/output")
    # The UI's "Choose output location" browses folders under this one (default: output_dir).
    output_root: Path | None = None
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
    # ... or with this much transcribed talk in it, however short ("That sounds so good,
    # it's ..., live on KEXP"): own banter too. A quick "thank you" stays with its song.
    banter_separate_talk_s: float = Field(default=5.0, ge=0.0)

    # Export
    auto_export_min_confidence: float | None = None
    # Lossy sources are stream-copied (cuts on codec frames, within ~26 ms). True:
    # re-encode each track with the source codec and bitrate for sample-exact cuts.
    exact_lossy_cuts: bool = False
    # Another format re-encodes every track once from the original stream (sample-exact cuts).
    export_format: ExportFormat = "original"
    export_bitrate_kbps: int | None = Field(default=None, ge=32, le=512)  # lossy; None: default
    overwrite: bool = False  # replace an existing album folder instead of adding " (2)"
    # Live albums in a folder of their own in the artist's: <Artist>/<live_folder_name>/<album>
    live_folder: bool = False
    live_folder_name: str = "Live"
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
            # YouTube's name for the stretch before a description's first timestamp, when
            # that isn't 0:00 ("Black Sun 0:07" makes 0:00-0:07 "<Untitled Chapter 1>")
            r"^\W*untitled\s+chapter\s+\d+\W*$",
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
    musicbrainz_user_agent: str = "livesplitter/0.1"
    setlistfm_include_tapes: bool = False  # keep tape/intro entries from setlist.fm

    # Sound events (task 05). Windows of ``events_window_s`` every ``events_hop_s``;
    # a hop coarser than the 0.1 s grid is interpolated onto it.
    # PANNs CNN14 on PyTorch (the image), or EfficientAT mn10 on ONNX Runtime (the "lite"
    # image: no PyTorch, a 19 MB model, tagged on the CPU from the source at 32 kHz)
    events_model: Literal["panns_cnn14_16k", "efficientat_mn10_as"] = "panns_cnn14_16k"
    events_window_s: float = Field(default=1.0, ge=0.32, le=10.0)
    # None = auto: 0.1 s on CUDA; 0.5 s on CPU (2 h show: ~3 min instead of ~16 min).
    events_hop_s: float | None = Field(default=None, ge=0.01, le=2.0)
    events_batch_size: int = Field(default=128, ge=1)  # GTX 1080: ~45 s per 2 h show

    # Silence (task 06): ffmpeg silencedetect, i.e. every sample below the threshold
    # for at least ``silence_min_s``.
    silence_threshold_db: float = Field(default=-35.0, le=0.0)
    silence_min_s: float = Field(default=0.5, gt=0.0)

    # Stage banter (task 13): faster-whisper on the speech-heavy stretches only.
    banter_enabled: bool = True
    whisper_model: str = "small"  # or "medium"; downloaded to config_dir/models/whisper
    # None = auto: int8_float32 on CUDA (Pascal has no float16), int8 on the CPU.
    whisper_compute_type: str | None = None
    whisper_language: str | None = "en"  # None = detect per stretch (short clips: unreliable)
    banter_speech_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    banter_min_speech_s: float = Field(default=2.0, ge=0.0)
    banter_pad_s: float = Field(default=1.0, ge=0.0)
    # Phrases (case-insensitive, whole words, punctuation ignored) that come right before a
    # song starts / right after one ends. Add other languages' phrases here.
    banter_cue_before: list[str] = Field(
        default_factory=lambda: [
            "this next one", "next one", "this one's called", "this one is called",
            "this is a song", "this song is", "this song's called", "here's",
            "one two three four", "1 2 3 4",
        ]
    )  # fmt: skip
    banter_cue_after: list[str] = Field(
        default_factory=lambda: ["thank you", "thanks", "goodnight", "good night"]
    )
    # Regexes with a ``title`` group, matched against what was said. Named titles may
    # become a song's title without a setlist; loose ones only confirm a setlist entry.
    banter_title_patterns: list[str] = Field(
        default_factory=lambda: [r"\b(?:called|titled|named)\s+(?P<title>.+)"]
    )
    banter_title_patterns_loose: list[str] = Field(
        default_factory=lambda: [
            r"\bthis (?:next )?(?:one|song|tune)(?: is|'s)\s+(?P<title>.+)",
            r"\b(?:this is|here's|here is)\s+(?P<title>.+)",
        ]
    )
    banter_title_min_score: float = Field(default=85.0, ge=0.0, le=100.0)  # vs setlist titles

    # Song identification by fingerprint (task 14c). Off by default: live recordings rarely
    # match studio fingerprints, so a match only votes on titles already assigned (and titles
    # "Track NN" songs); it never replaces a title from the setlist or chapters.
    fingerprint_enabled: bool = False
    acoustid_api_key: SecretStr | None = None  # https://acoustid.org/new-application; needs fpcalc
    # Unofficial and liable to break: runs in a separate process, any failure counts as no match.
    fingerprint_shazam: bool = False
    fingerprint_window_s: float = Field(default=25.0, ge=10.0, le=60.0)  # from each song's middle
    fingerprint_min_score: float = Field(default=0.5, ge=0, le=1)  # weaker AcoustID hits: ignored
    fingerprint_shazam_score: float = Field(default=0.7, ge=0.0, le=1.0)  # Shazam reports none
    fingerprint_shazam_interval_s: float = Field(default=2.0, ge=0.0)  # between Shazam requests
    # A vote of weight w (the match score, halved for another artist than the show's) moves a
    # song's confidence c to c + (1 - c)·gain·w when it agrees, c·(1 - loss·w) when it doesn't.
    fingerprint_agree_gain: float = Field(default=0.5, ge=0.0, le=1.0)
    fingerprint_disagree_loss: float = Field(default=0.4, ge=0.0, le=1.0)
    fingerprint_title_min_score: float = Field(default=85.0, ge=0.0, le=100.0)  # same title

    # Boundary alignment (task 07). Evidence curve b(t) = Σ weight·signal / Σ weight, over
    # the signals present; keys are signal names.
    align_weights: dict[str, float] = Field(
        default_factory=lambda: {
            "gap_score": 0.4,
            "novelty": 0.2,
            "tempo_change": 0.1,
            "key_change": 0.1,
            "energy_dip": 0.1,
            "silence": 0.1,
            "cue_phrase": 0.15,  # task 13; only present when there was banter to transcribe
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
    # Keep the sound-event model and Whisper loaded between jobs (faster next job, ~1-1.5 GB
    # of GPU memory held). Off: unloaded whenever the queue runs empty.
    keep_models_loaded: bool = False
    device: Device = "auto"

    @field_validator(
        "setlistfm_api_key",
        "acoustid_api_key",
        "whisper_language",
        "whisper_compute_type",
        mode="before",
    )
    @classmethod
    def _blank_is_unset(cls, value: Any) -> Any:
        # Compose passes an unset ${SETLISTFM_API_KEY} as "": that means no key (and an
        # empty CS_WHISPER_LANGUAGE means "detect it").
        return None if isinstance(value, str) and not value.strip() else value

    @model_validator(mode="after")
    def _roots_default_to_their_folders(self) -> Settings:
        if self.input_root is None:
            self.input_root = self.input_dir
        if self.output_root is None:
            self.output_root = self.output_dir
        return self

    @property
    def frame_hop_s(self) -> float:
        return FRAME_HOP_S
