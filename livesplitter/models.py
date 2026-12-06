"""Shared data models. Every pipeline stage consumes and produces these."""

from __future__ import annotations

import datetime as dt
import math
import os
import uuid
import zipfile
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any, Literal, Self

import numpy as np
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_serializer,
    field_validator,
    model_validator,
)

from livesplitter.config import FRAME_HOP_S


class SourceKind(StrEnum):
    youtube = "youtube"
    video_file = "video_file"
    audio_file = "audio_file"


class JobStatus(StrEnum):
    queued = "queued"
    ingesting = "ingesting"
    analyzing = "analyzing"
    awaiting_review = "awaiting_review"
    exporting = "exporting"
    done = "done"
    failed = "failed"


# How the source introduced the place: "Live on KEXP", "Live in Moscow". The album tag
# keeps it ("Live at Wembley Stadium"); the folder name and setlist.fm search don't.
# How the album name starts, before the place: "Live on KEXP". The sources' own phrases
# (VENUE_INTROS, what the title parser and the review page offer) or the user's own text.
VENUE_INTROS = ("Live at", "Live from", "Live in", "Live on")
VenueIntro = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=40)]


class JobOverrides(BaseModel):
    """User-supplied album metadata. Always wins over anything inferred."""

    artist: str | None = None
    date: dt.date | None = None
    venue: str | None = None
    city: str | None = None
    venue_intro: VenueIntro | None = None

    @field_validator("artist", "date", "venue", "city", "venue_intro", mode="before")
    @classmethod
    def _blank_is_unset(cls, value: Any) -> Any:
        # Forms and the API send "" for untouched fields; that must not override anything.
        if isinstance(value, str):
            value = value.strip()
            return value or None
        return value


class Job(BaseModel):
    id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    source: str  # local path or URL
    kind: SourceKind
    status: JobStatus = JobStatus.queued
    created_at: dt.datetime = Field(default_factory=lambda: dt.datetime.now(dt.UTC))
    overrides: JobOverrides | None = None


class AudioAssets(BaseModel):
    analysis_wav: Path  # mono, 22050 Hz, 16-bit
    source_audio: Path  # original stream, untouched
    source_codec: str
    duration_s: float = Field(gt=0)
    # title, description, chapters, comments, thumbnail path, ...
    source_meta: dict[str, Any] = Field(default_factory=dict)


class SetlistEntry(BaseModel):
    position: int = Field(ge=1)
    title: str
    expected_duration_s: float | None = None
    known_start_s: float | None = None
    mbid: str | None = None


class Priors(BaseModel):
    artist: str | None = None
    date: dt.date | None = None
    venue: str | None = None
    city: str | None = None
    venue_intro: VenueIntro | None = None
    entries: list[SetlistEntry] = Field(default_factory=list)
    source: Literal["chapters", "description", "comments", "setlistfm", "none"] = "none"
    complete_timestamps: bool = False


_NPZ_HOP_KEY = "__frame_hop_s__"
_NPZ_CACHE_KEY = "__cache_key__"
_NPZ_RESERVED = {_NPZ_HOP_KEY, _NPZ_CACHE_KEY}


def frame_count(duration_s: float, frame_hop_s: float = FRAME_HOP_S) -> int:
    """Number of frames covering ``duration_s`` on the shared grid."""
    return math.ceil(round(duration_s / frame_hop_s, 6))


class SignalSet(BaseModel):
    """Named 1-D frame-level signals, all on the same ``frame_hop_s`` grid.

    Arrays are stored as float32. JSON serializes them as lists; ``save``/``load``
    use ``.npz`` and are lossless.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    frame_hop_s: float = FRAME_HOP_S
    signals: dict[str, np.ndarray] = Field(default_factory=dict)

    @field_validator("signals", mode="before")
    @classmethod
    def _coerce_arrays(cls, value: Any) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for name, arr in dict(value).items():
            a = np.asarray(arr, dtype=np.float32)
            if a.ndim != 1:
                raise ValueError(f"signal {name!r} must be 1-D, got shape {a.shape}")
            out[name] = a
        return out

    @model_validator(mode="after")
    def _check_aligned(self) -> Self:
        lengths = {name: len(a) for name, a in self.signals.items()}
        if len(set(lengths.values())) > 1:
            raise ValueError(f"signals are not on the same frame grid: {lengths}")
        return self

    @field_serializer("signals")
    def _serialize_signals(self, signals: dict[str, np.ndarray]) -> dict[str, list[float]]:
        return {name: a.tolist() for name, a in signals.items()}

    @property
    def n_frames(self) -> int:
        return len(next(iter(self.signals.values()))) if self.signals else 0

    def times(self) -> np.ndarray:
        """Start time in seconds of each frame."""
        return np.arange(self.n_frames, dtype=np.float64) * self.frame_hop_s

    def __getitem__(self, name: str) -> np.ndarray:
        return self.signals[name]

    def __contains__(self, name: object) -> bool:
        return name in self.signals

    def merge(self, *others: SignalSet) -> SignalSet:
        """Combine signal sets on the same grid. Later sets win on name clashes."""
        merged = dict(self.signals)
        for other in others:
            if not math.isclose(other.frame_hop_s, self.frame_hop_s):
                raise ValueError(f"frame hop mismatch: {self.frame_hop_s} vs {other.frame_hop_s}")
            merged.update(other.signals)
        return SignalSet(frame_hop_s=self.frame_hop_s, signals=merged)

    def save(self, path: Path, cache_key: str | None = None) -> None:
        """Write ``.npz`` atomically, so a crash never leaves a truncated cache file.

        ``cache_key`` (e.g. a hash of the analysis WAV) is stored for ``load_cached``.
        """
        if reserved := _NPZ_RESERVED & self.signals.keys():
            raise ValueError(f"signal names {sorted(reserved)} are reserved")
        path = Path(path)
        extra: dict[str, np.ndarray] = {_NPZ_HOP_KEY: np.array(self.frame_hop_s, dtype=np.float64)}
        if cache_key is not None:
            extra[_NPZ_CACHE_KEY] = np.array(cache_key)
        tmp = path.with_name(path.name + ".part")
        with tmp.open("wb") as f:
            np.savez(f, **extra, **self.signals)
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: Path) -> SignalSet:
        with np.load(path, allow_pickle=False) as data:
            hop = float(data[_NPZ_HOP_KEY])
            signals = {k: data[k] for k in data.files if k not in _NPZ_RESERVED}
        return cls(frame_hop_s=hop, signals=signals)

    @classmethod
    def load_cached(cls, path: Path, cache_key: str) -> SignalSet | None:
        """The saved set if it exists, is readable and was saved with ``cache_key``."""
        try:
            with np.load(path, allow_pickle=False) as data:
                if _NPZ_CACHE_KEY not in data.files or str(data[_NPZ_CACHE_KEY]) != cache_key:
                    return None
        except (OSError, ValueError, EOFError, zipfile.BadZipFile):
            return None
        return cls.load(path)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SignalSet):
            return NotImplemented
        return (
            self.frame_hop_s == other.frame_hop_s
            and self.signals.keys() == other.signals.keys()
            and all(np.array_equal(a, other.signals[k]) for k, a in self.signals.items())
        )


class Boundary(BaseModel):
    time_s: float = Field(ge=0)
    confidence: float = Field(ge=0, le=1)
    reasons: list[str] = Field(default_factory=list)


# A song; banter (stage talk: intro, between songs, outro); or the applause after a song
# (or before the first one).
SegmentKind = Literal["song", "banter", "applause"]


class Segment(BaseModel):
    index: int = Field(ge=0)
    start_s: float = Field(ge=0)
    end_s: float
    kind: SegmentKind = "song"
    title: str
    confidence: float = Field(ge=0, le=1)
    reasons: list[str] = Field(default_factory=list)  # e.g. "unlabeled"
    skip: bool = False  # deleted in review: kept in the plan (it tiles), left out of the export

    @model_validator(mode="after")
    def _check_order(self) -> Self:
        if self.end_s <= self.start_s:
            raise ValueError(f"segment end_s ({self.end_s}) must be after start_s ({self.start_s})")
        return self


# The album's cover art, chosen in review: the source's thumbnail (YouTube), the album's
# cover from MusicBrainz / the Cover Art Archive, a picture the user uploaded, or none.
CoverChoice = Literal["thumbnail", "thumbnail_wide", "album", "file", "none"]
# How talk (banter segments: intro, between songs, outro) is exported: as tracks of its
# own, or as part of the song before it (an intro: the song after it). The plan keeps the
# segments either way, so the choice can be changed back.
TalkMode = Literal["separate", "in_songs"]
# How applause segments are exported: as part of the song it follows (applause before the
# first song: that song), or as tracks of their own. Kept either way, as talk is.
ApplauseMode = Literal["separate", "in_songs"]


class SplitPlan(BaseModel):
    job_id: str
    segments: list[Segment] = Field(default_factory=list)
    boundaries: list[Boundary] = Field(default_factory=list)
    priors: Priors
    cover: CoverChoice | None = None  # None: the thumbnail if there is one (as "thumbnail")
    talk: TalkMode = "separate"
    applause: ApplauseMode = "in_songs"  # as before applause was told apart: in its song
