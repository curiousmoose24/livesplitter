"""Album layout: folder and file names, album metadata, the cue sheet."""

from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from concert_splitter.models import Priors, Segment, SplitPlan

UNKNOWN_ARTIST = "Unknown Artist"
UNKNOWN_DATE = "Unknown Date"
MAX_NAME_BYTES = 200  # ext4/btrfs allow 255 bytes per name; leave room for " (2)" and ".flac"

_UNSAFE = re.compile(r'[\x00-\x1f\x7f/\\:*?"<>|]')


def safe_name(name: str, fallback: str = "Untitled") -> str:
    """A file or folder name that is valid everywhere (also on SMB shares and Windows)."""
    s = unicodedata.normalize("NFC", name)
    s = _UNSAFE.sub("_", s)
    s = re.sub(r"\s+", " ", s).strip().strip(".").strip()
    raw = s.encode("utf-8")[:MAX_NAME_BYTES]
    s = raw.decode("utf-8", "ignore").rstrip().rstrip(".")
    return s or fallback


@dataclass(frozen=True)
class Album:
    artist: str
    title: str  # "Live at Venue", or the venue alone: the date is in its own tag
    folder: str  # "YYYY-MM-DD - Venue"
    date: str | None  # ISO date for the tag

    @classmethod
    def from_priors(cls, priors: Priors, fallback_title: str | None = None) -> Album:
        date = priors.date.isoformat() if priors.date else None
        place = (priors.venue or priors.city) if priors.venue_intro else priors.venue
        if place and priors.venue_intro:
            place = f"{priors.venue_intro} {place}"  # "Live on KEXP", "Live in Moscow"
        title = place or fallback_title or "Live"
        folder = f"{date or UNKNOWN_DATE} - {priors.venue}" if priors.venue else date
        if folder is None:
            folder = safe_name(fallback_title, UNKNOWN_DATE) if fallback_title else UNKNOWN_DATE
        return cls(priors.artist or UNKNOWN_ARTIST, title, safe_name(folder), date)


def track_width(total: int) -> int:
    """Digits of the track number: zero-padded to the total count, at least two."""
    return max(2, len(str(total)))


def track_name(number: int, title: str, total: int, ext: str) -> str:
    """``NN - Title.ext``: ``number`` among the ``total`` tracks exported."""
    title = safe_name(title)
    number = str(number).zfill(track_width(total))
    stem = f"{number} - {title}".encode()[:MAX_NAME_BYTES].decode("utf-8", "ignore").rstrip()
    return f"{stem}{ext}"


def cue_time(seconds: float) -> str:
    """``mm:ss:ff`` with 75 frames per second (minutes may exceed 99)."""
    frames = math.floor(seconds * 75 + 0.5 + 1e-6)  # half up; 7.3 * 75 is 547.4999... in floats
    return f"{frames // 4500:02d}:{frames // 75 % 60:02d}:{frames % 75:02d}"


def _q(s: str) -> str:
    return '"' + s.replace('"', "'").replace("\n", " ") + '"'


def cue_sheet(plan: SplitPlan, album: Album, source_name: str, genre: str) -> str:
    """A cue sheet over the original recording: re-splittable, and documents the cuts."""
    kind = "MP3" if source_name.lower().endswith(".mp3") else "WAVE"
    lines = [f"REM GENRE {_q(genre)}"]
    if album.date:
        lines.append(f"REM DATE {album.date}")
    if plan.priors.venue:  # for cs resplit: the album title is the venue alone
        lines.append(f"REM VENUE {_q(plan.priors.venue)}")
    if plan.priors.city:
        lines.append(f"REM CITY {_q(plan.priors.city)}")
    lines += [
        'REM COMMENT "concert-splitter"',
        f"PERFORMER {_q(album.artist)}",
        f"TITLE {_q(album.title)}",
        f"FILE {_q(source_name)} {kind}",
    ]
    kept = exported(plan)
    width = track_width(len(kept))
    skipped_from: float | None = None  # a deleted stretch before the next track
    number = 0
    for s in plan.segments:
        if s.skip:
            skipped_from = s.start_s if skipped_from is None else skipped_from
            continue
        number += 1
        lines += [
            f"  TRACK {str(number).zfill(width)} AUDIO",
            f"    TITLE {_q(s.title)}",
            f"    PERFORMER {_q(album.artist)}",
        ]
        if skipped_from is not None:  # a pregap: players skip it, cs resplit restores it
            lines.append(f"    INDEX 00 {cue_time(skipped_from)}")
            skipped_from = None
        lines.append(f"    INDEX 01 {cue_time(s.start_s)}")
    if skipped_from is not None:  # deleted at the end: no next track to hold it as a pregap
        lines.append(f"REM DELETED_FROM {cue_time(skipped_from)}")
    return "\n".join(lines) + "\n"


def exported(plan: SplitPlan) -> list[Segment]:
    """The segments that become tracks: all but the ones deleted in review."""
    return [s for s in plan.segments if not s.skip]


def mbid_for(plan: SplitPlan) -> dict[int, str]:
    """MusicBrainz recording IDs by segment index: songs map to setlist entries in order.

    A title edited in review that no longer matches its entry falls back to the one entry
    with exactly that title (or nothing, rather than a wrong ID).
    """
    entries = plan.priors.entries
    by_title: dict[str, list[str | None]] = {}
    for e in entries:
        by_title.setdefault(e.title.casefold(), []).append(e.mbid)
    out: dict[int, str] = {}
    songs = [s for s in plan.segments if s.kind == "song"]
    for i, s in enumerate(songs):
        mbid: str | None = None
        if i < len(entries) and entries[i].title.casefold() == s.title.casefold():
            mbid = entries[i].mbid
        elif len(same := by_title.get(s.title.casefold(), [])) == 1:
            mbid = same[0]
        if mbid:
            out[s.index] = mbid
    return out


def unique_folder(path: Path) -> Path:
    """``path``, or ``path (2)``, ``path (3)``, ... whichever does not exist yet."""
    if not path.exists():
        return path
    n = 2
    while (candidate := path.with_name(f"{path.name} ({n})")).exists():
        n += 1
    return candidate
