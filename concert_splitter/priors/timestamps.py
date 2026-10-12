"""Setlist priors from the source's own metadata: chapters, description, comments (task 03)."""

from __future__ import annotations

import calendar
import datetime as dt
import functools
import itertools
import logging
import re
import statistics
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Literal, cast

from concert_splitter.config import Settings
from concert_splitter.models import AudioAssets, Job, Priors, SetlistEntry, VenueIntro

log = logging.getLogger(__name__)

MIN_ENTRIES = 3
# A list that stops long before the recording ends is partial (or a "best moments"
# comment), not a setlist: treating it as complete would force too few songs.
MAX_TAIL_S = 20 * 60
# Median spacing below this is moments, not songs ("1:00 lol 1:30 omg 2:00 wow").
MIN_MEDIAN_SPACING_S = 60.0

CandidateSource = Literal["chapters", "description", "comments"]

# ---------------------------------------------------------------------------
# Timestamp lines
# ---------------------------------------------------------------------------

# m:ss, mm:ss, mmm:ss (long shows written in minutes) or h:mm:ss, optionally bracketed.
# Not part of a longer number, and not a clock time ("doors 8:30pm").
_TS_RE = re.compile(
    r"(?<![\d:])[\[(]?\s*(?P<ts>\d{1,3}(?::[0-5]\d){1,2})\s*[\])]?(?![\d:])(?!\s*[ap]\.?m\b)",
    re.IGNORECASE,
)
_RANGE_SEP_RE = re.compile(r"\s*(?:[-–—~]|to)\s*", re.IGNORECASE)
_NUMBERING_RE = re.compile(r"^(?:#\s*\d{1,3}\b|\d{1,3}\s*(?:[.)\]:](?!\d)|[-–—](?=\s)))\s*")
_BARE_NUMBER_RE = re.compile(r"#?\d{1,3}")
_EDGE_CHARS = frozenset(" \t-–—|:•·*>~=→»►▶▸♪♫,;/\\")
_QUOTES = {'"': '"', "“": "”", "'": "'", "‘": "’", "«": "»"}


@functools.lru_cache(maxsize=32)
def compile_patterns(patterns: tuple[str, ...]) -> tuple[re.Pattern[str], ...]:
    """Case-insensitive regexes from config, compiled once per distinct list."""
    return tuple(re.compile(p, re.IGNORECASE) for p in patterns)


def parse_ts(text: str) -> float | None:
    """``m:ss`` / ``mmm:ss`` / ``h:mm:ss`` to seconds, or None if malformed."""
    parts = text.split(":")
    if len(parts) == 3 and len(parts[0]) > 2:
        return None
    seconds = 0
    for part in parts:
        seconds = seconds * 60 + int(part)
    return float(seconds)


def _is_edge(ch: str) -> bool:
    return ch in _EDGE_CHARS or unicodedata.category(ch) in {"So", "Sk", "Cf", "Mn"}


def _strip_edges(s: str) -> str:
    i, j = 0, len(s)
    while i < j and _is_edge(s[i]):
        i += 1
    while j > i and _is_edge(s[j - 1]):
        j -= 1
    return s[i:j]


def clean_title(raw: str, strip_patterns: Iterable[re.Pattern[str]] = ()) -> str:
    """Remove bullets, separators, list numbering, quotes and configured trailing leftovers."""
    s = _strip_edges(raw.strip())
    s = _strip_edges(_NUMBERING_RE.sub("", s, count=1))
    if _BARE_NUMBER_RE.fullmatch(s):
        return ""
    if len(s) >= 2 and _QUOTES.get(s[0]) == s[-1]:
        s = s[1:-1].strip()
    patterns = list(strip_patterns)
    changed = True
    while changed and s:
        changed = False
        for p in patterns:
            stripped = p.sub("", s).strip()
            if stripped != s and stripped:
                s, changed = _strip_edges(stripped), True
    return s


def _parse_line(line: str, strip_patterns: list[re.Pattern[str]]) -> list[tuple[float, str]]:
    # Collapse "start - end" ranges into one span that keeps the start time.
    spans: list[tuple[int, int, float]] = []
    for m in _TS_RE.finditer(line):
        t = parse_ts(m.group("ts"))
        if t is None:
            continue
        if spans and _RANGE_SEP_RE.fullmatch(line[spans[-1][1] : m.start()]):
            start, _, t0 = spans[-1]
            spans[-1] = (start, m.end(), t0)
        else:
            spans.append((m.start(), m.end(), t))
    if not spans:
        return []

    pieces = (
        [line[: spans[0][0]]]
        + [line[a[1] : b[0]] for a, b in itertools.pairwise(spans)]
        + [line[spans[-1][1] :]]
    )
    titles = [clean_title(p, strip_patterns) for p in pieces]
    times = [t for _, _, t in spans]
    if len(spans) == 1:
        # Title after the timestamp unless only the text before it is non-empty.
        title = titles[1] or titles[0]
        return [(times[0], title)] if title else []
    # Several timestamps on one line: an inline list. Titles follow the timestamps,
    # unless the line ends on a timestamp and starts with text.
    title_before = bool(titles[0]) and not titles[-1]
    chosen = titles[:-1] if title_before else titles[1:]
    return [(t, title) for t, title in zip(times, chosen, strict=True) if title]


def parse_timestamp_lines(
    text: str | None, strip_patterns: Iterable[re.Pattern[str]] = ()
) -> list[tuple[float, str]]:
    """All ``(start_s, title)`` pairs found in ``text``, in order of appearance."""
    if not text:
        return []
    patterns = list(strip_patterns)
    out: list[tuple[float, str]] = []
    for line in text.splitlines():
        out.extend(_parse_line(line, patterns))
    return out


# ---------------------------------------------------------------------------
# Setlists without timestamps
# ---------------------------------------------------------------------------

# "SET LIST", "Setlist:", "Track list", "Songs performed:" alone on a line.
_SETLIST_HEADING_RE = re.compile(
    r"^\W*(?:set\s*-?\s*list|track\s*-?\s*list|songs(?:\s+(?:performed|played))?)\W*$",
    re.IGNORECASE,
)
# The next section: "MUSICIANS", "Credits:", "Follow us" ...
_SECTION_RE = re.compile(
    r"^\W*(?:musicians|credits|personnel|band|line-?up|featuring|tour\s+dates|links?|follow"
    r"|subscribe|connect|stream|listen|buy|tickets|about)\b",
    re.IGNORECASE,
)
_URL_RE = re.compile(r"https?://|www\.", re.IGNORECASE)
MAX_SETLIST_LINE = 80  # longer lines are prose, not a song title


def parse_setlist_block(
    text: str | None, strip_patterns: Iterable[re.Pattern[str]] = ()
) -> list[str]:
    """Titles listed one per line under a "Set list" heading, in order (no timestamps).

    The list ends at a blank line, the next section's heading, a link or a line of prose.
    """
    if not text:
        return []
    patterns = list(strip_patterns)
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if not _SETLIST_HEADING_RE.match(line.strip()):
            continue
        titles: list[str] = []
        for raw in lines[i + 1 :]:
            line = raw.strip()
            if not line:
                if titles:
                    break
                continue
            if (_SECTION_RE.match(line) or line.endswith(":") or _URL_RE.search(line)
                    or len(line) > MAX_SETLIST_LINE):  # fmt: skip
                break
            if title := clean_title(line, patterns):
                titles.append(title)
        if titles:
            return titles
    return []


# ---------------------------------------------------------------------------
# Candidate lists
# ---------------------------------------------------------------------------


@dataclass
class Candidate:
    source: CandidateSource
    entries: list[tuple[float, str]]
    likes: int = 0
    origin: str = ""  # comment id etc., for logging


def is_nonsong(title: str, patterns: Iterable[re.Pattern[str]]) -> bool:
    return any(p.search(title) for p in patterns)


def qualify(
    entries: list[tuple[float, str]], duration_s: float, nonsong: Iterable[re.Pattern[str]]
) -> tuple[list[tuple[float, str]] | None, str]:
    """Filter non-song entries, then validate. Returns ``(entries | None, reason)``."""
    times = [t for t, _ in entries]
    if any(b <= a for a, b in itertools.pairwise(times)):
        return None, "not strictly increasing"
    songs = [(t, title) for t, title in entries if not is_nonsong(title, nonsong)]
    if len(songs) < MIN_ENTRIES:
        return None, f"only {len(songs)} song entries"
    last = songs[-1][0]
    if last >= duration_s:
        return None, f"last start {last:.0f}s beyond duration {duration_s:.0f}s"
    if duration_s - last > MAX_TAIL_S:
        return None, f"list ends {duration_s - last:.0f}s before the recording does"
    spacing = statistics.median(b - a for (a, _), (b, _) in itertools.pairwise(songs))
    if spacing < MIN_MEDIAN_SPACING_S:
        return None, f"median spacing {spacing:.0f}s is too short for songs"
    return songs, "ok"


def _candidates(meta: dict[str, Any], strip: Iterable[re.Pattern[str]]) -> Iterable[Candidate]:
    chapters = meta.get("chapters") or []
    if len(chapters) >= MIN_ENTRIES:
        entries = []
        for c in chapters:
            title = clean_title(c.get("title") or "", strip)
            if title:
                entries.append((float(c["start_time"]), title))
        yield Candidate("chapters", entries)
    yield Candidate("description", parse_timestamp_lines(meta.get("description"), strip))
    for c in meta.get("comments") or []:
        if c.get("parent", "root") != "root":
            continue  # replies quote and correct the setlist; the top-level comment is the list
        yield Candidate(
            "comments",
            parse_timestamp_lines(c.get("text"), strip),
            likes=int(c.get("like_count") or 0),
            origin=str(c.get("id", "")),
        )


def choose_candidate(
    meta: dict[str, Any], duration_s: float, settings: Settings
) -> Candidate | None:
    """Chapters, then description, then the comment with the most entries (ties: likes)."""
    strip = compile_patterns(tuple(settings.title_strip_patterns))
    nonsong = compile_patterns(tuple(settings.nonsong_title_patterns))
    best_comment: Candidate | None = None
    for cand in _candidates(meta, strip):
        if not cand.entries:
            continue
        songs, reason = qualify(cand.entries, duration_s, nonsong)
        if songs is None:
            log.info(
                "timestamp candidate rejected",
                extra={"source": cand.source, "origin": cand.origin, "reason": reason,
                       "n_raw": len(cand.entries)},
            )  # fmt: skip
            continue
        cand.entries = songs
        if cand.source != "comments":
            return cand
        if best_comment is None or (len(songs), cand.likes) > (
            len(best_comment.entries),
            best_comment.likes,
        ):
            best_comment = cand
    return best_comment


# ---------------------------------------------------------------------------
# Artist / date / venue from the title
# ---------------------------------------------------------------------------

_MONTHS: dict[str, int] = {}
for _i in range(1, 13):
    _MONTHS[calendar.month_name[_i].lower()] = _i
    _MONTHS[calendar.month_abbr[_i].lower()] = _i
_MONTHS["sept"] = 9
_MONTH_RE = "|".join(sorted(_MONTHS, key=len, reverse=True))

_DATE_RES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"(?<!\d)(\d{4})[-./](\d{1,2})[-./](\d{1,2})(?!\d)"), "ymd"),
    (re.compile(r"(?<!\d)(\d{1,2})[-./](\d{1,2})[-./](\d{4})(?!\d)"), "dmy"),
    (
        re.compile(rf"\b({_MONTH_RE})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(\d{{4}})\b", re.I),
        "mdy_name",
    ),
    (
        re.compile(
            rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?({_MONTH_RE})\.?,?\s+(\d{{4}})\b", re.I
        ),
        "dmy_name",
    ),
]

_NOISE = (
    r"full|complete|entire|concert|show|set|performance|gig|hd|4k|\d{3,4}p|pro-?shot|official"
    r"|multi-?cam|remaster(?:ed)?|audio|video|soundboard|sbd|aud|matrix|live(?:stream)?|stream"
    r"|webcast|broadcast"
)
_LIVE_ON = r"\blive\s+on\b(?!\s+(?:stage|tour)\b)"  # "Live on KEXP", not "live on stage"
_VENUE_BRACKET_RE = re.compile(
    rf"[(\[]([^)\]]*(?:\blive\s+(?:at|from|in)\b|{_LIVE_ON}|@)[^)\]]*)[)\]]", re.I
)
_BRACKET_RE = re.compile(r"[(\[]([^)\]]*)[)\]]")
_NOISE_WORD_RE = re.compile(rf"\b(?:{_NOISE})\b", re.I)
_NOISE_PHRASE_RE = re.compile(
    r"\b(?:full|complete|entire)\s+(?:live\s+)?(?:concert|show|set|performance|gig)\b"
    r"|\b(?:hd|4k|\d{3,4}p|pro-?shot|multi-?cam)\b",
    re.I,
)
_YEAR_RE = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")
_CLOSE = {"(": ")", "[": "]"}
_OPEN = {")": "(", "]": "["}
# "Artist - Show", "Artist | Show", "Artist // Show", "Artist: Show" (not a time: "8:30")
_SEP_RE = re.compile(r"\s+[-–—|]\s+|\s*\|\s*|\s*//\s*|(?<!\d):\s+")
_MARKERS = [
    (re.compile(r"\blive\s+(?:at|from)\b", re.I), "venue"),
    (re.compile(r"@"), "venue"),
    (re.compile(r"\blive\s+in\b", re.I), "city"),
    (re.compile(_LIVE_ON, re.I), "venue"),  # a radio or TV session: the station or show
]


@dataclass
class TitleInfo:
    artist: str | None = None
    date: dt.date | None = None
    venue: str | None = None
    city: str | None = None
    venue_intro: VenueIntro | None = None


def _make_date(y: int, m: int, d: int) -> dt.date | None:
    try:
        return dt.date(y, m, d)
    except ValueError:
        return None


def extract_date(text: str) -> tuple[dt.date | None, str]:
    """First recognizable full date in ``text``, and the text with it removed."""
    for regex, kind in _DATE_RES:
        for m in regex.finditer(text):
            a, b, c = m.groups()
            if kind == "ymd":
                date = _make_date(int(a), int(b), int(c))
            elif kind == "dmy":
                x, y = int(a), int(b)
                # Day first by default; a month > 12 means the writer put the month first.
                date = _make_date(int(c), x, y) if y > 12 else _make_date(int(c), y, x)
            elif kind == "mdy_name":
                date = _make_date(int(c), _MONTHS[a.lower()], int(b))
            else:
                date = _make_date(int(c), _MONTHS[b.lower()], int(a))
            if date is not None:
                return date, text[: m.start()] + " " + text[m.end() :]
    return None, text


def _tidy(s: str | None, drop_years: bool = False) -> str | None:
    if s is None:
        return None
    if drop_years:  # only for places: "Glastonbury 2019" → "Glastonbury", but "The 1975" stays
        s = _YEAR_RE.sub(" ", s)
    s = _strip_edges(re.sub(r"\s+", " ", s))
    # Drop only unbalanced brackets left over from splitting; keep "R.E.M." and "Sunn O)))".
    # A leftover bracket stands alone ("( Venue", "Venue )"); one glued to a word is a name.
    while len(s) > 1 and s[0] in "([" and s[1] == " " and s.count(s[0]) > s.count(_CLOSE[s[0]]):
        s = _strip_edges(s[1:])
    while len(s) > 1 and s[-1] in ")]" and s[-2] == " " and s.count(s[-1]) > s.count(_OPEN[s[-1]]):
        s = _strip_edges(s[:-1])
    return s or None


def parse_title(title: str | None) -> TitleInfo:
    """Best-effort artist / date / venue / city from a video or file title."""
    if not title:
        return TitleInfo()
    s = title.replace("_", " ")
    date, s = extract_date(s)
    s = _VENUE_BRACKET_RE.sub(lambda m: f" - {m.group(1)} - ", s)
    s = _BRACKET_RE.sub(lambda m: " " if _NOISE_WORD_RE.search(m.group(1)) or
                        _YEAR_RE.fullmatch(m.group(1).strip()) else m.group(0), s)  # fmt: skip
    s = _NOISE_PHRASE_RE.sub(" ", s)

    info = TitleInfo(date=date)
    for regex, kind in _MARKERS:
        m = regex.search(s)
        if not m:
            continue
        info.artist = _tidy(re.sub(r"\blive\b\s*$", "", s[: m.start()].strip(), flags=re.I))
        phrase = "live at" if m.group(0) == "@" else " ".join(m.group(0).split()).lower()
        info.venue_intro = cast(VenueIntro, phrase.capitalize())  # "Live at", "Live on"
        rest = _SEP_RE.split(s[m.end() :])[0]
        rest = _BRACKET_RE.split(rest)[0]
        place, _, city = rest.partition(",")
        if kind == "city":
            info.city = _tidy(place, drop_years=True)
        else:
            info.venue = _tidy(place, drop_years=True)
            info.city = _tidy(city.split(",")[0], drop_years=True) if city else None
        return info

    parts = [p for p in (_tidy(x) for x in _SEP_RE.split(s)) if p]
    parts = [p for p in parts if not re.fullmatch(r"(?:live|in concert|(?:19|20)\d{2})", p, re.I)]
    # A bare name ("show.flac", "Daft Punk") is no evidence of an artist: export files it
    # under "Unknown Artist" rather than guess. A separator or a date makes it a title,
    # also when all after the separator was noise ("Artist - Full Performance").
    if parts and (len(parts) > 1 or date or _SEP_RE.search(s)):
        info.artist = _tidy(re.sub(r"\s+live$", "", parts[0], flags=re.I))
    # Taper style "Artist - Venue, City": only trust a bare segment when it has a comma.
    if len(parts) > 1 and "," in parts[1]:
        venue, _, city = parts[1].partition(",")
        info.venue = _tidy(venue, drop_years=True)
        info.city = _tidy(city.split(",")[0], drop_years=True)
    # "Artist: Show" (session series, broadcasts): the show is where it was played.
    elif len(parts) == 2 and (sep := _SEP_RE.search(s)) and sep.group(0).strip() == ":":
        info.venue = _tidy(parts[1], drop_years=True)
    return info


LEADING_DATE_CHARS = 40  # "April 24, 2019 | Host -- ...": a dateline, not a date in the prose
# "Recorded March 17, 2019.", "Filmed live at the Fillmore on May 17, 2024": the date
# of this recording, wherever it is. Other dates in the prose are about other things.
_RECORDED_RE = re.compile(r"\b(?:recorded|filmed|taped|captured)\b", re.I)
RECORDED_DATE_CHARS = 80  # how far after "recorded" the date may be (same line)


def _description_info(description: str | None) -> TitleInfo:
    """The date of the recording: a dateline opening the description, or a date that
    follows "recorded" (filmed, taped, captured)."""
    text = description or ""
    head = _strip_edges(text.lstrip()[:LEADING_DATE_CHARS].split("\n", 1)[0])
    for regex, _ in _DATE_RES:
        if (m := regex.match(head)) and (date := extract_date(m.group(0))[0]) is not None:
            return TitleInfo(date=date)
    for m in _RECORDED_RE.finditer(text):
        after = text[m.end() : m.end() + RECORDED_DATE_CHARS].split("\n", 1)[0]
        if (date := extract_date(after)[0]) is not None:
            return TitleInfo(date=date)
    return TitleInfo()


def _tag_info(tags: dict[str, Any]) -> TitleInfo:
    artist = tags.get("album_artist") or tags.get("artist")
    date = None
    raw = str(tags.get("date") or "")
    if raw:
        date, _ = extract_date(raw)
    return TitleInfo(artist=_tidy(str(artist)) if artist else None, date=date)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def priors_from_source(
    assets: AudioAssets, job: Job | None = None, settings: Settings | None = None
) -> Priors | None:
    """Setlist with known start times from chapters / description / comments.

    Returns None when the source carries neither a usable setlist nor any album metadata.
    ``job.overrides`` always win over metadata parsed from tags or the title.
    """
    settings = settings or Settings()
    meta = assets.source_meta
    cand = choose_candidate(meta, assets.duration_s, settings)

    from_title = parse_title(meta.get("title"))
    from_tags = _tag_info(meta.get("tags") or {})
    from_description = _description_info(meta.get("description"))
    overrides = job.overrides if job and job.overrides else None
    fields: dict[str, Any] = {}
    for name in ("artist", "date", "venue", "city", "venue_intro"):
        fields[name] = next(
            (
                v
                for v in (
                    getattr(overrides, name, None),
                    getattr(from_tags, name),
                    getattr(from_title, name),
                    getattr(from_description, name),
                )
                if v is not None
            ),
            None,
        )

    untimed: list[str] = []
    if cand is None:  # no timestamps anywhere: maybe a plain list under "Set list"
        strip = compile_patterns(tuple(settings.title_strip_patterns))
        nonsong = compile_patterns(tuple(settings.nonsong_title_patterns))
        untimed = [t for t in parse_setlist_block(meta.get("description"), strip)
                   if not is_nonsong(t, nonsong)]  # fmt: skip

    if cand is None and not untimed and not any(fields.values()):
        log.info("no source timestamps or metadata")
        return None

    if cand is not None:
        entries = [
            SetlistEntry(position=i, title=title, known_start_s=t)
            for i, (t, title) in enumerate(cand.entries, start=1)
        ]
    else:
        entries = [SetlistEntry(position=i, title=t) for i, t in enumerate(untimed, start=1)]
    priors = Priors(
        **fields,
        entries=entries,
        source=cand.source if cand else ("description" if untimed else "none"),
        complete_timestamps=bool(entries) and all(e.known_start_s is not None for e in entries),
    )
    log.info(
        "source priors",
        extra={
            "source": priors.source,
            "origin": cand.origin if cand else "",
            "n_entries": len(entries),
            "complete": priors.complete_timestamps,
            "artist": priors.artist,
            "date": priors.date.isoformat() if priors.date else None,
            "venue": priors.venue,
            "city": priors.city,
        },
    )
    return priors
