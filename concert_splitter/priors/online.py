"""Priors from setlist.fm and MusicBrainz, merged with source timestamps (task 04)."""

from __future__ import annotations

import datetime as dt
import functools
import logging
import re
import statistics
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests
from rapidfuzz import fuzz

from concert_splitter import progress
from concert_splitter.config import Settings
from concert_splitter.models import AudioAssets, Job, Priors, SetlistEntry
from concert_splitter.priors.http import NEGATIVE_TTL_S, HttpClient, JsonCache
from concert_splitter.priors.timestamps import compile_patterns, is_nonsong, priors_from_source

log = logging.getLogger(__name__)

SETLISTFM_SEARCH = "https://api.setlist.fm/rest/1.0/search/setlists"
SETLISTFM_ARTISTS = "https://api.setlist.fm/rest/1.0/search/artists"
MUSICBRAINZ_RECORDING = "https://musicbrainz.org/ws/2/recording"
UNKNOWN_SONG = "Unknown"

MATCH_MIN_RATIO = 90
# Setlists for recent shows are still being added and corrected on setlist.fm.
RECENT_SHOW_DAYS = 60
# Release-group secondary types that are not a studio recording of the song.
_NON_STUDIO_TYPES = {
    "live", "remix", "demo", "dj-mix", "mixtape/street", "interview", "spokenword",
    "audiobook", "audio drama", "field recording",
}  # fmt: skip
_NON_STUDIO_WORDS = re.compile(
    r"\b(live|demo|remix|rmx|mix|edit|acoustic|instrumental|karaoke|rehearsal|session"
    r"|unplugged|bootleg|cover)\b",
    re.IGNORECASE,
)


def default_client(settings: Settings) -> HttpClient:
    """One shared client per cache dir, so the rate limits hold across calls."""
    return _shared_client(settings.config_dir / "cache" / "http")


@functools.lru_cache(maxsize=4)
def _shared_client(cache_dir: Path) -> HttpClient:
    return HttpClient(
        JsonCache(cache_dir),
        # MusicBrainz allows 1 req/s; setlist.fm standard keys allow 2 req/s.
        # the iTunes Search API allows about 20 requests a minute (album covers)
        min_interval_s={"musicbrainz.org": 1.0, "api.setlist.fm": 0.5, "itunes.apple.com": 3.0},
    )


# ---------------------------------------------------------------------------
# setlist.fm
# ---------------------------------------------------------------------------


@dataclass
class SetlistSong:
    title: str
    tape: bool = False  # played from tape, or an intro: not performed live
    cover_artist: str | None = None


def songs_from_setlist(setlist: dict[str, Any], settings: Settings) -> list[SetlistSong]:
    """Flatten all sets (main + encores) in order. Tapes/intros dropped unless configured."""
    nonsong = compile_patterns(tuple(settings.nonsong_title_patterns))
    songs: list[SetlistSong] = []
    for s in (setlist.get("sets") or {}).get("set") or []:
        for song in s.get("song") or []:
            name = (song.get("name") or "").strip()
            tape = bool(song.get("tape")) or is_nonsong(name, nonsong)
            cover = (song.get("cover") or {}).get("name")
            songs.append(SetlistSong(title=name or UNKNOWN_SONG, tape=tape, cover_artist=cover))
    if settings.setlistfm_include_tapes:
        return songs
    return [s for s in songs if not s.tape]


def _same_artist(a: str, b: str) -> bool:
    return fuzz.ratio(_norm(a), _norm(b)) >= MATCH_MIN_RATIO


def _setlist_score(setlist: dict[str, Any], venue: str | None, city: str | None) -> float:
    v = setlist.get("venue") or {}
    score = 0.0
    if venue:
        score += fuzz.token_set_ratio(venue.casefold(), (v.get("name") or "").casefold())
    if city:
        city_name = ((v.get("city") or {}).get("name") or "").casefold()
        score += 0.25 * fuzz.token_set_ratio(city.casefold(), city_name)
    return score


def check_key(key: str, get: Any = requests.get) -> bool | None:
    """Whether setlist.fm accepts ``key``: True, False (refused), None (no clear answer:
    offline, throttled, down). One small uncached request (the cache ignores keys)."""
    try:
        r = get(SETLISTFM_ARTISTS, params={"artistName": "The Beatles", "p": 1},
                headers={"x-api-key": key, "Accept": "application/json"}, timeout=10)  # fmt: skip
    except requests.RequestException as e:
        log.warning("setlist.fm key check failed", extra={"error": type(e).__name__})
        return None
    if r.status_code in (401, 403):
        return False
    if r.status_code in (200, 404):  # 404: no such artist, but the key got in
        return True
    log.warning("setlist.fm key check: no clear answer", extra={"status": r.status_code})
    return None


def search_setlist(
    artist: str,
    date: dt.date | None,
    venue: str | None = None,
    city: str | None = None,
    *,
    settings: Settings,
    http: HttpClient,
) -> dict[str, Any] | None:
    """The best-matching setlist.fm setlist JSON, or None (missing key, no date, no match)."""
    if settings.setlistfm_api_key is None:
        log.warning("setlist.fm skipped: no API key (set CS_SETLISTFM_API_KEY)")
        return None
    if date is None:
        log.warning("setlist.fm skipped: concert date unknown", extra={"artist": artist})
        return None
    recent = (dt.date.today() - date).days < RECENT_SHOW_DAYS
    resp = http.get_json(
        SETLISTFM_SEARCH,
        params={"artistName": artist, "date": date.strftime("%d-%m-%Y"), "p": 1},
        headers={
            "x-api-key": settings.setlistfm_api_key.get_secret_value(),
            "Accept": "application/json",
        },
        ttl_s=NEGATIVE_TTL_S if recent else None,
    )
    if resp is None or resp.status != 200 or not isinstance(resp.body, dict):
        log.warning(
            "setlist.fm: no setlist found",
            extra={"artist": artist, "date": date.isoformat(),
                   "status": resp.status if resp else None},
        )  # fmt: skip
        return None
    # artistName is a substring search: "Band" also returns "Band Tribute" shows.
    found = [
        s
        for s in resp.body.get("setlist") or []
        if _same_artist((s.get("artist") or {}).get("name") or "", artist)
        and songs_from_setlist(s, settings)
    ]
    if not found:
        log.warning(
            "setlist.fm: matching shows have no songs listed",
            extra={"artist": artist, "date": date.isoformat()},
        )
        return None
    if venue or city:
        best = max(found, key=lambda s: _setlist_score(s, venue, city))
    else:
        best = max(found, key=lambda s: len(songs_from_setlist(s, settings)))
    log.info(
        "setlist.fm match",
        extra={
            "setlist_id": best.get("id"),
            "venue": (best.get("venue") or {}).get("name"),
            "n_candidates": len(found),
            "score": _setlist_score(best, venue, city),
        },
    )
    return best


def fetch_setlist(
    artist: str,
    date: dt.date | None,
    venue: str | None = None,
    city: str | None = None,
    *,
    settings: Settings | None = None,
    http: HttpClient | None = None,
) -> list[str] | None:
    """Song titles in performed order (encores included, tapes skipped), or None."""
    settings = settings or Settings()
    http = http or default_client(settings)
    setlist = search_setlist(artist, date, venue, city, settings=settings, http=http)
    if setlist is None:
        return None
    return [s.title for s in songs_from_setlist(setlist, settings)]


# ---------------------------------------------------------------------------
# MusicBrainz
# ---------------------------------------------------------------------------


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s).casefold()
    s = s.replace("’", "'").replace("&", " and ")  # noqa: RUF001
    return re.sub(r"[^\w']+", " ", s).strip()


def _lucene_quote(s: str) -> str:
    return '"' + re.sub(r'(["\\])', r"\\\1", s) + '"'


def _is_studio_recording(rec: dict[str, Any], artist: str, title: str) -> bool:
    if not rec.get("length") or rec.get("video"):
        return False
    if fuzz.ratio(_norm(rec.get("title") or ""), _norm(title)) < MATCH_MIN_RATIO:
        return False
    if _NON_STUDIO_WORDS.search(rec.get("disambiguation") or ""):
        return False
    credits = rec.get("artist-credit") or []
    names = [c.get("name") or (c.get("artist") or {}).get("name") or "" for c in credits]
    if not any(_same_artist(n, artist) for n in names):
        return False
    for rel in rec.get("releases") or []:
        group = rel.get("release-group") or {}
        secondary = {t.casefold() for t in group.get("secondary-types") or []}
        if (rel.get("status") or "").casefold() == "official" and not (
            secondary & _NON_STUDIO_TYPES
        ):
            return True
    return False


def lookup_duration(
    artist: str,
    title: str,
    *,
    settings: Settings | None = None,
    http: HttpClient | None = None,
) -> tuple[float, str] | None:
    """Median length (s) over official studio recordings, plus the closest recording's MBID."""
    settings = settings or Settings()
    http = http or default_client(settings)
    resp = http.get_json(
        MUSICBRAINZ_RECORDING,
        params={
            # status:official mirrors the local filter and cuts the response ~5x.
            "query": (
                f"recording:{_lucene_quote(title)} AND artist:{_lucene_quote(artist)}"
                " AND status:official"
            ),
            "fmt": "json",
            "limit": 100,
        },
        headers={"User-Agent": settings.musicbrainz_user_agent, "Accept": "application/json"},
    )
    if resp is None or resp.status != 200 or not isinstance(resp.body, dict):
        return None
    recs = [r for r in resp.body.get("recordings") or [] if _is_studio_recording(r, artist, title)]
    if not recs:
        log.info("musicbrainz: no studio recording", extra={"artist": artist, "title": title})
        return None
    lengths = [r["length"] / 1000.0 for r in recs]
    median = float(statistics.median(lengths))
    closest = min(recs, key=lambda r: abs(r["length"] / 1000.0 - median))
    log.info(
        "musicbrainz duration",
        extra={"artist": artist, "title": title, "duration_s": median, "n_recordings": len(recs)},
    )
    return median, closest["id"]


# ---------------------------------------------------------------------------
# Merge
# ---------------------------------------------------------------------------


def build_priors(
    assets: AudioAssets, job: Job, settings: Settings, http: HttpClient | None = None
) -> Priors:
    """Source timestamps if complete; else setlist.fm order + MusicBrainz durations."""
    progress.step("Looking for a setlist in the title, description, chapters and comments")
    base = priors_from_source(assets, job, settings)
    if base is not None and base.complete_timestamps:
        log.info("priors from source timestamps", extra={"source": base.source})
        return base
    priors = base or Priors()
    if priors.entries:  # the source's own list, untimed: it beats setlist.fm (same show for sure)
        log.info(
            "priors from the source's setlist",
            extra={"source": priors.source, "n_entries": len(priors.entries)},
        )
        if not priors.artist:
            return priors
        http = http or default_client(settings)
        return priors.model_copy(update={"entries": _with_durations(
            [(e.title, None) for e in priors.entries], priors.artist, settings, http
        )})  # fmt: skip
    if not priors.artist:
        log.warning("no artist known: no online priors, unconstrained mode")
        return priors

    http = http or default_client(settings)
    when = f" on {priors.date}" if priors.date else ""
    progress.step(f"Searching setlist.fm for {priors.artist}{when}")
    setlist = search_setlist(
        priors.artist, priors.date, priors.venue, priors.city, settings=settings, http=http
    )
    if setlist is None:
        return priors

    songs = songs_from_setlist(setlist, settings)
    entries = _with_durations(
        [(song.title, song.cover_artist) for song in songs], priors.artist, settings, http
    )
    venue = setlist.get("venue") or {}
    result = priors.model_copy(
        update={
            "entries": entries,
            "source": "setlistfm",
            "complete_timestamps": False,
            "venue": priors.venue or venue.get("name"),
            "city": priors.city or (venue.get("city") or {}).get("name"),
        }
    )
    log.info(
        "priors from setlist.fm",
        extra={
            "n_entries": len(entries),
            "n_durations": sum(e.expected_duration_s is not None for e in entries),
        },
    )
    return result


def _with_durations(
    songs: list[tuple[str, str | None]], artist: str, settings: Settings, http: HttpClient
) -> list[SetlistEntry]:
    """Setlist entries for ``(title, cover artist)`` pairs, with MusicBrainz studio lengths."""
    entries: list[SetlistEntry] = []
    for i, (title, cover_artist) in enumerate(songs, start=1):
        found = None
        progress.step("Looking up studio song lengths on MusicBrainz")
        progress.advance(i - 1, len(songs), "songs")
        if title != UNKNOWN_SONG:
            found = lookup_duration(cover_artist or artist, title, settings=settings, http=http)
        entries.append(
            SetlistEntry(
                position=i,
                title=title,
                expected_duration_s=found[0] if found else None,
                mbid=found[1] if found else None,
            )
        )
    return entries
