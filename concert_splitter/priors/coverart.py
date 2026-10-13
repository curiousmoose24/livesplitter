"""Album cover art from MusicBrainz and the Cover Art Archive (the review page's "Album
cover art" choice).

1. An official live release of this very show: the artist's release with the show's
   date and the "Live" secondary type.
2. Otherwise the studio album most of the setlist's songs are on: for each song, the same
   MusicBrainz recording search as the song-length lookup (task 04; so usually a cache
   hit), and the official albums (no secondary type: no live, compilation or
   soundtrack) its recordings by this artist are on. The album with the most songs wins;
   ties go to the earlier one.

The picture is the album as the streaming services show it, not a scan of a CD or LP:
1. Apple Music's artwork for the album (the iTunes Search API, no key; 1200 px), matched by
   artist and title;
2. else the front cover of the album's digital release on MusicBrainz (format "Digital
   Media"; coverartarchive.org, 1200 px);
3. else the release (group)'s front cover on coverartarchive.org, whatever it is (often a
   scan of a physical copy).
Nothing found, or no picture anywhere: None.
"""

from __future__ import annotations

import logging
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Literal

import requests
from pydantic import BaseModel
from rapidfuzz import fuzz

from concert_splitter.config import Settings
from concert_splitter.models import Priors
from concert_splitter.priors.http import HttpClient
from concert_splitter.priors.online import (
    MATCH_MIN_RATIO,
    MUSICBRAINZ_RECORDING,
    UNKNOWN_SONG,
    _lucene_quote,
    _norm,
    _same_artist,
    default_client,
)

log = logging.getLogger(__name__)

MUSICBRAINZ_RELEASE = "https://musicbrainz.org/ws/2/release"
COVER_ART = "https://coverartarchive.org/{kind}/{mbid}/front-500"
DIGITAL_COVER = "https://coverartarchive.org/release/{mbid}/front-1200"
ITUNES_SEARCH = "https://itunes.apple.com/search"
STREAMING_PX = 1200  # Apple's artwork, asked for at this size (it scales it on its side)
# "Album - EP", "Album - Single", "Album (Deluxe Edition)": the same album for the cover
_STORE_SUFFIX = re.compile(
    r"\s+-\s+(?:EP|Single)$|\s*[(\[][^)\]]*\b(?:edition|version|remaster(?:ed)?)\b[^)\]]*[)\]]$",
    re.I,
)
MAX_IMAGE_BYTES = 10 << 20
MAX_ALBUMS_TRIED = 3  # the best-matching albums tried for a front cover, in order
TIMEOUT_S = 20.0


class AlbumCover(BaseModel):
    """Which album the cover is from, for the review page to say."""

    kind: Literal["live", "studio"]  # a release of this show, or the songs' studio album
    title: str
    date: str | None = None
    mbid: str  # release (live) or release group (studio)
    url: str  # the image (Apple Music's, or coverartarchive.org's)
    # where the picture came from: "apple" (Apple Music), "digital" (the album's digital
    # release on MusicBrainz), "caa" (whatever the Cover Art Archive has); None: an older
    # lookup, from before streaming covers (the page looks again)
    source: Literal["apple", "digital", "caa"] | None = None
    songs: int = 0  # studio: how many of the setlist's songs are on it
    of: int = 0  # ... of how many songs looked up
    artist: str | None = None  # the artist it was looked up for (the page looks again if edited)


def find_album_cover(
    priors: Priors, settings: Settings, http: HttpClient | None = None, fetch: Any = None
) -> tuple[AlbumCover, bytes] | None:
    """The best album cover for the show, and its image (JPEG or PNG), or None."""
    if not priors.artist:
        log.info("album cover: no artist known")
        return None
    http = http or default_client(settings)
    fetch = fetch or _fetch

    def candidates():  # lazily: the studio search only when there's no live release
        if (live := _live_release(priors, settings, http)) is not None:
            yield live
        yield from _studio_albums(priors, settings, http)[:MAX_ALBUMS_TRIED]

    for found in candidates():
        for url, source in _pictures(found, priors.artist, settings, http):
            image = fetch(url, settings)
            if image is not None:
                found = found.model_copy(
                    update={"artist": priors.artist, "url": url, "source": source}
                )
                log.info("album cover found", extra=found.model_dump())
                return found, image
        log.info("album cover: no picture anywhere", extra={"mbid": found.mbid})
    log.info("album cover: nothing found", extra={"artist": priors.artist})
    return None


def _pictures(found: AlbumCover, artist: str, settings: Settings, http: HttpClient) -> Any:
    """Where the album's picture may be, best first: (url, source). Lazily: each is asked
    only when the one before it has nothing."""
    if (apple := _apple_artwork(artist, found.title, http)) is not None:
        yield apple, "apple"
    if found.kind == "studio" and (rel := _digital_release(found.mbid, settings, http)):
        yield DIGITAL_COVER.format(mbid=rel), "digital"
    yield found.url, "caa"


def _apple_artwork(artist: str, title: str, http: HttpClient) -> str | None:
    """Apple Music's artwork for ``artist``'s album ``title`` (an EP's, a single's, a
    deluxe edition's counts), at STREAMING_PX; None: no such album there."""
    params = {"term": f"{artist} {title}", "entity": "album", "limit": 25}
    resp = http.get_json(ITUNES_SEARCH, params=params, headers={"Accept": "application/json"})
    if resp is None or resp.status != 200 or not isinstance(resp.body, dict):
        return None
    want = _norm(title)
    for album in resp.body.get("results") or []:
        name = _STORE_SUFFIX.sub("", album.get("collectionName") or "")
        art = album.get("artworkUrl100") or ""
        if (art and _same_artist(album.get("artistName") or "", artist)
                and fuzz.ratio(_norm(name), want) >= MATCH_MIN_RATIO):  # fmt: skip
            return re.sub(r"/\d+x\d+bb\.", f"/{STREAMING_PX}x{STREAMING_PX}bb.", art)
    return None


def _digital_release(group: str, settings: Settings, http: HttpClient) -> str | None:
    """The release group's earliest release on "Digital Media" with a front cover."""
    resp = http.get_json(MUSICBRAINZ_RELEASE, params={"release-group": group, "inc": "media",
                                                      "fmt": "json", "limit": 100},
                         headers=_headers(settings))  # fmt: skip
    if resp is None or resp.status != 200 or not isinstance(resp.body, dict):
        return None
    digital = [
        r for r in resp.body.get("releases") or []
        if r.get("media") and all(m.get("format") == "Digital Media" for m in r["media"])
        and (r.get("cover-art-archive") or {}).get("front")
    ]  # fmt: skip
    digital.sort(key=lambda r: r.get("date") or "9999")
    return digital[0]["id"] if digital else None


def _headers(settings: Settings) -> dict[str, str]:
    return {"User-Agent": settings.musicbrainz_user_agent, "Accept": "application/json"}


def _live_release(priors: Priors, settings: Settings, http: HttpClient) -> AlbumCover | None:
    if priors.date is None:
        return None
    query = (f"artist:{_lucene_quote(priors.artist or '')} AND date:{priors.date.isoformat()}"
             " AND secondarytype:live AND status:official")  # fmt: skip
    resp = http.get_json(MUSICBRAINZ_RELEASE, params={"query": query, "fmt": "json", "limit": 10},
                         headers=_headers(settings))  # fmt: skip
    if resp is None or resp.status != 200 or not isinstance(resp.body, dict):
        return None
    for rel in resp.body.get("releases") or []:
        credits = rel.get("artist-credit") or []
        names = [c.get("name") or (c.get("artist") or {}).get("name") or "" for c in credits]
        if rel.get("date") == priors.date.isoformat() and any(
            _same_artist(n, priors.artist or "") for n in names
        ):
            url = COVER_ART.format(kind="release", mbid=rel["id"])
            return AlbumCover(kind="live", title=rel.get("title") or "", date=rel.get("date"),
                              mbid=rel["id"], url=url)  # fmt: skip
    return None


def _studio_albums(priors: Priors, settings: Settings, http: HttpClient) -> list[AlbumCover]:
    """Studio albums holding the setlist's songs, most songs first (ties: the earlier)."""
    artist = priors.artist or ""
    titles = [e.title for e in priors.entries if e.title != UNKNOWN_SONG]
    songs: dict[str, set[int]] = defaultdict(set)  # release group → songs on it
    info: dict[str, tuple[str, str | None]] = {}  # release group → title, earliest date
    for k, title in enumerate(titles):
        for gid, name, date in _albums_with(title, artist, settings, http):
            songs[gid].add(k)
            old = info.get(gid, (name, None))[1]
            info[gid] = (name, min((d for d in (old, date) if d), default=None))
    ranked = sorted(songs, key=lambda g: (-len(songs[g]), info[g][1] or "9999"))
    return [
        AlbumCover(
            kind="studio",
            title=info[g][0],
            date=info[g][1],
            mbid=g,
            url=COVER_ART.format(kind="release-group", mbid=g),
            songs=len(songs[g]),
            of=len(titles),
        )
        for g in ranked
    ]


def _albums_with(
    title: str, artist: str, settings: Settings, http: HttpClient
) -> list[tuple[str, str, str | None]]:
    """(release group, its title, release date) of the official studio albums with
    ``artist``'s recording of ``title``. The query is the song-length lookup's, verbatim:
    its answer is in the HTTP cache already."""
    from rapidfuzz import fuzz

    resp = http.get_json(
        MUSICBRAINZ_RECORDING,
        params={
            "query": (
                f"recording:{_lucene_quote(title)} AND artist:{_lucene_quote(artist)}"
                " AND status:official"
            ),
            "fmt": "json",
            "limit": 100,
        },
        headers=_headers(settings),
    )
    if resp is None or resp.status != 200 or not isinstance(resp.body, dict):
        return []
    out = []
    for rec in resp.body.get("recordings") or []:
        if fuzz.ratio(_norm(rec.get("title") or ""), _norm(title)) < MATCH_MIN_RATIO:
            continue
        credits = rec.get("artist-credit") or []
        names = [c.get("name") or (c.get("artist") or {}).get("name") or "" for c in credits]
        if not any(_same_artist(n, artist) for n in names):
            continue
        for rel in rec.get("releases") or []:
            group = rel.get("release-group") or {}
            if (
                group.get("id")
                and group.get("primary-type") == "Album"
                and not group.get("secondary-types")
                and (rel.get("status") or "").casefold() == "official"
            ):
                out.append(
                    (group["id"], group.get("title") or rel.get("title") or "", rel.get("date"))
                )
    return out


def _fetch(url: str, settings: Settings) -> bytes | None:
    """The image at ``url`` (Cover Art Archive redirects to archive.org), or None."""
    try:
        with requests.get(url, headers={"User-Agent": settings.musicbrainz_user_agent},
                          timeout=TIMEOUT_S, stream=True) as r:  # fmt: skip
            if r.status_code != 200 or not r.headers.get("content-type", "").startswith("image/"):
                return None
            data = bytearray()
            for chunk in r.iter_content(1 << 16):
                data += chunk
                if len(data) > MAX_IMAGE_BYTES:
                    return None
            return bytes(data)
    except requests.RequestException as e:
        log.warning("cover art download failed", extra={"url": url, "error": type(e).__name__})
        return None


def save(found: AlbumCover, image: bytes, folder: Path, image_name: str, info_name: str) -> None:
    """Keep the cover and what it is in the job's work folder."""
    folder.mkdir(parents=True, exist_ok=True)
    tmp = folder / f"{image_name}.part"
    tmp.write_bytes(image)
    tmp.replace(folder / image_name)
    (folder / info_name).write_text(found.model_dump_json(), encoding="utf-8")
