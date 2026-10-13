"""The review page's "Album cover art": a live release of the show, else the songs' album."""

import datetime as dt

from concert_splitter.config import Settings
from concert_splitter.models import Priors, SetlistEntry
from concert_splitter.priors import coverart
from concert_splitter.priors.http import Response

SETTINGS = Settings()
ARTIST = "The Band"
SHOW = dt.date(2024, 5, 17)


def _rec(title: str, *groups: tuple[str, str, list[str], str], artist: str = ARTIST) -> dict:
    """A recording search hit on releases in ``groups``: (id, title, secondary types, date)."""
    return {
        "title": title,
        "artist-credit": [{"name": artist}],
        "releases": [
            {"status": "Official", "date": date, "title": name,
             "release-group": {"id": gid, "title": name, "primary-type": "Album",
                               "secondary-types": secondary}}
            for gid, name, secondary, date in groups
        ],
    }  # fmt: skip


FIRST = ("rg-first", "First Album", [], "2010-03-01")
SECOND = ("rg-second", "Second Album", [], "2014-06-01")
LIVE = ("rg-live", "Live Somewhere", ["Live"], "2016-01-01")
HITS = ("rg-hits", "Greatest Hits", ["Compilation"], "2020-01-01")


class FakeMusicBrainz:
    def __init__(self, recordings: dict[str, list[dict]], live: list[dict] | None = None) -> None:
        self.recordings, self.live, self.asked = recordings, live or [], []

    def get_json(self, url, params=None, headers=None, ttl_s=None) -> Response:
        self.asked.append(url)
        if url == coverart.MUSICBRAINZ_RELEASE:
            return Response(200, {"releases": self.live})
        title = params["query"].split('"')[1]
        return Response(200, {"recordings": self.recordings.get(title, [])})


def _priors(*titles: str, date: dt.date | None = SHOW) -> Priors:
    entries = [SetlistEntry(position=i, title=t) for i, t in enumerate(titles, 1)]
    return Priors(artist=ARTIST, date=date, entries=entries)


def _fetch_all(url: str, settings: Settings) -> bytes:
    return b"\xff\xd8 image of " + url.encode()


def test_the_album_most_of_the_songs_are_on() -> None:
    mb = FakeMusicBrainz({
        "One": [_rec("One", FIRST, LIVE, HITS)],
        "Two": [_rec("Two", SECOND, HITS)],
        "Three": [_rec("Three", SECOND)],
        "Cover": [_rec("Cover", ("rg-other", "Their Album", [], "1999-01-01"), artist="Others")],
    })  # fmt: skip
    found = coverart.find_album_cover(_priors("One", "Two", "Three", "Cover"), SETTINGS, mb,
                                      fetch=_fetch_all)  # fmt: skip
    assert found is not None
    album, image = found
    assert (album.kind, album.title, album.mbid, album.songs, album.of) == (
        "studio",
        "Second Album",
        "rg-second",
        2,
        4,
    )  # live, compilation, other artist: no
    assert album.url == "https://coverartarchive.org/release-group/rg-second/front-500"
    assert album.artist == ARTIST  # what it was looked up for
    assert image.startswith(b"\xff\xd8")


def test_a_tie_goes_to_the_earlier_album_and_a_missing_cover_to_the_next() -> None:
    mb = FakeMusicBrainz({"One": [_rec("One", SECOND)], "Two": [_rec("Two", FIRST)]})
    album, _ = coverart.find_album_cover(_priors("One", "Two"), SETTINGS, mb, fetch=_fetch_all)
    assert album.title == "First Album"

    def no_first(url: str, settings: Settings) -> bytes | None:
        return None if "rg-first" in url else _fetch_all(url, settings)

    album, _ = coverart.find_album_cover(_priors("One", "Two"), SETTINGS, mb, fetch=no_first)
    assert album.title == "Second Album"  # the first has no front cover


def test_a_live_release_of_this_show_comes_first() -> None:
    live = [{"id": "rel-live", "title": "Live at the Fillmore", "date": SHOW.isoformat(),
             "artist-credit": [{"name": ARTIST}]}]  # fmt: skip
    mb = FakeMusicBrainz({"One": [_rec("One", FIRST)]}, live=live)
    album, _ = coverart.find_album_cover(_priors("One"), SETTINGS, mb, fetch=_fetch_all)
    assert (album.kind, album.title) == ("live", "Live at the Fillmore")
    assert album.url == "https://coverartarchive.org/release/rel-live/front-500"
    assert coverart.MUSICBRAINZ_RECORDING not in mb.asked  # no song search needed

    another_day = [{**live[0], "date": "2024-05-18"}]
    mb = FakeMusicBrainz({"One": [_rec("One", FIRST)]}, live=another_day)
    album, _ = coverart.find_album_cover(_priors("One"), SETTINGS, mb, fetch=_fetch_all)
    assert album.kind == "studio"


def test_nothing_to_go_by() -> None:
    mb = FakeMusicBrainz({})
    assert coverart.find_album_cover(_priors("One"), SETTINGS, mb, fetch=_fetch_all) is None
    nobody = Priors(entries=[SetlistEntry(position=1, title="One")])
    assert coverart.find_album_cover(nobody, SETTINGS, mb, fetch=_fetch_all) is None
    assert mb.asked == [coverart.MUSICBRAINZ_RELEASE, coverart.MUSICBRAINZ_RECORDING]
