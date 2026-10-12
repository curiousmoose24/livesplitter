"""Task 04: setlist.fm + MusicBrainz priors, against recorded-shape fixture JSON (no network)."""

import datetime as dt
import json
from pathlib import Path
from typing import Any

import pytest
import requests

from concert_splitter.config import Settings
from concert_splitter.models import AudioAssets, Job, JobOverrides, SourceKind
from concert_splitter.priors.http import HttpClient, JsonCache, RateLimiter
from concert_splitter.priors.online import (
    MUSICBRAINZ_RECORDING,
    SETLISTFM_SEARCH,
    build_priors,
    fetch_setlist,
    lookup_duration,
    search_setlist,
    songs_from_setlist,
)

FIXTURES = Path(__file__).parent.parent / "fixtures"
ARTIST = "The Example Band"
DATE = dt.date(2019, 6, 14)


def _fixture(name: str) -> Any:
    return json.loads((FIXTURES / name).read_text())


class FakeResponse:
    def __init__(self, status: int, body: Any = None) -> None:
        self.status_code = status
        self._body = body

    def json(self) -> Any:
        if self._body is None:
            raise ValueError("no JSON")
        return self._body


class FakeSession:
    """Routes setlist.fm searches and MusicBrainz recording queries to fixtures."""

    def __init__(
        self,
        setlists: Any = None,
        recordings: dict[str, Any] | None = None,
        error: Exception | None = None,
    ) -> None:
        self.setlists = setlists
        self.recordings = recordings or {}
        self.error = error
        self.calls: list[tuple[str, dict[str, Any], dict[str, str]]] = []

    def get(self, url: str, *, params: Any = None, headers: Any = None, timeout: Any = None):
        self.calls.append((url, dict(params or {}), dict(headers or {})))
        if self.error is not None:
            raise self.error
        if url == SETLISTFM_SEARCH:
            return FakeResponse(404) if self.setlists is None else FakeResponse(200, self.setlists)
        if url == MUSICBRAINZ_RECORDING:
            for title, body in self.recordings.items():
                if f'recording:"{title}"' in params["query"]:
                    return FakeResponse(200, body)
            return FakeResponse(200, {"count": 0, "offset": 0, "recordings": []})
        raise AssertionError(f"unexpected URL {url}")


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(config_dir=tmp_path / "config", setlistfm_api_key="test-key")


def _client(session: FakeSession, settings: Settings, **kw: Any) -> HttpClient:
    return HttpClient(JsonCache(settings.config_dir / "cache" / "http"), session=session, **kw)


def _assets(meta: dict[str, Any]) -> AudioAssets:
    return AudioAssets(
        analysis_wav=Path("/w/analysis.wav"),
        source_audio=Path("/w/source.flac"),
        source_codec="flac",
        duration_s=5400.0,
        source_meta=meta,
    )


# ---------------------------------------------------------------------------
# setlist.fm
# ---------------------------------------------------------------------------


def _ballroom(settings: Settings) -> dict[str, Any]:
    return _fixture("setlistfm/search_two_shows.json")["setlist"][1]


def test_flattens_sets_and_encores_skipping_tapes(settings: Settings) -> None:
    songs = songs_from_setlist(_ballroom(settings), settings)
    assert [s.title for s in songs] == [
        "Song A", "Song B", "Unknown", "Borrowed Tune", "Song C", "Song D",
    ]  # fmt: skip
    assert songs[3].cover_artist == "Other Artist"


def test_tapes_kept_when_configured(settings: Settings) -> None:
    settings = settings.model_copy(update={"setlistfm_include_tapes": True})
    songs = songs_from_setlist(_ballroom(settings), settings)
    assert [(s.title, s.tape) for s in songs if s.tape] == [
        ("Intro Theme", True),
        ("Outro Music", True),
    ]


def test_venue_fuzzy_match_picks_setlist(settings: Settings) -> None:
    session = FakeSession(setlists=_fixture("setlistfm/search_two_shows.json"))
    http = _client(session, settings)
    best = search_setlist(ARTIST, DATE, "Imaginary Ballroom", None, settings=settings, http=http)
    assert best is not None and best["id"] == "73d6a2b5"
    best = search_setlist(ARTIST, DATE, None, "springfield", settings=settings, http=http)
    assert best is not None and best["id"] == "63d6a2b1"


def test_without_venue_picks_longest_setlist(settings: Settings) -> None:
    session = FakeSession(setlists=_fixture("setlistfm/search_two_shows.json"))
    titles = fetch_setlist(ARTIST, DATE, settings=settings, http=_client(session, settings))
    assert titles is not None and titles[0] == "Song A" and len(titles) == 6


def test_request_shape(settings: Settings) -> None:
    session = FakeSession(setlists=_fixture("setlistfm/search_two_shows.json"))
    fetch_setlist(ARTIST, DATE, settings=settings, http=_client(session, settings))
    ((url, params, headers),) = session.calls
    assert url == SETLISTFM_SEARCH
    assert params == {"artistName": ARTIST, "date": "14-06-2019", "p": 1}
    assert headers == {"x-api-key": "test-key", "Accept": "application/json"}


def test_no_api_key_returns_none_without_requests(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    settings = Settings(config_dir=tmp_path)
    session = FakeSession(setlists=_fixture("setlistfm/search_two_shows.json"))
    assert fetch_setlist(ARTIST, DATE, settings=settings, http=_client(session, settings)) is None
    assert session.calls == []
    assert "no API key" in caplog.text


def test_no_date_returns_none(settings: Settings) -> None:
    session = FakeSession(setlists=_fixture("setlistfm/search_two_shows.json"))
    assert fetch_setlist(ARTIST, None, settings=settings, http=_client(session, settings)) is None
    assert session.calls == []


def test_not_found_returns_none(settings: Settings) -> None:
    session = FakeSession(setlists=None)  # setlist.fm answers 404 for no results
    assert fetch_setlist(ARTIST, DATE, settings=settings, http=_client(session, settings)) is None


def test_network_error_returns_none(settings: Settings) -> None:
    session = FakeSession(error=requests.ConnectionError("offline"))
    assert fetch_setlist(ARTIST, DATE, settings=settings, http=_client(session, settings)) is None


# ---------------------------------------------------------------------------
# MusicBrainz
# ---------------------------------------------------------------------------


def test_median_ignores_live_demo_remix(settings: Settings) -> None:
    session = FakeSession(recordings={"Song A": _fixture("musicbrainz/recording_song_a.json")})
    found = lookup_duration(ARTIST, "Song A", settings=settings, http=_client(session, settings))
    # Studio: 240, 242, 251 s. Excluded: live 420, demo 150, remix EP 380, club mix 480,
    # other artist 199, bootleg 260, no length.
    assert found == (242.0, "aaaaaaaa-0000-4000-8000-000000000002")


def test_only_live_recordings_gives_none(settings: Settings) -> None:
    session = FakeSession(recordings={"Song B": _fixture("musicbrainz/recording_only_live.json")})
    assert (
        lookup_duration(ARTIST, "Song B", settings=settings, http=_client(session, settings))
        is None
    )


def test_musicbrainz_request_shape(settings: Settings) -> None:
    session = FakeSession()
    lookup_duration(ARTIST, 'Say "Hi"', settings=settings, http=_client(session, settings))
    ((url, params, headers),) = session.calls
    assert url == MUSICBRAINZ_RECORDING
    assert params["query"] == (
        'recording:"Say \\"Hi\\"" AND artist:"The Example Band" AND status:official'
    )
    assert params["fmt"] == "json"
    assert headers["User-Agent"] == settings.musicbrainz_user_agent


# ---------------------------------------------------------------------------
# Cache and rate limit
# ---------------------------------------------------------------------------


def test_responses_cached_on_disk_without_api_key(settings: Settings) -> None:
    session = FakeSession(setlists=_fixture("setlistfm/search_two_shows.json"))
    http = _client(session, settings)
    first = fetch_setlist(ARTIST, DATE, settings=settings, http=http)
    second = fetch_setlist(ARTIST, DATE, settings=settings, http=_client(session, settings))
    assert first == second
    assert len(session.calls) == 1
    (cached,) = (settings.config_dir / "cache" / "http").glob("*.json")
    assert "test-key" not in cached.read_text()


def test_not_found_is_cached(settings: Settings) -> None:
    session = FakeSession(setlists=None)
    for _ in range(2):
        fetch_setlist(ARTIST, DATE, settings=settings, http=_client(session, settings))
    assert len(session.calls) == 1


def test_cache_expires(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    import concert_splitter.priors.http as http_mod

    session = FakeSession(setlists=_fixture("setlistfm/search_two_shows.json"))
    fetch_setlist(ARTIST, DATE, settings=settings, http=_client(session, settings))
    now = http_mod.time.time()
    monkeypatch.setattr(http_mod.time, "time", lambda: now + 31 * 24 * 3600)
    fetch_setlist(ARTIST, DATE, settings=settings, http=_client(session, settings))
    assert len(session.calls) == 2


class Throttled(FakeSession):
    """Answers the given statuses in turn (then repeats the last), with optional headers."""

    def __init__(self, statuses: list[int], body: Any = None, headers: Any = None) -> None:
        super().__init__()
        self.statuses = statuses
        self.body = body
        self.headers = headers or {}

    def get(self, url: str, **kw: Any) -> FakeResponse:
        self.calls.append((url, {}, {}))
        status = self.statuses[min(len(self.calls), len(self.statuses)) - 1]
        r = FakeResponse(status, self.body if status == 200 else None)
        r.headers = self.headers  # type: ignore[attr-defined]
        return r


def test_server_errors_retried_then_not_cached(settings: Settings) -> None:
    session = Throttled([503])
    slept: list[float] = []
    for _ in range(2):
        http = _client(session, settings, sleep=slept.append)
        assert fetch_setlist(ARTIST, DATE, settings=settings, http=http) is None
    assert len(session.calls) == 2 * 3  # first try + 2 retries, nothing cached
    assert slept == [2.0, 4.0, 2.0, 4.0]


def test_throttle_retry_succeeds(settings: Settings) -> None:
    session = Throttled([503, 200], body=_fixture("setlistfm/search_two_shows.json"))
    slept: list[float] = []
    http = _client(session, settings, sleep=slept.append)
    assert fetch_setlist(ARTIST, DATE, settings=settings, http=http) is not None
    assert len(session.calls) == 2
    assert slept == [2.0]


def test_retry_after_header_honored(settings: Settings) -> None:
    session = Throttled([429, 404], headers={"Retry-After": "7"})
    slept: list[float] = []
    http = _client(session, settings, sleep=slept.append)
    assert fetch_setlist(ARTIST, DATE, settings=settings, http=http) is None
    assert slept == [7.0]


@pytest.mark.parametrize(("header", "delay"), [("-5", 0.0), ("3600", 60.0), ("soon", 2.0)])
def test_odd_retry_after_values(settings: Settings, header: str, delay: float) -> None:
    session = Throttled([429, 404], headers={"Retry-After": header})
    slept: list[float] = []
    http = _client(session, settings, sleep=slept.append)
    fetch_setlist(ARTIST, DATE, settings=settings, http=http)
    assert slept == [delay]  # never negative (time.sleep would raise), capped at a minute


def test_rate_limiter_spaces_requests() -> None:
    now = [100.0]
    slept: list[float] = []

    def sleep(s: float) -> None:
        slept.append(s)
        now[0] += s

    limiter = RateLimiter(1.0, clock=lambda: now[0], sleep=sleep)
    limiter.wait()
    now[0] += 0.3
    limiter.wait()
    now[0] += 2.0
    limiter.wait()
    assert slept == [pytest.approx(0.7)]


def test_musicbrainz_one_request_per_second(settings: Settings) -> None:
    now = [0.0]
    slept: list[float] = []

    def sleep(s: float) -> None:
        slept.append(s)
        now[0] += s

    session = FakeSession()
    http = HttpClient(
        None, session=session, min_interval_s={"musicbrainz.org": 1.0},
        sleep=sleep, clock=lambda: now[0],
    )  # fmt: skip
    for title in ("One", "Two", "Three"):
        lookup_duration(ARTIST, title, settings=settings, http=http)
    assert slept == [1.0, 1.0]


# ---------------------------------------------------------------------------
# build_priors
# ---------------------------------------------------------------------------


def test_complete_source_timestamps_win_without_network(settings: Settings) -> None:
    session = FakeSession(setlists=_fixture("setlistfm/search_two_shows.json"))
    meta = {
        "title": "The Example Band @ The Imaginary Ballroom, Shelbyville 14/06/2019",
        "description": "0:00 Song A\n4:10 Song B\n9:00 Song C\n1:22:00 Song D",
    }
    job = Job(source="x", kind=SourceKind.youtube)
    priors = build_priors(_assets(meta), job, settings, http=_client(session, settings))
    assert priors.source == "description" and priors.complete_timestamps
    assert session.calls == []


def test_the_sources_own_setlist_beats_setlistfm(settings: Settings) -> None:
    session = FakeSession(
        setlists=_fixture("setlistfm/search_two_shows.json"),
        recordings={"Song A": _fixture("musicbrainz/recording_song_a.json")},
    )
    meta = {
        "title": "The Example Band live at the Imaginary Ballroom - June 14, 2019",
        "description": 'A short session.\n\nSET LIST\n"Song A"\n"Song Z"\nMUSICIANS\n...',
    }
    job = Job(source="x", kind=SourceKind.youtube)
    priors = build_priors(_assets(meta), job, settings, http=_client(session, settings))
    assert priors.source == "description" and not priors.complete_timestamps
    assert [(e.title, e.expected_duration_s) for e in priors.entries] == [
        ("Song A", 242.0), ("Song Z", None),
    ]  # fmt: skip
    assert {u for u, _, _ in session.calls} == {MUSICBRAINZ_RECORDING}  # no setlist.fm search

    meta["title"] = "Some session"  # no artist: nothing to look up, the list still counts
    session.calls.clear()
    priors = build_priors(_assets(meta), job, settings, http=_client(session, settings))
    assert [e.title for e in priors.entries] == ["Song A", "Song Z"] and session.calls == []


def test_setlistfm_with_musicbrainz_durations(settings: Settings) -> None:
    session = FakeSession(
        setlists=_fixture("setlistfm/search_two_shows.json"),
        recordings={
            "Song A": _fixture("musicbrainz/recording_song_a.json"),
            "Song B": _fixture("musicbrainz/recording_only_live.json"),
        },
    )
    meta = {"title": "The Example Band live at the Imaginary Ballroom - June 14, 2019"}
    job = Job(source="x", kind=SourceKind.youtube)
    priors = build_priors(_assets(meta), job, settings, http=_client(session, settings))

    assert priors.source == "setlistfm"
    assert priors.complete_timestamps is False
    assert [(e.position, e.title) for e in priors.entries] == [
        (1, "Song A"), (2, "Song B"), (3, "Unknown"), (4, "Borrowed Tune"), (5, "Song C"),
        (6, "Song D"),
    ]  # fmt: skip
    assert priors.entries[0].expected_duration_s == 242.0
    assert priors.entries[0].mbid == "aaaaaaaa-0000-4000-8000-000000000002"
    assert all(e.expected_duration_s is None for e in priors.entries[1:])
    assert all(e.known_start_s is None for e in priors.entries)
    assert (priors.venue, priors.city) == ("the Imaginary Ballroom", "Shelbyville")

    mb_queries = [p["query"] for u, p, _ in session.calls if u == MUSICBRAINZ_RECORDING]
    assert len(mb_queries) == 5  # the unknown song is not looked up
    assert any('recording:"Borrowed Tune" AND artist:"Other Artist"' in q for q in mb_queries)


def test_overrides_drive_the_search(settings: Settings) -> None:
    session = FakeSession(setlists=_fixture("setlistfm/search_two_shows.json"))
    job = Job(
        source="x",
        kind=SourceKind.audio_file,
        overrides=JobOverrides(artist=ARTIST, date=DATE, venue="Fictional Festival"),
    )
    priors = build_priors(
        _assets({"title": "recording"}), job, settings, http=_client(session, settings)
    )
    assert [e.title for e in priors.entries] == ["Opening Number", "Festival Hit"]
    assert priors.city == "Springfield"
    assert session.calls[0][1]["artistName"] == ARTIST


def test_nothing_available_gives_empty_priors(tmp_path: Path) -> None:
    settings = Settings(config_dir=tmp_path)  # no API key
    session = FakeSession()
    meta = {"title": "Radiohead - Live at Glastonbury (1997)"}
    job = Job(source="x", kind=SourceKind.youtube)
    priors = build_priors(_assets(meta), job, settings, http=_client(session, settings))
    assert (priors.source, priors.entries) == ("none", [])
    assert priors.artist == "Radiohead"
    assert session.calls == []

    bare = build_priors(_assets({}), job, settings, http=_client(session, settings))
    assert bare.source == "none" and bare.entries == []


def test_other_artists_from_substring_search_ignored(settings: Settings) -> None:
    body = _fixture("setlistfm/search_two_shows.json")
    body["setlist"][1]["artist"]["name"] = "The Example Band Tribute Act"
    http = _client(FakeSession(setlists=body), settings)
    best = search_setlist(ARTIST, DATE, "Imaginary Ballroom", None, settings=settings, http=http)
    assert best is not None and best["id"] == "63d6a2b1"


def _advance(monkeypatch: pytest.MonkeyPatch, days: float) -> None:
    import concert_splitter.priors.http as http_mod

    now = http_mod.time.time()
    monkeypatch.setattr(http_mod.time, "time", lambda: now + days * 24 * 3600)


def test_not_found_rechecked_after_a_day(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = FakeSession(setlists=None)
    fetch_setlist(ARTIST, DATE, settings=settings, http=_client(session, settings))
    _advance(monkeypatch, 2)
    fetch_setlist(ARTIST, DATE, settings=settings, http=_client(session, settings))
    assert len(session.calls) == 2


@pytest.mark.parametrize(("days_ago", "refetched"), [(5, True), (400, False)])
def test_recent_show_setlists_expire_quickly(
    days_ago: int, refetched: bool, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = FakeSession(setlists=_fixture("setlistfm/search_two_shows.json"))
    date = dt.date.today() - dt.timedelta(days=days_ago)
    fetch_setlist(ARTIST, date, settings=settings, http=_client(session, settings))
    _advance(monkeypatch, 2)
    fetch_setlist(ARTIST, date, settings=settings, http=_client(session, settings))
    assert len(session.calls) == (2 if refetched else 1)


def test_default_client_shared_so_rate_limit_holds(settings: Settings) -> None:
    from concert_splitter.priors.online import default_client

    assert default_client(settings) is default_client(settings.model_copy())
