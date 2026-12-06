"""Task 03: setlist priors from chapters, description and comments."""

import datetime as dt
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from livesplitter.config import Settings
from livesplitter.models import AudioAssets, Job, JobOverrides, SourceKind
from livesplitter.priors.timestamps import (
    choose_candidate,
    clean_title,
    parse_setlist_block,
    parse_timestamp_lines,
    parse_title,
    parse_ts,
    priors_from_source,
)

SETTINGS = Settings()
STRIP = [re.compile(p, re.IGNORECASE) for p in SETTINGS.title_strip_patterns]

# Titles chosen to trip the parser: an apostrophe, an all-digit title, a start past 1 h.
SONGS = [(0.0, "Don't Stop"), (225.0, "1979"), (3723.0, "Hey Jude")]
NEXT = [225.0, 3723.0, 3900.0]


def ms(t: float) -> str:  # minutes may exceed 59: "62:03"
    return f"{int(t) // 60}:{int(t) % 60:02d}"


def mmss(t: float) -> str:
    return f"{int(t) // 60:02d}:{int(t) % 60:02d}"


def hms(t: float) -> str:
    return f"{int(t) // 3600}:{int(t) % 3600 // 60:02d}:{int(t) % 60:02d}"


def auto(t: float) -> str:
    return hms(t) if t >= 3600 else ms(t)


def auto_pad(t: float) -> str:
    return hms(t) if t >= 3600 else mmss(t)


Line = Callable[[int, float, str], str]

FORMATS: list[tuple[str, Line]] = [
    ("plain", lambda i, t, s: f"{auto(t)} {s}"),
    ("padded dash", lambda i, t, s: f"{auto_pad(t)} - {s}"),
    ("numbered dot", lambda i, t, s: f"{i}. {auto(t)} {s}"),
    ("numbered zero-pad dash", lambda i, t, s: f"{i:02d} - {auto_pad(t)} - {s}"),
    ("title first dash", lambda i, t, s: f"{s} - {auto(t)}"),
    ("title first space", lambda i, t, s: f"{s} {auto(t)}"),
    ("bullet", lambda i, t, s: f"• {auto(t)} {s}"),
    ("square brackets", lambda i, t, s: f"[{auto_pad(t)}] {s}"),
    ("parens", lambda i, t, s: f"({auto(t)}) {s}"),
    ("always h:mm:ss pipe", lambda i, t, s: f"{hms(t)} | {s}"),
    ("en dash", lambda i, t, s: f"{auto(t)} – {s}"),
    ("title then parens", lambda i, t, s: f"{s} ({auto(t)})"),
    ("dash bullet", lambda i, t, s: f"- {auto(t)} {s}"),
    ("emoji bullet", lambda i, t, s: f"🎵 {auto_pad(t)} {s}"),
    ("hash numbering", lambda i, t, s: f"#{i} {auto(t)} {s}"),
    ("range", lambda i, t, s: f"{auto(t)} - {auto(NEXT[i - 1])} {s}"),
    ("paren numbering title first", lambda i, t, s: f"{i}) {s} {auto(t)}"),
    ("title colon", lambda i, t, s: f"{s}: {auto(t)}"),
    ("numbering after time", lambda i, t, s: f"{auto(t)} {i}. {s}"),
    ("quoted", lambda i, t, s: f'{auto(t)} "{s}"'),
    ("long minutes", lambda i, t, s: f"{ms(t)} {s}"),
    ("arrow emoji with variation selector", lambda i, t, s: f"▶️ {auto(t)} → {s}"),
    ("trailing cover tag", lambda i, t, s: f"{auto(t)} {s}" + (" (cover)" if i == 3 else "")),
    ("trailing live tag", lambda i, t, s: f"{auto(t)} {s} [Live]"),
]


@pytest.mark.parametrize(("name", "line"), FORMATS, ids=[n for n, _ in FORMATS])
def test_timestamp_formats(name: str, line: Line) -> None:
    text = "\n".join(
        [
            "Recorded from the front row, enjoy!",
            "Setlist:",
            *(line(i, t, s) for i, (t, s) in enumerate(SONGS, start=1)),
            "",
            "Doors opened at 7:30pm, no copyright intended.",
        ]
    )
    assert parse_timestamp_lines(text, STRIP) == SONGS


def test_inline_list_on_one_line() -> None:
    text = "setlist: 0:00 Don't Stop 3:45 1979 1:02:03 Hey Jude"
    assert parse_timestamp_lines(text, STRIP) == SONGS


def test_inline_list_titles_first() -> None:
    text = "Don't Stop 0:00, 1979 3:45, Hey Jude 1:02:03"
    assert parse_timestamp_lines(text, STRIP) == SONGS


@pytest.mark.parametrize(
    ("text", "expected"),
    [("0:00", 0.0), ("3:45", 225.0), ("62:03", 3723.0), ("1:02:03", 3723.0), ("100:02:03", None)],
)
def test_parse_ts(text: str, expected: float | None) -> None:
    assert parse_ts(text) == expected


def test_clock_times_and_dates_are_not_timestamps() -> None:
    text = "Doors 8:30 PM\nShow at 9:15pm\nRecorded 12/05/2019\nScore 2:1"
    assert parse_timestamp_lines(text, STRIP) == []


def test_title_stripping_is_configurable() -> None:
    assert clean_title("Hey Jude (Beatles cover)", STRIP) == "Hey Jude"
    assert clean_title("Hey Jude (Beatles cover) [Live]", STRIP) == "Hey Jude"
    assert clean_title("Hey Jude (debut)", STRIP) == "Hey Jude"
    assert clean_title("Hey Jude (Beatles cover)", []) == "Hey Jude (Beatles cover)"
    # Parenthesized words that are part of the title survive.
    assert clean_title("(I Can't Get No) Satisfaction", STRIP) == "(I Can't Get No) Satisfaction"
    assert clean_title("99 Luftballons", STRIP) == "99 Luftballons"


# ---------------------------------------------------------------------------
# Candidate selection
# ---------------------------------------------------------------------------


def _assets(meta: dict[str, Any], duration_s: float = 4000.0) -> AudioAssets:
    return AudioAssets(
        analysis_wav=Path("/w/analysis.wav"),
        source_audio=Path("/w/source.opus"),
        source_codec="opus",
        duration_s=duration_s,
        source_meta=meta,
    )


def _desc(*songs: tuple[float, str]) -> str:
    return "\n".join(f"{auto(t)} {s}" for t, s in songs)


def _comment(cid: str, text: str, likes: int = 0, parent: str = "root") -> dict[str, Any]:
    return {"id": cid, "parent": parent, "author": "x", "text": text, "like_count": likes}


def _chapters(*items: tuple[float, str]) -> list[dict[str, Any]]:
    starts = [t for t, _ in items]
    ends = [*starts[1:], 4000.0]
    return [
        {"start_time": t, "end_time": e, "title": s} for (t, s), e in zip(items, ends, strict=True)
    ]


def test_non_monotonic_list_rejected() -> None:
    meta = {"description": _desc((0, "A"), (500, "B"), (300, "C"), (900, "D"))}
    assert choose_candidate(meta, 4000.0, SETTINGS) is None


def test_equal_times_rejected() -> None:
    meta = {"description": _desc((0, "A"), (300, "B"), (300, "C"))}
    assert choose_candidate(meta, 4000.0, SETTINGS) is None


def test_track_durations_are_not_mistaken_for_starts() -> None:
    meta = {"description": "Don't Stop 4:12\n1979 3:58\nHey Jude 7:05\nCreep 4:01"}
    assert choose_candidate(meta, 4000.0, SETTINGS) is None


def test_list_past_duration_rejected() -> None:
    meta = {"description": _desc(*SONGS)}
    assert choose_candidate(meta, 3700.0, SETTINGS) is None
    assert choose_candidate(meta, 3800.0, SETTINGS) is not None


def test_list_ending_long_before_recording_rejected() -> None:
    # "best moments" comment: increasing times, but the show runs on for another hour
    meta = {"comments": [_comment("c", "12:30 that solo!!\n45:00 that bridge\n1:10:00 goosebumps")]}
    assert choose_candidate(meta, 7200.0, SETTINGS) is None
    assert choose_candidate(meta, 4500.0, SETTINGS) is not None


def test_dense_moments_rejected() -> None:
    meta = {"description": "1:00 lol\n1:30 omg\n2:00 wow\n2:40 here it comes"}
    assert choose_candidate(meta, 400.0, SETTINGS) is None


def test_fewer_than_three_rejected() -> None:
    meta = {"description": _desc((0, "A"), (300, "B"))}
    assert choose_candidate(meta, 4000.0, SETTINGS) is None


def test_non_monotonic_description_falls_back_to_comment() -> None:
    meta = {
        "description": _desc((0, "A"), (500, "B"), (300, "C")),
        "comments": [_comment("c1", _desc(*SONGS))],
    }
    cand = choose_candidate(meta, 4000.0, SETTINGS)
    assert cand is not None
    assert (cand.source, cand.entries) == ("comments", SONGS)


def test_chapters_beat_description() -> None:
    meta = {
        "chapters": _chapters((0, "Intro"), (60, "Song A"), (400, "Song B"), (800, "Song C")),
        "description": _desc(*SONGS),
    }
    cand = choose_candidate(meta, 1100.0, SETTINGS)
    assert cand is not None
    assert cand.source == "chapters"
    assert cand.entries == [(60.0, "Song A"), (400.0, "Song B"), (800.0, "Song C")]


def test_youtubes_untitled_first_chapter_is_not_a_song() -> None:
    """A description whose first timestamp isn't 0:00 makes YouTube start the chapters with
    "<Untitled Chapter 1>": the talk before the first song, not the first song (the titles
    were all one song late)."""
    songs = ["Black Sun", "No Room In Frame", "Your Heart Is An Empty Room", "Passenger Seat"]
    starts = [7, 313, 563, 840]
    meta = {"chapters": _chapters((0, "<Untitled Chapter 1>"), *zip(starts, songs, strict=True))}
    cand = choose_candidate(meta, 1095.0, SETTINGS)
    assert cand is not None and cand.source == "chapters"
    assert [t for _, t in cand.entries] == songs
    assert cand.entries[0][0] == 7.0


def test_non_song_chapters_skipped_then_too_few_falls_back() -> None:
    meta = {
        "chapters": _chapters(
            (0, "Intro"), (60, "Song A"), (400, "Encore Break"), (500, "Song B"), (900, "Outro")
        ),
        "description": _desc(*SONGS),
    }
    cand = choose_candidate(meta, 4000.0, SETTINGS)
    assert cand is not None
    assert cand.source == "description"


def test_non_song_lines_dropped_from_description() -> None:
    text = "0:00 Intro\n1:10 Don't Stop\n5:00 crowd singing\n6:00 1979\n9:30 Tuning\n10:00 Hey Jude"
    cand = choose_candidate({"description": text}, 900.0, SETTINGS)
    assert cand is not None
    assert [s for _, s in cand.entries] == ["Don't Stop", "1979", "Hey Jude"]


def test_two_chapters_ignored() -> None:
    meta = {"chapters": _chapters((0, "Part 1"), (2000, "Part 2")), "description": _desc(*SONGS)}
    cand = choose_candidate(meta, 4000.0, SETTINGS)
    assert cand is not None
    assert cand.source == "description"


def test_comment_with_most_entries_wins() -> None:
    four = [*SONGS[:2], (1500.0, "Creep"), SONGS[2]]
    meta = {
        "description": "Thanks for watching!",
        "comments": [
            _comment("short", _desc(*SONGS), likes=900),
            _comment("chatter", "2:15 goosebumps"),
            _comment("long", _desc(*four), likes=3),
            _comment("broken", _desc((0, "A"), (900, "B"), (100, "C"), (50, "D"), (20, "E"))),
            _comment("reply", _desc(*four, (3800, "Encore")), likes=50, parent="long"),
        ],
    }
    cand = choose_candidate(meta, 4000.0, SETTINGS)
    assert cand is not None
    assert (cand.source, cand.origin, cand.entries) == ("comments", "long", four)


def test_comment_tie_broken_by_likes() -> None:
    other = [(0.0, "A"), (300.0, "B"), (3600.0, "C")]
    meta = {
        "comments": [
            _comment("few", _desc(*SONGS), likes=2),
            _comment("many", _desc(*other), likes=40),
            _comment("none", _desc(*SONGS)),
        ]
    }
    cand = choose_candidate(meta, 4000.0, SETTINGS)
    assert cand is not None
    assert cand.origin == "many"


# ---------------------------------------------------------------------------
# Title metadata
# ---------------------------------------------------------------------------

TITLES = [
    ("Radiohead - Live at Glastonbury (1997)", "Radiohead", None, "Glastonbury", None),
    (
        "Pearl Jam @ Madison Square Garden, New York 12/05/2003",
        "Pearl Jam", dt.date(2003, 5, 12), "Madison Square Garden", "New York",
    ),
    (
        "2019-05-12 Phish - Dick's Sporting Goods Park, Commerce City, CO",
        "Phish", dt.date(2019, 5, 12), "Dick's Sporting Goods Park", "Commerce City",
    ),
    ("Metallica Live in Moscow 1991 [Full Concert] HD", "Metallica", None, None, "Moscow"),
    (
        "Queen | Live at Wembley Stadium | July 12, 1986",
        "Queen", dt.date(1986, 7, 12), "Wembley Stadium", None,
    ),
    ("Foo Fighters (Live at Wembley Stadium 2008)", "Foo Fighters", None, "Wembley Stadium", None),
    ("The Example Band: Studio Session Concert", "The Example Band", None,
     "Studio Session Concert", None),
    ("The Example Band - Studio Session", "The Example Band", None, None, None),
    ("The Example Band: 12/31/1995", "The Example Band", dt.date(1995, 12, 31), None, None),
    ("Doors 8:30 pm show", None, None, None, None),
    (
        "Panic! at the Disco - Live at Lollapalooza 2009",
        "Panic! at the Disco", None, "Lollapalooza", None,
    ),
    (
        "Nirvana live at the Paramount, Seattle - 24 October 1991 (Full Show, Remastered)",
        "Nirvana", dt.date(1991, 10, 24), "the Paramount", "Seattle",
    ),
    ("Arctic Monkeys - Full Concert - Reading Festival 2014", "Arctic Monkeys", None, None, None),
    (
        "The National @ Haldern Pop, Rees 08.08.2014 [4K]",
        "The National", dt.date(2014, 8, 8), "Haldern Pop", "Rees",
    ),
    ("Daft Punk", None, None, None, None),  # a bare name is not evidence of an artist
    ("show", None, None, None, None),
    ("Phish 1997-11-22", "Phish", dt.date(1997, 11, 22), None, None),
    (
        "R.E.M. - Live at the Olympia, Dublin 2007",
        "R.E.M.", None, "the Olympia", "Dublin",
    ),
    ("The 1975 - Live at Reading Festival 2016", "The 1975", None, "Reading Festival", None),
    (
        "Sunn O))) @ Roadburn, Tilburg 20/04/2019",
        "Sunn O)))", dt.date(2019, 4, 20), "Roadburn", "Tilburg",
    ),
    (
        "The Example Band - Full Performance (Live on KEXP)",
        "The Example Band", None, "KEXP", None,
    ),
    ("The Example Band - Full Concert", "The Example Band", None, None, None),
    ("The Example Band live on Letterman 2015", "The Example Band", None, "Letterman", None),
    ("The Example Band - Live on Stage", "The Example Band", None, None, None),
]  # fmt: skip


@pytest.mark.parametrize(
    ("title", "artist", "date", "venue", "city"), TITLES, ids=[t[0][:40] for t in TITLES]
)
def test_parse_title(
    title: str, artist: str | None, date: dt.date | None, venue: str | None, city: str | None
) -> None:
    info = parse_title(title)
    assert (info.artist, info.date, info.venue, info.city) == (artist, date, venue, city)


def test_month_first_slash_date_when_unambiguous() -> None:
    assert parse_title("Band @ Club, Austin 03/25/2018").date == dt.date(2018, 3, 25)


# ---------------------------------------------------------------------------
# priors_from_source
# ---------------------------------------------------------------------------


def test_priors_complete_from_description() -> None:
    meta = {"title": "Pearl Jam @ Madison Square Garden, New York 12/05/2003",
            "description": _desc(*SONGS)}  # fmt: skip
    priors = priors_from_source(_assets(meta))
    assert priors is not None
    assert priors.source == "description"
    assert priors.complete_timestamps is True
    assert [(e.position, e.title, e.known_start_s) for e in priors.entries] == [
        (1, "Don't Stop", 0.0),
        (2, "1979", 225.0),
        (3, "Hey Jude", 3723.0),
    ]
    assert (priors.artist, priors.date, priors.venue, priors.city) == (
        "Pearl Jam", dt.date(2003, 5, 12), "Madison Square Garden", "New York",
    )  # fmt: skip


def test_blank_overrides_do_not_override() -> None:
    meta = {"title": "Pearl Jam @ Madison Square Garden, New York 12/05/2003"}
    job = Job(
        source="x",
        kind=SourceKind.youtube,
        overrides=JobOverrides.model_validate({"artist": "  ", "date": "", "venue": "Override"}),
    )
    priors = priors_from_source(_assets(meta), job, SETTINGS)
    assert priors is not None
    assert (priors.artist, priors.date, priors.venue) == (
        "Pearl Jam", dt.date(2003, 5, 12), "Override",
    )  # fmt: skip


def test_overrides_win() -> None:
    meta = {"title": "Pearl Jam @ Madison Square Garden, New York 12/05/2003",
            "tags": {"artist": "Tag Artist"}}  # fmt: skip
    job = Job(
        source="x",
        kind=SourceKind.youtube,
        overrides=JobOverrides(artist="Override", date=dt.date(2003, 5, 13)),
    )
    priors = priors_from_source(_assets(meta), job, SETTINGS)
    assert priors is not None
    assert (priors.artist, priors.date, priors.venue) == (
        "Override", dt.date(2003, 5, 13), "Madison Square Garden",
    )  # fmt: skip


def test_file_tags_beat_title() -> None:
    meta = {
        "title": "Some Upload - Live at Club",
        "tags": {"artist": "Real Band", "date": "2011-09-03"},
    }
    priors = priors_from_source(_assets(meta))
    assert priors is not None
    assert (priors.artist, priors.date, priors.venue) == ("Real Band", dt.date(2011, 9, 3), "Club")


def test_metadata_without_setlist() -> None:
    priors = priors_from_source(_assets({"title": "Radiohead - Live at Glastonbury (1997)"}))
    assert priors is not None
    assert (priors.source, priors.entries, priors.complete_timestamps) == ("none", [], False)
    assert priors.artist == "Radiohead"


def test_nothing_usable_returns_none() -> None:
    assert priors_from_source(_assets({"title": "", "description": "no setlist here"})) is None


def test_reads_ingest_file_meta_shape() -> None:
    """Chapters as produced by ingest.local.file_meta (float start/end + title)."""
    meta = {
        "title": "show",
        "description": None,
        "chapters": _chapters((0, "01. Don't Stop"), (225, "02. 1979"), (3723, "03. Hey Jude")),
        "comments": [],
        "thumbnail": None,
        "tags": {},
        "source_name": "show.flac",
    }
    priors = priors_from_source(_assets(meta))
    assert priors is not None
    assert priors.source == "chapters"
    assert [(e.known_start_s, e.title) for e in priors.entries] == SONGS


# --- setlists without timestamps -------------------------------------------------------------

SESSION_DESC = """May 2, 2021 | The host -- A lovely session, opening with "Blue Lights."

"I am a quoted lyric line"

SET LIST
"Blue Lights"
"Exception (Live)"
"Red Skies"
MUSICIANS
Somebody: vocals, guitar; Somebody Else: drums

CREDITS
Producer: Someone
"""


def test_untimed_setlist_under_a_heading() -> None:
    assert parse_setlist_block(SESSION_DESC, STRIP) == ["Blue Lights", "Exception", "Red Skies"]


@pytest.mark.parametrize(
    ("text", "titles"),
    [("Setlist:\n\n1. One\n2. Two\n\nThanks for watching", ["One", "Two"]),
     ("Track list\n- One\n- Two\nFollow us on the socials", ["One", "Two"]),
     ("Songs performed:\nOne\nhttps://example.com\nTwo", ["One"]),
     ("Setlist\n" + "x" * 90, []),
     ("The setlist was great\nOne\nTwo", []),  # no heading: prose is not a list
     ("One\nTwo\nThree", [])],
)  # fmt: skip
def test_setlist_block_boundaries(text: str, titles: list[str]) -> None:
    assert parse_setlist_block(text, STRIP) == titles


def test_untimed_setlist_becomes_priors_without_start_times() -> None:
    meta = {"title": "The Example Band - Studio Session", "description": SESSION_DESC}
    priors = priors_from_source(_assets(meta))
    assert priors is not None and priors.source == "description"
    assert not priors.complete_timestamps
    assert [(e.position, e.title, e.known_start_s) for e in priors.entries] == [
        (1, "Blue Lights", None), (2, "Exception", None), (3, "Red Skies", None),
    ]  # fmt: skip


def test_timestamps_beat_an_untimed_list() -> None:
    meta = {"description": _desc(*SONGS) + "\n\n" + SESSION_DESC}
    priors = priors_from_source(_assets(meta))
    assert priors is not None and priors.complete_timestamps


@pytest.mark.parametrize(
    ("title", "description", "date"),
    [("Band: Session", "April 24, 2019 | The host -- A fine set", dt.date(2019, 4, 24)),
     ("Band: Session", "2019-04-24\nA fine set", dt.date(2019, 4, 24)),
     ("Band: Session", "A fine set, first played on April 24, 2019.", None),  # not a dateline
     ("Band - May 1, 2020", "April 24, 2019 | The host", dt.date(2020, 5, 1)),  # title wins
     ("Band: Session", "A studio session.\n\nRecorded March 17, 2019.", dt.date(2019, 3, 17)),
     ("Band: Session", "Filmed live at the Club on 17 May 2024 by us", dt.date(2024, 5, 17)),
     ("Band: Session", "Recorded live.\nTheir album came out May 1, 2020.", None)],  # not after it
)  # fmt: skip
def test_the_description_dates_the_show(title: str, description: str, date: dt.date | None) -> None:
    priors = priors_from_source(_assets({"title": title, "description": description}))
    assert priors is not None and priors.date == date


@pytest.mark.parametrize(
    ("title", "intro"),
    [("The Example Band - Full Performance (Live on KEXP)", "Live on"),
     ("Radiohead - Live at Glastonbury (1997)", "Live at"),
     ("Nirvana live at the Paramount, Seattle - 24 October 1991", "Live at"),
     ("Pearl Jam @ Madison Square Garden, New York 12/05/2003", "Live at"),
     ("Metallica Live in Moscow 1991 [Full Concert] HD", "Live in"),
     ("The Example Band LIVE FROM The Basement", "Live from"),
     ("The Example Band: Studio Session Concert", None),  # a venue, but no intro
     ("2019-05-12 Phish - Dick's Sporting Goods Park, Commerce City, CO", None)],
)  # fmt: skip
def test_title_keeps_how_it_introduced_the_place(title: str, intro: str | None) -> None:
    assert parse_title(title).venue_intro == intro


def test_overridden_venue_keeps_the_titles_intro() -> None:
    meta = {"title": "The Example Band - Live at The Club"}
    job = Job(source="x", kind=SourceKind.youtube, overrides=JobOverrides(venue="The Hall"))
    priors = priors_from_source(_assets(meta), job)
    assert priors is not None and (priors.venue_intro, priors.venue) == ("Live at", "The Hall")
