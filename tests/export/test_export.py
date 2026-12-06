"""Task 09: cutting, tagging, layout, cue sheet and the atomic move into the library."""

import datetime as dt
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
from mutagen import File as MutagenFile
from mutagen.flac import FLAC
from mutagen.id3 import ID3
from mutagen.mp4 import MP4

import livesplitter.export as ex
from livesplitter.config import Settings
from livesplitter.export import cut as cutmod
from livesplitter.export import layout
from livesplitter.models import (
    AudioAssets,
    Priors,
    Segment,
    SetlistEntry,
    SplitPlan,
)
from tests.synth import have_ffmpeg

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(not have_ffmpeg(), reason="ffmpeg not installed"),
]

DATE = "2024-05-17"
PRIORS = Priors(
    artist="The Band",
    date=dt.date(2024, 5, 17),
    venue="The Fillmore",
    city="San Francisco",
    entries=[
        SetlistEntry(position=1, title="Opener", mbid="11111111-1111-1111-1111-111111111111"),
        SetlistEntry(position=2, title="Second Song"),
        SetlistEntry(
            position=3, title='Closer: "Finale"', mbid="33333333-3333-3333-3333-333333333333"
        ),
    ],
    source="setlistfm",
)


def ffmpeg(*args: str) -> None:
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", *args], check=True)


def decode(path: Path, fmt: str = "s32le") -> bytes:
    return subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-map", "0:a:0", "-f", fmt, "-"],
        capture_output=True, check=True,
    ).stdout  # fmt: skip


def probe_json(path: Path, *entries: str) -> dict:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-count_packets", "-select_streams", "a:0",
         "-show_entries", ",".join(entries), "-of", "json", str(path)],
        capture_output=True, check=True, text=True,
    ).stdout  # fmt: skip
    return json.loads(out)


def source(tmp: Path, name: str, *encode: str, seconds: float = 30.0, rate: int = 44100) -> Path:
    """A stereo test signal: a different tone every 5 s, so misaligned cuts would show."""
    # commas inside a filter option are escaped; one expression per stereo channel
    tones = "+".join(f"sin(2*PI*{220 * (i + 1)}*t)*between(t\\,{5 * i}\\,{5 * i + 5})"
                     for i in range(int(seconds // 5) + 1))  # fmt: skip
    expr = f"0.4*({tones})"
    out = tmp / name
    ffmpeg("-f", "lavfi", "-i", f"aevalsrc={expr}|{expr}:s={rate}:d={seconds}",
           *encode, str(out))  # fmt: skip
    return out


def assets_for(src: Path, meta: dict | None = None) -> AudioAssets:
    decoded = len(decode(src, "f32le")) / 4 / 2  # stereo float32
    rate = int(probe_json(src, "stream=sample_rate")["streams"][0]["sample_rate"])
    return AudioAssets(
        analysis_wav=src, source_audio=src, source_codec="x",
        duration_s=decoded / rate, source_meta=meta or {"source": str(src), "title": "Show"},
    )  # fmt: skip


def plan_for(duration: float, cuts: list[float], titles: list[str], priors: Priors = PRIORS,
             kinds: list[str] | None = None) -> SplitPlan:  # fmt: skip
    bounds = [0.0, *cuts, duration]
    kinds = kinds or ["song"] * len(titles)
    segs = [
        Segment(index=i, start_s=bounds[i], end_s=bounds[i + 1], title=t, confidence=0.9,
                kind=kinds[i])  # type: ignore[arg-type]
        for i, t in enumerate(titles)
    ]  # fmt: skip
    return SplitPlan(job_id="job1", segments=segs, priors=priors)


def settings(tmp: Path, **kw: object) -> Settings:
    return Settings(output_dir=tmp / "library", **kw)  # type: ignore[arg-type]


TITLES = ["Opener", "Second Song", 'Closer: "Finale"']
CUTS = [7.3, 19.1]


# --- acceptance: FLAC is sample-identical ------------------------------------------------


@pytest.mark.parametrize(
    ("name", "encode", "rate"),
    [
        ("show.flac", ["-c:a", "flac"], 44100),
        ("show24.flac", ["-c:a", "flac", "-sample_fmt", "s32", "-bits_per_raw_sample", "24"],
         48000),
        ("show.wav.flac", ["-c:a", "flac", "-sample_fmt", "s16"], 96000),
    ],
)  # fmt: skip
def test_flac_tracks_concatenate_to_the_source_exactly(
    tmp_path: Path, name: str, encode: list[str], rate: int
) -> None:
    src = source(tmp_path, name, *encode, rate=rate)
    a = assets_for(src)
    tracks = ex.export(plan_for(a.duration_s, CUTS, TITLES), a, settings(tmp_path))
    assert [t.suffix for t in tracks] == [".flac"] * 3
    assert b"".join(decode(t) for t in tracks) == decode(src)
    src_bits = probe_json(src, "stream=bits_per_raw_sample")["streams"][0]
    for t in tracks:
        assert probe_json(t, "stream=bits_per_raw_sample")["streams"][0] == src_bits
    # each track starts at its exact sample
    lengths = [len(decode(t)) // 8 for t in tracks]  # s32 stereo
    assert np.cumsum(lengths)[:-1].tolist() == [round(c * rate) for c in CUTS]


def test_a_cut_just_before_a_decoded_frame_boundary_still_encodes(tmp_path: Path) -> None:
    """A track whose first decoded frame would be 8 samples: FLAC can't open on that."""
    src = source(tmp_path, "show.flac", "-c:a", "flac", "-frame_size", "4096")
    a = assets_for(src)
    cut = (4096 * 50 - 8) / 44100  # 8 samples before a source frame starts
    tracks = ex.export(plan_for(a.duration_s, [cut, 20.0], TITLES), a, settings(tmp_path))
    assert b"".join(decode(t) for t in tracks) == decode(src)
    assert len(decode(tracks[0])) // 8 == 4096 * 50 - 8


# --- lossy sources: stream copy ------------------------------------------------------------


LOSSY = [
    ("show.mp3", ["-c:a", "libmp3lame", "-b:a", "192k"], ".mp3", 0.03),
    ("show.m4a", ["-c:a", "aac", "-b:a", "160k"], ".m4a", 0.03),
    ("show.opus", ["-c:a", "libopus", "-b:a", "96k"], ".opus", 0.03),
    ("show.webm", ["-c:a", "libopus", "-b:a", "96k"], ".opus", 0.03),  # YouTube's format
    ("show.ogg", ["-c:a", "libvorbis"], ".ogg", 0.03),
]


@pytest.mark.parametrize(("name", "encode", "ext", "tol"), LOSSY)
def test_lossy_sources_are_copied_without_losing_a_packet(
    tmp_path: Path, name: str, encode: list[str], ext: str, tol: float
) -> None:
    src = source(tmp_path, name, *encode, rate=48000)
    a = assets_for(src)
    tracks = ex.export(plan_for(a.duration_s, CUTS, TITLES), a, settings(tmp_path))
    assert [t.suffix for t in tracks] == [ext] * 3
    packets = [int(probe_json(t, "stream=nb_read_packets")["streams"][0]["nb_read_packets"])
               for t in tracks]  # fmt: skip
    total = int(probe_json(src, "stream=nb_read_packets")["streams"][0]["nb_read_packets"])
    assert sum(packets) == total  # nothing lost, nothing doubled
    durations = [len(decode(t, "f32le")) / 8 / 48000 for t in tracks]
    for cut, end in zip(CUTS, np.cumsum(durations)[:-1], strict=True):
        assert abs(end - cut) <= tol + 0.0075  # a codec frame, plus Opus pre-skip


def test_exact_lossy_cuts_reencode_at_the_source_bitrate(tmp_path: Path) -> None:
    src = source(tmp_path, "show.mp3", "-c:a", "libmp3lame", "-b:a", "128k")
    a = assets_for(src)
    tracks = ex.export(plan_for(a.duration_s, CUTS, TITLES), a,
                       settings(tmp_path, exact_lossy_cuts=True))  # fmt: skip
    rates = {int(probe_json(t, "stream=bit_rate")["streams"][0]["bit_rate"]) for t in tracks}
    assert rates == {128000}
    # decoded length: a gapless decoder trims the encoder delay/padding (LAME header)
    durations = [len(decode(t, "f32le")) / 8 / 44100 for t in tracks]
    assert durations[0] == pytest.approx(7.3, abs=0.001)
    assert sum(durations) == pytest.approx(a.duration_s, abs=0.001)


# --- a chosen export format --------------------------------------------------------------


@pytest.mark.parametrize(
    ("fmt", "kbps", "ext", "codec", "rate"),
    [
        ("mp3", 256, ".mp3", "mp3", 44100),
        ("opus", None, ".opus", "opus", 48000),  # libopus: 44.1 kHz is resampled to 48 kHz
        ("aac", 160, ".m4a", "aac", 44100),
        ("vorbis", None, ".ogg", "vorbis", 44100),
    ],
)
def test_a_lossless_source_exports_in_the_chosen_format(
    tmp_path: Path, fmt: str, kbps: int | None, ext: str, codec: str, rate: int
) -> None:
    src = source(tmp_path, "show.flac", "-c:a", "flac")
    a = assets_for(src)
    s = settings(tmp_path, export_format=fmt, export_bitrate_kbps=kbps)
    tracks = ex.export(plan_for(a.duration_s, CUTS, TITLES), a, s)
    assert [t.suffix for t in tracks] == [ext] * 3
    for t in tracks:
        stream = probe_json(t, "stream=codec_name,sample_rate")["streams"][0]
        assert (stream["codec_name"], int(stream["sample_rate"])) == (codec, rate)
        assert _tags_of(t)["title"]  # tagged like any export
    if fmt == "mp3":  # MP3 says its bitrate; a gapless decoder trims delay and padding
        assert int(probe_json(tracks[0], "stream=bit_rate")["streams"][0]["bit_rate"]) == 256000
        durations = [len(decode(t, "f32le")) / 8 / 44100 for t in tracks]
        assert durations[0] == pytest.approx(7.3, abs=0.001)
        assert sum(durations) == pytest.approx(a.duration_s, abs=0.001)


def test_a_lossy_source_can_export_as_flac(tmp_path: Path) -> None:
    src = source(tmp_path, "show.mp3", "-c:a", "libmp3lame", "-b:a", "128k")
    a = assets_for(src)
    tracks = ex.export(plan_for(a.duration_s, CUTS, TITLES), a,
                       settings(tmp_path, export_format="flac"))  # fmt: skip
    assert [t.suffix for t in tracks] == [".flac"] * 3
    durations = [len(decode(t, "f32le")) / 8 / 44100 for t in tracks]
    assert durations[0] == pytest.approx(7.3, abs=0.001)  # sample-exact, unlike a copy


def test_the_source_format_is_cut_as_it_is(tmp_path: Path) -> None:
    src = source(tmp_path, "show.mp3", "-c:a", "libmp3lame", "-b:a", "128k")
    a = assets_for(src)
    cut = cutmod.plan_cut(src, a.duration_s, False, "mp3", 320)
    assert (cut.mode, cut.encoder) == ("copy", "copy")  # no needless re-encode at 320
    flac = source(tmp_path, "show.flac", "-c:a", "flac")
    assert cutmod.plan_cut(flac, a.duration_s, False, "flac").encoder == "flac"
    assert cutmod.plan_cut(flac, a.duration_s, False, "opus").bitrate == 128000  # default


def test_cuts_too_close_for_a_copy_fall_back_to_exact_cuts(tmp_path: Path) -> None:
    src = source(tmp_path, "show.mp3", "-c:a", "libmp3lame", "-b:a", "128k")
    a = assets_for(src)
    plan = plan_for(a.duration_s, [7.3, 7.31], TITLES)  # a 10 ms track: inside one MP3 frame
    tracks = ex.export(plan, a, settings(tmp_path))
    durations = [len(decode(t, "f32le")) / 8 / 44100 for t in tracks]
    assert durations[:2] == [pytest.approx(7.3, abs=0.001), pytest.approx(0.01, abs=0.001)]


def test_ac3_from_a_video_becomes_flac(tmp_path: Path) -> None:
    src = source(tmp_path, "source.mka", "-c:a", "ac3", "-b:a", "192k", rate=48000)
    a = assets_for(src)
    tracks = ex.export(plan_for(a.duration_s, CUTS, TITLES), a, settings(tmp_path))
    assert [t.suffix for t in tracks] == [".flac"] * 3

    # AC-3 decodes to float; FLAC keeps 24 bits of it (-144 dB), so compare at 24 bits
    def top24(raw: bytes) -> np.ndarray:
        return np.frombuffer(raw, dtype="<i4") >> 8

    np.testing.assert_array_equal(top24(b"".join(decode(t) for t in tracks)), top24(decode(src)))


def test_a_source_starting_at_a_nonzero_timestamp_cuts_on_the_decoded_timeline(
    tmp_path: Path,
) -> None:
    plain = source(tmp_path, "plain.flac", "-c:a", "flac")
    src = tmp_path / "offset.mka"
    ffmpeg("-i", str(plain), "-c", "copy", "-output_ts_offset", "2.5", str(src))
    start = float(probe_json(src, "stream=start_time")["streams"][0]["start_time"])
    assert start == pytest.approx(2.5)
    a = assets_for(src)
    tracks = ex.export(plan_for(a.duration_s, CUTS, TITLES), a, settings(tmp_path))
    assert b"".join(decode(t) for t in tracks) == decode(plain)
    assert len(decode(tracks[0])) // 8 == round(7.3 * 44100)  # not shifted by 2.5 s


def test_timestamp_gaps_switch_copy_to_sample_cuts(monkeypatch: pytest.MonkeyPatch,
                                                   tmp_path: Path) -> None:  # fmt: skip
    src = source(tmp_path, "show.mp3", "-c:a", "libmp3lame")
    a = assets_for(src)
    assert cutmod.plan_cut(src, a.duration_s, exact_lossy=False).mode == "copy"
    # the container says 40 s, the decode 30 s: timestamps jump somewhere
    assert cutmod.plan_cut(src, a.duration_s - 10, exact_lossy=False).mode == "exact"


# --- tags, cover, cue, plan.json ---------------------------------------------------------------


def _tags_of(path: Path) -> dict[str, str]:
    if path.suffix == ".mp3":
        id3 = ID3(path)
        ufid = id3.get("UFID:http://musicbrainz.org")
        return {
            "artist": str(id3["TPE1"]), "albumartist": str(id3["TPE2"]),
            "album": str(id3["TALB"]), "title": str(id3["TIT2"]), "track": str(id3["TRCK"]),
            "date": str(id3["TDRC"]), "genre": str(id3["TCON"]),
            "releasetype": str(id3["TXXX:MusicBrainz Album Type"]),
            "mbid": ufid.data.decode() if ufid else "",
            "cover": str(len(id3.getall("APIC"))),
        }  # fmt: skip
    if path.suffix == ".m4a":
        t = MP4(path).tags
        mbid = t.get("----:com.apple.iTunes:MusicBrainz Track Id")
        return {
            "artist": t["\xa9ART"][0], "albumartist": t["aART"][0], "album": t["\xa9alb"][0],
            "title": t["\xa9nam"][0], "track": "{}/{}".format(*t["trkn"][0]),
            "date": t["\xa9day"][0], "genre": t["\xa9gen"][0],
            "releasetype": bytes(t["----:com.apple.iTunes:MusicBrainz Album Type"][0]).decode(),
            "mbid": bytes(mbid[0]).decode() if mbid else "", "cover": str(len(t.get("covr", []))),
        }  # fmt: skip
    f = MutagenFile(path)
    t = f.tags
    pictures = len(f.pictures) if isinstance(f, FLAC) else len(t.get("metadata_block_picture", []))
    return {
        "artist": t["artist"][0], "albumartist": t["albumartist"][0], "album": t["album"][0],
        "title": t["title"][0], "track": f"{t['tracknumber'][0]}/{t['tracktotal'][0]}",
        "date": t["date"][0], "genre": t["genre"][0], "releasetype": t["releasetype"][0],
        "mbid": t.get("musicbrainz_trackid", [""])[0], "cover": str(pictures),
    }  # fmt: skip


@pytest.mark.parametrize(
    ("name", "encode"),
    [("show.flac", ["-c:a", "flac"]), *((n, e) for n, e, _, _ in LOSSY)],
)
def test_tags_and_cover_read_back(tmp_path: Path, name: str, encode: list[str]) -> None:
    src = source(tmp_path, name, *encode, rate=48000)
    thumb = tmp_path / "thumbnail.jpg"
    ffmpeg("-f", "lavfi", "-i", "color=c=red:s=64x64:d=1", "-frames:v", "1", str(thumb))
    a = assets_for(src, {"title": "Show", "thumbnail": str(thumb),
                         "webpage_url": "https://youtu.be/xyz"})  # fmt: skip
    tracks = ex.export(plan_for(a.duration_s, CUTS, TITLES), a, settings(tmp_path))
    album = "The Fillmore"
    got = [_tags_of(t) for t in tracks]
    for i, g in enumerate(got):
        assert g["artist"] == g["albumartist"] == "The Band"
        assert g["album"] == album
        assert g["title"] == TITLES[i]
        assert g["track"] == f"{i + 1}/3"
        assert g["date"] == DATE
        assert g["genre"] == "Live"
        assert g["releasetype"] == "live"
        assert g["cover"] == "1"
    assert [g["mbid"] for g in got] == [PRIORS.entries[0].mbid, "", PRIORS.entries[2].mbid]
    assert (tracks[0].parent / "cover.jpg").read_bytes() == thumb.read_bytes()


def test_album_folder_names_and_cue_sheet(tmp_path: Path) -> None:
    src = source(tmp_path, "show.flac", "-c:a", "flac")
    a = assets_for(src)
    plan = plan_for(a.duration_s, CUTS, TITLES)
    tracks = ex.export(plan, a, settings(tmp_path))
    folder = tmp_path / "library" / "The Band" / "2024-05-17 - The Fillmore"
    assert [t.name for t in tracks] == [
        "01 - Opener.flac", "02 - Second Song.flac", "03 - Closer_ _Finale_.flac"
    ]  # fmt: skip
    assert all(t.parent == folder for t in tracks)
    assert {p.name for p in folder.iterdir()} == {
        *(t.name for t in tracks),
        "plan.json",
        "2024-05-17 - The Fillmore.cue",
    }  # no cover without a thumbnail
    cue = (folder / "2024-05-17 - The Fillmore.cue").read_text()
    assert 'FILE "show.flac" WAVE' in cue
    assert "TRACK 03 AUDIO" in cue and "TITLE \"Closer: 'Finale'\"" in cue
    indexes = [line.split()[-1] for line in cue.splitlines() if "INDEX 01" in line]
    assert indexes == ["00:00:00", layout.cue_time(7.3), layout.cue_time(19.1)]
    assert layout.cue_time(7.3) == "00:07:23"  # 547.5 frames, rounded up (not by float noise)
    assert SplitPlan.model_validate_json((folder / "plan.json").read_text()) == plan
    assert not [p for p in folder.parent.iterdir() if p.name.startswith(".")]  # no temp left


def test_existing_album_gets_a_suffix_or_is_replaced(tmp_path: Path) -> None:
    src = source(tmp_path, "show.flac", "-c:a", "flac")
    a = assets_for(src)
    plan = plan_for(a.duration_s, CUTS, TITLES)
    first = ex.export(plan, a, settings(tmp_path))[0].parent
    second = ex.export(plan, a, settings(tmp_path))[0].parent
    assert second.name == f"{first.name} (2)"
    renamed = plan.model_copy(update={"segments": [
        s.model_copy(update={"title": f"New {s.title}"}) for s in plan.segments
    ]})  # fmt: skip
    third = ex.export(renamed, a, settings(tmp_path, overwrite=True))[0].parent
    assert third == first
    assert sorted(p.name for p in first.glob("*.flac"))[0] == "01 - New Opener.flac"
    assert not [p for p in first.parent.iterdir() if p.name.startswith(".")]


def test_a_failed_export_leaves_nothing_behind(monkeypatch: pytest.MonkeyPatch,
                                               tmp_path: Path) -> None:  # fmt: skip
    src = source(tmp_path, "show.flac", "-c:a", "flac")
    a = assets_for(src)

    def broken_tags(*_a: object, **_k: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(ex, "write_tags", broken_tags)
    with pytest.raises(OSError, match="disk full"):
        ex.export(plan_for(a.duration_s, CUTS, TITLES), a, settings(tmp_path))
    artist_dir = tmp_path / "library" / "The Band"
    assert list(artist_dir.iterdir()) == []


def test_unknown_metadata_and_unlabeled_tracks(tmp_path: Path) -> None:
    src = source(tmp_path, "show.flac", "-c:a", "flac")
    a = assets_for(src, {"source": "/input/show.flac", "title": "Some Show"})
    plan = plan_for(a.duration_s, CUTS, ["Track 01", "Banter", "Track 02"], priors=Priors(),
                    kinds=["song", "banter", "song"])  # fmt: skip
    tracks = ex.export(plan, a, settings(tmp_path))
    assert tracks[0].parent == tmp_path / "library" / "Unknown Artist" / "Some Show"
    tags = FLAC(tracks[1]).tags
    assert tags["title"] == ["Banter"] and tags["album"] == ["Some Show"]
    assert "date" not in tags and tags["comment"] == ["show.flac"]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda s: [s[0], s[2]], "not 0..n-1"),
        (lambda s: [s[0].model_copy(update={"start_s": 1.0}), *s[1:]], "starts at 1.0"),
        (lambda s: [s[0].model_copy(update={"end_s": 7.0}), *s[1:]], "not contiguous"),
        (lambda s: [*s[:2], s[2].model_copy(update={"end_s": 99.0})], "ends at 99.0"),
        (lambda s: [], "no segments"),
    ],
)
def test_broken_plans_are_refused_before_anything_is_written(
    tmp_path: Path, change, message: str
) -> None:
    src = source(tmp_path, "show.flac", "-c:a", "flac")
    a = assets_for(src)
    plan = plan_for(a.duration_s, CUTS, TITLES)
    broken = plan.model_copy(update={"segments": change(plan.segments)})
    with pytest.raises(ex.ExportError, match=message):
        ex.export(broken, a, settings(tmp_path))
    assert not (tmp_path / "library").exists()


# --- layout helpers -----------------------------------------------------------------------


def test_safe_names() -> None:
    assert layout.safe_name('AC/DC: "Live" <1979>?') == "AC_DC_ _Live_ _1979__"
    assert layout.safe_name("  ...  ") == "Untitled"
    assert layout.safe_name("..hidden.") == "hidden"
    long = layout.safe_name("é" * 300)
    assert len(long.encode()) <= layout.MAX_NAME_BYTES and long == "é" * len(long)


def test_track_numbers_pad_to_the_total() -> None:
    assert layout.track_name(5, "X", 9, ".flac") == "05 - X.flac"
    assert layout.track_name(5, "X", 120, ".flac") == "005 - X.flac"


def test_mbids_follow_the_setlist_and_survive_title_edits() -> None:
    plan = plan_for(30.0, CUTS, ["Opener", "Renamed in review", 'Closer: "Finale"'])
    assert layout.mbid_for(plan) == {0: PRIORS.entries[0].mbid, 2: PRIORS.entries[2].mbid}
    moved = plan_for(30.0, CUTS, ['Closer: "Finale"', "Banter", "Opener"],
                     kinds=["song", "banter", "song"])  # fmt: skip
    assert layout.mbid_for(moved) == {0: PRIORS.entries[2].mbid, 2: PRIORS.entries[0].mbid}


@pytest.mark.parametrize(
    ("venue", "city", "intro", "album", "folder"),
    [("KEXP", None, "Live on", "Live on KEXP", "2024-05-17 - KEXP"),
     ("The Fillmore", "SF", "Live at", "Live at The Fillmore", "2024-05-17 - The Fillmore"),
     ("Studio 4", None, "Recorded at", "Recorded at Studio 4", "2024-05-17 - Studio 4"),  # typed
     (None, "Moscow", "Live in", "Live in Moscow", "2024-05-17"),
     ("The Fillmore", "San Francisco", None, "The Fillmore", "2024-05-17 - The Fillmore"),
     (None, "Moscow", None, "Some Video", "2024-05-17"),  # a city alone, unintroduced: no title
     (None, None, "Live at", "Some Video", "2024-05-17")],
)  # fmt: skip
def test_album_title_keeps_the_intro(
    venue: str | None, city: str | None, intro: str | None, album: str, folder: str
) -> None:
    priors = Priors(artist="The Band", date=dt.date(2024, 5, 17), venue=venue, city=city,
                    venue_intro=intro)  # fmt: skip
    got = layout.Album.from_priors(priors, fallback_title="Some Video")
    assert (got.title, got.folder) == (album, folder)


# --- deleted tracks -------------------------------------------------------------------


def _deleted(plan: SplitPlan, *indexes: int) -> SplitPlan:
    segs = [s.model_copy(update={"skip": s.index in indexes}) for s in plan.segments]
    return plan.model_copy(update={"segments": segs})


@pytest.mark.parametrize(("name", "encode"), [("show.flac", ["-c:a", "flac"]), LOSSY[0][:2]])
def test_a_deleted_track_is_left_out_and_the_rest_renumbered(
    tmp_path: Path, name: str, encode: list[str]
) -> None:
    src = source(tmp_path, name, *encode, rate=48000)
    a = assets_for(src)
    full = ex.export(plan_for(a.duration_s, CUTS, TITLES), a, settings(tmp_path / "full"))
    plan = _deleted(plan_for(a.duration_s, CUTS, TITLES), 1)
    tracks = ex.export(plan, a, settings(tmp_path))
    ext = full[0].suffix
    assert [t.name for t in tracks] == [f"01 - Opener{ext}", f"02 - Closer_ _Finale_{ext}"]
    assert sorted(p.name for p in tracks[0].parent.iterdir() if p.suffix == ext) == [
        t.name for t in tracks
    ]  # no leftover of the deleted one, hidden or not
    assert [_tags_of(t)["track"] for t in tracks] == ["1/2", "2/2"]
    # the kept tracks are the same audio as in the full export
    assert decode(tracks[0]) == decode(full[0]) and decode(tracks[1]) == decode(full[2])


def test_the_cue_sheet_skips_a_deleted_track_with_a_pregap() -> None:
    plan = _deleted(plan_for(30.0, CUTS, TITLES), 1)
    cue = layout.cue_sheet(plan, layout.Album.from_priors(PRIORS), "show.flac", "Live")
    assert "Second Song" not in cue
    assert "TRACK 02 AUDIO" in cue and "TRACK 03" not in cue
    lines = [x.strip() for x in cue.splitlines() if "INDEX" in x]
    assert lines == ["INDEX 01 00:00:00", f"INDEX 00 {layout.cue_time(7.3)}",
                     f"INDEX 01 {layout.cue_time(19.1)}"]  # fmt: skip


def test_every_track_deleted_is_refused(tmp_path: Path) -> None:
    src = source(tmp_path, "show.flac", "-c:a", "flac")
    a = assets_for(src)
    plan = _deleted(plan_for(a.duration_s, CUTS, TITLES), 0, 1, 2)
    with pytest.raises(ex.ExportError, match="every track is deleted"):
        ex.export(plan, a, settings(tmp_path))
    assert not (tmp_path / "library" / "The Band").exists() or not any(
        p for p in (tmp_path / "library" / "The Band").iterdir() if not p.name.startswith(".")
    )


def test_a_deleted_track_is_not_encoded_at_all(tmp_path: Path) -> None:
    cut = cutmod.CutPlan("exact", ".flac", 0, 48000, "flac", "flac")
    outs = [tmp_path / "1.flac", None, tmp_path / "3.flac"]
    cmd = cutmod.exact_cmd(tmp_path / "show.flac", cut, [7.3, 19.1], outs)
    graph = cmd[cmd.index("-filter_complex") + 1]
    assert "asplit=2[a0][a2]" in graph and "[o1]" not in graph
    assert [c for c in cmd if c.endswith(".flac")][1:] == [str(outs[0]), str(outs[2])]
    with pytest.raises(ValueError, match="no outputs"):
        cutmod.exact_cmd(tmp_path / "show.flac", cut, [7.3], [None, None])


def test_the_cue_sheet_marks_a_deleted_ending() -> None:
    plan = _deleted(plan_for(30.0, CUTS, TITLES), 2)
    cue = layout.cue_sheet(plan, layout.Album.from_priors(PRIORS), "show.flac", "Live")
    assert cue.splitlines()[-1] == f"REM DELETED_FROM {layout.cue_time(19.1)}"
    assert "TRACK 03" not in cue


# --- the cover art choice -------------------------------------------------------------------


def _picture(path: Path, color: str, size: str) -> Path:
    ffmpeg("-f", "lavfi", "-i", f"color={color}:s={size}", "-frames:v", "1", str(path))
    return path


def _center_rgb(jpeg: Path) -> tuple[int, ...]:
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(jpeg), "-vf", "crop=2:2",
                          "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         capture_output=True, check=True).stdout  # fmt: skip
    return tuple(raw[:3])


@pytest.mark.parametrize(
    ("choice", "want"),
    [
        (None, "red"),
        ("thumbnail", "red"),
        ("thumbnail_wide", "red"),
        ("file", "blue"),
        ("album", "green"),
        ("none", None),
    ],
)
def test_the_chosen_cover_is_embedded(tmp_path: Path, choice: str | None, want: str | None) -> None:
    job = tmp_path / "work" / "job1"  # the job's work folder: next to its analysis WAV
    job.mkdir(parents=True)
    src = source(job, "show.flac", "-c:a", "flac", seconds=10)
    thumb = _picture(job / "thumbnail.jpg", "red", "64x36")
    _picture(job / f"{ex.COVER_UPLOAD}.png", "blue", "40x40")  # a square PNG: re-encoded
    _picture(job / f"{ex.COVER_ALBUM}.jpg", "0x00ff00", "50x50")
    a = assets_for(src, {"title": "Show", "thumbnail": str(thumb)})
    plan = plan_for(a.duration_s, [5.0], ["One", "Two"]).model_copy(update={"cover": choice})
    tracks = ex.export(plan, a, settings(tmp_path))
    cover = tracks[0].parent / "cover.jpg"
    assert _tags_of(tracks[0])["cover"] == ("0" if want is None else "1")
    if want is None:
        assert not cover.exists()
        return
    assert cover.read_bytes()[:2] == b"\xff\xd8"  # JPEG, whatever it was
    r, g, b = _center_rgb(cover)
    assert {"red": r, "green": g, "blue": b}[want] > 200
    w, h = _size(cover)
    assert (w, h) == ((64, 36) if choice == "thumbnail_wide" else (w, w))  # wide or square


def _size(jpeg: Path) -> tuple[int, int]:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "stream=width,height",
        "-of",
        "json",
        str(jpeg),
    ]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    stream = json.loads(raw)["streams"][0]
    return int(stream["width"]), int(stream["height"])


def test_a_chosen_cover_that_is_missing_falls_back_to_the_thumbnail(tmp_path: Path) -> None:
    job = tmp_path / "job1"
    job.mkdir()
    src = source(job, "show.flac", "-c:a", "flac", seconds=10)
    thumb = _picture(job / "thumbnail.jpg", "red", "64x36")
    a = assets_for(src, {"title": "Show", "thumbnail": str(thumb)})
    for choice in ("album", "file"):
        plan = plan_for(a.duration_s, [5.0], ["One", "Two"]).model_copy(update={"cover": choice})
        assert ex.cover_source(plan, a) == thumb
    no_thumb = assets_for(src, {"title": "Show"})
    assert ex.cover_source(plan.model_copy(update={"cover": None}), no_thumb) is None


# --- talk in songs ----------------------------------------------------------------------

TALK_CASES = json.loads(
    (Path(__file__).parents[1] / "talk_cases.json").read_text()
)  # + plan.test.mjs


KIND_CODES = {"s": "song", "b": "banter", "a": "applause"}


def _talk_plan(codes: list[str], talk: str, applause: str = "in_songs") -> SplitPlan:
    """``"s"``/``"b"``/``"a"``: song/banter/applause, ``"-"``: deleted; 10 s each."""
    segs = [
        Segment(index=i, start_s=10.0 * i, end_s=10.0 * (i + 1), title=f"T{i}", confidence=1.0,
                kind=KIND_CODES[c[0]], skip=c.endswith("-"))
        for i, c in enumerate(codes)
    ]  # fmt: skip
    return SplitPlan(job_id="j", segments=segs, priors=PRIORS, talk=talk, applause=applause)


@pytest.mark.parametrize("case", TALK_CASES, ids=[c["name"] for c in TALK_CASES])
def test_track_groups(case: dict) -> None:
    separate = [[i] for i, c in enumerate(case["segs"]) if not c.endswith("-")]
    if "groups" in case:  # both modes given
        got = layout.track_groups(_talk_plan(case["segs"], case["talk"], case["applause"]))
        assert got == case["groups"]
    else:  # talk in songs, then both as tracks of their own
        assert layout.track_groups(_talk_plan(case["segs"], "in_songs")) == case["in_songs"]
    assert layout.track_groups(_talk_plan(case["segs"], "separate", "separate")) == separate


def test_applause_in_songs_or_as_tracks_of_its_own(tmp_path: Path) -> None:
    src = source(tmp_path, "show.flac", "-c:a", "flac", seconds=30)
    a = assets_for(src)
    titles, cuts = ["One", "Applause", "Two", "Applause"], [10.0, 14.0, 26.0]
    plan = plan_for(a.duration_s, cuts, titles, kinds=["song", "applause", "song", "applause"])
    assert plan.applause == "in_songs"  # the default: in the song it follows, as before
    tracks = ex.export(plan, a, settings(tmp_path / "in"))
    assert [t.name for t in tracks] == ["01 - One.flac", "02 - Two.flac"]
    lengths = [float(probe_json(t, "format=duration")["format"]["duration"]) for t in tracks]
    assert lengths == pytest.approx([14.0, a.duration_s - 14.0], abs=0.001)
    own = plan.model_copy(update={"applause": "separate"})
    names = [t.name for t in ex.export(own, a, settings(tmp_path / "own"))]
    assert names == ["01 - One.flac", "02 - Applause.flac", "03 - Two.flac", "04 - Applause.flac"]


def test_talk_in_songs_is_exported_inside_them(tmp_path: Path) -> None:
    src = source(tmp_path, "show.flac", "-c:a", "flac", seconds=30)
    a = assets_for(src)
    titles = ["Intro", "One", "Talk", "Two", "Outro"]
    cuts = [3.0, 12.0, 15.0, 27.0]
    plan = plan_for(
        a.duration_s, cuts, titles, kinds=["banter", "song", "banter", "song", "banter"]
    )
    plan = plan.model_copy(update={"talk": "in_songs"})
    tracks = ex.export(plan, a, settings(tmp_path))
    assert [t.name for t in tracks] == ["01 - One.flac", "02 - Two.flac"]
    lengths = [float(probe_json(t, "format=duration")["format"]["duration"]) for t in tracks]
    assert lengths == pytest.approx([15.0, a.duration_s - 15.0], abs=0.001)  # gapless, all of it
    assert [_tags_of(t)["track"] for t in tracks] == ["1/2", "2/2"]
    album = tracks[0].parent
    saved = SplitPlan.model_validate_json((album / "plan.json").read_text())
    assert saved.talk == "in_songs" and len(saved.segments) == 5  # as edited: can go back
    cue = next(album.glob("*.cue")).read_text()
    assert cue.count("TRACK") == 2 and "Intro" not in cue
    assert [x.strip() for x in cue.splitlines() if "INDEX" in x] == [
        "INDEX 01 00:00:00", f"INDEX 01 {layout.cue_time(15.0)}"]  # fmt: skip


@pytest.mark.parametrize(
    ("venue", "fallback", "folder"),
    [("KEXP", "Some Video", "KEXP"),  # no date: the venue alone, no "Unknown Date"
     (None, "Some Video", "Some Video"),
     (None, None, "Live")],
)  # fmt: skip
def test_album_folder_without_a_date(venue: str | None, fallback: str | None, folder: str) -> None:
    got = layout.Album.from_priors(Priors(artist="The Band", venue=venue), fallback_title=fallback)
    assert got.folder == folder and got.date is None
