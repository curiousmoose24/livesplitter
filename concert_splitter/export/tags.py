"""Tagging the exported tracks with mutagen: FLAC / Ogg (Vorbis comments), MP3 (ID3v2.4), M4A.

Tags follow the MusicBrainz Picard mappings, which Navidrome and beets read. The release
type is ``live``, so library tools file the album as a live album.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
from pathlib import Path

from mutagen.flac import FLAC, Picture
from mutagen.id3 import APIC, COMM, ID3, TALB, TCON, TDRC, TIT2, TPE1, TPE2, TRCK, TXXX, UFID
from mutagen.mp4 import MP4, MP4Cover, MP4FreeForm
from mutagen.oggopus import OggOpus
from mutagen.oggvorbis import OggVorbis

from concert_splitter.export.cover import Cover

RELEASE_TYPE = "live"


@dataclass(frozen=True)
class TrackTags:
    artist: str
    album: str
    title: str
    track: int
    total: int
    genre: str
    comment: str
    date: str | None = None
    mbid: str | None = None  # MusicBrainz recording ID


def write_tags(path: Path, tags: TrackTags, cover: Cover | None = None) -> None:
    ext = path.suffix.lower()
    if ext == ".flac":
        _vorbis(FLAC(path), tags, cover, embed_as_block=True)
    elif ext == ".opus":
        _vorbis(OggOpus(path), tags, cover)
    elif ext == ".ogg":
        _vorbis(OggVorbis(path), tags, cover)
    elif ext == ".mp3":
        _id3(path, tags, cover)
    elif ext == ".m4a":
        _mp4(path, tags, cover)
    else:
        raise ValueError(f"no tagger for {ext} files")


def _picture(cover: Cover) -> Picture:
    pic = Picture()
    pic.type = 3  # front cover
    pic.mime = "image/jpeg"
    pic.desc = "Cover"
    pic.width = cover.width
    pic.height = cover.height
    pic.depth = 24 if cover.width else 0  # bits per pixel: JPEG is 8-bit RGB
    pic.data = cover.data
    return pic


def _vorbis(f: FLAC | OggOpus | OggVorbis, t: TrackTags, cover: Cover | None,
            embed_as_block: bool = False) -> None:  # fmt: skip
    values = {
        "ARTIST": t.artist,
        "ALBUMARTIST": t.artist,
        "ALBUM": t.album,
        "TITLE": t.title,
        "TRACKNUMBER": str(t.track),
        "TRACKTOTAL": str(t.total),
        "TOTALTRACKS": str(t.total),
        "GENRE": t.genre,
        "COMMENT": t.comment,
        "RELEASETYPE": RELEASE_TYPE,
    }
    if t.date:
        values["DATE"] = t.date
    if t.mbid:
        values["MUSICBRAINZ_TRACKID"] = t.mbid
    if f.tags is None:
        f.add_tags()
    assert f.tags is not None
    f.tags.clear()
    for key, value in values.items():
        f.tags[key] = [value]
    if cover:
        if embed_as_block:
            assert isinstance(f, FLAC)
            f.clear_pictures()
            f.add_picture(_picture(cover))
        else:  # Ogg: base64 FLAC picture block in a comment
            data = base64.b64encode(_picture(cover).write()).decode("ascii")
            f.tags["METADATA_BLOCK_PICTURE"] = [data]
    f.save()


def _id3(path: Path, t: TrackTags, cover: Cover | None) -> None:
    tags = ID3()
    tags.add(TPE1(encoding=3, text=t.artist))
    tags.add(TPE2(encoding=3, text=t.artist))
    tags.add(TALB(encoding=3, text=t.album))
    tags.add(TIT2(encoding=3, text=t.title))
    tags.add(TRCK(encoding=3, text=f"{t.track}/{t.total}"))
    tags.add(TCON(encoding=3, text=t.genre))
    tags.add(COMM(encoding=3, lang="eng", desc="", text=t.comment))
    tags.add(TXXX(encoding=3, desc="MusicBrainz Album Type", text=RELEASE_TYPE))
    tags.add(TXXX(encoding=3, desc="RELEASETYPE", text=RELEASE_TYPE))
    if t.date:
        tags.add(TDRC(encoding=3, text=t.date))
    if t.mbid:
        tags.add(UFID(owner="http://musicbrainz.org", data=t.mbid.encode("ascii")))
    if cover:
        tags.add(APIC(encoding=3, mime="image/jpeg", type=3, desc="Cover", data=cover.data))
    tags.save(path, v2_version=4)


def _freeform(value: str) -> list[MP4FreeForm]:
    return [MP4FreeForm(value.encode("utf-8"))]


def _mp4(path: Path, t: TrackTags, cover: Cover | None) -> None:
    f = MP4(path)
    if f.tags is None:
        f.add_tags()
    assert f.tags is not None
    f.tags.clear()
    f.tags["\xa9ART"] = [t.artist]
    f.tags["aART"] = [t.artist]
    f.tags["\xa9alb"] = [t.album]
    f.tags["\xa9nam"] = [t.title]
    f.tags["trkn"] = [(t.track, t.total)]
    f.tags["\xa9gen"] = [t.genre]
    f.tags["\xa9cmt"] = [t.comment]
    f.tags["----:com.apple.iTunes:MusicBrainz Album Type"] = _freeform(RELEASE_TYPE)
    f.tags["----:com.apple.iTunes:RELEASETYPE"] = _freeform(RELEASE_TYPE)
    if t.date:
        f.tags["\xa9day"] = [t.date]
    if t.mbid:
        f.tags["----:com.apple.iTunes:MusicBrainz Track Id"] = _freeform(t.mbid)
    if cover:
        f.tags["covr"] = [MP4Cover(cover.data, imageformat=MP4Cover.FORMAT_JPEG)]
    f.save()
