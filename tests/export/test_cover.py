"""Album art from the thumbnail: black bars trimmed, padded to a square, or left wide
(synthetic images)."""

import subprocess
from pathlib import Path

import numpy as np
import pytest
from mutagen.flac import FLAC

from livesplitter.export.cover import Crop, make_cover, picture_area, square_cover
from livesplitter.export.tags import TrackTags, write_tags
from tests.synth import have_ffmpeg

needs_ffmpeg = pytest.mark.skipif(not have_ffmpeg(), reason="ffmpeg not installed")


def ffmpeg(*args: str) -> None:
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", *args], check=True)


def image(path: Path, lavfi: str) -> Path:
    ffmpeg("-f", "lavfi", "-i", lavfi, "-frames:v", "1", "-q:v", "2", str(path))
    return path


def gray(path: Path, width: int | None = None) -> np.ndarray:
    raw = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-f", "rawvideo",
         "-pix_fmt", "gray", "-"], capture_output=True, check=True,
    ).stdout  # fmt: skip
    width = width or int(len(raw) ** 0.5)  # default: square
    return np.frombuffer(raw, dtype=np.uint8).reshape(-1, width)


def picture(h: int, w: int) -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.integers(60, 255, size=(h, w), dtype=np.uint8)


def test_symmetric_bars_are_trimmed() -> None:
    g = picture(90, 160)
    g[:, :20] = g[:, -21:] = 3  # pillarbox, JPEG-ish uneven by one pixel
    g[:5] = g[-5:] = 0  # and letterbox
    assert picture_area(g) == Crop(x=20, y=5, width=119, height=80)


def test_dark_edges_that_are_not_bars_are_kept() -> None:
    one_side = picture(90, 160)
    one_side[:, :30] = 0  # a dark corner of the stage
    assert picture_area(one_side) == Crop(0, 0, 160, 90)
    uneven = picture(90, 160)
    uneven[:, :10] = uneven[:, -40:] = 0
    assert picture_area(uneven) == Crop(0, 0, 160, 90)
    mostly_dark = picture(90, 160)
    mostly_dark[:, :45] = mostly_dark[:, -45:] = 0  # bars would leave less than half
    assert picture_area(mostly_dark) == Crop(0, 0, 160, 90)
    black = np.zeros((90, 160), dtype=np.uint8)
    assert picture_area(black) == Crop(0, 0, 160, 90)
    specks = picture(90, 160)
    specks[:, :20] = specks[:, -20:] = 0
    specks[::3, 5] = specks[::3, -6] = 255  # a third of the column is bright: not a bar
    assert picture_area(specks) == Crop(x=5, y=0, width=150, height=90)


@needs_ffmpeg
def test_pillarboxed_thumbnail_becomes_a_padded_square(tmp_path: Path) -> None:
    thumb = image(tmp_path / "thumbnail.jpg", "color=c=white:s=120x90,pad=160:90:20:0:black")
    cover = square_cover(thumb)
    assert (cover.width, cover.height) == (120, 120)
    out = tmp_path / "cover.jpg"
    out.write_bytes(cover.data)
    g = gray(out)
    assert g.shape == (120, 120)
    assert g[:12].max() < 40 and g[-12:].max() < 40  # bands above and below
    assert g[20:100, 5:115].min() > 200  # the whole picture, side to side


@needs_ffmpeg
def test_wide_keeps_its_shape_and_loses_only_its_bars(tmp_path: Path) -> None:
    letterboxed = image(tmp_path / "thumbnail.jpg", "color=c=white:s=160x70,pad=160:90:0:10:black")
    cover = make_cover(letterboxed, square=False)
    assert (cover.width, cover.height) == (160, 70)
    out = tmp_path / "cover.jpg"
    out.write_bytes(cover.data)
    g = gray(out, width=160)
    assert g.shape == (70, 160)
    assert g[3:-3, 3:-3].min() > 200  # no bands: the picture edge to edge
    plain = image(tmp_path / "plain.jpg", "color=c=red:s=160x90")
    assert make_cover(plain, square=False).data == plain.read_bytes()  # nothing to trim


@needs_ffmpeg
def test_square_thumbnail_is_kept_as_is(tmp_path: Path) -> None:
    thumb = image(tmp_path / "thumbnail.jpg", "color=c=red:s=64x64")
    cover = square_cover(thumb)
    assert cover.data == thumb.read_bytes()
    assert (cover.width, cover.height) == (64, 64)


def test_unreadable_image_is_used_as_is(tmp_path: Path) -> None:
    thumb = tmp_path / "thumbnail.jpg"
    thumb.write_bytes(b"not a jpeg")
    cover = square_cover(thumb)
    assert (cover.data, cover.width, cover.height) == (b"not a jpeg", 0, 0)


@needs_ffmpeg
def test_flac_picture_carries_its_size(tmp_path: Path) -> None:
    track = tmp_path / "t.flac"
    ffmpeg("-f", "lavfi", "-i", "sine=d=1", "-c:a", "flac", str(track))
    cover = square_cover(image(tmp_path / "thumbnail.jpg", "color=c=blue:s=160x90"))
    tags = TrackTags(artist="A", album="B", title="C", track=1, total=1, genre="Live",
                     comment="")  # fmt: skip
    write_tags(track, tags, cover)
    pic = FLAC(track).pictures[0]
    assert (pic.width, pic.height, pic.depth, pic.type) == (160, 160, 24, 3)
