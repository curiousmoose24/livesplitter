"""Streaming the analysis audio: ffmpeg chunks and re-cutting them into windows."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from concert_splitter.ingest.tools import IngestError
from concert_splitter.signals import audio


def test_pcm_chunks_reports_ffmpeg_failure(tmp_path: Path) -> None:
    with pytest.raises(IngestError, match="ffmpeg decode"):
        list(audio.pcm_chunks(tmp_path / "missing.wav", 16000))


def test_missing_ffmpeg_is_an_ingest_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def no_ffmpeg(*_a: Any, **_kw: Any) -> None:
        raise FileNotFoundError("ffmpeg")

    monkeypatch.setattr(audio.subprocess, "Popen", no_ffmpeg)
    with pytest.raises(IngestError, match="not found"):
        list(audio.pcm_chunks(tmp_path / "a.wav", 16000))


@pytest.mark.parametrize("sizes", [[1000], [7, 300, 1, 692], [100] * 10, [999, 1]])
def test_windows_cover_every_sample_once_with_context(sizes: list[int]) -> None:
    x = np.arange(sum(sizes), dtype=np.float32)
    chunks = np.split(x, np.cumsum(sizes)[:-1])
    out = list(audio.windows(chunks, core=128, margin=20))
    assert [w.core_start for w in out] == list(range(0, 1000, 128))
    assert out[-1].core_end == 1000
    for w in out:
        np.testing.assert_array_equal(w.samples, x[w.offset : w.offset + len(w.samples)])
        assert w.offset == max(0, w.core_start - 20)
        assert w.offset + len(w.samples) == min(1000, w.core_end + 20)


def test_windows_of_nothing() -> None:
    assert list(audio.windows([], core=128, margin=20)) == []
    assert list(audio.windows([np.zeros(0, dtype=np.float32)], core=128, margin=20)) == []
