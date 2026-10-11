"""Streaming the analysis audio: ffmpeg-decoded PCM chunks, optionally with context."""

from __future__ import annotations

import subprocess
import tempfile
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from concert_splitter.ingest.tools import IngestError, decode_pcm_cmd

CHUNK_S = 60.0


def pcm_chunks(path: Path, sample_rate: int, chunk_s: float = CHUNK_S) -> Iterator[np.ndarray]:
    """Mono float32 samples of ``path`` at ``sample_rate``, decoded by ffmpeg in chunks."""
    chunk_bytes = int(chunk_s * sample_rate) * 4
    with tempfile.TemporaryFile() as err:  # a file, so a chatty stderr can't block the pipe
        try:
            proc = subprocess.Popen(
                decode_pcm_cmd(path, sample_rate), stdout=subprocess.PIPE, stderr=err
            )
        except FileNotFoundError as e:
            raise IngestError("ffmpeg not found on PATH") from e
        assert proc.stdout is not None
        try:
            while data := proc.stdout.read(chunk_bytes):
                usable = len(data) - len(data) % 4
                yield np.frombuffer(data[:usable], dtype="<f4")
        finally:
            proc.stdout.close()
            code = proc.wait()
        if code != 0:
            err.seek(0)
            msg = err.read().decode("utf-8", "replace").strip()[-2000:]
            raise IngestError(f"ffmpeg decode of {path} exited with {code}: {msg}")


@dataclass(frozen=True)
class Window:
    """``samples`` starts at absolute sample ``offset``; the core is ``[core_start, core_end)``.

    Samples outside the core are context (``margin`` on each side where the audio has
    it), so features near the core's edges see the same audio as in one long pass.
    """

    samples: np.ndarray
    offset: int
    core_start: int
    core_end: int


def windows(chunks: Iterable[np.ndarray], core: int, margin: int) -> Iterator[Window]:
    """Re-cut a stream of sample chunks into cores of ``core`` samples plus context."""
    buf = np.zeros(0, dtype=np.float32)
    buf_start = 0  # absolute index of buf[0]
    core_start = 0

    def cut(end: int) -> Window:
        lo = max(0, core_start - margin)
        return Window(buf[lo - buf_start : end + margin - buf_start], lo, core_start, end)

    for chunk in chunks:
        buf = np.concatenate([buf, chunk])
        while buf_start + len(buf) >= core_start + core + margin:
            yield cut(core_start + core)
            core_start += core
            drop = max(0, core_start - margin - buf_start)
            buf, buf_start = buf[drop:], buf_start + drop
    total = buf_start + len(buf)
    while core_start < total:
        end = min(core_start + core, total)
        yield cut(end)
        core_start = end
