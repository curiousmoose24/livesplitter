"""Synthetic test audio: tone "songs" and helpers. No recorded audio except tests/fixtures/audio."""

from __future__ import annotations

import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np

ANALYSIS_SR = 22050
FIXTURES = Path(__file__).parent / "fixtures"


def tone_music(
    seconds: float, sr: int = ANALYSIS_SR, root_hz: float = 220.0, bpm: float = 120.0
) -> np.ndarray:
    """A chord progression of harmonic tones with a kick on every beat (tagged as music)."""
    n = int(seconds * sr)
    t = np.arange(n) / sr
    out = np.zeros(n)
    beat = 60.0 / bpm
    progression = [0, 5, 7, 3]
    kick_len = int(0.1 * sr)
    kick = np.sin(2 * np.pi * 60 * np.arange(kick_len) / sr) * np.exp(
        -np.arange(kick_len) / (0.02 * sr)
    )
    for k in range(int(np.ceil(seconds / beat))):
        s, e = int(k * beat * sr), min(int((k + 1) * beat * sr), n)
        if s >= n:
            break
        f0 = root_hz * 2 ** (progression[(k // 4) % 4] / 12)
        env = np.exp(-np.arange(e - s) / (0.4 * sr))
        for f in (f0, f0 * 1.25, f0 * 1.5):
            for h in range(1, 6):
                out[s:e] += env * np.sin(2 * np.pi * f * h * t[s:e]) / h
        m = min(kick_len, n - s)
        out[s : s + m] += 2 * kick[:m]
    return normalize(out)


def normalize(x: np.ndarray, peak: float = 0.3) -> np.ndarray:
    m = float(np.abs(x).max())
    return x * (peak / m) if m > 0 else x


def decode(path: Path, sr: int = ANALYSIS_SR) -> np.ndarray:
    """Mono float samples of an audio file (requires ffmpeg)."""
    out = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-map", "0:a:0",
         "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"],
        capture_output=True, check=True,
    ).stdout  # fmt: skip
    return np.frombuffer(out, dtype="<f4").astype(np.float64)


def applause(seconds: float | None = None, sr: int = ANALYSIS_SR) -> np.ndarray:
    """The CC0 applause clip (tests/fixtures/audio/README.md), optionally trimmed."""
    x = decode(FIXTURES / "audio" / "applause_cc0.opus", sr)
    return normalize(x if seconds is None else x[: int(seconds * sr)])


def write_wav(path: Path, x: np.ndarray, sr: int = ANALYSIS_SR) -> Path:
    """16-bit mono WAV, like the analysis WAV from ingest."""
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())
    return path


def have_ffmpeg() -> bool:
    return shutil.which("ffmpeg") is not None
