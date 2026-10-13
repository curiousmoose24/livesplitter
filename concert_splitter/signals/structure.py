"""Musical-change and energy signals (task 06).

Boundaries without applause (segues, songs run together) still change the music:
harmony and timbre (``novelty``), tempo (``tempo_change``), key (``key_change``),
loudness (``rms_db``, ``energy_dip``), and sometimes there is real ``silence``.

One streaming pass over the analysis audio computes the frame features (hop 512 at
22.05 kHz); everything after works on 0.5 s blocks or the 0.1 s grid, so memory stays
linear in the show length (the self-similarity matrix is only ever built in bands).
"""

from __future__ import annotations

import logging
import math
import re
import time
from collections import deque
from collections.abc import Iterable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass

import librosa
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.ndimage import median_filter, uniform_filter1d

from concert_splitter import progress
from concert_splitter.config import FRAME_HOP_S, Settings
from concert_splitter.ingest.tools import ANALYSIS_SAMPLE_RATE, run_cmd, silencedetect_cmd
from concert_splitter.models import AudioAssets, SignalSet, frame_count
from concert_splitter.signals.audio import Window, pcm_chunks, windows
from concert_splitter.signals.cache import signal_cache_key

log = logging.getLogger(__name__)

CACHE_FILE = "signals_structure.npz"
CACHE_VERSION = 2  # 2: level_db

SR = ANALYSIS_SAMPLE_RATE
HOP = 512  # feature frames: ~43 per second
N_FFT = 2048
N_MELS = 128
N_MFCC = 20  # coefficient 0 (overall level) is dropped: loudness has its own signals
CORE_S = 60.0  # audio per feature pass, plus context on each side
MARGIN_S = 3.0  # > the longest CQT filter (~1.6 s at C1)
BLOCK_S = 0.5
_THREADS = 4  # more don't help (GIL-bound beyond ~4)

# Foote novelty: full kernel widths (half before the boundary, half after).
NOVELTY_KERNELS_S = (8.0, 30.0)
NOVELTY_PERCENTILE = 99.0  # per-scale level that maps to tanh(1) ≈ 0.76
# Tempo: one estimate per window, compared across adjacent windows.
TEMPO_WINDOW_S = 10.0
TEMPO_BPM_RANGE = (40.0, 240.0)
TEMPO_PRIOR_BPM = 120.0  # log-normal prior (1 octave std) against octave errors
TEMPO_FULL_RATIO = 1.25  # a 25% tempo change (octave errors folded out) scores 1
PULSE_RANGE = (0.1, 0.4)  # normalized autocorrelation peak: no beat → clear beat
# Key: Krumhansl-Kessler profiles correlated with the window's mean chroma.
KEY_WINDOW_S = 15.0
# Key strength = best profile correlation * chroma peakiness (std/mean), so that flat
# chroma (applause ~0.01, noise) whose small wiggles happen to correlate counts as no key.
KEY_STRENGTH_RANGE = (0.02, 0.08)
# Energy
RMS_SMOOTH_S = 0.5
DIP_MEDIAN_S = 20.0
DIP_FULL_DB = 20.0  # this far below the rolling median scores 1
SILENCE_DB = -100.0

KK_MAJOR = (6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88)
KK_MINOR = (6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17)

_BLOCK = round(BLOCK_S * SR)
_FRAME = round(FRAME_HOP_S * SR)
_FPS = SR / HOP


def structure_signals(assets: AudioAssets, settings: Settings) -> SignalSet:
    """``novelty``, ``tempo_change``, ``key_change``, ``rms_db`` (and unsmoothed ``level_db``),
    ``energy_dip``, ``silence``."""
    n_frames = frame_count(assets.duration_s)
    cache = assets.analysis_wav.parent / CACHE_FILE
    key = signal_cache_key(
        assets.analysis_wav,
        stage="structure",
        version=CACHE_VERSION,
        silence_threshold_db=settings.silence_threshold_db,
        silence_min_s=settings.silence_min_s,
        # the module constants, so changing one invalidates old caches
        params={k: v for k, v in globals().items() if k.isupper() and not k.startswith("_")},
    )
    cached = SignalSet.load_cached(cache, key)
    if cached is not None and cached.n_frames == n_frames:
        progress.step("Using the novelty/tempo/key/silence curves from an earlier run")
        log.info("structure signals from cache", extra={"path": str(cache)})
        return cached

    timings: dict[str, float] = {}
    t0 = time.perf_counter()
    progress.step("Extracting chroma, timbre (MFCC), onsets and loudness")
    chunks = progress.counted(pcm_chunks(assets.analysis_wav, SR), round(assets.duration_s, 1),
                              "s", size=len, scale=1 / SR)  # fmt: skip
    feats = extract_features(chunks)
    timings["features_s"] = time.perf_counter() - t0

    bounds = np.arange(feats.n_blocks + 1) * BLOCK_S  # block-boundary times
    grid = (np.arange(n_frames) + 0.5) * FRAME_HOP_S

    def on_grid(values: np.ndarray) -> np.ndarray:
        return np.interp(grid, bounds, values).astype(np.float32)

    t = time.perf_counter()
    progress.step("Finding where the sound changes (self-similarity novelty)")
    novelty = on_grid(multiscale_novelty(block_features(feats)))
    timings["novelty_s"] = time.perf_counter() - t
    t = time.perf_counter()
    progress.step("Finding tempo, key and loudness changes")
    tempo = on_grid(tempo_change(feats.onset, feats.n_blocks))
    key_ch = on_grid(key_change(feats.chroma_blocks()))
    power = fit_length(feats.frame_power, n_frames)
    rms_db, dip = energy(power)
    # unsmoothed, per 0.1 s frame: where a sound stops, to the frame (task 08 cuts banter there)
    level_db = np.maximum(10.0 * np.log10(np.maximum(power, 1e-30)), SILENCE_DB).astype(np.float32)
    timings["tempo_key_energy_s"] = time.perf_counter() - t
    t = time.perf_counter()
    progress.step(f"Finding silences (below {settings.silence_threshold_db:g} dB)")
    spans = detect_silence(assets, settings)
    silence = silence_mask(spans, n_frames)
    timings["silence_s"] = time.perf_counter() - t

    signals = SignalSet(
        frame_hop_s=FRAME_HOP_S,
        signals={
            "novelty": novelty,
            "tempo_change": tempo,
            "key_change": key_ch,
            "rms_db": rms_db,
            "level_db": level_db,
            "energy_dip": dip,
            "silence": silence,
        },
    )
    elapsed = time.perf_counter() - t0
    log.info(
        "structure signals computed",
        extra={
            "audio_s": round(assets.duration_s, 1),
            "blocks": feats.n_blocks,
            "silences": len(spans),
            "silent_s": round(float(silence.sum()) * FRAME_HOP_S, 1),
            **{k: round(v, 2) for k, v in timings.items()},
            "elapsed_s": round(elapsed, 2),
            "realtime_x": round(assets.duration_s / elapsed, 1) if elapsed else None,
        },
    )
    signals.save(cache, cache_key=key)
    return signals


# ---------------------------------------------------------------------------
# Feature pass
# ---------------------------------------------------------------------------


@dataclass
class Features:
    """Per-feature-frame values (frame m at sample m·HOP) and power per 0.1 s grid frame."""

    n_samples: int
    onset: np.ndarray  # (frames,)
    chroma: np.ndarray  # (frames, 12), CQT magnitude, not normalized
    mfcc: np.ndarray  # (frames, N_MFCC - 1)
    frame_power: np.ndarray  # (grid frames,), mean square of the samples

    @property
    def n_blocks(self) -> int:
        return max(1, math.ceil(self.n_samples / _BLOCK))

    def block_mean(self, x: np.ndarray) -> np.ndarray:
        """Average feature frames into 0.5 s blocks."""
        out = np.zeros((self.n_blocks, *x.shape[1:]))
        if not len(x):
            return out
        block_of = np.arange(len(x)) * HOP // _BLOCK
        starts = np.searchsorted(block_of, np.arange(self.n_blocks))
        filled = starts < len(x)
        counts = np.diff(np.append(starts[filled], len(x)))
        sums = np.add.reduceat(x.astype(np.float64), starts[filled], axis=0)
        out[filled] = sums / counts.reshape(-1, *([1] * (x.ndim - 1)))
        return out

    def chroma_blocks(self) -> np.ndarray:
        """Block chroma, each block summing to 1 (silent blocks stay 0)."""
        c = self.block_mean(self.chroma)
        total = c.sum(axis=1, keepdims=True)
        return np.divide(c, total, out=np.zeros_like(c), where=total > 1e-9)


def extract_features(chunks: Iterable[np.ndarray], workers: int = _THREADS) -> Features:
    """One pass over the audio: CQT chroma, MFCC, onset strength and frame power.

    Windows are processed by a few threads (librosa releases the GIL in its FFTs and
    filtering; ~2x faster with 4), with at most ``2·workers`` in flight.
    """
    core = HOP * round(CORE_S * SR / HOP)  # multiples of HOP keep frames on one grid
    margin = HOP * math.ceil(MARGIN_S * SR / HOP)
    results: list[_WindowFeatures] = []
    n_samples = 0
    with ThreadPoolExecutor(max(1, workers)) as pool:
        pending: deque[Future[_WindowFeatures]] = deque()
        for w in windows(chunks, core, margin):
            n_samples = w.core_end
            if not results and not pending:
                # First window on this thread: librosa's numba functions compile on first
                # use, and concurrent compiles of one function are not safe.
                results.append(_window_features(w))
                continue
            pending.append(pool.submit(_window_features, w))
            if len(pending) >= 2 * max(1, workers):
                results.append(pending.popleft().result())
        results.extend(f.result() for f in pending)
    return Features(
        n_samples=n_samples,
        onset=np.concatenate([r.onset for r in results]) if results else np.zeros(0),
        chroma=np.concatenate([r.chroma for r in results]) if results else np.zeros((0, 12)),
        mfcc=(np.concatenate([r.mfcc for r in results]) if results
              else np.zeros((0, N_MFCC - 1))),
        frame_power=_assemble_power([r.power for r in results]),
    )  # fmt: skip


@dataclass
class _WindowFeatures:
    onset: np.ndarray
    chroma: np.ndarray
    mfcc: np.ndarray
    power: tuple[int, np.ndarray, np.ndarray]


def _window_features(w: Window) -> _WindowFeatures:
    """Features of the frames that start inside the window's core."""
    y = w.samples
    if len(y) < 4 * SR:  # CQT's lowest octave needs ~3 s; pad like centered framing would
        y = np.pad(y, (0, 4 * SR - len(y)))
    first = (w.core_start - w.offset) // HOP
    last = -(-(w.core_end - w.offset) // HOP)
    mel = librosa.feature.melspectrogram(y=y, sr=SR, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS)
    log_mel = librosa.power_to_db(mel, ref=1.0, amin=1e-10, top_db=None)
    # Fixed A440 tuning: estimating it per chunk would shift chroma between chunks.
    chroma = librosa.feature.chroma_cqt(y=y, sr=SR, hop_length=HOP, norm=None, tuning=0.0)
    return _WindowFeatures(
        onset=librosa.onset.onset_strength(S=log_mel, sr=SR)[first:last],
        chroma=chroma[:, first:last].T,
        mfcc=librosa.feature.mfcc(S=log_mel, n_mfcc=N_MFCC)[1:, first:last].T,
        power=_frame_power(w.samples, w.offset, w.core_start, w.core_end),
    )


def _frame_power(
    samples: np.ndarray, offset: int, start: int, end: int
) -> tuple[int, np.ndarray, np.ndarray]:
    """Sum of squares and sample count per grid frame for samples ``[start, end)``."""
    core = samples[start - offset : end - offset].astype(np.float64)
    first = start // _FRAME
    idx = np.arange(start, end) // _FRAME - first
    return first, np.bincount(idx, weights=core * core), np.bincount(idx)


def _assemble_power(parts: list[tuple[int, np.ndarray, np.ndarray]]) -> np.ndarray:
    if not parts:
        return np.zeros(0)
    n = max(first + len(s) for first, s, _ in parts)
    sums, counts = np.zeros(n), np.zeros(n)
    for first, s, c in parts:
        sums[first : first + len(s)] += s
        counts[first : first + len(c)] += c
    return np.divide(sums, counts, out=np.zeros(n), where=counts > 0)


def fit_length(x: np.ndarray, n: int) -> np.ndarray:
    """Trim or edge-pad ``x`` to ``n`` values (decoded length vs. probed duration)."""
    if len(x) >= n:
        return x[:n]
    return np.pad(x, (0, n - len(x)), mode="edge") if len(x) else np.zeros(n)


# ---------------------------------------------------------------------------
# Novelty
# ---------------------------------------------------------------------------


def _unit_rows(x: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    return np.divide(x, norm, out=np.zeros_like(x), where=norm > 1e-9)


def block_features(feats: Features) -> np.ndarray:
    """Per-block vectors whose dot product is the mean of chroma and timbre cosines."""
    chroma = _unit_rows(feats.block_mean(feats.chroma))
    mfcc = feats.block_mean(feats.mfcc)
    std = mfcc.std(axis=0)
    mfcc = _unit_rows((mfcc - mfcc.mean(axis=0)) / np.where(std > 1e-9, std, 1.0))
    return (np.hstack([chroma, mfcc]) / math.sqrt(2)).astype(np.float32)


def checkerboard(half: int) -> np.ndarray:
    """Gaussian-tapered Foote kernel (2·half square): + within a side, - across; Σ|k| = 1."""
    x = (np.arange(2 * half) - half + 0.5) / half
    g = np.exp(-0.5 * (x / 0.5) ** 2) * np.sign(x)
    k = np.outer(g, g)
    return (k / np.abs(k).sum()).astype(np.float32)


def foote_novelty(feats: np.ndarray, half: int, batch: int = 512) -> np.ndarray:
    """Novelty at each block boundary 0..n, from banded self-similarity (no n x n matrix)."""
    n = len(feats)
    if n == 0:
        return np.zeros(1)
    padded = np.pad(feats, ((half, half), (0, 0)), mode="reflect" if n > 1 else "edge")
    win = sliding_window_view(padded, 2 * half, axis=0)  # (n + 1, d, 2·half), a view
    kernel = checkerboard(half)
    out = np.empty(n + 1)
    for s in range(0, n + 1, batch):
        w = win[s : s + batch]
        sim = np.matmul(w.transpose(0, 2, 1), w)  # (b, 2·half, 2·half)
        out[s : s + len(w)] = np.einsum("bkl,kl->b", sim, kernel)
    return out


def _robust_unit(x: np.ndarray, percentile: float) -> np.ndarray:
    """``tanh(x / level)`` with level = the percentile: 0-1, and peaks are never clipped flat."""
    x = np.maximum(x, 0.0)
    level = float(np.percentile(x, percentile)) if len(x) else 0.0
    return np.tanh(x / level) if level > 1e-9 else np.zeros_like(x)


def multiscale_novelty(feats: np.ndarray) -> np.ndarray:
    """Mean of the per-scale novelty curves, each compressed so its 99th percentile is 0.76."""
    curves = [
        _robust_unit(foote_novelty(feats, max(1, round(width / 2 / BLOCK_S))), NOVELTY_PERCENTILE)
        for width in NOVELTY_KERNELS_S
    ]
    return np.mean(curves, axis=0)


# ---------------------------------------------------------------------------
# Tempo and key: compare the window ending at each block boundary with the one starting there
# ---------------------------------------------------------------------------


def _ramp(x: np.ndarray, lo_hi: tuple[float, float]) -> np.ndarray:
    lo, hi = lo_hi
    return np.clip((x - lo) / (hi - lo), 0.0, 1.0)


def _before(values: np.ndarray, gap: int) -> tuple[np.ndarray, np.ndarray]:
    """Per boundary c, the value of the window starting at c - gap (if c ≥ gap)."""
    c = np.arange(len(values))
    ok = c >= gap
    return values[np.where(ok, c - gap, 0)], ok


def local_tempo(onset: np.ndarray, starts_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """BPM and pulse clarity (normalized autocorrelation peak) of the window at each start.

    Windows that run past the end get clarity 0.
    """
    w = round(TEMPO_WINDOW_S * _FPS)
    bpm = np.full(len(starts_s), TEMPO_PRIOR_BPM)
    clarity = np.zeros(len(starts_s))
    first = np.round(starts_s * _FPS).astype(np.int64)
    idx = np.flatnonzero(first + w <= len(onset))
    if not len(idx):
        return bpm, clarity
    lo = max(1, math.ceil(60 * _FPS / TEMPO_BPM_RANGE[1]))
    hi = min(w - 2, math.floor(60 * _FPS / TEMPO_BPM_RANGE[0]))
    lags = np.arange(lo, hi + 1, dtype=np.float64)  # only these compete (not lag 0)
    prior = np.exp(-0.5 * np.log2(60 * _FPS / lags / TEMPO_PRIOR_BPM) ** 2)
    nfft = 1 << (2 * w - 1).bit_length()
    frames = sliding_window_view(onset, w)
    for s in range(0, len(idx), 2048):
        rows = idx[s : s + 2048]
        x = frames[first[rows]]
        x = x - x.mean(axis=1, keepdims=True)
        acf = np.fft.irfft(np.abs(np.fft.rfft(x, nfft, axis=1)) ** 2, nfft, axis=1)[:, :w]
        acf = np.divide(acf, acf[:, :1], out=np.zeros_like(acf), where=acf[:, :1] > 1e-12)
        best = lo + np.argmax(acf[:, lo : hi + 1] * prior, axis=1)
        # parabolic interpolation of the peak: sub-frame lag precision
        r = np.arange(len(rows))
        a, b, c = acf[r, best - 1], acf[r, best], acf[r, best + 1]
        denom = a - 2 * b + c
        shift = np.divide(0.5 * (a - c), denom, out=np.zeros_like(b), where=np.abs(denom) > 1e-12)
        bpm[rows] = 60 * _FPS / (best + np.clip(shift, -0.5, 0.5))
        clarity[rows] = np.clip(b, 0.0, 1.0)
    return bpm, clarity


def tempo_change(onset: np.ndarray, n_blocks: int) -> np.ndarray:
    """|log tempo ratio| of the 10 s windows before and after each block boundary (0-1)."""
    gap = round(TEMPO_WINDOW_S / BLOCK_S)
    bpm, clarity = local_tempo(onset, np.arange(n_blocks + 1) * BLOCK_S)
    bpm_before, ok = _before(bpm, gap)
    clarity_before, _ = _before(clarity, gap)
    d = np.abs(np.log2(bpm / bpm_before))
    folded = np.abs(d - np.round(d))  # x2 and x1/2 are octave errors, not tempo changes
    change = np.clip(folded / math.log2(TEMPO_FULL_RATIO), 0.0, 1.0)
    confidence = _ramp(np.minimum(clarity, clarity_before), PULSE_RANGE)
    # A tempo step reads as a plateau while each window is mostly one song (~±window/2);
    # a box filter of the window's width turns it into a peak at the plateau's center.
    smooth = uniform_filter1d(np.where(ok, change * confidence, 0.0), gap, mode="constant")
    return np.clip(smooth, 0.0, 1.0)


def key_profiles() -> np.ndarray:
    """(24, 12) z-scored Krumhansl-Kessler profiles: 12 major keys, then 12 minor (C first)."""
    p = np.array([np.roll(base, k) for base in (KK_MAJOR, KK_MINOR) for k in range(12)])
    return (p - p.mean(axis=1, keepdims=True)) / p.std(axis=1, keepdims=True)


def key_correlations(chroma_blocks: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Correlation with each of the 24 keys for the window starting at each block boundary.

    Also returns the key strength and which windows are usable (inside the audio, not silent).
    """
    n = len(chroma_blocks)
    width = round(KEY_WINDOW_S / BLOCK_S)
    csum = np.vstack([np.zeros((1, 12)), np.cumsum(chroma_blocks, axis=0)])
    starts = np.arange(n + 1)
    window = csum[np.minimum(starts + width, n)] - csum[starts]
    std = window.std(axis=1, keepdims=True)
    z = np.divide(window - window.mean(axis=1, keepdims=True), std,
                  out=np.zeros_like(window), where=std > 1e-9)  # fmt: skip
    mean = window.mean(axis=1)
    ok = (starts + width <= n) & (std[:, 0] > 1e-9)
    corr = z @ key_profiles().T / 12
    peakiness = np.divide(std[:, 0], mean, out=np.zeros_like(mean), where=mean > 1e-12)
    return corr, corr.max(axis=1) * peakiness, ok


def key_change(chroma_blocks: np.ndarray) -> np.ndarray:
    """(1 - correlation) / 2 of the key vectors before and after each block boundary.

    Scaled down where either side has no clear key (applause, drums, noise).
    """
    corr, strength, ok = key_correlations(chroma_blocks)
    gap = round(KEY_WINDOW_S / BLOCK_S)
    before, has_before = _before(corr, gap)
    ok_before, _ = _before(ok, gap)
    zb = before - before.mean(axis=1, keepdims=True)
    za = corr - corr.mean(axis=1, keepdims=True)
    denom = np.linalg.norm(zb, axis=1) * np.linalg.norm(za, axis=1)
    r = np.divide((zb * za).sum(axis=1), denom, out=np.ones(len(denom)), where=denom > 1e-12)
    strength_before, _ = _before(strength, gap)
    clear = _ramp(np.minimum(strength, strength_before), KEY_STRENGTH_RANGE)
    change = (1.0 - np.clip(r, -1.0, 1.0)) / 2 * clear
    return np.where(has_before & ok_before & ok, change, 0.0)


# ---------------------------------------------------------------------------
# Energy and silence
# ---------------------------------------------------------------------------


def energy(power: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Smoothed RMS in dBFS, and its depth below the 20 s rolling median (0-1)."""
    smooth = uniform_filter1d(power, max(1, round(RMS_SMOOTH_S / FRAME_HOP_S)), mode="nearest")
    rms_db = np.maximum(10.0 * np.log10(np.maximum(smooth, 1e-30)), SILENCE_DB)
    size = 2 * round(DIP_MEDIAN_S / FRAME_HOP_S / 2) + 1
    median = median_filter(rms_db, size=size, mode="nearest")
    dip = np.clip((median - rms_db) / DIP_FULL_DB, 0.0, 1.0)
    return rms_db.astype(np.float32), dip.astype(np.float32)


_SILENCE_RE = re.compile(r"silence_(start|end):\s*(-?\d+(?:\.\d*)?(?:e[-+]?\d+)?)")


def parse_silencedetect(stderr: str, duration_s: float) -> list[tuple[float, float]]:
    """``[(start, end), ...]`` from silencedetect's log; an open silence runs to the end."""
    spans: list[tuple[float, float]] = []
    start: float | None = None
    for kind, value in _SILENCE_RE.findall(stderr):
        t = min(max(float(value), 0.0), duration_s)
        if kind == "start":
            start = t
        elif start is not None:
            if t > start:
                spans.append((start, t))
            start = None
    if start is not None and start < duration_s:
        spans.append((start, duration_s))
    return spans


def detect_silence(assets: AudioAssets, settings: Settings) -> list[tuple[float, float]]:
    cmd = silencedetect_cmd(
        assets.analysis_wav, settings.silence_threshold_db, settings.silence_min_s
    )
    return parse_silencedetect(run_cmd(cmd, progress_s=assets.duration_s).stderr, assets.duration_s)


def silence_mask(spans: list[tuple[float, float]], n_frames: int) -> np.ndarray:
    """1 for grid frames whose center lies inside a silence."""
    centers = (np.arange(n_frames) + 0.5) * FRAME_HOP_S
    mask = np.zeros(n_frames, dtype=np.float32)
    if spans:  # sorted, disjoint spans: index ranges instead of a pass per span
        starts, ends = np.array(spans, dtype=np.float64).T
        lo = np.searchsorted(centers, starts, side="left")
        hi = np.searchsorted(centers, ends, side="left")
        for a, b in zip(lo, hi, strict=True):
            mask[a:b] = 1.0
    return mask
