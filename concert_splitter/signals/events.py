"""Sound-event signals: applause / speech / music probabilities and the gap score (task 05).

CNN14 tags ~1 s windows of the analysis audio. The log-mel spectrogram is computed once
for the whole file (streamed from ffmpeg in chunks) and windows are sliced from it, so
overlapping windows don't redo the STFT and the raw audio is never held in memory.
"""

from __future__ import annotations

import functools
import logging
import math
import time
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import median_filter

from concert_splitter import progress
from concert_splitter.config import FRAME_HOP_S, Settings
from concert_splitter.models import AudioAssets, SignalSet, frame_count
from concert_splitter.signals import panns
from concert_splitter.signals.audio import pcm_chunks
from concert_splitter.signals.cache import signal_cache_key
from concert_splitter.signals.device import device_name, resolve_device

log = logging.getLogger(__name__)

CACHE_FILE = "signals_events.npz"
CACHE_VERSION = 1
MEL_FPS = panns.SAMPLE_RATE // panns.HOP  # 100 log-mel frames per second
GAP_MEDIAN_S = 1.5
SPEECH_WEIGHT = 0.5
GPU_HOP_S = FRAME_HOP_S  # one window per grid frame
CPU_HOP_S = 0.5  # ~5x fewer windows; interpolated onto the grid


def sound_event_signals(assets: AudioAssets, settings: Settings) -> SignalSet:
    """``applause``, ``speech``, ``music`` and ``gap_score`` on the shared 0.1 s grid."""
    n_frames = frame_count(assets.duration_s)
    device = resolve_device(settings.device)
    hop_s = settings.events_hop_s or (GPU_HOP_S if device == "cuda" else CPU_HOP_S)
    cache = assets.analysis_wav.parent / CACHE_FILE
    key = signal_cache_key(
        assets.analysis_wav,
        stage="events",
        version=CACHE_VERSION,
        model=settings.events_model,
        window_s=settings.events_window_s,
        hop_s=hop_s,
        # everything else that shapes the output, so changing a constant invalidates caches
        applause=sorted(panns.APPLAUSE_CLASSES.values()),
        music=sorted(panns.MUSIC_CLASSES.values()),
        speech_weight=SPEECH_WEIGHT,
        gap_median_s=GAP_MEDIAN_S,
    )
    cached = SignalSet.load_cached(cache, key)
    if cached is not None and cached.n_frames == n_frames:
        progress.step("Using the applause/speech/music tags from an earlier run")
        log.info("sound events from cache", extra={"path": str(cache)})
        return cached

    t0 = time.perf_counter()
    progress.step(f"Loading the sound-event model (PANNs CNN14) on {device}")
    model = _load(settings.config_dir / "models", device)
    progress.step("Computing the spectrogram for the sound-event model")
    chunks = progress.counted(
        pcm_chunks(assets.analysis_wav, panns.SAMPLE_RATE), round(assets.duration_s, 1), "s",
        size=len, scale=1 / panns.SAMPLE_RATE,
    )  # fmt: skip
    mel = log_mel(chunks, device)
    t_mel = time.perf_counter() - t0
    try:
        centers, probs = tag_windows(
            model,
            mel,
            n_windows=math.ceil(round(assets.duration_s / hop_s, 6)),
            window_s=settings.events_window_s,
            hop_s=hop_s,
            batch_size=settings.events_batch_size,
            device=device,
        )
    finally:
        if device == "cuda":
            # Return the allocator's cache (~2.5 GB at batch 128) so later GPU stages
            # (Whisper, Demucs) have the card; only the model itself stays resident.
            torch.cuda.empty_cache()
    signals = combine(centers, probs, n_frames)
    elapsed = time.perf_counter() - t0
    log.info(
        "sound events computed",
        extra={
            "device": device,
            "device_name": device_name(device),
            "audio_s": round(assets.duration_s, 1),
            "windows": len(centers),
            "hop_s": hop_s,
            "mel_s": round(t_mel, 2),
            "elapsed_s": round(elapsed, 2),
            "realtime_x": round(assets.duration_s / elapsed, 1) if elapsed else None,
        },
    )
    signals.save(cache, cache_key=key)
    return signals


@functools.lru_cache(maxsize=2)
def _load(models_dir: Path, device: str) -> panns.Cnn14:
    """Kept in memory across jobs (the service runs one job after another)."""
    return panns.load_model(panns.ensure_weights(models_dir), device)


def log_mel(chunks: Iterable[np.ndarray], device: str) -> torch.Tensor:
    """Log-mel frames (frames, mels) on CPU; frame j is centered on sample j·HOP.

    Equivalent to one centered STFT over the whole signal (zero-padded at the ends),
    whatever the chunk sizes.
    """
    frontend = panns.LogMel().to(device)
    half = panns.N_FFT // 2
    carry = torch.zeros(half)
    out: list[torch.Tensor] = []

    def emit(buf: torch.Tensor) -> torch.Tensor:
        n = (len(buf) - panns.N_FFT) // panns.HOP + 1 if len(buf) >= panns.N_FFT else 0
        if n > 0:
            with torch.inference_mode():
                frames = frontend(buf[: (n - 1) * panns.HOP + panns.N_FFT].to(device))
            out.append(frames.cpu())
        return buf[n * panns.HOP :]

    for chunk in chunks:
        carry = emit(torch.cat([carry, torch.tensor(chunk, dtype=torch.float32)]))
    emit(torch.cat([carry, torch.zeros(half)]))
    if not out:
        return torch.empty(0, panns.MEL_BINS)
    return torch.cat(out)


def window_starts(n_windows: int, window_s: float, hop_s: float) -> tuple[np.ndarray, int]:
    """Window centers (s) at (k + 0.5)·hop, and the window width in mel frames.

    Window k covers mel frames ``[c_k - half, c_k + half]``; in a log-mel padded with
    ``half`` silent frames in front, that is ``[c_k, c_k + width)``.
    """
    centers = (np.arange(n_windows) + 0.5) * hop_s
    half = round(window_s * MEL_FPS / 2)
    return centers, 2 * half + 1


def tag_windows(
    model: panns.Cnn14,
    mel: torch.Tensor,
    *,
    n_windows: int,
    window_s: float,
    hop_s: float,
    batch_size: int,
    device: str,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Class probabilities per window: ``applause``, ``speech``, ``music`` (n_windows,)."""
    centers, width = window_starts(n_windows, window_s, hop_s)
    half = width // 2
    starts = torch.from_numpy(np.round(centers * MEL_FPS).astype(np.int64))
    tail = max(0, int(starts[-1]) + width - half - len(mel)) if n_windows else 0
    padded = torch.cat(
        [
            torch.full((half, panns.MEL_BINS), panns.SILENCE_DB),
            mel,
            torch.full((tail, panns.MEL_BINS), panns.SILENCE_DB),
        ]
    )
    applause_ix = list(panns.APPLAUSE_CLASSES.values())
    music_ix = list(panns.MUSIC_CLASSES.values())
    offsets = torch.arange(width)
    applause, speech, music = [], [], []
    b = 0
    progress.step(f"Tagging applause, speech and music in {window_s:g} s windows ({device})")
    with torch.inference_mode():
        while b < n_windows:
            idx = starts[b : b + batch_size, None] + offsets
            try:
                probs = model(padded[idx].to(device))
            except torch.cuda.OutOfMemoryError:
                # Something else holds GPU memory: shrink the batch instead of failing.
                if batch_size == 1:
                    raise
                batch_size = max(1, batch_size // 2)
                torch.cuda.empty_cache()
                log.warning("GPU out of memory, smaller batches", extra={"batch_size": batch_size})
                continue
            applause.append(probs[:, applause_ix].amax(dim=1).cpu())
            speech.append(probs[:, panns.SPEECH].cpu())
            music.append(probs[:, music_ix].amax(dim=1).cpu())
            b += len(idx)
            progress.advance(b, n_windows, "windows")

    def cat(parts: list[torch.Tensor]) -> np.ndarray:
        return torch.cat(parts).numpy() if parts else np.zeros(0, dtype=np.float32)

    return centers, {"applause": cat(applause), "speech": cat(speech), "music": cat(music)}


def combine(centers: np.ndarray, probs: dict[str, np.ndarray], n_frames: int) -> SignalSet:
    """Interpolate window probabilities onto the frame grid and derive ``gap_score``."""
    grid = (np.arange(n_frames) + 0.5) * FRAME_HOP_S
    out = {name: np.interp(grid, centers, p).astype(np.float32) for name, p in probs.items()}
    raw_gap = np.clip(out["applause"] + SPEECH_WEIGHT * out["speech"] - out["music"], 0.0, 1.0)
    size = max(1, round(GAP_MEDIAN_S / FRAME_HOP_S))
    out["gap_score"] = median_filter(raw_gap, size=size, mode="nearest").astype(np.float32)
    return SignalSet(frame_hop_s=FRAME_HOP_S, signals=out)
