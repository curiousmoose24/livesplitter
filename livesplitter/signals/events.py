"""Sound-event signals: applause / speech / music probabilities and the gap score (task 05).

The tagger is ``settings.events_model``: PANNs CNN14 on PyTorch (the image's default), or
EfficientAT mn10 on ONNX Runtime (``efficientat``; the "lite" image, without PyTorch).
Both give AudioSet's classes at 100 log-mel frames per second, so the windows are the same.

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
from typing import TYPE_CHECKING

import numpy as np
from scipy.ndimage import median_filter

from livesplitter import progress
from livesplitter.config import FRAME_HOP_S, Settings
from livesplitter.models import AudioAssets, SignalSet, frame_count
from livesplitter.signals import audioset, efficientat
from livesplitter.signals.audio import pcm_chunks
from livesplitter.signals.cache import signal_cache_key
from livesplitter.signals.device import device_name, resolve_device

if TYPE_CHECKING:  # the CNN14 path only: the lite image has no PyTorch
    import torch

    from livesplitter.signals import panns

log = logging.getLogger(__name__)

CACHE_FILE = "signals_events.npz"
CACHE_VERSION = 1
MEL_FPS = (
    100  # log-mel frames per second: CNN14 (16 kHz, hop 160) and EfficientAT (32 kHz, hop 320)
)
GAP_MEDIAN_S = 1.5
SPEECH_WEIGHT = 0.5
GPU_HOP_S = FRAME_HOP_S  # one window per grid frame
CPU_HOP_S = 0.5  # ~5x fewer windows; interpolated onto the grid


def sound_event_signals(assets: AudioAssets, settings: Settings) -> SignalSet:
    """``applause``, ``speech``, ``music`` and ``gap_score`` on the shared 0.1 s grid."""
    n_frames = frame_count(assets.duration_s)
    lite = settings.events_model == efficientat.MODEL_NAME
    device = "cpu" if lite else resolve_device(settings.device)  # EfficientAT: on the CPU
    default_hop = efficientat.HOP_S if lite else GPU_HOP_S if device == "cuda" else CPU_HOP_S
    hop_s = settings.events_hop_s or default_hop
    cache = assets.analysis_wav.parent / CACHE_FILE
    key = signal_cache_key(
        assets.analysis_wav,
        stage="events",
        version=CACHE_VERSION,
        model=settings.events_model,
        window_s=settings.events_window_s,
        hop_s=hop_s,
        # everything else that shapes the output, so changing a constant invalidates caches
        applause=sorted(audioset.APPLAUSE_CLASSES.values()),
        music=sorted(audioset.MUSIC_CLASSES.values()),
        speech_weight=SPEECH_WEIGHT,
        gap_median_s=GAP_MEDIAN_S,
        **({"calibration": efficientat.CALIBRATION_VERSION} if lite else {}),
    )
    cached = SignalSet.load_cached(cache, key)
    if cached is not None and cached.n_frames == n_frames:
        progress.step("Using the applause/speech/music tags from an earlier run")
        log.info("sound events from cache", extra={"path": str(cache)})
        return cached

    if lite:
        signals = _efficientat_signals(assets, settings, hop_s, n_frames)
        signals.save(cache, cache_key=key)
        return signals

    import torch

    from livesplitter.signals import panns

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


def _efficientat_signals(
    assets: AudioAssets, settings: Settings, hop_s: float, n_frames: int
) -> SignalSet:
    """EfficientAT mn10 on ONNX Runtime, from the source decoded at 32 kHz (the analysis
    WAV stops at 11 kHz, below much of applause; the source is on hand, cut from later)."""
    t0 = time.perf_counter()
    path = efficientat.model_path(settings.config_dir / "models")
    progress.step("Loading the sound-event model (EfficientAT mn10, ONNX) on cpu")
    sess = efficientat.session(path)
    src = assets.source_audio if assets.source_audio.is_file() else assets.analysis_wav
    progress.step("Computing the spectrogram for the sound-event model")
    chunks = progress.counted(
        pcm_chunks(src, efficientat.SAMPLE_RATE), round(assets.duration_s, 1), "s",
        size=len, scale=1 / efficientat.SAMPLE_RATE,
    )  # fmt: skip
    mel = efficientat.log_mel(chunks)
    t_mel = time.perf_counter() - t0
    n_windows = math.ceil(round(assets.duration_s / hop_s, 6))
    centers, width = window_starts(n_windows, settings.events_window_s, hop_s)
    starts = np.round(centers * MEL_FPS).astype(np.int64)
    progress.step(
        f"Tagging applause, speech and music in {settings.events_window_s:g} s windows (cpu)"
    )
    probs = efficientat.tag(
        sess, mel, starts, width, settings.events_batch_size,
        lambda done, total: progress.advance(done, total, "windows"),
    )  # fmt: skip
    raw = {
        "applause": probs[:, list(audioset.APPLAUSE_CLASSES.values())].max(axis=1),
        "speech": probs[:, audioset.SPEECH],
        "music": probs[:, list(audioset.MUSIC_CLASSES.values())].max(axis=1),
    }
    # on CNN14's scale, which the cut rules' thresholds were tuned on
    signals = combine(
        centers, {k: efficientat.calibrate(k, v, hop_s) for k, v in raw.items()}, n_frames
    )
    elapsed = time.perf_counter() - t0
    log.info(
        "sound events computed",
        extra={"model": efficientat.MODEL_NAME, "device": "cpu", "source": str(src),
               "audio_s": round(assets.duration_s, 1), "windows": len(centers), "hop_s": hop_s,
               "mel_s": round(t_mel, 2), "elapsed_s": round(elapsed, 2),
               "realtime_x": round(assets.duration_s / elapsed, 1) if elapsed else None},
    )  # fmt: skip
    return signals


@functools.lru_cache(maxsize=2)
def _load(models_dir: Path, device: str) -> panns.Cnn14:
    """Kept in memory across jobs (the service runs one job after another)."""
    from livesplitter.signals import panns

    return panns.load_model(panns.ensure_weights(models_dir), device)


def log_mel(chunks: Iterable[np.ndarray], device: str) -> torch.Tensor:
    """Log-mel frames (frames, mels) on CPU; frame j is centered on sample j·HOP.

    Equivalent to one centered STFT over the whole signal (zero-padded at the ends),
    whatever the chunk sizes.
    """
    import torch

    from livesplitter.signals import panns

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
    import torch

    from livesplitter.signals import panns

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
    applause_ix = list(audioset.APPLAUSE_CLASSES.values())
    music_ix = list(audioset.MUSIC_CLASSES.values())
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
            speech.append(probs[:, audioset.SPEECH].cpu())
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
