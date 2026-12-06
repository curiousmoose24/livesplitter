"""EfficientAT ``mn10_as`` audio tagger on ONNX Runtime: the "lite" image's sound events.

EfficientAT (Schmid et al. 2023; code and weights MIT, https://github.com/fschmid56/EfficientAT)
is a MobileNetV3 trained on AudioSet: about 5 M parameters and mAP 0.471, against PANNs CNN14's
80 M and 0.438. ``docker/export_mn10.py`` exports it to ONNX at image build; this module is
its front end and runner, with NumPy and ONNX Runtime only (no PyTorch in that image).

The log-mel is EfficientAT's ``AugmentMelSTFT`` in eval mode, in NumPy: 32 kHz, pre-emphasis
0.97, a 25 ms Hann window in a 1024-point FFT every 10 ms (centered, reflect-padded), 128
Kaldi mel bands from 0 to 15 kHz, ``(log(x + 1e-5) + 4.5) / 5``. It reads the source
itself at 32 kHz: the analysis WAV (22.05 kHz) has nothing over 11 kHz, where much of
applause is. Frames are at 100 per second, as CNN14's are, so the windowing is shared.
"""

from __future__ import annotations

import functools
import logging
from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

MODEL_NAME = "efficientat_mn10_as"
ONNX_FILE = "mn10_as.onnx"
IMAGE_MODELS_DIR = Path("/opt/models")  # where the lite image puts the exported model
SAMPLE_RATE = 32000
N_FFT = 1024
WIN = 800
HOP = 320  # 10 ms: 100 frames per second
MEL_BINS = 128
FMIN, FMAX = 0.0, 15000.0  # AugmentMelSTFT: fmax = sr / 2 - fmax_aug_range / 2
PREEMPHASIS = 0.97
SILENCE = (np.log(1e-5) + 4.5) / 5.0  # the log-mel of digital silence
# mn10 was trained on 10 s clips and says nonsense on short ones (every class near 1.0 up
# to about 3 s): each ~1 s window is repeated end to end to this many frames (10 s), so it
# hears only that second, at the length it knows. Costs ~10x a bare window; worth it.
TILE_FRAMES = 1000
HOP_S = 0.2  # windows every 0.2 s (CNN14 on the GPU: 0.1 s), interpolated onto the grid

# Speech and applause are smoothed over SMOOTH_S (a median of the windows' values) before
# calibrating: one window judged alone, out of context, is jumpier than CNN14, and a single
# dip in speech split an 11 min interview into three runs of talk (KEXP). Music is not:
# smoothed or held, it hid applause between songs (Death Cab for Cutie).
SMOOTH_S = 1.0
SMOOTHED = ("speech", "applause")

# Calibration onto CNN14's scale: the cut rules' thresholds (applause 0.5 and 0.35, music
# 0.5, ...) were tuned on CNN14, which is far readier to say "applause" (mn10's 0.1 is its
# 0.64). Per signal, a rising map from mn10's value to CNN14's: quantile matching (the
# frames in mn10's top x % get CNN14's top-x % values, so as much of a show is over each
# threshold), fitted on every 0.1 s frame of the three reference shows (KEXP, two Tiny
# Desks: 34,673 frames), after the smoothing. (mn10 knots, CNN14 values), interpolated
# linearly. With it, the three shows split into exactly CNN14's tracks, every cut within
# 1.5 s of CNN14's (most within 0.5 s).
CALIBRATION_VERSION = 2
CALIBRATION: dict[str, tuple[tuple[float, ...], tuple[float, ...]]] = {
    "applause": (
        (
            0, 0.0003, 0.0004, 0.0005, 0.0006, 0.0007, 0.0008, 0.0009, 0.001, 0.0011, 0.0012,
            0.0014, 0.0016, 0.0019, 0.002, 0.0022, 0.0024, 0.0026, 0.0032, 0.0049, 0.0247, 0.0851,
            0.3061, 0.3694, 0.4336, 0.5177, 0.6307, 1,
        ),
        (
            0.0001, 0.0004, 0.0005, 0.0005, 0.0006, 0.0007, 0.0007, 0.0009, 0.0009, 0.0011,
            0.0012, 0.0014, 0.0017, 0.0024, 0.0026, 0.003, 0.0035, 0.0046, 0.0072, 0.029, 0.3407,
            0.6398, 0.7915, 0.8144, 0.8391, 0.8632, 0.8899, 0.9321,
        ),
    ),
    "speech": (
        (
            0, 0.0071, 0.0084, 0.0095, 0.0104, 0.0113, 0.0121, 0.0131, 0.0142, 0.0153, 0.0167,
            0.0186, 0.0212, 0.0261, 0.037, 0.1207, 0.3952, 0.5232, 0.6021, 0.6152, 0.6294, 0.6449,
            0.6602, 0.6763, 0.6924, 0.7118, 0.7314, 0.7607, 0.7685, 0.7765, 0.793, 0.8107, 1,
        ),
        (
            0.0092, 0.0184, 0.0211, 0.0232, 0.0252, 0.027, 0.0289, 0.0309, 0.0331, 0.0357, 0.0389,
            0.0431, 0.0503, 0.0651, 0.1087, 0.4172, 0.7897, 0.8255, 0.8429, 0.8458, 0.8484, 0.851,
            0.8536, 0.8563, 0.8592, 0.8628, 0.8664, 0.8733, 0.875, 0.8772, 0.8802, 0.8857, 0.9206,
        ),
    ),
    "music": (
        (
            0, 0.0148, 0.0229, 0.0347, 0.0546, 0.0968, 0.2275, 0.4615, 0.6105, 0.6889, 0.736,
            0.7699, 0.7936, 0.8116, 0.8264, 0.8394, 0.8512, 0.863, 0.875, 0.8776, 0.8801, 0.8828,
            0.886, 0.8897, 0.8933, 0.8981, 0.9041, 0.9123, 0.9148, 0.9177, 0.922, 0.9267, 1,
        ),
        (
            0.011, 0.0307, 0.0357, 0.0407, 0.0488, 0.0702, 0.276, 0.7716, 0.8083, 0.8254, 0.8372,
            0.8462, 0.8537, 0.8605, 0.8664, 0.872, 0.8777, 0.8838, 0.8904, 0.8918, 0.8934, 0.8949,
            0.8969, 0.8986, 0.9009, 0.9037, 0.9073, 0.9126, 0.9144, 0.9164, 0.9193, 0.924, 0.9506,
        ),
    ),
}  # fmt: skip


def calibrate(name: str, values: np.ndarray, hop_s: float) -> np.ndarray:
    """``values`` of signal ``name`` (mn10's, one per window every ``hop_s``) smoothed if it
    is one of ``SMOOTHED``, then on CNN14's scale (``CALIBRATION``)."""
    from scipy.ndimage import median_filter

    width = max(1, round(SMOOTH_S / hop_s)) | 1  # odd: centered
    if name in SMOOTHED and width > 1 and len(values):
        values = median_filter(np.asarray(values, dtype=np.float64), size=width, mode="nearest")
    x, y = CALIBRATION[name]
    return np.interp(values, x, y).astype(np.float32)


def model_path(models_dir: Path) -> Path:
    """The exported ONNX model: in the config volume's models (an override), else the image's."""
    for d in (models_dir, IMAGE_MODELS_DIR):
        if (d / ONNX_FILE).is_file():
            return d / ONNX_FILE
    raise FileNotFoundError(
        f"{ONNX_FILE} not found in {models_dir} or {IMAGE_MODELS_DIR}: the lite image exports "
        "it at build (docker/export_mn10.py)"
    )


@functools.lru_cache(maxsize=1)
def session(path: Path) -> object:
    """An ONNX Runtime session on the CPU (the model is small: no GPU needed). Kept across jobs."""
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])


@functools.cache
def mel_basis() -> np.ndarray:
    """(n_fft // 2 + 1, mels): Kaldi's triangular mel banks (torchaudio's ``get_mel_banks``,
    no VTLN), with a zero row for the Nyquist bin, as AugmentMelSTFT pads them."""

    def mel(f: np.ndarray | float) -> np.ndarray:
        return 1127.0 * np.log(1.0 + np.asarray(f, dtype=np.float64) / 700.0)

    n_bins = N_FFT // 2
    lo, hi = mel(FMIN), mel(FMAX)
    delta = (hi - lo) / (MEL_BINS + 1)
    left = lo + np.arange(MEL_BINS)[:, None] * delta
    center, right = left + delta, left + 2 * delta
    m = mel(SAMPLE_RATE / N_FFT * np.arange(n_bins))[None, :]
    up = (m - left) / (center - left)
    down = (right - m) / (right - center)
    banks = np.maximum(0.0, np.minimum(up, down))  # (mels, n_bins)
    return np.concatenate([banks, np.zeros((MEL_BINS, 1))], axis=1).T.astype(np.float32)


@functools.cache
def window() -> np.ndarray:
    """The 800-sample Hann window (symmetric, as ``hann_window(periodic=False)``), centered
    in the 1024-point frame as ``torch.stft`` pads a shorter window."""
    w = np.hanning(WIN).astype(np.float32)  # symmetric
    pad = (N_FFT - WIN) // 2
    return np.pad(w, (pad, N_FFT - WIN - pad))


def _frames(x: np.ndarray) -> np.ndarray:
    """Log-mel frames (frames, mels) for the pre-emphasized ``x``: frame j covers
    ``x[j * HOP : j * HOP + N_FFT]`` (``x`` already padded)."""
    n = (len(x) - N_FFT) // HOP + 1
    if n <= 0:
        return np.zeros((0, MEL_BINS), dtype=np.float32)
    idx = np.arange(n)[:, None] * HOP + np.arange(N_FFT)[None, :]
    spec = np.fft.rfft(x[idx] * window(), axis=1)
    power = (spec.real**2 + spec.imag**2).astype(np.float32)
    return ((np.log(power @ mel_basis() + 1e-5) + 4.5) / 5.0).astype(np.float32)


def log_mel(chunks: Iterable[np.ndarray]) -> np.ndarray:
    """(frames, mels) of the whole signal, streamed: frame j is centered on sample j·HOP of
    the pre-emphasized signal, which is one sample shorter than the input. The same as
    AugmentMelSTFT on it all at once, whatever the chunk sizes."""
    half = N_FFT // 2
    out: list[np.ndarray] = []
    prev: float | None = None  # the last raw sample (pre-emphasis spans chunks)
    buf = np.zeros(0, dtype=np.float32)
    started = False
    for chunk in _nonempty(chunks):
        x = chunk.astype(np.float32)
        if prev is not None:
            x = np.concatenate([[prev], x])
        prev = float(x[-1])
        y = x[1:] - PREEMPHASIS * x[:-1]  # conv1d with [-0.97, 1]
        if not started:  # reflect-pad the start (needs half + 1 samples: chunks are long)
            y = np.concatenate([y[1 : half + 1][::-1], y])
            started = True
        buf = np.concatenate([buf, y])
        n = (len(buf) - N_FFT) // HOP + 1
        if n > 0:
            out.append(_frames(buf[: (n - 1) * HOP + N_FFT]))
            buf = buf[n * HOP :]
    if not started:
        return np.zeros((0, MEL_BINS), dtype=np.float32)
    # reflect-pad the end: the last half samples of the signal (they are in buf, as buf
    # always keeps at least N_FFT - HOP of them), mirrored
    tail = buf[-(half + 1) : -1][::-1]
    out.append(_frames(np.concatenate([buf, tail])))
    return np.concatenate(out)


def _nonempty(chunks: Iterable[np.ndarray]) -> Iterator[np.ndarray]:
    for c in chunks:
        if len(c):
            yield c


def tag(
    sess: object, mel: np.ndarray, centers_frames: np.ndarray, width: int, batch_size: int,
    progress_step=None,
) -> np.ndarray:  # fmt: skip
    """Class probabilities (windows, 527): window k is mel frames ``[c_k, c_k + width)`` of
    ``mel`` padded with ``width // 2`` silent frames in front (and enough behind), repeated
    to ``TILE_FRAMES`` (the model's clip length)."""
    half = width // 2
    tail = max(0, int(centers_frames[-1]) + width - half - len(mel)) if len(centers_frames) else 0
    padded = np.concatenate(
        [np.full((half, MEL_BINS), SILENCE, np.float32), mel,
         np.full((tail, MEL_BINS), SILENCE, np.float32)]
    )  # fmt: skip
    offsets = np.arange(width)
    out = []
    for b in range(0, len(centers_frames), batch_size):
        idx = centers_frames[b : b + batch_size, None] + offsets  # (batch, width)
        reps = -(-TILE_FRAMES // width)  # the window, end to end, to ~10 s
        batch = np.tile(padded[idx], (1, reps, 1)).transpose(0, 2, 1)  # (batch, mels, frames)
        out.append(sess.run(["probs"], {"mel": np.ascontiguousarray(batch)})[0])
        if progress_step is not None:
            progress_step(min(b + batch_size, len(centers_frames)), len(centers_frames))
    return np.concatenate(out) if out else np.zeros((0, 527), dtype=np.float32)
