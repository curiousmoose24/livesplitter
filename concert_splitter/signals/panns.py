"""PANNs CNN14 (16 kHz) audio tagger: log-mel front end, network, and weights.

The network is a trimmed copy of ``Cnn14`` from PANNs (Kong et al., "PANNs: Large-Scale
Pretrained Audio Neural Networks for Audio Pattern Recognition", 2020; code MIT,
weights CC BY 4.0, https://zenodo.org/records/3987831). It is vendored rather than
imported from ``panns_inference``, which downloads files into ``~/panns_data`` with
``wget`` at import time.

The 16 kHz variant (mAP 0.438) is used because it runs directly on the 22.05 kHz
analysis WAV (resampled down), where the 32 kHz model would see nothing above 11 kHz.
"""

from __future__ import annotations

import hashlib
import logging
import os
from pathlib import Path

import librosa
import numpy as np
import requests
import torch
import torch.nn.functional as F
from torch import nn

from concert_splitter import progress

log = logging.getLogger(__name__)

SAMPLE_RATE = 16000
N_FFT = 512
HOP = 160  # 10 ms mel frames
MEL_BINS = 64
FMIN, FMAX = 50.0, 8000.0
N_CLASSES = 527
AMIN = 1e-10
SILENCE_DB = 10.0 * float(torch.log10(torch.tensor(AMIN)))  # log-mel of digital silence

WEIGHTS_FILE = "Cnn14_16k_mAP=0.438.pth"
WEIGHTS_URL = f"https://zenodo.org/records/3987831/files/{WEIGHTS_FILE}?download=1"
WEIGHTS_MD5 = "362fc5ff18f1d6ad2f6d464b45893f2c"
WEIGHTS_SIZE = 358668570

# AudioSet class indices (class_labels_indices.csv).
SPEECH = 0
APPLAUSE_CLASSES = {"Clapping": 63, "Cheering": 66, "Applause": 67, "Crowd": 69}
MUSIC_CLASSES = {
    "Singing": 27, "Male singing": 32, "Female singing": 33, "Music": 137,
    "Musical instrument": 138, "Guitar": 140, "Electric guitar": 141, "Bass guitar": 142,
    "Acoustic guitar": 143, "Keyboard (musical)": 152, "Piano": 153, "Organ": 155,
    "Synthesizer": 158, "Percussion": 161, "Drum kit": 162, "Drum": 164,
    "Brass instrument": 185, "Violin, fiddle": 191, "Saxophone": 197,
}  # fmt: skip


class LogMel(nn.Module):
    """Power-spectrogram log-mel, matching torchlibrosa's (hann, power 2, 10·log10)."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("window", torch.hann_window(N_FFT, periodic=True))
        mel = librosa.filters.mel(
            sr=SAMPLE_RATE, n_fft=N_FFT, n_mels=MEL_BINS, fmin=FMIN, fmax=FMAX
        )
        self.register_buffer("mel_w", torch.from_numpy(mel.T).float())  # (n_fft/2+1, mels)

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        """``audio`` (samples,), not centered → (frames, mels); frame j starts at j·HOP."""
        spec = torch.stft(
            audio, N_FFT, HOP, window=self.window, center=False, return_complex=True
        )  # (freq, frames)
        power = spec.real.square() + spec.imag.square()
        mel = power.transpose(0, 1) @ self.mel_w
        return 10.0 * torch.log10(torch.clamp(mel, min=AMIN))


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, 1, 1, bias=False)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.bn2 = nn.BatchNorm2d(out_channels)

    def forward(self, x: torch.Tensor, pool: tuple[int, int]) -> torch.Tensor:
        x = F.relu_(self.bn1(self.conv1(x)))
        x = F.relu_(self.bn2(self.conv2(x)))
        return F.avg_pool2d(x, kernel_size=pool)


class Cnn14(nn.Module):
    """CNN14 from log-mel input (inference only: no dropout, augmentation or mixup)."""

    def __init__(self) -> None:
        super().__init__()
        self.bn0 = nn.BatchNorm2d(MEL_BINS)
        widths = [1, 64, 128, 256, 512, 1024, 2048]
        for i in range(6):
            setattr(self, f"conv_block{i + 1}", ConvBlock(widths[i], widths[i + 1]))
        self.fc1 = nn.Linear(2048, 2048, bias=True)
        self.fc_audioset = nn.Linear(2048, N_CLASSES, bias=True)

    def forward(self, logmel: torch.Tensor) -> torch.Tensor:
        """``logmel`` (batch, frames, mels) → clip-wise class probabilities (batch, 527)."""
        x = logmel.unsqueeze(1)  # (B, 1, T, M)
        x = self.bn0(x.transpose(1, 3)).transpose(1, 3)
        for i in range(1, 6):
            x = getattr(self, f"conv_block{i}")(x, (2, 2))
        x = self.conv_block6(x, (1, 1))
        x = x.mean(dim=3)
        x = x.max(dim=2).values + x.mean(dim=2)
        x = F.relu_(self.fc1(x))
        return torch.sigmoid(self.fc_audioset(x))


def ensure_weights(models_dir: Path) -> Path:
    """Path to the checkpoint, downloading (and md5-checking) it on first use."""
    path = models_dir / WEIGHTS_FILE
    if path.is_file() and path.stat().st_size == WEIGHTS_SIZE:
        return path
    models_dir.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    log.info("downloading model weights", extra={"url": WEIGHTS_URL, "dst": str(path)})
    progress.step("Downloading the sound-event model, PANNs CNN14 (first run only)")
    md5 = hashlib.md5()
    try:
        with requests.get(WEIGHTS_URL, stream=True, timeout=60) as r:
            r.raise_for_status()
            with tmp.open("wb") as f:
                for chunk in progress.counted(
                    r.iter_content(chunk_size=1 << 20), WEIGHTS_SIZE, "bytes", size=len
                ):
                    f.write(chunk)
                    md5.update(chunk)
        if md5.hexdigest() != WEIGHTS_MD5:
            raise RuntimeError(f"checksum mismatch for {WEIGHTS_FILE}: {md5.hexdigest()}")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    log.info("model weights ready", extra={"path": str(path)})
    return path


def _numpy_globals() -> list[object]:
    """numpy types pickled in the checkpoint's training-sampler state (never code)."""
    from numpy import dtypes as npd
    from numpy._core.multiarray import _reconstruct

    return [
        (_reconstruct, "numpy.core.multiarray._reconstruct"),  # numpy 1 pickles
        _reconstruct,  # numpy 2 pickles (numpy._core)
        np.ndarray,
        (np.dtype, "numpy.dtype"),
        *(getattr(npd, n) for n in ("Int64DType", "Int32DType", "Float64DType",
                                     "Float32DType", "BoolDType")),
    ]  # fmt: skip


def load_model(weights: Path, device: str) -> Cnn14:
    # weights_only stays on (no arbitrary unpickling); only plain numpy arrays are allowed.
    with torch.serialization.safe_globals(_numpy_globals()):
        checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    state = checkpoint.get("model", checkpoint)
    # The front end is recomputed here (LogMel); drop torchlibrosa's frozen STFT/mel buffers.
    state = {
        k: v
        for k, v in state.items()
        if not k.startswith(("spectrogram_extractor.", "logmel_extractor."))
    }
    model = Cnn14()
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()
