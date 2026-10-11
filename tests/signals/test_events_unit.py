"""Task 05 plumbing: log-mel streaming, window indexing, signal math, device, cache, weights.

No model weights needed: a fake model stands in for CNN14.
"""

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from torch import nn

from concert_splitter.config import Settings
from concert_splitter.ingest.tools import IngestError
from concert_splitter.models import AudioAssets, frame_count
from concert_splitter.signals import device as dev
from concert_splitter.signals import events, panns
from tests.synth import have_ffmpeg, tone_music, write_wav

# --- log-mel -------------------------------------------------------------------------


def test_log_mel_is_independent_of_chunking() -> None:
    rng = np.random.default_rng(0)
    audio = rng.standard_normal(16000 * 3 + 123).astype(np.float32)
    whole = events.log_mel([audio], "cpu")
    cuts = np.sort(rng.choice(np.arange(1, len(audio)), size=7, replace=False))
    chunked = events.log_mel(np.split(audio, cuts), "cpu")
    assert whole.shape == (len(audio) // panns.HOP + 1, panns.MEL_BINS)
    torch.testing.assert_close(chunked, whole, rtol=1e-4, atol=1e-3)


def test_log_mel_matches_one_centered_stft() -> None:
    audio = np.random.default_rng(1).standard_normal(16000).astype(np.float32)
    half = panns.N_FFT // 2
    padded = torch.cat([torch.zeros(half), torch.from_numpy(audio), torch.zeros(half)])
    with torch.inference_mode():
        want = panns.LogMel()(padded)
    torch.testing.assert_close(events.log_mel([audio], "cpu"), want, rtol=1e-4, atol=1e-3)


def test_log_mel_of_silence_and_empty() -> None:
    mel = events.log_mel([np.zeros(1600, dtype=np.float32)], "cpu")
    assert torch.all(mel == panns.SILENCE_DB)
    assert events.log_mel([], "cpu").shape == (1, panns.MEL_BINS)  # padding alone: one frame


# --- windows -------------------------------------------------------------------------


class CenterFrameModel(nn.Module):
    """Reports each window's center mel frame value as "Applause", nothing else."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.zeros(x.shape[0], panns.N_CLASSES)
        for ix in panns.APPLAUSE_CLASSES.values():  # all of them: the signal is their max
            out[:, ix] = x[:, x.shape[1] // 2, 0]
        out[:, panns.SPEECH] = x[:, 0, 0]  # first frame of the window
        return out


def _indexed_mel(n_frames: int) -> torch.Tensor:
    """Mel frame j holds the value j, so the model output reveals which frames it saw."""
    return torch.arange(n_frames, dtype=torch.float32)[:, None].expand(n_frames, panns.MEL_BINS)


@pytest.mark.parametrize(("hop_s", "batch_size"), [(0.1, 7), (0.5, 64)])
def test_windows_are_centered_on_their_times(hop_s: float, batch_size: int) -> None:
    seconds = 30
    mel = _indexed_mel(seconds * 100 + 1)
    n = int(seconds / hop_s)
    centers, probs = events.tag_windows(
        CenterFrameModel(), mel, n_windows=n, window_s=1.0, hop_s=hop_s,
        batch_size=batch_size, device="cpu",
    )  # fmt: skip
    np.testing.assert_allclose(centers, (np.arange(n) + 0.5) * hop_s)
    np.testing.assert_allclose(probs["applause"], np.round(centers * 100), atol=1e-4)
    # window = 101 frames: first frame is 50 before the center, or padding near t=0
    first = probs["speech"]
    assert first[0] == pytest.approx(panns.SILENCE_DB)
    k = n // 2
    assert first[k] == pytest.approx(round(centers[k] * 100) - 50)


def test_last_window_past_the_end_is_padded() -> None:
    mel = _indexed_mel(201)  # 2 s
    _, probs = events.tag_windows(
        CenterFrameModel(), mel, n_windows=25, window_s=1.0, hop_s=0.1,
        batch_size=8, device="cpu",
    )  # fmt: skip
    assert len(probs["applause"]) == 25
    assert probs["applause"][-1] == pytest.approx(panns.SILENCE_DB)  # center 2.45 s > end


def test_window_width() -> None:
    _, width = events.window_starts(3, 1.0, 0.1)
    assert width == 101  # 1 s of 10 ms frames, centered


# --- combine -------------------------------------------------------------------------


def test_combine_formula_interpolation_and_smoothing() -> None:
    hop = 0.5
    centers = (np.arange(20) + 0.5) * hop  # 10 s
    applause = np.zeros(20)
    applause[8:14] = 0.9  # 4.0-7.0 s
    speech = np.full(20, 0.4)
    music = np.full(20, 0.8)
    music[8:14] = 0.1
    ss = events.combine(centers, {"applause": applause, "speech": speech, "music": music}, 100)
    assert set(ss.signals) == {"applause", "speech", "music", "gap_score"}
    assert ss.n_frames == 100
    g = ss["gap_score"]
    assert g[:30].max() == 0.0  # music wins outside the gap (clipped at 0)
    assert g[50:65].min() == pytest.approx(min(1.0, 0.9 + 0.5 * 0.4 - 0.1))
    assert g.max() <= 1.0


def test_gap_score_median_removes_short_spikes() -> None:
    centers = (np.arange(100) + 0.5) * 0.1
    applause = np.zeros(100)
    applause[50:53] = 1.0  # 0.3 s blip: shorter than half the 1.5 s median window
    zeros = np.zeros(100)
    ss = events.combine(centers, {"applause": applause, "speech": zeros, "music": zeros}, 100)
    assert ss["applause"].max() == 1.0
    assert ss["gap_score"].max() == 0.0


# --- device --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("available", "cap", "archs", "usable"),
    [
        (True, (6, 1), ["sm_50", "sm_60", "sm_70"], True),  # GTX 1080 on a cu126 build
        (True, (6, 1), ["sm_70", "sm_80", "sm_90"], False),  # Pascal dropped
        (True, (6, 1), ["sm_75", "compute_60"], True),  # PTX JIT
        (True, (8, 6), ["sm_80", "sm_90a"], True),
        (True, (6, 0), ["sm_61"], False),  # newer minor doesn't run on older
        (False, (0, 0), [], False),
    ],
)
def test_cuda_problem(
    available: bool, cap: tuple[int, int], archs: list[str], usable: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:  # fmt: skip
    monkeypatch.setattr(torch.cuda, "is_available", lambda: available)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: cap)
    monkeypatch.setattr(torch.cuda, "get_arch_list", lambda: archs)
    assert (dev.cuda_problem() is None) is usable


@pytest.mark.parametrize(
    ("pref", "problem", "want"),
    [("cpu", None, "cpu"), ("auto", None, "cuda"), ("auto", "no GPU", "cpu"),
     ("cuda", "no GPU", "cpu"), ("cuda", None, "cuda")],
)  # fmt: skip
def test_resolve_device(
    pref: Any, problem: str | None, want: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(dev, "cuda_problem", lambda: problem)
    assert dev.resolve_device(pref) == want


# --- end to end with a fake model, and the cache ------------------------------------


class ConstModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        out = torch.zeros(x.shape[0], panns.N_CLASSES)
        out[:, panns.MUSIC_CLASSES["Music"]] = 0.7
        return out


@pytest.fixture
def assets(tmp_path: Path) -> AudioAssets:
    job = tmp_path / "work" / "job1"
    job.mkdir(parents=True)
    wav = write_wav(job / "analysis.wav", tone_music(4.05))
    return AudioAssets(
        analysis_wav=wav, source_audio=wav, source_codec="pcm_s16le", duration_s=4.05
    )


@pytest.mark.skipif(not have_ffmpeg(), reason="ffmpeg not installed")
def test_sound_event_signals_with_cache(
    assets: AudioAssets, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = ConstModel()
    monkeypatch.setattr(events, "_load", lambda *_a: model)
    settings = Settings(config_dir=tmp_path / "config", device="cpu", events_hop_s=0.1)

    ss = events.sound_event_signals(assets, settings)
    assert ss.n_frames == frame_count(4.05) == 41
    assert set(ss.signals) == {"applause", "speech", "music", "gap_score"}
    np.testing.assert_allclose(ss["music"], 0.7, atol=1e-6)
    assert (assets.analysis_wav.parent / events.CACHE_FILE).is_file()
    calls = model.calls

    assert events.sound_event_signals(assets, settings) == ss
    assert model.calls == calls  # served from cache

    events.sound_event_signals(assets, settings.model_copy(update={"events_window_s": 2.0}))
    assert model.calls > calls  # different parameters → recomputed


@pytest.mark.skipif(not have_ffmpeg(), reason="ffmpeg not installed")
def test_cpu_uses_coarser_hop_by_default(
    assets: AudioAssets, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, Any] = {}
    real = events.tag_windows

    def spy(*a: Any, **kw: Any) -> Any:
        seen.update(kw)
        return real(*a, **kw)

    monkeypatch.setattr(events, "_load", lambda *_a: ConstModel())
    monkeypatch.setattr(events, "tag_windows", spy)
    events.sound_event_signals(assets, Settings(config_dir=tmp_path, device="cpu"))
    assert seen["hop_s"] == events.CPU_HOP_S


def test_pcm_chunks_reports_ffmpeg_failure(tmp_path: Path) -> None:
    with pytest.raises(IngestError, match="ffmpeg decode"):
        list(events.pcm_chunks(tmp_path / "missing.wav", 16000))


# --- weights -------------------------------------------------------------------------


def test_load_model_accepts_checkpoint_with_numpy_sampler_state(tmp_path: Path) -> None:
    state = panns.Cnn14().state_dict()
    state["spectrogram_extractor.stft.conv_real.weight"] = torch.zeros(1)  # dropped
    ckpt = {"iteration": 1, "model": state, "sampler": {"indexes": np.arange(5, dtype=np.int64)}}
    path = tmp_path / "ckpt.pth"
    torch.save(ckpt, path)
    model = panns.load_model(path, "cpu")
    assert not model.training
    with torch.inference_mode():
        out = model(torch.zeros(2, 101, panns.MEL_BINS))
    assert out.shape == (2, panns.N_CLASSES)


class FakeDownload:
    def __init__(self, payload: bytes) -> None:
        self.payload = payload

    def __enter__(self) -> "FakeDownload":
        return self

    def __exit__(self, *_a: object) -> None:
        return None

    def raise_for_status(self) -> None:
        return None

    def iter_content(self, chunk_size: int) -> list[bytes]:
        return [self.payload[i : i + chunk_size] for i in range(0, len(self.payload), chunk_size)]


def test_ensure_weights_downloads_and_verifies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = b"weights" * 1000
    monkeypatch.setattr(panns, "WEIGHTS_SIZE", len(payload))
    monkeypatch.setattr(panns, "WEIGHTS_MD5", hashlib.md5(payload).hexdigest())
    gets: list[str] = []
    monkeypatch.setattr(
        panns.requests, "get", lambda url, **_kw: gets.append(url) or FakeDownload(payload)
    )
    path = panns.ensure_weights(tmp_path / "models")
    assert path.read_bytes() == payload
    assert panns.ensure_weights(tmp_path / "models") == path
    assert len(gets) == 1  # second call finds the file


def test_ensure_weights_rejects_corrupt_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(panns.requests, "get", lambda *_a, **_kw: FakeDownload(b"truncated"))
    with pytest.raises(RuntimeError, match="checksum"):
        panns.ensure_weights(tmp_path / "models")
    assert list((tmp_path / "models").iterdir()) == []  # no partial file left


def test_signal_cache_key_changes_with_params(tmp_path: Path) -> None:
    from concert_splitter.signals.cache import signal_cache_key

    wav = write_wav(tmp_path / "a.wav", np.zeros(100))
    k1 = signal_cache_key(wav, model="m", hop_s=0.1)
    assert k1 == signal_cache_key(wav, hop_s=0.1, model="m")
    assert k1 != signal_cache_key(wav, model="m", hop_s=0.5)
    write_wav(wav, np.ones(100) * 0.1)
    assert k1 != signal_cache_key(wav, model="m", hop_s=0.1)


class OomAboveModel(CenterFrameModel):
    """Raises CUDA OOM for batches larger than ``limit``, like a busy GPU."""

    def __init__(self, limit: int) -> None:
        super().__init__()
        self.limit = limit
        self.sizes: list[int] = []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[0] > self.limit:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        self.sizes.append(x.shape[0])
        return super().forward(x)


def test_out_of_memory_shrinks_batches(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    mel = _indexed_mel(1001)
    kw: dict[str, Any] = {"n_windows": 100, "window_s": 1.0, "hop_s": 0.1, "device": "cpu"}
    _, want = events.tag_windows(CenterFrameModel(), mel, batch_size=64, **kw)
    model = OomAboveModel(limit=10)
    _, got = events.tag_windows(model, mel, batch_size=64, **kw)
    np.testing.assert_array_equal(got["applause"], want["applause"])
    assert max(model.sizes) <= 10 and sum(model.sizes) == 100


def test_out_of_memory_at_batch_one_is_raised(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    with pytest.raises(torch.cuda.OutOfMemoryError):
        events.tag_windows(
            OomAboveModel(limit=0), _indexed_mel(201), n_windows=5, window_s=1.0,
            hop_s=0.1, batch_size=4, device="cpu",
        )  # fmt: skip


def test_missing_ffmpeg_is_an_ingest_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def no_ffmpeg(*_a: Any, **_kw: Any) -> None:
        raise FileNotFoundError("ffmpeg")

    monkeypatch.setattr(events.subprocess, "Popen", no_ffmpeg)
    with pytest.raises(IngestError, match="not found"):
        list(events.pcm_chunks(tmp_path / "a.wav", 16000))
