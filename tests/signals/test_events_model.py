"""Task 05 acceptance with the real CNN14: tone music → real (CC0) applause → tone music.

Needs the weights (~360 MB). They are looked up in ``$CS_TEST_MODELS_DIR`` or the
repo's gitignored ``.models/``; the test is skipped when neither has them. Fetch with:
``python -c "from pathlib import Path; from concert_splitter.signals.panns import
ensure_weights; ensure_weights(Path('.models'))"``.
"""

import os
from pathlib import Path

import numpy as np
import pytest
import torch

from concert_splitter.config import Settings
from concert_splitter.models import AudioAssets
from concert_splitter.signals import panns
from concert_splitter.signals.events import sound_event_signals
from tests.synth import ANALYSIS_SR, applause, have_ffmpeg, tone_music, write_wav

MODELS_DIR = Path(os.environ.get("CS_TEST_MODELS_DIR", Path(__file__).parents[2] / ".models"))

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(not have_ffmpeg(), reason="ffmpeg not installed"),
    pytest.mark.skipif(
        not (MODELS_DIR / panns.WEIGHTS_FILE).is_file(), reason=f"no CNN14 weights in {MODELS_DIR}"
    ),
]

SONG_S = 30.0


@pytest.fixture(scope="module")
def gap() -> tuple[float, float]:
    """Where the applause sits, from the clip's decoded length (not its header)."""
    return SONG_S, SONG_S + len(applause()) / ANALYSIS_SR


@pytest.fixture(scope="module")
def assets(tmp_path_factory: pytest.TempPathFactory) -> AudioAssets:
    job = tmp_path_factory.mktemp("job")
    x = np.concatenate(
        [
            tone_music(SONG_S, root_hz=220, bpm=120),
            applause(),
            tone_music(SONG_S, root_hz=196, bpm=96),
        ]
    )
    wav = write_wav(job / "analysis.wav", x)
    return AudioAssets(
        analysis_wav=wav, source_audio=wav, source_codec="pcm_s16le",
        duration_s=len(x) / ANALYSIS_SR,
    )  # fmt: skip


def _settings(tmp_path: Path, device: str) -> Settings:
    config = tmp_path / "config"
    config.mkdir()
    (config / "models").symlink_to(MODELS_DIR.resolve())
    return Settings(config_dir=config, device=device)


@pytest.mark.parametrize("device", ["auto", "cpu"])
def test_gap_score_peaks_in_applause(
    assets: AudioAssets, gap: tuple[float, float], tmp_path: Path, device: str
) -> None:
    (assets.analysis_wav.parent / "signals_events.npz").unlink(missing_ok=True)
    ss = sound_event_signals(assets, _settings(tmp_path, device))
    t = ss.times()
    score, music = ss["gap_score"], ss["music"]
    inside = (t > gap[0] + 1) & (t < gap[1] - 1)
    songs = (t < gap[0] - 2) | (t > gap[1] + 2)

    assert gap[0] <= t[score.argmax()] <= gap[1]
    assert score[inside].mean() > 0.5
    assert score[songs].max() < 0.1
    assert music[songs].mean() > 0.5
    assert ss["applause"][inside].mean() > 0.5
    # the gap region found (gap_score > 0.5) is the applause, within a second
    found = t[score > 0.5]
    assert abs(found.min() - gap[0]) < 1.0
    assert abs(found.max() - gap[1]) < 1.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")
def test_gpu_memory_released_after_stage(assets: AudioAssets, tmp_path: Path) -> None:
    (assets.analysis_wav.parent / "signals_events.npz").unlink(missing_ok=True)
    sound_event_signals(assets, _settings(tmp_path, "cuda"))
    # only the resident model (~0.35 GB) remains, not the batch activations
    assert torch.cuda.memory_reserved() < 0.6e9
