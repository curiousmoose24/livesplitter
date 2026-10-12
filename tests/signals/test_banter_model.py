"""Task 13 acceptance with real models: song → applause → TTS speech → song.

The speech is "Thank you so much, everybody. This next one is called Blue Lights."
(tests/fixtures/audio/README.md). Needs the CNN14 weights and a faster-whisper model in
``$CS_TEST_MODELS_DIR`` or ``.models/`` (skipped otherwise). Fetch the model with
``python -c "from faster_whisper import WhisperModel; WhisperModel('small',
download_root='.models/whisper')"``.
"""

import os
from pathlib import Path

import numpy as np
import pytest

from concert_splitter import pipeline
from concert_splitter.config import Settings
from concert_splitter.decide.align import align
from concert_splitter.decide.segments import build_plan
from concert_splitter.models import AudioAssets, Job, Priors, SetlistEntry, SourceKind
from concert_splitter.signals import panns
from concert_splitter.signals.banter import banter_signals
from tests.synth import ANALYSIS_SR, FIXTURES, applause, decode, normalize, tone_music, write_wav

MODELS_DIR = Path(os.environ.get("CS_TEST_MODELS_DIR", Path(__file__).parents[2] / ".models"))
WHISPER = os.environ.get("CS_TEST_WHISPER_MODEL", "small")

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(not (MODELS_DIR / panns.WEIGHTS_FILE).is_file(), reason="no CNN14 weights"),
    pytest.mark.skipif(
        not (MODELS_DIR / "whisper" / f"models--Systran--faster-whisper-{WHISPER}").is_dir(),
        reason=f"no faster-whisper {WHISPER} model in {MODELS_DIR / 'whisper'}",
    ),
]
pytest.importorskip("faster_whisper")

SONG_S, APPLAUSE_S, PAUSE_S = 120.0, 6.0, 0.5
SPEECH_AT = SONG_S + APPLAUSE_S + PAUSE_S
LAST_WORD_END = SPEECH_AT + 4.0  # "...Blue Lights." ends ~4.1 s into the clip


@pytest.fixture(scope="module")
def show(tmp_path_factory: pytest.TempPathFactory) -> tuple[AudioAssets, Settings, float]:
    job = tmp_path_factory.mktemp("job")
    speech = normalize(decode(FIXTURES / "audio" / "speech_tts.opus"))
    pause = np.zeros(int(PAUSE_S * ANALYSIS_SR))
    x = np.concatenate([
        tone_music(SONG_S, root_hz=220, bpm=120), applause(APPLAUSE_S), pause, speech, pause,
        tone_music(SONG_S, root_hz=196, bpm=96),
    ])  # fmt: skip
    wav = write_wav(job / "analysis.wav", x)
    assets = AudioAssets(analysis_wav=wav, source_audio=wav, source_codec="pcm_s16le",
                         duration_s=len(x) / ANALYSIS_SR)  # fmt: skip
    config = tmp_path_factory.mktemp("config")
    (config / "models").symlink_to(MODELS_DIR.resolve())
    music_at = SPEECH_AT + len(speech) / ANALYSIS_SR + PAUSE_S
    return assets, Settings(config_dir=config, whisper_model=WHISPER), music_at


@pytest.mark.parametrize("setlist", [False, True])
def test_the_cut_lands_after_the_speech_and_the_title_is_heard(
    show: tuple[AudioAssets, Settings, float], setlist: bool
) -> None:
    assets, settings, music_at = show
    priors = Priors()
    if setlist:
        priors = Priors(entries=[SetlistEntry(position=1, title="Red Skies"),
                                 SetlistEntry(position=2, title="Blue Lights")])  # fmt: skip
    signals = pipeline.compute_signals(assets, settings)
    banter = banter_signals(assets, signals, priors, settings)
    assert [h.text for h in banter.hints] == ["Blue Lights"]
    assert banter.hints[0].entry_position == (2 if setlist else None)

    signals = signals.merge(banter.signals)
    boundaries = align(priors, signals, assets.duration_s, settings)
    job = Job(source=str(assets.source_audio), kind=SourceKind.audio_file)
    plan = build_plan(job, priors, signals, boundaries, assets.duration_s, settings,
                      hints=banter.hints)  # fmt: skip

    assert [s.kind for s in plan.segments] == ["song", "song"]
    cut = plan.segments[0].end_s
    assert LAST_WORD_END <= cut <= music_at + 0.5, cut
    assert any(r.startswith("cue phrase") for r in plan.boundaries[0].reasons)
    second = plan.segments[1]
    assert second.title == "Blue Lights"
    assert second.reasons == (["title confirmed by banter"] if setlist else ["title from banter"])
