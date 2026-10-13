"""Task 06: novelty, tempo/key change, energy and silence signals."""

from pathlib import Path

import numpy as np
import pytest

from concert_splitter.config import FRAME_HOP_S, Settings
from concert_splitter.models import AudioAssets, frame_count
from concert_splitter.signals import structure as st
from tests.synth import ANALYSIS_SR, have_ffmpeg, tone_music, write_wav

needs_ffmpeg = pytest.mark.skipif(not have_ffmpeg(), reason="ffmpeg not installed")

NAMES = {"novelty", "tempo_change", "key_change", "rms_db", "level_db", "energy_dip", "silence"}
UNIT = NAMES - {"rms_db", "level_db"}  # dBFS, not 0-1


def _assets(wav: Path, x: np.ndarray) -> AudioAssets:
    return AudioAssets(
        analysis_wav=wav, source_audio=wav, source_codec="pcm_s16le",
        duration_s=len(x) / ANALYSIS_SR,
    )  # fmt: skip


def _peak_s(x: np.ndarray) -> float:
    return (int(np.argmax(x)) + 0.5) * FRAME_HOP_S


# --- feature pass --------------------------------------------------------------------


def test_features_do_not_depend_on_the_chunking(monkeypatch: pytest.MonkeyPatch) -> None:
    x = tone_music(25.0, bpm=100).astype(np.float32)
    whole = st.extract_features([x])
    monkeypatch.setattr(st, "CORE_S", 4.0)
    pieces = st.extract_features(np.array_split(x, 7))
    assert whole.n_samples == pieces.n_samples == len(x)
    np.testing.assert_allclose(pieces.frame_power, whole.frame_power, rtol=1e-9)
    for name in ("onset", "mfcc", "chroma"):
        a, b = getattr(whole, name), getattr(pieces, name)
        assert a.shape == b.shape
        np.testing.assert_allclose(b, a, rtol=1e-3, atol=1e-3 * float(np.abs(a).max()))


def test_threads_do_not_change_the_features(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(st, "CORE_S", 3.0)
    x = tone_music(20.0).astype(np.float32)
    one, many = st.extract_features([x], workers=1), st.extract_features([x], workers=4)
    for name in ("onset", "chroma", "mfcc", "frame_power"):
        np.testing.assert_array_equal(getattr(many, name), getattr(one, name))


def test_frame_power_and_rms_db_of_a_sine() -> None:
    t = np.arange(10 * ANALYSIS_SR) / ANALYSIS_SR
    x = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    feats = st.extract_features([x])
    assert len(feats.frame_power) == 100
    rms_db, dip = st.energy(feats.frame_power)
    np.testing.assert_allclose(rms_db, 20 * np.log10(0.5 / np.sqrt(2)), atol=0.01)
    assert dip.max() < 0.01


def test_very_short_audio() -> None:
    feats = st.extract_features([np.zeros(1000, dtype=np.float32)])
    assert feats.n_blocks == 1
    assert len(feats.onset) == len(feats.chroma) == len(feats.mfcc) == 2


def test_block_mean_averages_frames_by_their_start_sample() -> None:
    n_frames = 100  # frames at m·512 samples; a block is 11025 samples (~21.5 frames)
    feats = st.Features(
        n_samples=n_frames * st.HOP, onset=np.arange(n_frames, dtype=float),
        chroma=np.zeros((n_frames, 12)), mfcc=np.zeros((n_frames, 19)), frame_power=np.zeros(0),
    )  # fmt: skip
    blocks = feats.block_mean(feats.onset)
    assert len(blocks) == feats.n_blocks == 5
    assert blocks[0] == pytest.approx(np.mean(np.arange(22)))  # frames 0..21 start < 11025
    assert blocks[-1] == pytest.approx(np.mean(np.arange(87, 100)))


def test_fit_length() -> None:
    np.testing.assert_array_equal(st.fit_length(np.array([1.0, 2.0]), 4), [1, 2, 2, 2])
    np.testing.assert_array_equal(st.fit_length(np.array([1.0, 2.0, 3.0]), 2), [1, 2])
    np.testing.assert_array_equal(st.fit_length(np.zeros(0), 2), [0, 0])


# --- novelty -------------------------------------------------------------------------


def test_checkerboard_kernel() -> None:
    k = st.checkerboard(8)
    assert k.shape == (16, 16)
    assert k.sum() == pytest.approx(0.0, abs=1e-6)
    assert np.abs(k).sum() == pytest.approx(1.0, abs=1e-6)
    assert k[0, 0] > 0 and k[-1, -1] > 0 and k[0, -1] < 0


def test_banded_novelty_matches_full_self_similarity() -> None:
    rng = np.random.default_rng(0)
    feats = rng.normal(size=(60, 5)).astype(np.float32)
    half = 6
    got = st.foote_novelty(feats, half, batch=7)
    padded = np.pad(feats, ((half, half), (0, 0)), mode="reflect")
    ssm = padded @ padded.T
    kernel = st.checkerboard(half)
    want = [float((ssm[c : c + 2 * half, c : c + 2 * half] * kernel).sum()) for c in range(61)]
    np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-5)


def test_novelty_peaks_where_the_features_change() -> None:
    a, b = np.eye(4)[0], np.eye(4)[1]
    feats = np.vstack([np.tile(a, (100, 1)), np.tile(b, (80, 1))]).astype(np.float32)
    nov = st.multiscale_novelty(feats)
    assert len(nov) == 181
    assert int(np.argmax(nov)) == 100
    assert nov.max() > 0.75
    assert nov[:50].max() == pytest.approx(0.0, abs=1e-6)  # reflected edges add nothing


def test_novelty_of_tiny_inputs() -> None:
    assert st.foote_novelty(np.zeros((0, 3), dtype=np.float32), 4).shape == (1,)
    assert st.multiscale_novelty(np.ones((1, 3), dtype=np.float32)).shape == (2,)


# --- tempo ---------------------------------------------------------------------------


def _pulses(bpms: list[tuple[float, float]]) -> np.ndarray:
    """Onset envelope with a spike on every beat; ``(bpm, seconds)`` per section."""
    fps = st.SR / st.HOP
    out: list[np.ndarray] = []
    for bpm, seconds in bpms:
        env = np.zeros(round(seconds * fps))
        env[np.round(np.arange(0, seconds, 60 / bpm) * fps).astype(int)] = 1.0
        out.append(env)
    return np.concatenate(out)


@pytest.mark.parametrize("bpm", [75.0, 100.0, 128.0, 170.0])
def test_local_tempo(bpm: float) -> None:
    got, clarity = st.local_tempo(_pulses([(bpm, 30)]), np.array([0.0, 5.0, 20.0, 25.0]))
    assert got[:3] == pytest.approx([bpm] * 3, rel=0.02)
    assert (clarity[:3] > st.PULSE_RANGE[1]).all()
    assert clarity[3] == 0.0  # window runs past the end


def test_tempo_stays_in_range_when_every_candidate_lag_is_negative(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(st, "TEMPO_BPM_RANGE", (235.0, 287.0))  # lags 9..11 frames
    onset = np.zeros(1000)
    onset[::20] = 1.0  # a beat every 20 frames: the ACF is negative at lags 9..11
    bpm, clarity = st.local_tempo(onset, np.array([0.0, 2.0]))
    assert ((bpm >= 230) & (bpm <= 290)).all()
    assert (clarity == 0.0).all()


def test_tempo_change_peaks_at_a_tempo_step() -> None:
    onset = _pulses([(120, 60), (90, 60)])
    change = st.tempo_change(onset, n_blocks=240)
    assert abs(int(np.argmax(change)) * st.BLOCK_S - 60) <= 2
    assert change.max() > 0.8
    assert change[:100].max() < 0.1 and change[140:].max() < 0.1


def test_tempo_doubling_is_not_a_change() -> None:
    change = st.tempo_change(_pulses([(120, 60), (60, 60)]), n_blocks=240)
    assert change.max() < 0.2


def test_no_beat_no_tempo_change() -> None:
    noise = np.random.default_rng(1).random(round(120 * st.SR / st.HOP))
    assert st.tempo_change(noise, n_blocks=240).max() < 0.2


# --- key -----------------------------------------------------------------------------


def _key_chroma(tonic: int, n: int, minor: bool = False) -> np.ndarray:
    profile = np.roll(st.KK_MINOR if minor else st.KK_MAJOR, tonic)
    rng = np.random.default_rng(tonic)
    c = np.clip(profile + rng.normal(0, 0.5, size=(n, 12)), 0, None)
    return c / c.sum(axis=1, keepdims=True)


def test_key_correlations_find_the_key() -> None:
    corr, strength, ok = st.key_correlations(_key_chroma(7, 60))  # G major
    assert ok[:31].all() and not ok[31:].any()  # 30-block windows inside the audio
    assert (corr[ok].argmax(axis=1) == 7).all()
    assert (strength[ok] > st.KEY_STRENGTH_RANGE[1]).all()
    corr, _, _ = st.key_correlations(_key_chroma(9, 60, minor=True))  # A minor
    assert corr[0].argmax() == 12 + 9


def test_key_change_peaks_at_a_modulation() -> None:
    chroma = np.vstack([_key_chroma(0, 120), _key_chroma(6, 120)])  # C → F♯ major
    change = st.key_change(chroma)
    assert abs(int(np.argmax(change)) - 120) <= 4  # blocks: ±2 s
    assert change.max() > 0.7
    assert change[:80].max() < 0.2 and change[160:].max() < 0.2


def test_no_key_no_key_change() -> None:
    flat = 1.0 + 0.3 * np.random.default_rng(2).random((240, 12))  # noise/applause: ~flat
    flat /= flat.sum(axis=1, keepdims=True)
    assert st.key_change(flat).max() < 0.1
    assert st.key_change(np.zeros((240, 12))).max() == 0.0  # silence


# --- energy and silence --------------------------------------------------------------


def test_energy_dip_marks_a_quiet_passage() -> None:
    power = np.full(600, 0.01)
    power[300:320] = 0.0001  # 20 dB down for 2 s
    rms_db, dip = st.energy(power)
    assert rms_db[310] == pytest.approx(-40.0, abs=0.1)
    assert dip[310] == pytest.approx(1.0)
    assert dip[:280].max() == 0.0
    assert st.energy(np.zeros(10))[0].min() == st.SILENCE_DB


SILENCEDETECT_LOG = """\
[silencedetect @ 0x5581] silence_start: -0.00133333
[silencedetect @ 0x5581] silence_end: 1.5 | silence_duration: 1.50133
[silencedetect @ 0x5581] silence_start: 60.25
[silencedetect @ 0x5581] silence_end: 62.75 | silence_duration: 2.5
[silencedetect @ 0x5581] silence_start: 118
"""


def test_parse_silencedetect() -> None:
    spans = st.parse_silencedetect(SILENCEDETECT_LOG, duration_s=120.0)
    assert spans == [(0.0, 1.5), (60.25, 62.75), (118.0, 120.0)]
    assert st.parse_silencedetect("", 10.0) == []


def test_silence_mask() -> None:
    mask = st.silence_mask([(0.0, 0.3), (1.0, 1.25)], n_frames=20)
    assert np.flatnonzero(mask).tolist() == [0, 1, 2, 10, 11]


# --- the stage -----------------------------------------------------------------------


@needs_ffmpeg
def test_segue_and_silence_on_a_synthetic_show(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two tone "songs" in different keys and tempos, run together, then a silent gap."""
    sr = ANALYSIS_SR
    a = tone_music(60.0, root_hz=220.0, bpm=120)
    b = tone_music(60.0, root_hz=220.0 * 2 ** (6 / 12), bpm=90)
    x = np.concatenate([a, b, np.zeros(3 * sr), a[: 20 * sr]])
    assets = _assets(write_wav(tmp_path / "analysis.wav", x), x)
    settings = Settings(config_dir=tmp_path)

    s = st.structure_signals(assets, settings)

    assert set(s.signals) == NAMES
    assert s.n_frames == frame_count(assets.duration_s)
    for name in UNIT:
        assert s[name].min() >= 0.0 and s[name].max() <= 1.0, name
    # the segue at 60 s: novelty or key change peaks within ±2 s (spec); key and tempo
    # change both do. Novelty is broader here: the tone songs change chords every 2 s.
    near = slice(round(30 / FRAME_HOP_S), round(100 / FRAME_HOP_S))
    error = {name: abs(_peak_s(s[name][near]) + 30 - 60.0) for name in s.signals}
    assert min(error["novelty"], error["key_change"]) <= 2.0
    assert error["key_change"] <= 2.0 and error["tempo_change"] <= 2.0
    assert error["novelty"] <= 3.0
    # the silent gap from 120 s to 123 s
    silent = np.flatnonzero(s["silence"]) * FRAME_HOP_S
    assert silent.min() == pytest.approx(120.0, abs=0.15)
    assert silent.max() == pytest.approx(123.0, abs=0.15)
    assert s["rms_db"][round(121.5 / FRAME_HOP_S)] == st.SILENCE_DB
    assert _peak_s(s["energy_dip"]) == pytest.approx(121.5, abs=1.5)

    # second call: from the cache, no feature pass
    def boom(*_a: object) -> None:
        raise AssertionError("recomputed")

    monkeypatch.setattr(st, "extract_features", boom)
    again = st.structure_signals(assets, settings)
    np.testing.assert_array_equal(again["novelty"], s["novelty"])
    # a different silence threshold is a different cache entry
    with pytest.raises(AssertionError, match="recomputed"):
        st.structure_signals(assets, Settings(config_dir=tmp_path, silence_threshold_db=-50))


@needs_ffmpeg
def test_silence_threshold_is_configurable(tmp_path: Path) -> None:
    sr = ANALYSIS_SR
    quiet = 0.003 * np.sin(2 * np.pi * 440 * np.arange(2 * sr) / sr)  # about -50 dBFS
    x = np.concatenate([tone_music(5.0), quiet, tone_music(5.0)])
    assets = _assets(write_wav(tmp_path / "analysis.wav", x), x)
    assert st.detect_silence(assets, Settings()) == [pytest.approx((5.0, 7.0), abs=0.05)]
    assert st.detect_silence(assets, Settings(silence_threshold_db=-60)) == []
    assert st.detect_silence(assets, Settings(silence_min_s=3.0)) == []
