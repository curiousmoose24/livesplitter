"""The lite image's tagger (EfficientAT mn10 on ONNX Runtime): its NumPy front end and windows.

The log-mel was checked against EfficientAT's own ``AugmentMelSTFT`` (PyTorch, torchaudio)
to 2e-5 when it was written; here, what holds without them: streaming, sizes, tiling.
"""

import itertools

import numpy as np

from livesplitter.signals import efficientat as ea


def _tone(seconds: float) -> np.ndarray:
    t = np.arange(int(ea.SAMPLE_RATE * seconds)) / ea.SAMPLE_RATE
    rng = np.random.default_rng(0)
    return (0.3 * np.sin(2 * np.pi * 440 * t) + 0.05 * rng.standard_normal(len(t))).astype(
        np.float32
    )


def test_the_log_mel_is_the_same_whatever_the_chunks() -> None:
    x = _tone(7.0)
    whole = ea.log_mel([x])
    assert whole.shape == (
        (len(x) - 1) // ea.HOP + 1,
        ea.MEL_BINS,
    )  # centered STFT of the pre-emphasized signal
    cuts = [700, 33_333, 64_000, 150_001]
    streamed = ea.log_mel(np.split(x, cuts))
    assert np.abs(streamed - whole).max() < 1e-4  # float32 rounding
    assert ea.log_mel([]).shape == (0, ea.MEL_BINS)


def test_mel_banks_and_silence() -> None:
    banks = ea.mel_basis()
    assert banks.shape == (ea.N_FFT // 2 + 1, ea.MEL_BINS)
    assert not banks[-1].any()  # the Nyquist bin: none (AugmentMelSTFT pads a zero)
    assert (banks.sum(axis=0) > 0).all()  # every band hears something below 15 kHz
    assert np.isclose(ea.log_mel([np.zeros(32000, np.float32)]).max(), ea.SILENCE)


class FakeSession:
    def __init__(self) -> None:
        self.shapes: list[tuple[int, ...]] = []

    def run(self, names: list[str], feeds: dict) -> list[np.ndarray]:
        mel = feeds["mel"]
        self.shapes.append(mel.shape)
        return [np.full((mel.shape[0], 527), 0.25, np.float32)]


def test_windows_are_repeated_to_the_models_clip_length() -> None:
    sess = FakeSession()
    mel = np.zeros((500, ea.MEL_BINS), np.float32)
    starts = np.arange(0, 500, 20)
    probs = ea.tag(sess, mel, starts, width=101, batch_size=10)
    assert probs.shape == (len(starts), 527)
    assert {s[1:] for s in sess.shapes} == {(ea.MEL_BINS, 101 * 10)}  # 1 s, ten times: ~10 s
    assert [s[0] for s in sess.shapes] == [10, 10, 5]


def test_the_calibration_rises_and_lands_on_cnn14s_scale() -> None:
    for name, (x, y) in ea.CALIBRATION.items():
        assert x[0] == 0.0 and x[-1] == 1.0, name
        assert all(b > a for a, b in itertools.pairwise(x)), name  # np.interp needs it
        assert all(b >= a for a, b in itertools.pairwise(y)), name  # more stays more
    # mn10 is far shyer of applause: its 0.1 is CNN14's 0.64
    assert 0.55 < float(ea.calibrate("applause", np.array([0.1]), 0.2)[0]) < 0.75
    # speech and applause are smoothed first (a lone dip is gone); music isn't
    dip = np.array([0.9] * 3 + [0.1] + [0.9] * 3)
    assert ea.calibrate("speech", dip, 0.2)[3] > 0.5
    assert ea.calibrate("music", dip, 0.2)[3] < 0.5
