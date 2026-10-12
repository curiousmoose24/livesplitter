from pathlib import Path

import pytest

from concert_splitter.config import FRAME_HOP_S, Settings


def test_defaults() -> None:
    s = Settings()
    assert s.frame_hop_s == FRAME_HOP_S == 0.1
    assert s.min_song_s == 90
    assert s.duration_tolerance == 0.4
    assert s.snap_window_s == 3.0
    assert s.gap_policy == "to_previous"
    assert s.banter_separate_min_s == 45
    assert s.auto_export_min_confidence is None
    assert s.device == "auto"
    assert s.config_dir == Path("/config")


def test_env_prefix(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CS_GAP_POLICY", "separate_if_long")
    monkeypatch.setenv("CS_DEVICE", "cpu")
    monkeypatch.setenv("CS_WORK_DIR", "/tmp/work")
    monkeypatch.setenv("CS_SETLISTFM_API_KEY", "secret")
    monkeypatch.setenv("CS_AUTO_EXPORT_MIN_CONFIDENCE", "0.8")
    s = Settings()
    assert s.gap_policy == "separate_if_long"
    assert s.device == "cpu"
    assert s.work_dir == Path("/tmp/work")
    assert s.auto_export_min_confidence == 0.8
    assert s.setlistfm_api_key is not None
    assert s.setlistfm_api_key.get_secret_value() == "secret"
    assert "secret" not in repr(s)


def test_invalid_literal_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CS_GAP_POLICY", "nope")
    with pytest.raises(ValueError):
        Settings()


def test_blank_setlistfm_key_means_none(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CS_SETLISTFM_API_KEY", "")
    assert Settings().setlistfm_api_key is None
    monkeypatch.setenv("CS_SETLISTFM_API_KEY", "abc")
    assert Settings().setlistfm_api_key.get_secret_value() == "abc"


def test_blank_whisper_language_means_detect(monkeypatch: pytest.MonkeyPatch) -> None:
    assert Settings().whisper_language == "en"
    monkeypatch.setenv("CS_WHISPER_LANGUAGE", "")
    assert Settings().whisper_language is None


def test_phrase_lists_come_from_json(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CS_BANTER_CUE_AFTER", '["merci", "danke"]')
    assert Settings().banter_cue_after == ["merci", "danke"]
