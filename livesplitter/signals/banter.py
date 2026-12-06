"""Stage banter (task 13): what the band says between songs, from faster-whisper.

1. Only speech-heavy stretches are transcribed: task 05's ``speech`` above the threshold
   for at least 2 s, padded by 1 s. Whisper never sees the music (slow, and it
   hallucinates lyrics and "Thank you." over it).
2. Each stretch is transcribed with VAD filtering and word timestamps. Utterances that
   Whisper itself doubts (likely no speech, low log-probability) are dropped.
3. Signals on the shared grid:
   - ``banter``: 1 where confident speech was transcribed (task 08 never cuts inside it).
   - ``gap_score`` raised to 1 - ``music`` there: task 05 weighs speech below applause, so
     talk after the applause would otherwise split the gap (and the cut would land before
     the talk). Talk over the band stays out of the gap, as in task 05.
   - ``cue_phrase``: bumps at phrases said right before a song ("this next one", count-ins),
     at the end of the talk, and right after one ("thank you"), where they are said;
     scaled down by the music under them, so a sung "thank you" counts little.
4. Title hints: "this one's called X" (named) or "this is X" (loose), fuzzy-matched against
   the setlist. Task 08 uses them to title songs without a setlist entry and to question
   a cut when the band announces a different entry than the one the plan put there.

The transcript is cached next to the analysis WAV, so a re-run with other priors only
redoes the cheap matching.
"""

from __future__ import annotations

import contextlib
import functools
import json
import logging
import math
import os
import re
import string
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel
from rapidfuzz import fuzz
from rapidfuzz.utils import default_process
from scipy.signal import resample_poly

from livesplitter import progress
from livesplitter.config import Settings
from livesplitter.models import AudioAssets, Priors, SignalSet
from livesplitter.signals import device as dev
from livesplitter.signals.cache import signal_cache_key

log = logging.getLogger(__name__)

CACHE_FILE = "banter.json"
CACHE_VERSION = 3
WHISPER_SR = 16000
# Whisper's own doubt about an utterance: decoding "failed" below this log-probability.
# Its no_speech_prob only counts together with a low log-probability (and medium gives 0.9
# on clear speech), so this covers it. Nor its compression ratio: that covers the whole
# 30 s window, and talk does repeat itself ("thank you, thank you"); the loops it guards
# against come from music, which is never sent here.
MIN_AVG_LOGPROB = -1.0
CUE_SIGMA_S = 1.0
MAX_TITLE_WORDS = 8
_TITLE_END = re.compile(r"[.,!?;:\"]")  # after _QUOTES: a closing quote ends it too
_TOKEN = re.compile(r"[^\w']+")
_QUOTES = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"'})


class Word(BaseModel):
    text: str
    start_s: float
    end_s: float
    probability: float


class Utterance(BaseModel):
    """One Whisper segment, in seconds from the start of the source."""

    start_s: float
    end_s: float
    text: str
    words: list[Word]
    confident: bool


class TitleHint(BaseModel):
    """A song title the band announced."""

    time_s: float  # when the announcement ended
    text: str  # the title as said
    named: bool  # "called X": good enough to title a song without a setlist
    entry_position: int | None = None  # the setlist entry it matches
    score: float = 0.0  # fuzzy match with that entry, 0-100


@dataclass
class Banter:
    signals: SignalSet = field(default_factory=SignalSet)
    hints: list[TitleHint] = field(default_factory=list)


def banter_signals(
    assets: AudioAssets, events: SignalSet, priors: Priors, settings: Settings
) -> Banter:
    """``banter`` and ``cue_phrase`` signals and title hints; empty when nothing was said."""
    if not settings.banter_enabled:
        return Banter()
    regions = speech_regions(events, assets.duration_s, settings)
    if not regions:
        log.info("banter: no speech-heavy stretches")
        return Banter()
    t0 = time.perf_counter()
    utterances = transcribe(assets, regions, settings)
    if utterances is None:  # faster-whisper unavailable: logged
        return Banter()
    confident = [u for u in utterances if u.confident]
    n = events.n_frames
    music = events["music"] if "music" in events else None  # noqa: SIM401  # no .get
    hop = events.frame_hop_s
    mask = banter_mask(confident, n, hop)
    out = {"banter": mask, "cue_phrase": cue_signal(confident, n, hop, music, settings)}
    if "gap_score" in events:  # talk over the band (mid-song "sing it!") is no gap
        quiet = mask if music is None else mask * (1.0 - np.clip(music, 0.0, 1.0))
        out["gap_score"] = np.maximum(events["gap_score"], quiet)
    signals = SignalSet(frame_hop_s=events.frame_hop_s, signals=out)
    hints = title_hints(confident, priors, settings)
    log.info(
        "banter",
        extra={
            "regions": len(regions),
            "speech_s": round(sum(b - a for a, b in regions), 1),
            "utterances": len(utterances),
            "confident": len(confident),
            "cues": int(np.sum(_peaks(signals["cue_phrase"]))),
            "hints": [h.model_dump(exclude_defaults=True) for h in hints],
            "elapsed_s": round(time.perf_counter() - t0, 2),
        },
    )
    return Banter(signals, hints)


def _peaks(x: np.ndarray) -> np.ndarray:
    inner = (x[1:-1] > x[:-2]) & (x[1:-1] >= x[2:]) & (x[1:-1] > 0.05)
    return np.concatenate([[False], inner, [False]]) if len(x) > 2 else np.zeros(len(x), bool)


# ---------------------------------------------------------------------------
# What to transcribe
# ---------------------------------------------------------------------------


def speech_regions(
    events: SignalSet, duration_s: float, settings: Settings
) -> list[tuple[float, float]]:
    """``[start, end)`` stretches where ``speech`` stays high, padded and merged."""
    if "speech" not in events or events.n_frames == 0:
        return []
    hop = events.frame_hop_s
    mask = np.concatenate([[False], events["speech"] > settings.banter_speech_threshold, [False]])
    edges = np.flatnonzero(np.diff(mask.astype(np.int8)))
    out: list[tuple[float, float]] = []
    for a, b in zip(edges[::2], edges[1::2], strict=True):
        if (b - a) * hop < settings.banter_min_speech_s:
            continue
        lo = max(0.0, a * hop - settings.banter_pad_s)
        hi = min(duration_s, b * hop + settings.banter_pad_s)
        if out and lo <= out[-1][1]:
            out[-1] = (out[-1][0], hi)
        else:
            out.append((lo, hi))
    return [(round(float(a), 3), round(float(b), 3)) for a, b in out]


# ---------------------------------------------------------------------------
# Transcription
# ---------------------------------------------------------------------------


def transcribe(
    assets: AudioAssets, regions: list[tuple[float, float]], settings: Settings
) -> list[Utterance] | None:
    """Utterances in all ``regions`` (cached per analysis WAV); None without faster-whisper."""
    device, compute_type = _whisper_device(settings)
    cache = assets.analysis_wav.parent / CACHE_FILE
    key = signal_cache_key(
        assets.analysis_wav,
        stage="banter",
        version=CACHE_VERSION,
        model=settings.whisper_model,
        compute_type=compute_type,
        language=settings.whisper_language,
        regions=regions,
    )
    cached = _load_cache(cache, key)
    if cached is not None:
        progress.step("Using the transcript from an earlier run")
        log.info("banter transcript from cache", extra={"path": str(cache)})
        return cached
    t0 = time.perf_counter()
    progress.step(f"Loading Whisper ({settings.whisper_model}) on {device}; downloads on first use")
    try:
        model = _model(
            settings.whisper_model, device, compute_type, settings.config_dir / "models" / "whisper"
        )
    except Exception as e:  # not installed, no network for the first download, CUDA trouble
        log.warning("banter skipped: can't load Whisper", extra={"error": repr(e)})
        return None
    t_load = time.perf_counter() - t0
    out: list[Utterance] = []
    total_s, done_s = round(sum(b - a for a, b in regions), 1), 0.0
    n = len(regions)
    progress.step(f"Transcribing {n} stretch{'es' if n > 1 else ''} where someone talks")
    progress.advance(0, total_s, "s")
    for (a, b), audio in zip(regions, _region_audio(assets.analysis_wav, regions), strict=True):
        segments, _info = model.transcribe(
            audio,
            language=settings.whisper_language,
            vad_filter=True,
            word_timestamps=True,
            condition_on_previous_text=False,  # one region's mistakes don't seed the next
            compression_ratio_threshold=None,  # no re-decoding repeated talk (see above)
        )
        out.extend(_utterance(s, a) for s in segments)  # transcribes as it iterates
        done_s += b - a
        progress.advance(round(done_s, 1), total_s, "s")
    elapsed = time.perf_counter() - t0
    log.info(
        "banter transcribed",
        extra={
            "model": settings.whisper_model,
            "device": device,
            "compute_type": compute_type,
            "regions": len(regions),
            "audio_s": round(sum(b - a for a, b in regions), 1),
            "load_s": round(t_load, 2),
            "elapsed_s": round(elapsed, 2),
        },
    )
    _save_cache(cache, key, out)
    return out


def _whisper_device(settings: Settings) -> tuple[str, str]:
    device = dev.resolve_device(settings.device)
    if device == "cuda" and (problem := dev.whisper_problem()) is not None:
        log.info("banter: Whisper on the CPU", extra={"reason": problem})
        device = "cpu"
    compute_type = settings.whisper_compute_type or ("int8_float32" if device == "cuda" else "int8")
    return device, compute_type


@functools.lru_cache(maxsize=1)
def _model(name: str, device: str, compute_type: str, root: Path) -> Any:
    """Kept in memory across jobs, like the sound-event tagger."""
    # torch's wheels bring the cuBLAS/cuDNN CTranslate2 needs (the lite image: its own)
    with contextlib.suppress(ImportError):
        import torch  # noqa: F401
    from faster_whisper import WhisperModel

    root.mkdir(parents=True, exist_ok=True)
    return WhisperModel(name, device=device, compute_type=compute_type, download_root=str(root))


def _region_audio(wav: Path, regions: list[tuple[float, float]]) -> Any:
    """Each region as 16 kHz mono float32, read straight from the analysis WAV."""
    import soundfile as sf

    with sf.SoundFile(wav) as f:
        sr = f.samplerate
        g = math.gcd(WHISPER_SR, sr)
        for a, b in regions:
            f.seek(int(a * sr))
            x = f.read(int((b - a) * sr), dtype="float32", always_2d=True).mean(axis=1)
            yield resample_poly(x, WHISPER_SR // g, sr // g).astype(np.float32)


def _utterance(seg: Any, offset: float) -> Utterance:
    words = [
        Word(
            text=w.word.strip(),
            start_s=round(offset + w.start, 3),
            end_s=round(offset + w.end, 3),
            probability=round(float(w.probability), 3),
        )
        for w in seg.words or []
    ]
    return Utterance(
        start_s=round(offset + seg.start, 3),
        end_s=round(offset + seg.end, 3),
        text=seg.text.strip(),
        words=words,
        confident=bool(words and seg.avg_logprob > MIN_AVG_LOGPROB),
    )


def _load_cache(path: Path, key: str) -> list[Utterance] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("key") != key:
            return None
        return [Utterance.model_validate(u) for u in data["utterances"]]
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _save_cache(path: Path, key: str, utterances: list[Utterance]) -> None:
    tmp = path.with_name(path.name + ".part")
    data = {"key": key, "utterances": [u.model_dump() for u in utterances]}
    tmp.write_text(json.dumps(data), encoding="utf-8")
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Signals
# ---------------------------------------------------------------------------


def banter_mask(utterances: Sequence[Utterance], n_frames: int, hop: float) -> np.ndarray:
    """1 from the first to the last word of each confident utterance."""
    out = np.zeros(n_frames, dtype=np.float32)
    for u in utterances:
        lo = max(0, math.floor(u.words[0].start_s / hop))
        out[lo : math.ceil(u.words[-1].end_s / hop)] = 1.0
    return out


@dataclass
class _Token:
    text: str
    word: Word


def _phrase(text: str) -> list[str]:
    """Lower-case word pieces without punctuation: "1-2-3-4!" → 1 2 3 4."""
    pieces = (p.strip("'") for p in _TOKEN.split(text.translate(_QUOTES).casefold()))
    return [p for p in pieces if p]


def _tokens(words: Sequence[Word]) -> list[_Token]:
    """``_phrase`` pieces of each word, keeping the word (and its times)."""
    return [_Token(piece, w) for w in words for piece in _phrase(w.text)]


def find_phrases(
    utterances: Sequence[Utterance], phrases: Sequence[str]
) -> list[tuple[str, list[Word]]]:
    """Every occurrence of each phrase (whole words, in order) with the words that said it."""
    targets = [p for p in (_phrase(x) for x in phrases) if p]
    out: list[tuple[str, list[Word]]] = []
    for u in utterances:
        tokens = _tokens(u.words)
        texts = [t.text for t in tokens]
        for target in targets:
            k = len(target)
            for i in range(len(texts) - k + 1):
                if texts[i : i + k] == target:
                    words: list[Word] = []
                    for t in tokens[i : i + k]:  # pieces of one word share it
                        if not words or words[-1] is not t.word:
                            words.append(t.word)
                    out.append((" ".join(target), words))
    return out


def cue_signal(
    utterances: Sequence[Utterance],
    n_frames: int,
    hop: float,
    music: np.ndarray | None,
    settings: Settings,
) -> np.ndarray:
    """Gaussian bumps (sigma 1 s) where a song likely starts or ends, 0-1."""
    out = np.zeros(n_frames, dtype=np.float32)
    if not utterances or n_frames == 0:
        return out
    talk_end = _talk_ends(utterances)

    def bump(t: float, height: float) -> None:
        r = round(3 * CUE_SIGMA_S / hop)
        c = round(t / hop)
        lo, hi = max(0, c - r), min(n_frames, c + r + 1)
        if lo >= hi:
            return
        x = (np.arange(lo, hi) - t / hop) * hop / CUE_SIGMA_S
        np.maximum(out[lo:hi], height * np.exp(-0.5 * x**2), out=out[lo:hi])

    def height(words: list[Word]) -> float:
        p = float(np.mean([w.probability for w in words]))
        if music is not None and len(music):
            lo = min(len(music) - 1, max(0, math.floor(words[0].start_s / hop)))
            hi = max(lo + 1, math.ceil(words[-1].end_s / hop))
            p *= 1.0 - float(np.clip(np.mean(music[lo:hi]), 0.0, 1.0))
        return p

    for _text, words in find_phrases(utterances, settings.banter_cue_before):
        bump(talk_end(words[-1].end_s), height(words))  # the song starts when the talk ends
    for _text, words in find_phrases(utterances, settings.banter_cue_after):
        bump(words[0].start_s, height(words))  # the song ended just before
    return out


def _talk_ends(utterances: Sequence[Utterance], join_s: float = 2.0) -> Any:
    """Maps a time to the end of the run of speech it is in (pauses under 2 s join)."""
    runs: list[list[float]] = []
    for u in sorted(utterances, key=lambda x: x.words[0].start_s):
        a, b = u.words[0].start_s, u.words[-1].end_s
        if runs and a - runs[-1][1] < join_s:
            runs[-1][1] = max(runs[-1][1], b)
        else:
            runs.append([a, b])

    def end(t: float) -> float:
        for a, b in runs:
            if a - 1e-6 <= t <= b + 1e-6:
                return b
        return t

    return end


# ---------------------------------------------------------------------------
# Title hints
# ---------------------------------------------------------------------------


def _compile(patterns: Sequence[str]) -> list[re.Pattern[str]]:
    return [re.compile(p, re.IGNORECASE) for p in patterns]


def clean_title(raw: str) -> str | None:
    """The title from what follows "called": up to the sentence's end, at most 8 words."""
    raw = raw.translate(_QUOTES).lstrip(" '\"")  # an opening quote doesn't end it
    words = _TITLE_END.split(raw, maxsplit=1)[0].split()[:MAX_TITLE_WORDS]
    title = " ".join(words).strip(" '")
    if not title:
        return None
    return string.capwords(title) if title == title.lower() else title


def match_entry(text: str, priors: Priors, prefix: bool = True) -> tuple[int | None, float]:
    """Best setlist entry for a title as said, and its score (0-100).

    ``prefix``: chatter after the title is ignored ("called Blue Lights and it's about...").
    Otherwise the whole text must match: "this is one more song" is not the song "One".
    """
    said = default_process(text).split()
    best: tuple[int | None, float] = (None, 0.0)
    for e in priors.entries:
        title = default_process(e.title)
        k = len(title.split())
        if not k:
            continue
        lengths = range(max(1, k - 1), k + 2) if prefix else [len(said)]
        score = max(fuzz.ratio(title, " ".join(said[:n])) for n in lengths)
        if score > best[1]:
            best = (e.position, score)
    return best


def title_hints(
    utterances: Sequence[Utterance], priors: Priors, settings: Settings
) -> list[TitleHint]:
    """Announced titles, in order. Loose ones are kept only when they match an entry."""
    named = _compile(settings.banter_title_patterns)
    loose = _compile(settings.banter_title_patterns_loose)
    out: list[TitleHint] = []
    for u in utterances:
        for patterns, is_named in ((named, True), (loose, False)):
            m = next((m for p in patterns if (m := p.search(u.text))), None)
            title = clean_title(m["title"]) if m else None
            if title is None:
                continue
            position, score = match_entry(title, priors, prefix=is_named)
            if score < settings.banter_title_min_score:
                position, score = None, 0.0
            if position is None and not is_named:
                continue
            out.append(
                TitleHint(
                    time_s=u.end_s,
                    text=title,
                    named=is_named,
                    entry_position=position,
                    score=round(score, 1),
                )
            )
            break
    return out
