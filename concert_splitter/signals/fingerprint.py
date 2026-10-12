"""Song identification by fingerprint (task 14c), after the plan is built.

1. From the middle of each song segment, a ``fingerprint_window_s`` clip of the analysis
   WAV (not the source: nothing is re-encoded).
2. AcoustID (Chromaprint's ``fpcalc``; needs ``acoustid_api_key``) and, if enabled, Shazam
   (shazamio, unofficial: run in its own process, see ``shazam_probe``) say what it is.
   Answers are cached under ``config_dir/cache/fingerprint/`` (no match: for a day) and
   requests are rate-limited. A service that fails is not asked again for this job.
3. Matches are votes on the title the segment already has. Per service, its best match
   with that title agrees (confidence up, "title confirmed by fingerprint"); otherwise its
   best match disagrees (confidence down, a reason naming what it heard, and the setlist
   entry it matches, if any). A vote weighs the match score, halved when the artist is
   not the show's. Titles from the setlist, chapters or banter are never replaced.
4. A "Track NN" song (no title from anywhere else) takes the title of its best match if
   that weighs at least ``fingerprint_min_score`` and is by the show's artist or confirmed
   by the other service ("title from fingerprint"). Otherwise what was heard is noted.

Live recordings match studio fingerprints poorly, so most songs get no vote at all.
Anything failing leaves the plan exactly as it was.
"""

from __future__ import annotations

import functools
import json
import logging
import re
import subprocess
import sys
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import requests
from pydantic import BaseModel
from rapidfuzz import fuzz
from rapidfuzz.utils import default_process

from concert_splitter import progress
from concert_splitter.config import Settings
from concert_splitter.decide.segments import UNLABELED_FACTOR
from concert_splitter.ingest.tools import IngestError, run_cmd
from concert_splitter.models import AudioAssets, Segment, SetlistEntry, SplitPlan
from concert_splitter.priors.http import JsonCache, RateLimiter, Response
from concert_splitter.signals.cache import signal_cache_key
from concert_splitter.signals.shazam_probe import NOT_INSTALLED

log = logging.getLogger(__name__)

ACOUSTID_LOOKUP = "https://api.acoustid.org/v2/lookup"
ACOUSTID_INTERVAL_S = 1 / 3  # AcoustID allows 3 requests a second
CACHE_VERSION = 1
FINGERPRINT_TITLE_FACTOR = 0.75  # confidence multiplier for songs titled by a fingerprint
OTHER_ARTIST_FACTOR = 0.5  # vote weight of a match by someone else (a cover? a wrong match?)
ARTIST_MIN_SCORE = 85.0
MIN_CLIP_S = 10.0  # shorter is too little to fingerprint
REQUEST_TIMEOUT_S = 20.0
SHAZAM_TIMEOUT_S = 60.0

# Version tags that don't make it another song: "(Live)", "- 2011 Remaster", "[Demo]"...
_BRACKETS = re.compile(r"\s*[(\[][^)\]]*[)\]]")
_VERSION_SUFFIX = re.compile(
    r"\s+-\s+.*\b(live|remaster(ed)?|version|mix|edit|mono|stereo|demo|acoustic)\b.*$",
    re.IGNORECASE,
)


class Match(BaseModel):
    service: str  # "acoustid" or "shazam"
    title: str
    artist: str | None = None
    score: float | None = None  # AcoustID's 0-1; None: Shazam, which reports none
    mbid: str | None = None  # MusicBrainz recording id (AcoustID)


@dataclass
class Vote:
    match: Match
    weight: float
    agrees: bool


Lookup = Callable[[Path], "list[Match] | None"]  # a clip → its matches (None: it failed)


# ---------------------------------------------------------------------------
# The stage
# ---------------------------------------------------------------------------


def identify(plan: SplitPlan, assets: AudioAssets, settings: Settings) -> SplitPlan:
    """``plan`` with fingerprint votes applied (unchanged if disabled or nothing answers)."""
    if not settings.fingerprint_enabled:
        return plan
    services = available_services(settings)
    songs = [s for s in plan.segments if s.kind == "song" and s.end_s - s.start_s >= MIN_CLIP_S]
    if not services or not songs:
        log.info("fingerprint skipped", extra={"services": list(services), "songs": len(songs)})
        return plan
    progress.step(f"Identifying the songs by fingerprint ({', '.join(services)})")
    matches: dict[int, list[Match]] = {}
    failed: set[str] = set()
    try:
        with tempfile.TemporaryDirectory(dir=assets.analysis_wav.parent) as tmp:
            for n, seg in enumerate(songs):
                matches[seg.index] = window_matches(
                    assets, seg, services, settings, Path(tmp), failed
                )
                progress.advance(n + 1, len(songs), "songs")
        return apply_votes(plan, matches, settings)
    except Exception:  # an optional booster: never the reason a job fails
        log.exception("fingerprint stage failed; plan left as it was")
        return plan


def available_services(settings: Settings) -> dict[str, Lookup]:
    services: dict[str, Lookup] = {}
    if settings.acoustid_api_key is not None:
        services["acoustid"] = functools.partial(acoustid_matches, settings=settings)
    if settings.fingerprint_shazam:
        services["shazam"] = functools.partial(shazam_matches, settings=settings)
    return services


def window(seg: Segment, settings: Settings) -> tuple[float, float]:
    """Start and length of the clip: the segment's middle, on whole seconds (a cut that
    moves a little on a re-run still finds the cached answer)."""
    length = min(settings.fingerprint_window_s, seg.end_s - seg.start_s)
    start = round((seg.start_s + seg.end_s - length) / 2)
    start = min(max(start, seg.start_s), seg.end_s - length)
    return round(start, 3), round(length, 3)


def window_matches(
    assets: AudioAssets,
    seg: Segment,
    services: dict[str, Lookup],
    settings: Settings,
    tmp: Path,
    failed: set[str],
) -> list[Match]:
    """Every service's matches for ``seg``'s clip, from the cache where possible."""
    start, length = window(seg, settings)
    cache = JsonCache(settings.config_dir / "cache" / "fingerprint")
    clip: Path | None = None
    out: list[Match] = []
    for name, lookup in services.items():
        if name in failed:
            continue
        key = signal_cache_key(
            assets.analysis_wav, service=name, start=start, length=length, v=CACHE_VERSION
        )
        if (hit := cache.get(key)) is not None:
            out.extend(Match.model_validate(m) for m in hit.body or [])
            continue
        if clip is None:
            clip = tmp / f"{seg.index:03d}.wav"
            try:
                run_cmd(["ffmpeg", "-nostdin", "-v", "error", "-y", "-ss", f"{start:.3f}",
                         "-t", f"{length:.3f}", "-i", str(assets.analysis_wav), "-c", "copy",
                         str(clip)])  # fmt: skip
            except IngestError as e:
                log.warning("fingerprint clip failed", extra={"error": str(e)})
                return out
        found = lookup(clip)
        if found is None:
            failed.add(name)
            log.warning("fingerprint service failed; not asking it again", extra={"service": name})
            continue
        body = [m.model_dump() for m in found]
        cache.put(key, name, Response(status=200 if found else 404, body=body))
        out.extend(found)
    return out


# ---------------------------------------------------------------------------
# AcoustID
# ---------------------------------------------------------------------------


@functools.cache
def _limiter(service: str, interval_s: float) -> RateLimiter:
    """One per service (and interval) for the process, so the limit holds across jobs."""
    return RateLimiter(interval_s)


def fpcalc(clip: Path) -> tuple[int, str] | None:
    """Chromaprint's duration (s) and fingerprint of ``clip``."""
    try:
        out = json.loads(run_cmd(["fpcalc", "-json", "-length", "120", str(clip)]).stdout)
        return round(out["duration"]), out["fingerprint"]
    except (IngestError, ValueError, KeyError) as e:
        log.warning("fpcalc failed", extra={"error": str(e)})
        return None


def acoustid_matches(
    clip: Path, settings: Settings, post: Callable[..., requests.Response] = requests.post
) -> list[Match] | None:
    fp = fpcalc(clip)
    if fp is None or settings.acoustid_api_key is None:
        return None
    duration, fingerprint = fp
    # POST, not GET: the key and the fingerprint stay out of URLs, so out of error messages
    data = {
        "client": settings.acoustid_api_key.get_secret_value(),
        "meta": "recordings",
        "duration": duration,
        "fingerprint": fingerprint,
    }
    _limiter("acoustid", ACOUSTID_INTERVAL_S).wait()
    try:
        r = post(ACOUSTID_LOOKUP, data=data, timeout=REQUEST_TIMEOUT_S)
        body = r.json()
    except (requests.RequestException, ValueError) as e:
        log.warning("acoustid request failed", extra={"error": type(e).__name__})
        return None
    if body.get("status") != "ok":
        error = (body.get("error") or {}).get("message")
        log.warning("acoustid lookup failed", extra={"status": r.status_code, "error": error})
        return None
    return parse_acoustid(body)


def parse_acoustid(body: dict) -> list[Match]:
    out: list[Match] = []
    for result in body.get("results") or []:
        for rec in result.get("recordings") or []:
            if not rec.get("title"):
                continue
            artists = ", ".join(a["name"] for a in rec.get("artists") or [] if a.get("name"))
            score = float(result.get("score") or 0.0)
            out.append(Match(service="acoustid", title=rec["title"], artist=artists or None,
                             score=score, mbid=rec.get("id")))  # fmt: skip
    return out


# ---------------------------------------------------------------------------
# Shazam
# ---------------------------------------------------------------------------


def shazam_matches(clip: Path, settings: Settings) -> list[Match] | None:
    _limiter("shazam", settings.fingerprint_shazam_interval_s).wait()
    args = [sys.executable, "-m", "concert_splitter.signals.shazam_probe", str(clip)]
    try:
        proc = subprocess.run(
            args, capture_output=True, text=True, timeout=SHAZAM_TIMEOUT_S, check=False
        )
    except (OSError, subprocess.TimeoutExpired) as e:
        log.warning("shazam failed", extra={"error": type(e).__name__})
        return None
    if proc.returncode != 0:
        why = "not installed" if proc.returncode == NOT_INSTALLED else proc.stderr.strip()[-500:]
        log.warning("shazam failed", extra={"exit": proc.returncode, "error": why})
        return None
    try:
        found = json.loads(proc.stdout)
    except ValueError:
        log.warning("shazam answered something else", extra={"stdout": proc.stdout[:200]})
        return None
    if not found.get("title"):
        return []
    return [Match(service="shazam", title=found["title"], artist=found.get("artist"))]


# ---------------------------------------------------------------------------
# Votes
# ---------------------------------------------------------------------------


def _norm(title: str) -> str:
    bare = _VERSION_SUFFIX.sub("", _BRACKETS.sub("", title)).strip()
    return bare or title


def same_title(a: str, b: str, settings: Settings) -> bool:
    score = fuzz.ratio(_norm(a), _norm(b), processor=default_process)
    return score >= settings.fingerprint_title_min_score


def same_artist(a: str, b: str) -> bool:
    return fuzz.token_set_ratio(a, b, processor=default_process) >= ARTIST_MIN_SCORE


def weight(m: Match, artist: str | None, settings: Settings) -> float:
    """How much a match counts: its score (0 if too weak), halved for another artist."""
    score = settings.fingerprint_shazam_score if m.score is None else m.score
    if score < settings.fingerprint_min_score:
        return 0.0
    if artist and m.artist and not same_artist(artist, m.artist):
        score *= OTHER_ARTIST_FACTOR
    return score


def votes_for(
    title: str, matches: Sequence[Match], artist: str | None, settings: Settings
) -> list[Vote]:
    """One vote per service: its best match for ``title``, else its best match."""
    votes: list[Vote] = []
    for service in dict.fromkeys(m.service for m in matches):
        weighed = [(m, w) for m in matches if m.service == service
                   if (w := weight(m, artist, settings)) > 0]  # fmt: skip
        agreeing = [(m, w) for m, w in weighed if same_title(m.title, title, settings)]
        if agreeing:
            votes.append(Vote(*max(agreeing, key=lambda x: x[1]), agrees=True))
        elif weighed:
            votes.append(Vote(*max(weighed, key=lambda x: x[1]), agrees=False))
    return votes


def _label(v: Vote) -> str:
    return v.match.service if v.match.score is None else f"{v.match.service} {v.match.score:.2f}"


def _heard(m: Match, entries: Sequence[SetlistEntry], settings: Settings) -> str:
    for e in entries:
        if same_title(m.title, e.title, settings):
            return f"setlist entry {e.position} ({e.title!r})"
    return repr(m.title) + (f" by {m.artist}" if m.artist else "")


def _names_it(best: Vote, others: Sequence[Vote], artist: str | None, settings: Settings) -> bool:
    """Whether a match may title a "Track NN" song: strong enough, and the show's artist or
    confirmed by another service (Shazam alone has named a synthetic chord as a real song)."""
    if best.weight < settings.fingerprint_min_score:
        return False
    by_the_band = bool(artist and best.match.artist and same_artist(artist, best.match.artist))
    return by_the_band or any(v.agrees for v in others)


def apply_votes(plan: SplitPlan, matches: dict[int, list[Match]], settings: Settings) -> SplitPlan:
    """``plan`` with each segment's votes applied; segments without matches are untouched."""
    artist, entries = plan.priors.artist, plan.priors.entries
    gain, loss = settings.fingerprint_agree_gain, settings.fingerprint_disagree_loss
    segments: list[Segment] = []
    tally = {"agree": 0, "disagree": 0, "titled": 0}
    for seg in plan.segments:
        found = matches.get(seg.index) or []
        if seg.kind != "song" or not found:
            segments.append(seg)
            continue
        title, conf, reasons = seg.title, seg.confidence, list(seg.reasons)
        votes = votes_for(title, found, artist, settings)

        def hears(v: Vote) -> str:
            return f"fingerprint ({_label(v)}) hears {_heard(v.match, entries, settings)}"

        if "unlabeled" in reasons:  # "Track NN": nothing to vote on, but a match may name it
            best = max(votes, key=lambda v: v.weight, default=None)
            others = [] if best is None else votes_for(
                _norm(best.match.title),
                [m for m in found if m.service != best.match.service], artist, settings,
            )  # fmt: skip
            if best is None or not _names_it(best, others, artist, settings):
                reasons.extend(hears(v) for v in votes)  # not enough to go by: noted only
                votes = []
            else:
                title = _norm(best.match.title)
                conf = conf / UNLABELED_FACTOR * FINGERPRINT_TITLE_FACTOR
                reasons = [r for r in reasons if r != "unlabeled"]
                reasons.append(f"title from fingerprint ({_label(best)})")
                tally["titled"] += 1
                votes = others
        for v in votes:
            if v.agrees:
                conf += (1.0 - conf) * gain * v.weight
                reasons.append(f"title confirmed by fingerprint ({_label(v)})")
            else:
                conf *= 1.0 - loss * v.weight
                reasons.append(hears(v))
            tally["agree" if v.agrees else "disagree"] += 1
        update = {"title": title, "confidence": min(max(conf, 0.0), 1.0), "reasons": reasons}
        segments.append(seg.model_copy(update=update))
    log.info("fingerprint votes", extra={"songs_matched": sum(bool(m) for m in matches.values()),
                                         **tally})  # fmt: skip
    return plan.model_copy(update={"segments": segments})
