"""End-to-end pipeline: ingest → priors → signals → decide, then export.

Each stage is a function owned by a later task; until implemented they raise
``NotImplementedError``.
"""

from __future__ import annotations

import gc
import logging
from pathlib import Path

from livesplitter import progress
from livesplitter.config import Settings
from livesplitter.decide.segments import build_plan
from livesplitter.decide.talk import align_around_talk
from livesplitter.export import export as export_plan
from livesplitter.ingest import ingest
from livesplitter.log import stage_timer
from livesplitter.models import AudioAssets, Job, Priors, SignalSet, SplitPlan
from livesplitter.priors.online import build_priors
from livesplitter.signals import banter as banter_stage
from livesplitter.signals import efficientat
from livesplitter.signals import events as events_stage
from livesplitter.signals.banter import banter_signals
from livesplitter.signals.events import sound_event_signals
from livesplitter.signals.fingerprint import identify
from livesplitter.signals.structure import structure_signals

log = logging.getLogger(__name__)


def compute_signals(assets: AudioAssets, settings: Settings) -> SignalSet:
    return sound_event_signals(assets, settings).merge(structure_signals(assets, settings))


def analyze(
    job: Job, settings: Settings | None = None, priors: Priors | None = None
) -> tuple[SplitPlan, AudioAssets]:
    """Run every analysis stage; return the plan and the assets export needs.

    ``priors`` skips the priors stage (review UI: "re-run with these priors").
    """
    settings = settings or Settings()
    with stage_timer(log, "ingest", job_id=job.id):
        assets = ingest(job, settings)
    if priors is None:
        with stage_timer(log, "priors", job_id=job.id):
            priors = build_priors(assets, job, settings)
    with stage_timer(log, "signals", job_id=job.id):
        signals = compute_signals(assets, settings)
    with stage_timer(log, "banter", job_id=job.id):
        banter = banter_signals(assets, signals, priors, settings)
        signals = signals.merge(banter.signals)
    with stage_timer(log, "decide", job_id=job.id):
        n = len(priors.entries)
        progress.step(
            f"Fitting the {n} setlist songs to the audio" if n
            else "Choosing cuts from the audio alone (no setlist found)"
        )  # fmt: skip
        boundaries = align_around_talk(priors, signals, assets.duration_s, settings)
        progress.step("Snapping cuts into gaps, naming and grading the segments")
        plan = build_plan(
            job, priors, signals, boundaries, assets.duration_s, settings, hints=banter.hints
        )
    if settings.fingerprint_enabled:
        with stage_timer(log, "fingerprint", job_id=job.id):
            plan = identify(plan, assets, settings)
    return plan, assets


def release_models() -> bool:
    """Unload the models kept between jobs (sound events, Whisper) and give the GPU memory
    they held back. The next job loads them again (a few seconds). False: none loaded."""
    caches = (events_stage._load, efficientat.session, banter_stage._model)
    if not any(c.cache_info().currsize for c in caches):
        return False
    try:
        import torch
    except ImportError:  # the lite image: CTranslate2 frees Whisper's memory with its object
        torch = None
    cuda = torch is not None and torch.cuda.is_available()
    before = torch.cuda.memory_reserved() if cuda else 0
    for c in caches:
        c.cache_clear()
    gc.collect()  # the last references: CTranslate2 frees Whisper's memory with its object
    if cuda:
        torch.cuda.empty_cache()
    after = torch.cuda.memory_reserved() if cuda else 0
    log.info("models unloaded: the queue is empty",
             extra={"torch_gpu_mb_freed": round((before - after) / 2**20)})  # fmt: skip
    return True


def run(job: Job, settings: Settings | None = None, priors: Priors | None = None) -> SplitPlan:
    return analyze(job, settings, priors)[0]


def export(
    plan: SplitPlan,
    assets: AudioAssets,
    settings: Settings | None = None,
    replace: Path | None = None,
    into: Path | None = None,
) -> list[Path]:
    settings = settings or Settings()
    with stage_timer(log, "export", job_id=plan.job_id):
        return export_plan(plan, assets, settings, replace=replace, into=into)
