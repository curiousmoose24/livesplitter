"""Settings changed from the UI, kept in ``config_dir/settings.json``.

Only a few settings are editable there. A saved value wins over the environment
(it is the more recent choice); delete the file to go back to the environment.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

from pydantic import BaseModel, Field, ValidationError

from concert_splitter.config import Settings

log = logging.getLogger(__name__)

PREFS_FILE = "settings.json"


class Prefs(BaseModel):
    """The settings the UI can change."""

    auto_export_min_confidence: float | None = Field(default=None, ge=0, le=1)


def prefs_path(settings: Settings) -> Path:
    return settings.config_dir / PREFS_FILE


def current(settings: Settings) -> Prefs:
    return Prefs.model_validate({k: getattr(settings, k) for k in Prefs.model_fields})


def apply_saved(settings: Settings) -> Settings:
    """Overlay the saved values onto ``settings`` (in place; returned for chaining)."""
    path = prefs_path(settings)
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
        prefs = Prefs.model_validate(saved)
    except FileNotFoundError:
        return settings
    except (OSError, ValueError, ValidationError):
        log.exception("ignoring unreadable UI settings", extra={"path": str(path)})
        return settings
    for name in prefs.model_fields_set:
        setattr(settings, name, getattr(prefs, name))
    return settings


def save(settings: Settings, prefs: Prefs) -> Prefs:
    """Persist ``prefs`` and apply them to ``settings`` (shared with the worker)."""
    path = prefs_path(settings)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.part")
    tmp.write_text(prefs.model_dump_json(indent=2), encoding="utf-8")
    os.replace(tmp, path)
    for name in Prefs.model_fields:
        setattr(settings, name, getattr(prefs, name))
    log.info("settings saved", extra=prefs.model_dump())
    return prefs
