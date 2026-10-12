"""Settings changed from the UI, kept in ``config_dir/settings.json``.

Only a few settings are editable there. A saved value wins over the environment
(it is the more recent choice); delete the file to go back to the environment.
The file holds only the settings the UI has set, so the others keep following it.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from concert_splitter.config import ExportFormat, Settings

log = logging.getLogger(__name__)

PREFS_FILE = "settings.json"


class Prefs(BaseModel):
    """The settings the UI can change. A PUT changes only the fields it sends."""

    auto_export_min_confidence: float | None = Field(default=None, ge=0, le=1)
    output_dir: Path | None = None  # a folder under output_root; null is refused
    export_format: ExportFormat = "original"
    export_bitrate_kbps: int | None = Field(default=None, ge=32, le=512)  # None: the default


class FolderError(ValueError):
    """A folder the UI may not browse or export to."""


class Folders(BaseModel):
    """One level of the output folder picker."""

    path: Path
    root: Path
    parent: Path | None  # None at the root: the picker can't go above it
    folders: list[str]
    writable: bool


def prefs_path(settings: Settings) -> Path:
    return settings.config_dir / PREFS_FILE


def current(settings: Settings) -> Prefs:
    return Prefs.model_validate({k: getattr(settings, k) for k in Prefs.model_fields})


def _root(settings: Settings) -> Path:
    return (settings.output_root or settings.output_dir).resolve()


def folder_under_root(settings: Settings, path: Path | str) -> Path:
    """``path`` resolved (relative to ``output_root``), if it is an existing folder under
    ``output_root`` and outside the service's own folders: albums written into the
    watch folder would be split again."""
    root = _root(settings)
    resolved = (root / path).resolve()
    if not resolved.is_relative_to(root):
        raise FolderError(f"{path} is outside {root}")
    if not resolved.is_dir():
        raise FolderError(f"{resolved} is not a folder")
    if own := _own_folder(settings, resolved):
        raise FolderError(f"{resolved} is inside {own}, which the service uses itself")
    return resolved


def _own_folder(settings: Settings, folder: Path) -> Path | None:
    """The service folder (input, config, work) that ``folder`` is in, if any. Compared
    as files, not paths: the inbox can be mounted twice (``/input``, ``/music/inbox``)."""
    own = [d for d in (settings.input_dir, settings.config_dir, settings.work_dir) if d.is_dir()]
    for f in (folder, *folder.parents):
        for d in own:
            if os.path.samefile(f, d):
                return d
    return None


def list_folders(settings: Settings, path: Path | str | None = None) -> Folders:
    root = _root(settings)
    folder = folder_under_root(settings, path or root)
    try:
        with os.scandir(folder) as entries:
            names = [e.name for e in entries if e.is_dir() and not e.name.startswith(".")]
    except OSError as e:
        raise FolderError(f"can't read {folder}: {e.strerror}") from e
    return Folders(
        path=folder,
        root=root,
        parent=None if folder == root else folder.parent,
        folders=sorted(
            (n for n in names if not _own_folder(settings, folder / n)), key=str.casefold
        ),
        writable=os.access(folder, os.W_OK | os.X_OK),
    )


def make_folder(settings: Settings, parent: Path | str, name: str) -> Path:
    """Create ``parent/name`` (one level; an existing one is fine) and return it."""
    name = name.strip()
    if not name or name.startswith(".") or "/" in name or "\0" in name:
        raise FolderError(f"{name!r} is not a usable folder name")
    folder = folder_under_root(settings, parent) / name
    try:
        folder.mkdir(exist_ok=True)
    except OSError as e:
        raise FolderError(f"can't create {folder}: {e.strerror}") from e
    log.info("folder created", extra={"path": str(folder)})
    return folder


def _checked(settings: Settings, prefs: Prefs) -> Prefs:
    """``prefs`` with its output folder resolved; ``FolderError`` if it can't be used."""
    if "output_dir" not in prefs.model_fields_set:
        return prefs
    if prefs.output_dir is None:
        raise FolderError("the output folder can't be empty")
    folder = folder_under_root(settings, prefs.output_dir)
    if not os.access(folder, os.W_OK | os.X_OK):
        raise FolderError(f"{folder} is not writable")
    return prefs.model_copy(update={"output_dir": folder})


def _read(path: Path) -> dict[str, Any]:
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    if not isinstance(saved, dict):
        raise ValueError("not a JSON object")
    return saved


def apply_saved(settings: Settings) -> Settings:
    """Overlay the saved values onto ``settings`` (in place; returned for chaining)."""
    path = prefs_path(settings)
    try:
        prefs = Prefs.model_validate(_read(path))
    except (OSError, ValueError, ValidationError):
        log.exception("ignoring unreadable UI settings", extra={"path": str(path)})
        return settings
    names = set(prefs.model_fields_set)
    try:
        prefs = _checked(settings, prefs)
    except FolderError as e:  # e.g. the folder was removed: export where the env says
        log.warning("ignoring the saved output folder", extra={"error": str(e)})
        names.discard("output_dir")
    for name in names:
        setattr(settings, name, getattr(prefs, name))
    return settings


def save(settings: Settings, prefs: Prefs) -> Prefs:
    """Persist the fields ``prefs`` sets and apply them to ``settings`` (shared with the
    worker). Raises ``FolderError`` for an output folder that can't be used."""
    prefs = _checked(settings, prefs)
    changed = prefs.model_dump(mode="json", include=prefs.model_fields_set)
    path = prefs_path(settings)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        saved = _read(path)
    except (OSError, ValueError):
        saved = {}  # unreadable: start over with what the UI sends now
    tmp = path.with_name(f"{path.name}.part")
    tmp.write_text(json.dumps(saved | changed, indent=2), encoding="utf-8")
    os.replace(tmp, path)
    for name in prefs.model_fields_set:
        setattr(settings, name, getattr(prefs, name))
    log.info("settings saved", extra=changed)
    return current(settings)
