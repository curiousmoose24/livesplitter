"""Settings changed from the UI, kept in ``config_dir/settings.json``.

Only a few settings are editable there. A saved value wins over the environment
(it is the more recent choice); delete the file to go back to the environment.
The file holds only the settings the UI has set, so the others keep following it.

The setlist.fm API key is one of them. It is write-only: ``GET /settings`` says whether
a key is in use, where it comes from and its last characters, never the key itself, and
it is never logged. Removing it in the UI goes back to the environment's key, if any.
The file is readable by the service's user only while it holds a key.

The default input folder (watched; uploads land there) and output folder (albums go
there) are picked under ``input_root`` and ``output_root``: the container's mounts, set
on the host in ``.env`` (``INBOX_DIR``, ``MUSIC_DIR``). The output folder may not be the
input folder or inside it: albums written there would be split again.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, SecretStr, ValidationError

from livesplitter.config import ExportFormat, Settings
from livesplitter.export.layout import safe_name
from livesplitter.priors import online

log = logging.getLogger(__name__)

PREFS_FILE = "settings.json"
SETLISTFM_KEY = "setlistfm_api_key"
KEY_HINT_CHARS = 4  # the key's last characters, to tell which one is in use
FOLDERS = ("input_dir", "output_dir")

Which = Literal["input", "output"]  # which folder a picker browses for


class Prefs(BaseModel):
    """The settings the UI can change. A PUT changes only the fields it sends."""

    auto_export_min_confidence: float | None = Field(default=None, ge=0, le=1)
    input_dir: Path | None = None  # a folder under input_root; null is refused
    output_dir: Path | None = None  # a folder under output_root; null is refused
    export_format: ExportFormat = "original"
    export_bitrate_kbps: int | None = Field(default=None, ge=32, le=512)  # None: the default
    live_folder: bool = False  # live albums in <Artist>/<live_folder_name>/
    live_folder_name: str = Field(default="Live", min_length=1, max_length=100)
    # write-only (see the module docstring); "" or null: remove the one saved here
    setlistfm_api_key: str | None = Field(default=None, max_length=200)


class KeyStatus(BaseModel):
    """Which setlist.fm key is in use, without the key."""

    source: Literal["ui", "environment"] | None  # None: no key, setlist.fm is skipped
    hint: str | None = None  # "…ab12"
    # set by a PUT that saved a key: setlist.fm accepted it, or couldn't be asked
    check: Literal["accepted", "unreachable"] | None = None


class PrefsView(BaseModel):
    """What ``GET /settings`` returns: the settings, and the key's status in its place."""

    auto_export_min_confidence: float | None
    input_dir: Path
    output_dir: Path | None
    export_format: ExportFormat
    export_bitrate_kbps: int | None
    live_folder: bool
    live_folder_name: str
    setlistfm_api_key: KeyStatus


class PrefsError(ValueError):
    """A setting the UI may not save (the API answers 422)."""


class FolderError(PrefsError):
    """A folder the UI may not browse or export to."""


class Folders(BaseModel):
    """One level of a folder picker."""

    path: Path
    root: Path
    parent: Path | None  # None at the root: the picker can't go above it
    folders: list[str]
    writable: bool


def prefs_path(settings: Settings) -> Path:
    return settings.config_dir / PREFS_FILE


def current(settings: Settings, check: KeyStatus | None = None) -> PrefsView:
    values = {k: getattr(settings, k) for k in PrefsView.model_fields if k != SETLISTFM_KEY}
    return PrefsView(**values, setlistfm_api_key=key_status(settings, check))


def key_status(settings: Settings, check: KeyStatus | None = None) -> KeyStatus:
    key = settings.setlistfm_api_key.get_secret_value() if settings.setlistfm_api_key else ""
    if not key:
        return KeyStatus(source=None)
    try:
        from_ui = bool(_read(prefs_path(settings)).get(SETLISTFM_KEY))
    except (OSError, ValueError):
        from_ui = False
    return KeyStatus(
        source="ui" if from_ui else "environment",
        hint="…" + key[-KEY_HINT_CHARS:] if len(key) > 2 * KEY_HINT_CHARS else None,
        check=check.check if check else None,
    )


def _secret(value: str | None) -> SecretStr | None:
    return SecretStr(value) if value else None


def _env_key() -> SecretStr | None:
    """The environment's key: what is left once the UI's is removed."""
    return Settings().setlistfm_api_key


def _root(settings: Settings, which: Which = "output") -> Path:
    if which == "input":
        return (settings.input_root or settings.input_dir).resolve()
    return (settings.output_root or settings.output_dir).resolve()


def folder_under_root(settings: Settings, path: Path | str, which: Which = "output") -> Path:
    """``path`` resolved (relative to the root), if it is an existing folder under the
    input or output root and outside the service's own folders (config and work; and
    for the output, the input folder: albums written there would be split again)."""
    root = _root(settings, which)
    resolved = (root / path).resolve()
    if not resolved.is_relative_to(root):
        raise FolderError(f"{path} is outside {root}")
    if not resolved.is_dir():
        raise FolderError(f"{resolved} is not a folder")
    if own := _own_folder(settings, resolved, which):
        raise FolderError(f"{resolved} is inside {own}, which the service uses itself")
    return resolved


def _own_folder(settings: Settings, folder: Path, which: Which = "output") -> Path | None:
    """The service folder that ``folder`` is in, if any: config and work, and for the
    output the input folder. Compared as files, not paths: the inbox can be mounted
    twice (``/input``, ``/music/inbox``)."""
    dirs = (settings.config_dir, settings.work_dir)
    if which == "output":
        dirs = (settings.input_dir, *dirs)
    own = [d for d in dirs if d.is_dir()]
    for f in (folder, *folder.parents):
        for d in own:
            if os.path.samefile(f, d):
                return d
    return None


def _inside(folder: Path, other: Path) -> bool:
    """``folder`` is ``other`` or inside it (as files: a folder can have two mount paths)."""
    if not (folder.is_dir() and other.is_dir()):
        return False
    return any(os.path.samefile(f, other) for f in (folder, *folder.parents))


def list_folders(
    settings: Settings, path: Path | str | None = None, which: Which = "output"
) -> Folders:
    root = _root(settings, which)
    folder = folder_under_root(settings, path or root, which)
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
            (n for n in names if not _own_folder(settings, folder / n, which)), key=str.casefold
        ),
        writable=os.access(folder, os.W_OK | os.X_OK),
    )


def make_folder(settings: Settings, parent: Path | str, name: str, which: Which = "output") -> Path:
    """Create ``parent/name`` (one level; an existing one is fine) and return it."""
    name = name.strip()
    if not name or name.startswith(".") or "/" in name or "\0" in name:
        raise FolderError(f"{name!r} is not a usable folder name")
    folder = folder_under_root(settings, parent, which) / name
    try:
        folder.mkdir(exist_ok=True)
    except OSError as e:
        raise FolderError(f"can't create {folder}: {e.strerror}") from e
    log.info("folder created", extra={"path": str(folder)})
    return folder


def _checked(settings: Settings, prefs: Prefs) -> Prefs:
    """``prefs`` with its folders resolved; ``FolderError`` if one can't be used."""
    if SETLISTFM_KEY in prefs.model_fields_set:  # "  " is no key; a pasted one may have spaces
        key = (prefs.setlistfm_api_key or "").strip() or None
        prefs = prefs.model_copy(update={SETLISTFM_KEY: key})
    if "live_folder_name" in prefs.model_fields_set:  # one folder name, valid everywhere
        name = prefs.live_folder_name.strip()
        if not name or name.startswith(".") or safe_name(name, "") != name:
            raise PrefsError(f'{name!r} is not a usable folder name (no / \\ : * ? " < > |)')
        prefs = prefs.model_copy(update={"live_folder_name": name})
    folders: dict[str, Path] = {}
    for name in FOLDERS:
        if name not in prefs.model_fields_set:
            continue
        which: Which = "input" if name == "input_dir" else "output"
        value = getattr(prefs, name)
        if value is None:
            raise FolderError(f"the {which} folder can't be empty")
        folder = folder_under_root(settings, value, which)
        if not os.access(folder, os.W_OK | os.X_OK):  # input: uploads, .done/ and .failed/
            raise FolderError(f"{folder} is not writable")
        folders[name] = folder
    if folders:  # the pair as it would be: albums must never land in the watched folder
        inbox = folders.get("input_dir", settings.input_dir)
        out = folders.get("output_dir", settings.output_dir)
        if _inside(out, inbox):
            where = ("is the output folder" if os.path.samefile(out, inbox)
                     else f"would hold the output folder {out}")  # fmt: skip
            raise FolderError(
                f"the input folder {inbox} {where}: exported albums would be split again"
            )
    return prefs.model_copy(update=folders)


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
    names = set(prefs.model_fields_set) - set(FOLDERS)
    for name in FOLDERS:  # one by one: a folder that was removed leaves the other be
        if name not in prefs.model_fields_set:
            continue
        try:
            one = _checked(settings, Prefs.model_validate({name: getattr(prefs, name)}))
        except FolderError as e:  # the environment's folder stays
            log.warning("ignoring a saved folder", extra={"setting": name, "error": str(e)})
            continue
        setattr(settings, name, getattr(one, name))
    prefs = _checked(settings, Prefs.model_validate(prefs.model_dump(include=names)))
    for name in names:
        value = getattr(prefs, name)
        if name == SETLISTFM_KEY:
            if not value:
                continue  # a removed key: the environment's stays
            value = _secret(value)
        setattr(settings, name, value)
    return settings


def save(settings: Settings, prefs: Prefs) -> PrefsView:
    """Persist the fields ``prefs`` sets and apply them to ``settings`` (shared with the
    worker). Raises ``FolderError`` for a folder that can't be used, and
    ``PrefsError`` for a setlist.fm key that setlist.fm refuses."""
    prefs = _checked(settings, prefs)
    check = None
    key = prefs.setlistfm_api_key if SETLISTFM_KEY in prefs.model_fields_set else None
    if key:
        accepted = online.check_key(key)
        if accepted is False:
            raise PrefsError("setlist.fm refused this API key: check it and try again")
        check = KeyStatus(source="ui", check="accepted" if accepted else "unreachable")
    changed = prefs.model_dump(mode="json", include=prefs.model_fields_set)
    path = prefs_path(settings)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        saved = _read(path)
    except (OSError, ValueError):
        saved = {}  # unreadable: start over with what the UI sends now
    merged = saved | changed
    if not merged.get(SETLISTFM_KEY):
        merged.pop(SETLISTFM_KEY, None)  # removed: the file holds no key at all
    tmp = path.with_name(f"{path.name}.part")
    # created private when it holds a key (the API key is the one secret in it)
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC,
                 0o600 if SETLISTFM_KEY in merged else 0o644)  # fmt: skip
    os.fchmod(fd, 0o600 if SETLISTFM_KEY in merged else 0o644)  # a reused .part too
    with os.fdopen(fd, "w", encoding="utf-8") as out:
        out.write(json.dumps(merged, indent=2))
    os.replace(tmp, path)
    for name in prefs.model_fields_set:
        value = getattr(prefs, name)
        if name == SETLISTFM_KEY:
            value = _secret(value) or _env_key()
        setattr(settings, name, value)
    if SETLISTFM_KEY in changed:  # never the key itself
        changed[SETLISTFM_KEY] = "saved" if key else "removed"
    log.info("settings saved", extra=changed)
    return current(settings, check)
