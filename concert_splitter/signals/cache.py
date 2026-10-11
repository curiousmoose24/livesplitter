"""Cache keys for signal files: the analysis audio plus everything that shapes the output."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def file_sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def signal_cache_key(analysis_wav: Path, **params: Any) -> str:
    """Hash of the WAV's content and the parameters (model, window, version, ...)."""
    blob = json.dumps({"wav": file_sha256(analysis_wav), **params}, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()
