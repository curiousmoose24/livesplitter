"""Cache keys for signal files: the analysis audio plus everything that shapes the output."""

from __future__ import annotations

import functools
import hashlib
import json
from pathlib import Path
from typing import Any


def file_sha256(path: Path) -> str:
    """Content hash, computed once per file version (both signal stages key on the WAV)."""
    st = path.stat()
    return _sha256(path.resolve(), st.st_ino, st.st_size, st.st_mtime_ns)


@functools.lru_cache(maxsize=8)
def _sha256(path: Path, inode: int, size: int, mtime_ns: int) -> str:
    del inode, size, mtime_ns  # part of the cache key only: a rewritten file is hashed again
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def signal_cache_key(analysis_wav: Path, **params: Any) -> str:
    """Hash of the WAV's content and the parameters (model, window, version, ...)."""
    blob = json.dumps({"wav": file_sha256(analysis_wav), **params}, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()
