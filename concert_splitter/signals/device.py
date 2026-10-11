"""Pick the torch device from ``settings.device``, falling back to CPU with a reason."""

from __future__ import annotations

import logging
import re

from concert_splitter.config import Device

log = logging.getLogger(__name__)


def cuda_problem() -> str | None:
    """Why CUDA can't be used, or None if it can.

    A card needs kernels for its own architecture or an older minor version of the same
    major one (sm_60 code runs on a GTX 1080's sm_61), or PTX at or below it to JIT.
    """
    import torch

    if not torch.cuda.is_available():
        return "no CUDA device available"
    major, minor = torch.cuda.get_device_capability()
    archs = torch.cuda.get_arch_list()
    for arch in archs:
        m = re.fullmatch(r"(sm|compute)_(\d)(\d+)\w?", arch)
        if not m:
            continue
        a_major, a_minor = int(m[2]), int(m[3])
        if m[1] == "sm" and a_major == major and a_minor <= minor:
            return None
        if m[1] == "compute" and (a_major, a_minor) <= (major, minor):
            return None
    return f"this torch build has no kernels for sm_{major}{minor} (built for {archs})"


def resolve_device(preference: Device) -> str:
    """``"cuda"`` or ``"cpu"``. ``auto`` and ``cuda`` both fall back to CPU when needed."""
    if preference == "cpu":
        return "cpu"
    problem = cuda_problem()
    if problem is None:
        return "cuda"
    level = logging.WARNING if preference == "cuda" else logging.INFO
    log.log(level, "using CPU", extra={"requested": preference, "reason": problem})
    return "cpu"


def device_name(device: str) -> str:
    if device == "cuda":
        import torch

        return torch.cuda.get_device_name()
    return "cpu"
