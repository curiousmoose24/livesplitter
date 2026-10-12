"""Pick the torch device from ``settings.device``, falling back to CPU with a reason.

Also the GPU checks for the image (``cs check``): the GTX 1080 is sm_61, and CUDA builds
have been dropping Pascal, so a torch or CTranslate2 upgrade must not silently lose it.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from concert_splitter.config import Device

log = logging.getLogger(__name__)

PASCAL = (6, 1)  # GTX 1080: the deployment target
NO_DEVICE = "no CUDA device available"


def runs_on(archs: list[str], capability: tuple[int, int]) -> bool:
    """Whether a build for ``archs`` has code a ``capability`` card can run.

    Kernels for its own architecture or an older minor version of the same major one
    (sm_60 code runs on sm_61), or PTX at or below it to JIT.
    """
    major, minor = capability
    for arch in archs:
        m = re.fullmatch(r"(sm|compute)_(\d+)(\d)[a-z]?", arch)  # sm_120: 12.0, not 1.20
        if not m:
            continue
        a_major, a_minor = int(m[2]), int(m[3])
        if m[1] == "sm" and a_major == major and a_minor <= minor:
            return True
        if m[1] == "compute" and (a_major, a_minor) <= (major, minor):
            return True
    return False


def build_archs() -> list[str]:
    """The architectures this torch was compiled for (no GPU needed)."""
    import torch

    try:
        flags = torch._C._cuda_getArchFlags()  # compile-time list, works without a driver
    except AttributeError:  # a CPU-only build
        return []
    return str(flags or "").split() or torch.cuda.get_arch_list()


def cuda_problem() -> str | None:
    """Why CUDA can't be used, or None if it can."""
    import torch

    if not torch.cuda.is_available():
        return NO_DEVICE
    capability = torch.cuda.get_device_capability()
    archs = torch.cuda.get_arch_list()
    if runs_on(archs, capability):
        return None
    major, minor = capability
    return f"this torch build has no kernels for sm_{major}{minor} (built for {archs})"


def resolve_device(preference: Device) -> str:
    """``"cuda"`` or ``"cpu"``. ``auto`` and ``cuda`` both fall back to CPU when needed."""
    if preference == "cpu":
        return "cpu"
    return _pick(preference, cuda_problem())


def _pick(preference: Device, problem: str | None) -> str:
    if preference == "cpu":
        return "cpu"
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


def whisper_problem() -> str | None:
    """Why faster-whisper's CTranslate2 can't use the GPU, or None if it can (task 13)."""
    return _whisper_cuda()[0]


def _whisper_cuda() -> tuple[str | None, list[str]]:
    """(problem, CUDA compute types) for CTranslate2."""
    try:
        import ctranslate2
    except ImportError:
        return "faster-whisper is not installed", []
    if ctranslate2.get_cuda_device_count() == 0:
        return "CTranslate2 sees no CUDA device (or is a CPU-only build)", []
    try:
        types = ctranslate2.get_supported_compute_types("cuda")
    except (RuntimeError, ValueError) as e:  # missing cuBLAS/cuDNN libraries, driver, ...
        return f"CTranslate2 can't use CUDA: {e}", []
    return None, sorted(types)


def report(preference: Device) -> dict[str, Any]:
    """Everything worth logging about the compute setup (``cs check``, ``cs serve``)."""
    import torch

    problem = cuda_problem()
    device = _pick(preference, problem)
    out: dict[str, Any] = {
        "device": device,
        "device_name": device_name(device),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "torch_archs": build_archs(),
        "cuda_problem": problem,
    }
    if problem != NO_DEVICE:
        major, minor = torch.cuda.get_device_capability()
        out["capability"] = f"sm_{major}{minor}"
    try:
        import ctranslate2
    except ImportError:
        out["ctranslate2"] = None
        return out
    out["ctranslate2"] = ctranslate2.__version__
    out["whisper_problem"], types = _whisper_cuda()
    if types:
        out["whisper_compute_types"] = types
    return out
