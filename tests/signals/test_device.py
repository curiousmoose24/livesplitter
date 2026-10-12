"""Task 12: the GPU checks behind `cs check` (sm_61 for the GTX 1080)."""

import json

import pytest
import torch
from typer.testing import CliRunner

from concert_splitter.service.cli import app
from concert_splitter.signals import device as dev

runner = CliRunner()


@pytest.mark.parametrize(
    ("archs", "ok"),
    [(["sm_50", "sm_60", "sm_70"], True), (["sm_61"], True), (["sm_70", "sm_75"], False),
     (["sm_75", "compute_60"], True), (["compute_70"], False), ([], False),
     (["sm_90a"], False), (["sm_100", "sm_120", "compute_120"], False)],  # cu128: no Pascal
)  # fmt: skip
def test_runs_on_pascal(archs: list[str], ok: bool) -> None:
    assert dev.runs_on(archs, dev.PASCAL) is ok


def test_build_archs_need_no_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch._C, "_cuda_getArchFlags", lambda: "sm_60 sm_90", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert dev.build_archs() == ["sm_60", "sm_90"]


@pytest.mark.parametrize(("archs", "code"), [(["sm_60"], 0), (["sm_70", "sm_80"], 1)])
def test_check_build_fails_without_sm61_kernels(
    archs: list[str], code: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(dev, "build_archs", lambda: archs)
    r = runner.invoke(app, ["check", "--build"])
    assert r.exit_code == code, r.output
    assert json.loads(r.output)["runs_on_sm_61"] is (code == 0)


@pytest.mark.parametrize(
    ("cuda_problem", "extra", "code"),
    [
        (None, {}, 0),
        (dev.NO_DEVICE, {}, 0),  # CPU host: fine, jobs run on the CPU
        ("this torch build has no kernels for sm_61", {}, 1),
        (None, {"ctranslate2": "4.8.2", "whisper_problem": "no cuDNN"}, 1),
        (dev.NO_DEVICE, {"ctranslate2": "4.8.2", "whisper_problem": "no device"}, 0),
    ],
)
def test_check_at_runtime(
    cuda_problem: str | None, extra: dict, code: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    info = {"device": "cuda" if cuda_problem is None else "cpu", "cuda_problem": cuda_problem}
    monkeypatch.setattr(dev, "report", lambda _pref: {**info, **extra})
    r = runner.invoke(app, ["check"])
    assert r.exit_code == code, r.output


def test_report_on_this_machine() -> None:
    info = dev.report("auto")
    assert info["device"] in ("cuda", "cpu") and info["torch"] == torch.__version__
    assert (info["device"] == "cuda") is (info["cuda_problem"] is None)
