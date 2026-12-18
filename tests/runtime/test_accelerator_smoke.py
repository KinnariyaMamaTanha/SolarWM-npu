from __future__ import annotations

import importlib
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from solar.runtime import accel


@pytest.mark.parametrize("selection", ("cpu", "cuda", "npu", "auto"))
def test_smoke_import_and_accelerator_failure(selection, monkeypatch, capsys):
    smoke = importlib.import_module("tools.accelerator_smoke")
    monkeypatch.setenv("SOLAR_ACCELERATOR", selection)
    if selection != "cpu":

        def unavailable(requested=None):
            return accel.AcceleratorProbe(
                requested=selection,
                kind="cuda" if selection == "cuda" else "npu",
                available=False,
                device_count=0,
                dist_backend="nccl" if selection == "cuda" else "hccl",
                torch_available=True,
                error_code="accelerator_unavailable",
                error_message="no visible devices",
            )

        monkeypatch.setattr(accel, "probe_accelerator", unavailable)
    assert smoke.main() != 0
    captured = capsys.readouterr()
    assert not captured.out
    assert f"SOLAR_ACCELERATOR={selection}" in captured.err
    expected_message = "required" if selection == "cpu" else "no visible devices"
    assert expected_message in captured.err
    assert "Traceback" not in captured.err


def test_smoke_module_cpu_exit():
    root = Path(__file__).resolve().parents[2]
    result = subprocess.run(
        [sys.executable, "-m", "tools.accelerator_smoke"],
        cwd=root,
        env={**os.environ, "SOLAR_ACCELERATOR": "cpu", "TMPDIR": str(root / ".pytest_cache")},
        text=True,
        capture_output=True,
        timeout=30,
    )
    assert result.returncode != 0
    assert "SOLAR_ACCELERATOR=cpu" in result.stderr
    assert "CUDA or NPU required" in result.stderr
    assert "Traceback" not in result.stderr


def test_cuda_short_queries_restore_padded_output_and_gradients(monkeypatch):
    import torch

    wan = importlib.import_module("solar.backends.wan22.runtime.modeling.attention")

    class CUDAView:
        device = SimpleNamespace(type="cuda")

        def __init__(self, tensor):
            self.tensor = tensor

        def __getattr__(self, name):
            return getattr(self.tensor, name)

        def __iter__(self):
            return iter(self.tensor)

    monkeypatch.setattr(wan, "FLASH_ATTN_2_AVAILABLE", True)
    monkeypatch.setattr(wan, "FLASH_ATTN_3_AVAILABLE", False)
    monkeypatch.setattr(
        wan,
        "flash_attn",
        SimpleNamespace(flash_attn_varlen_func=lambda **kwargs: kwargs["q"]),
        raising=False,
    )
    q = torch.randn(2, 16, 4, 64, dtype=torch.float16, requires_grad=True)
    k = torch.zeros_like(q)
    out = wan.attention(
        *(CUDAView(x) for x in (q, k, k)),
        q_lens=torch.tensor([10, 16], dtype=torch.int32),
        k_lens=torch.tensor([12, 16], dtype=torch.int32),
        dtype=torch.float16,
    )
    assert out.shape == q.shape
    assert torch.equal(out[0, :10], q[0, :10])
    assert torch.count_nonzero(out[0, 10:]) == 0
    out.sum().backward()
    assert torch.count_nonzero(q.grad[0, 10:]) == 0
    assert torch.equal(q.grad[1], torch.ones_like(q[1]))
