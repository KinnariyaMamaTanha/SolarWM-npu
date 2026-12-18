"""Runtime environment inspection."""

from __future__ import annotations

import importlib.metadata
import os
import sys
from typing import Any

from solar.errors import ConfigurationError

from .accel import probe_accelerator


def probe_python_runtime() -> dict[str, Any]:
    """Return a serializable in-container probe without importing a backend."""

    result: dict[str, Any] = {
        "python": sys.executable,
        "python_version": sys.version.split()[0],
    }
    try:
        import torch
    except ImportError:
        result.update({"torch": None, "cuda": None, "cuda_available": False, "nccl": None})
    else:
        result.update(
            {
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "cuda_available": torch.cuda.is_available(),
                "nccl": list(torch.cuda.nccl.version())
                if torch.cuda.is_available() and torch.distributed.is_nccl_available()
                else None,
            }
        )
    packages: dict[str, str] = {}
    for name in ("diffusers", "transformers", "flash-attn", "peft", "safetensors", "torch-npu"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    result["packages"] = packages
    try:
        probe = probe_accelerator()
    except ConfigurationError as exc:
        probe = probe_accelerator("cpu")
        error = {"code": "invalid_accelerator", "message": str(exc)}
    else:
        error = (
            {"code": probe.error_code, "message": probe.error_message}
            if probe.error_code is not None
            else None
        )
    result.update(
        {
            "requested_accelerator": os.environ.get("SOLAR_ACCELERATOR", "auto").strip().lower(),
            "accelerator": probe.kind,
            "visible_devices": probe.device_count,
            "dist_backend": probe.dist_backend,
            "npu_available": probe.npu_available,
            "torch_npu": probe.torch_npu_version or packages.get("torch-npu"),
            "hccl_available": probe.hccl_available,
            "accelerator_error": error,
        }
    )
    return result
