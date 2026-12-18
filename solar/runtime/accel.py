"""Lazy accelerator selection and device-aware runtime operations."""

from __future__ import annotations

import importlib
import os
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any, Literal

from solar.errors import BackendContractError, ConfigurationError

if TYPE_CHECKING:
    import torch

Kind = Literal["cuda", "npu", "cpu"]
Backend = Literal["nccl", "hccl", "gloo"]


@dataclass(frozen=True)
class AcceleratorProbe:
    requested: str
    kind: Kind
    available: bool
    device_count: int
    dist_backend: Backend
    torch_available: bool
    cuda_available: bool = False
    npu_available: bool = False
    torch_npu_version: str | None = None
    hccl_available: bool | None = None
    error_code: str | None = None
    error_message: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def probe_accelerator(requested: str | None = None) -> AcceleratorProbe:
    selection = os.environ.get("SOLAR_ACCELERATOR", "auto") if requested is None else requested
    selection = selection.strip().lower()
    if selection not in {"auto", "cuda", "npu", "cpu"}:
        raise ConfigurationError(
            f"invalid SOLAR_ACCELERATOR={selection!r}; expected auto, cuda, npu, or cpu"
        )
    kind: Kind = selection if selection in {"cuda", "npu"} else "cpu"
    backend: Backend = {"cuda": "nccl", "npu": "hccl", "cpu": "gloo"}[kind]
    values: dict[str, Any] = {
        "requested": selection,
        "kind": kind,
        "available": kind == "cpu",
        "device_count": 0,
        "dist_backend": backend,
        "torch_available": False,
    }

    def failure(code: str, message: str) -> AcceleratorProbe:
        return AcceleratorProbe(**values, error_code=code, error_message=message)

    try:
        torch = importlib.import_module("torch")
    except ImportError as exc:
        return failure("torch_missing", f"Install a matching PyTorch runtime: {exc}")
    values["torch_available"] = True
    if selection == "cpu":
        return AcceleratorProbe(**values)
    if selection in {"auto", "cuda"}:
        cuda = getattr(torch, "cuda", None)
        count = int(cuda.device_count()) if cuda is not None and cuda.is_available() else 0
        values["cuda_available"] = count > 0
        if count > 0:
            values.update(kind="cuda", available=True, device_count=count, dist_backend="nccl")
            return AcceleratorProbe(**values)
        if selection == "cuda":
            return failure(
                "cuda_unavailable", "CUDA has no visible devices; check Torch and drivers"
            )
    try:
        torch_npu = importlib.import_module("torch_npu")
    except ModuleNotFoundError as exc:
        code = "torch_npu_missing" if exc.name == "torch_npu" else "torch_npu_load_failed"
        return failure(code, f"Prepare matching Torch / torch_npu / CANN: {exc}")
    except Exception as exc:
        return failure(
            "torch_npu_load_failed", f"Cannot load torch_npu; check CANN libraries: {exc}"
        )
    values["torch_npu_version"] = (
        str(torch_npu.__version__) if hasattr(torch_npu, "__version__") else None
    )
    dist = getattr(torch, "distributed", None)
    hccl_check = getattr(dist, "is_hccl_available", None)
    if hccl_check is None:
        hccl_check = getattr(getattr(torch_npu, "distributed", None), "is_hccl_available", None)
    if hccl_check is not None:
        values["hccl_available"] = bool(hccl_check())
    npu = getattr(torch, "npu", None)
    try:
        count = int(npu.device_count()) if npu is not None and npu.is_available() else 0
    except Exception as exc:
        return failure(
            "npu_unavailable", f"Cannot query NPU devices; check CANN and visibility: {exc}"
        )
    if count <= 0:
        return failure("npu_unavailable", "NPU has no visible devices; check CANN and visibility")
    values.update(kind="npu", available=True, device_count=count, dist_backend="hccl")
    values["npu_available"] = True
    return AcceleratorProbe(**values)


@dataclass(frozen=True)
class Accelerator:
    kind: Kind
    requested: str
    module: Any
    dist_backend: Backend
    device_count: int

    def device(self, local_rank: int = 0) -> torch.device:
        import torch

        if local_rank < 0 or (self.kind != "cpu" and local_rank >= self.device_count):
            raise BackendContractError(
                f"{self.kind} local_rank={local_rank} outside visible "
                f"device count={self.device_count}"
            )
        return (
            torch.device("cpu") if self.kind == "cpu" else torch.device(self.kind, int(local_rank))
        )

    def bind(self, local_rank: int = 0) -> torch.device:
        device = self.device(local_rank)
        if self.module is not None:
            self.module.set_device(int(local_rank))
        return device

    def _target(self, device: Any) -> Any:
        if device is not None:
            return device
        rank = int(self.module.current_device()) if self.module is not None else 0
        return self.device(rank)

    def synchronize(self, device: Any = None) -> None:
        synchronize(self._target(device))

    def empty_cache(self, device: Any = None) -> None:
        empty_cache(self._target(device))

    def memory_allocated(self, device: Any = None) -> int:
        return memory_allocated(self._target(device))

    def max_memory_allocated(self, device: Any = None) -> int:
        return max_memory_allocated(self._target(device))

    def reset_peak_memory_stats(self, device: Any = None) -> None:
        reset_peak_memory_stats(self._target(device))

    def manual_seed(self, seed: int) -> None:
        if self.module is not None:
            self.module.manual_seed(int(seed))
        else:
            import torch

            torch.random.default_generator.manual_seed(int(seed))

    def manual_seed_all(self, seed: int) -> None:
        if self.module is not None:
            self.module.manual_seed_all(int(seed))
        else:
            self.manual_seed(seed)

    def generator(self, seed: int, *, local_rank: int | None = None, device: Any = None) -> Any:
        if device is not None and local_rank is not None:
            raise BackendContractError("generator accepts either local_rank or device")
        target = self.device(local_rank) if local_rank is not None else self._target(device)
        return make_generator(seed, device=target)

    def get_rng_state(self, device: Any = None) -> Any:
        return get_device_rng_state(self._target(device))

    def set_rng_state(self, state: Any, device: Any = None) -> None:
        set_device_rng_state(state, self._target(device))

    def autocast(self, dtype: Any, *, enabled: bool = True) -> Any:
        return autocast(self.kind, dtype=dtype, enabled=enabled)


def resolve_accelerator(
    *, requested: str | None = None, require_accelerator: bool = False
) -> Accelerator:
    probe = probe_accelerator(requested)
    if not probe.available or (require_accelerator and probe.kind == "cpu"):
        raise BackendContractError(
            f"SOLAR_ACCELERATOR={probe.requested}: {probe.error_code or 'accelerator_required'}: "
            f"{probe.error_message or 'CUDA or NPU required; check drivers and visible devices'}"
        )
    return Accelerator(
        probe.kind,
        probe.requested,
        device_module_for(probe.kind),
        probe.dist_backend,
        probe.device_count,
    )


def device_kind(device_or_tensor: Any) -> str:
    device = getattr(device_or_tensor, "device", device_or_tensor)
    if isinstance(device, str):
        return device.split(":", 1)[0].lower()
    if hasattr(device, "type"):
        return str(device.type)
    raise BackendContractError(f"Expected an explicit device or tensor, got {device_or_tensor!r}")


def device_module_for(device_or_kind: Any) -> Any:
    kind = device_kind(device_or_kind)
    if kind not in {"cuda", "npu"}:
        return None
    torch = importlib.import_module("torch")
    if kind == "npu" and not hasattr(torch, "npu"):
        importlib.import_module("torch_npu")
    return getattr(torch, kind)


def _device_operation(name: str, device: Any, *, default: Any = None) -> Any:
    if device is None:
        device = resolve_accelerator().kind
    module = device_module_for(device)
    if module is None:
        return default
    target = getattr(device, "device", device)
    if name == "empty_cache":
        # empty_cache has no device argument; honor an explicitly indexed device.
        with module.device(target):
            return module.empty_cache()
    return getattr(module, name)(target)


def synchronize(device: Any = None) -> None:
    _device_operation("synchronize", device)


def empty_cache(device: Any = None) -> None:
    _device_operation("empty_cache", device)


def memory_allocated(device: Any = None) -> int:
    return int(_device_operation("memory_allocated", device, default=0))


def max_memory_allocated(device: Any = None) -> int:
    return int(_device_operation("max_memory_allocated", device, default=0))


def reset_peak_memory_stats(device: Any = None) -> None:
    _device_operation("reset_peak_memory_stats", device)


def manual_seed_all(seed: int, *, accelerator: Accelerator | None = None) -> None:
    (resolve_accelerator() if accelerator is None else accelerator).manual_seed_all(seed)


def make_generator(seed: int, *, device: Any) -> Any:
    import torch

    device_module_for(device)
    return torch.Generator(device=device).manual_seed(int(seed))


def get_device_rng_state(device: Any) -> Any:
    module = device_module_for(device)
    if module is None:
        return None
    return module.get_rng_state(device).cpu()


def set_device_rng_state(state: Any, device: Any) -> None:
    import torch

    if not isinstance(state, torch.Tensor) or (
        state.dtype != torch.uint8 or state.ndim != 1 or state.numel() == 0
    ):
        raise BackendContractError("device RNG state must be a non-empty 1D uint8 tensor")
    module = device_module_for(device)
    if module is not None:
        module.set_rng_state(state.cpu(), device)


def autocast(device_or_kind: Any, *, dtype: Any, enabled: bool = True) -> Any:
    import torch

    kind = device_kind(device_or_kind)
    device_module_for(kind)
    return torch.amp.autocast(
        device_type="cpu" if kind == "meta" else kind,
        dtype=dtype,
        enabled=enabled and kind != "meta",
    )


def should_force_sync_transfer(device_or_kind: Any, *, path: str | None = None) -> bool:
    paths = {tag.strip() for tag in os.environ.get("SOLAR_NPU_SYNC_PATHS", "").split(",")}
    paths.discard("")
    return device_kind(device_or_kind) == "npu" and ("all" in paths or path in paths)


def copy_to_device(
    tensor: Any, device: Any, *, non_blocking: bool = False, path: str | None = None
) -> Any:
    return tensor.to(
        device=device,
        non_blocking=non_blocking and not should_force_sync_transfer(device, path=path),
    )


def copy_to_host(tensor: Any, *, non_blocking: bool = False, path: str | None = None) -> Any:
    return tensor.to(
        device="cpu",
        non_blocking=non_blocking and not should_force_sync_transfer(tensor.device, path=path),
    )


def wait_host_transfer(source_device: Any) -> None:
    synchronize(source_device)


def resolve_wan5b_execution_policy(
    config: Mapping[str, Any], *, requested: str | None = None
) -> dict[str, Any]:
    probe = probe_accelerator(requested)
    runtime = config.get("runtime", {})
    compile_flex = runtime.get("compile_flex")
    return {
        "requested_accelerator": probe.requested,
        "accelerator": probe.kind,
        "dist_backend": probe.dist_backend,
        "visible_devices": probe.device_count,
        "attention_backend": {
            "npu": "npu_fusion_attention",
            "cuda": "flash_attention",
            "cpu": "unavailable",
        }[probe.kind],
        "masked_attention_backend": "npu_segmented_attention"
        if probe.kind == "npu"
        else "flex_attention",
        "amp_device_type": probe.kind,
        "amp_dtype": "bfloat16",
        "compile_flex_configured": compile_flex if isinstance(compile_flex, bool) else None,
        "compile_flex_effective": compile_flex is True and probe.kind != "npu",
        "offload_frozen_components": bool(runtime.get("offload_frozen_components", False)),
    }
