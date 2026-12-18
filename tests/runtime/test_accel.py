from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
import textwrap
from argparse import Namespace
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from solar.errors import BackendContractError, ConfigurationError
from solar.runtime import accel
from solar.runtime.images import probe_python_runtime
from solar.runtime.provenance import build_launch_manifest
from solar.runtime.randomness import seed_process

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs/solar_wm/wan22_ti2v_5b"


@dataclass(frozen=True)
class Device:
    type: str
    index: int | None = None


@pytest.fixture
def runtime(monkeypatch):
    monkeypatch.delenv("SOLAR_ACCELERATOR", raising=False)
    imports = []
    cuda = SimpleNamespace(is_available=lambda: False, device_count=lambda: 0)
    npu = SimpleNamespace(is_available=lambda: False, device_count=lambda: 0)
    fake = SimpleNamespace(
        cuda=cuda,
        npu=npu,
        device=Device,
        distributed=SimpleNamespace(is_hccl_available=lambda: True),
    )
    original = importlib.import_module
    state = SimpleNamespace(torch=fake, npu_error=None, torch_error=None, imports=imports)

    def load(name, *args, **kwargs):
        if name in {"torch", "torch_npu"}:
            imports.append(name)
        if name == "torch":
            if state.torch_error:
                raise state.torch_error
            return fake
        if name == "torch_npu":
            if state.npu_error:
                raise state.npu_error
            return SimpleNamespace(__version__="test-npu")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(accel.importlib, "import_module", load)
    return state


def available(module, count=2):
    module.is_available = lambda: True
    module.device_count = lambda: count


@pytest.mark.parametrize("requested", ["auto", "cuda", "CUDA"])
def test_cuda_selection_never_imports_npu(runtime, requested):
    available(runtime.torch.cuda)
    available(runtime.torch.npu)
    probe = accel.probe_accelerator(requested)
    assert (probe.kind, probe.dist_backend, probe.device_count) == ("cuda", "nccl", 2)
    assert probe.available and probe.cuda_available
    assert "torch_npu" not in runtime.imports
    assert accel.resolve_accelerator(requested=requested).module is runtime.torch.cuda
    assert "torch_npu" not in runtime.imports
    json.dumps(probe.as_dict())


@pytest.mark.parametrize("requested", ["auto", "npu", "NpU"])
def test_npu_selection_imports_lazily(runtime, requested):
    available(runtime.torch.npu)
    assert not runtime.imports
    probe = accel.probe_accelerator(requested)
    assert (probe.kind, probe.dist_backend, probe.device_count) == ("npu", "hccl", 2)
    assert probe.npu_available and probe.torch_npu_version == "test-npu"
    assert probe.hccl_available
    assert runtime.imports == ["torch", "torch_npu"]


def test_explicit_npu_wins_when_both_available(runtime):
    available(runtime.torch.cuda)
    available(runtime.torch.npu)
    assert accel.resolve_accelerator(requested="npu").kind == "npu"
    assert "torch_npu" in runtime.imports


@pytest.mark.parametrize("requested", ["auto", "cpu"])
def test_cpu_selection_and_heavy_tasks_fail_closed(runtime, requested):
    probe = accel.probe_accelerator(requested)
    assert (probe.kind, probe.dist_backend, probe.device_count) == ("cpu", "gloo", 0)
    assert probe.available
    assert accel.resolve_accelerator(requested=requested).kind == "cpu"
    with pytest.raises(BackendContractError, match="SOLAR_ACCELERATOR="):
        accel.resolve_accelerator(requested=requested, require_accelerator=True)
    if requested == "cpu":
        assert "torch_npu" not in runtime.imports


@pytest.mark.parametrize("requested", ["auto", "cuda", "npu", "cpu"])
def test_missing_torch(runtime, requested):
    runtime.torch_error = ModuleNotFoundError("torch missing", name="torch")
    probe = accel.probe_accelerator(requested)
    assert not probe.torch_available
    assert probe.error_code == "torch_missing"
    assert "torch_npu" not in runtime.imports
    if requested in {"auto", "cpu"}:
        assert probe.kind == "cpu" and probe.dist_backend == "gloo" and probe.available


@pytest.mark.parametrize(
    "error,code",
    [
        (ModuleNotFoundError("torch_npu missing", name="torch_npu"), "torch_npu_missing"),
        (ModuleNotFoundError("dependency missing", name="dependency"), "torch_npu_load_failed"),
        (ImportError("ABI mismatch"), "torch_npu_load_failed"),
        (OSError("CANN library missing"), "torch_npu_load_failed"),
        (RuntimeError("registration failed"), "torch_npu_load_failed"),
    ],
)
def test_broken_npu_install(runtime, error, code):
    runtime.npu_error = error
    probe = accel.probe_accelerator("npu")
    assert not probe.available and probe.error_code == code
    assert str(error) in probe.error_message
    with pytest.raises(BackendContractError, match=code):
        accel.resolve_accelerator(requested="npu")
    auto = accel.probe_accelerator("auto")
    assert auto.kind == "cpu" and auto.available and auto.error_code == code


@pytest.mark.parametrize("mode", ["absent", "false", "zero"])
def test_npu_unavailable(runtime, mode):
    if mode == "absent":
        del runtime.torch.npu
    elif mode == "zero":
        available(runtime.torch.npu, count=0)
    probe = accel.probe_accelerator("npu")
    assert probe.error_code == "npu_unavailable" and not probe.available
    with pytest.raises(BackendContractError, match="npu_unavailable"):
        accel.resolve_accelerator(requested="npu")


def test_explicit_cuda_unavailable_does_not_try_npu(runtime):
    available(runtime.torch.npu)
    with pytest.raises(BackendContractError, match="cuda_unavailable"):
        accel.resolve_accelerator(requested="cuda")
    assert "torch_npu" not in runtime.imports


def test_invalid_selection_and_serializable_environment(monkeypatch):
    monkeypatch.setenv("SOLAR_ACCELERATOR", "invalid")
    with pytest.raises(ConfigurationError, match="SOLAR_ACCELERATOR"):
        accel.probe_accelerator()
    with pytest.raises(ConfigurationError):
        accel.resolve_accelerator()
    result = probe_python_runtime()
    assert result["accelerator_error"]["code"] == "invalid_accelerator"
    assert {"python", "python_version", "torch", "cuda", "cuda_available", "nccl", "packages"} <= (
        result.keys()
    )
    json.dumps(result)


@pytest.mark.parametrize("kind", ["cuda", "npu", "cpu"])
def test_indexed_device_and_bind(runtime, monkeypatch, kind):
    monkeypatch.setattr(torch, "device", Device)
    module = None if kind == "cpu" else getattr(runtime.torch, kind)
    if module:
        available(module)
        module.set_device = Mock()
    accelerator = accel.resolve_accelerator(requested=kind)
    assert accelerator.bind(1) == Device(kind, None if kind == "cpu" else 1)
    if module:
        module.set_device.assert_called_once_with(1)
    with pytest.raises(BackendContractError, match="local_rank=-1"):
        accelerator.device(-1)
    if module:
        with pytest.raises(BackendContractError, match="device count=2"):
            accelerator.bind(2)
        module.set_device.assert_called_once_with(1)


@pytest.mark.parametrize("kind,backend", [("cuda", "nccl"), ("npu", "hccl")])
@pytest.mark.parametrize("owned", [True, False])
def test_torchrun_bind_order_and_partial_failure(monkeypatch, kind, backend, owned):
    from solar.backends.wan22.runtime import distributed
    from solar.backends.wan22.runtime import sequence_parallel as sp

    events = []
    accelerator = accel.Accelerator(kind, kind, None, backend, 2)
    monkeypatch.setattr(distributed, "resolve_accelerator", lambda **kw: accelerator)
    monkeypatch.setattr(accel.Accelerator, "bind", lambda self, rank: events.append(("bind", rank)))
    for key, value in {
        "WORLD_SIZE": "2",
        "RANK": "0",
        "LOCAL_WORLD_SIZE": "2",
        "LOCAL_RANK": "0",
    }.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: not owned)
    monkeypatch.setattr(torch.distributed, "get_backend", lambda: backend)

    def init(**kw):
        assert events == [("bind", 0)]
        assert kw["backend"] == backend
        events.append(("init", backend))

    monkeypatch.setattr(torch.distributed, "init_process_group", init)
    destroyed = Mock()
    monkeypatch.setattr(torch.distributed, "destroy_process_group", destroyed)

    def fail(**kw):
        assert kw == {"sp_size": 1, "backend": backend}
        assert events[0] == ("bind", 0)
        sp._STATE = sp._SPState(initialized=True, sequence_lengths=(999,))
        raise RuntimeError("partial initialization")

    monkeypatch.setattr(sp, "init_sequence_parallel", fail)
    with pytest.raises(RuntimeError, match="partial initialization"):
        distributed.initialize_torchrun(1)
    assert destroyed.call_count == int(owned)
    assert sp._SPState() == sp._STATE


@pytest.mark.parametrize("kind,backend", [("cuda", "nccl"), ("npu", "hccl")])
def test_torchrun_visible_count_and_backend_compatibility(monkeypatch, kind, backend):
    from solar.backends.wan22.runtime import distributed

    bound = Mock()
    accelerator = SimpleNamespace(kind=kind, device_count=1, dist_backend=backend, bind=bound)
    resolver = Mock(return_value=accelerator)
    monkeypatch.setattr(distributed, "resolve_accelerator", resolver)
    for key, value in {
        "WORLD_SIZE": "2",
        "RANK": "0",
        "LOCAL_WORLD_SIZE": "2",
        "LOCAL_RANK": "0",
    }.items():
        monkeypatch.setenv(key, value)
    with pytest.raises(BackendContractError, match=f"{kind}.*count=1.*LOCAL_WORLD_SIZE=2"):
        distributed.initialize_torchrun(1)
    bound.assert_not_called()
    accelerator.device_count = 2
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_backend", lambda: "gloo")
    with pytest.raises(BackendContractError, match="incompatible"):
        distributed.initialize_torchrun(1, family="wan22_i2v_a14b")
    resolver.assert_called_with(requested="cuda", require_accelerator=True)


@pytest.mark.parametrize("fail_at", ["synchronize", "empty_cache", "destroy", None])
def test_cleanup_always_resets_state(monkeypatch, fail_at):
    from solar.backends.wan22.runtime import distributed
    from solar.backends.wan22.runtime import sequence_parallel as sp

    events = []

    def operation(name):
        def call(*args):
            events.append(name)
            if fail_at == name:
                raise RuntimeError(name)

        return call

    accelerator = SimpleNamespace(
        kind="npu",
        device=lambda rank: Device("npu", rank),
        synchronize=operation("synchronize"),
        empty_cache=operation("empty_cache"),
    )
    monkeypatch.setattr(distributed, "resolve_accelerator", lambda: accelerator)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "destroy_process_group", operation("destroy"))
    sp._STATE = sp._SPState(initialized=True, sequence_lengths=(10,))
    if fail_at:
        with pytest.raises(RuntimeError, match=fail_at):
            distributed.cleanup_torchrun()
    else:
        distributed.cleanup_torchrun()
    assert "destroy" in events
    assert sp._SPState() == sp._STATE
    sp.reset_sequence_parallel_state()
    assert sp._SPState() == sp._STATE


def test_fsdp_single_rank_uses_explicit_device(monkeypatch):
    from solar.backends.wan22.runtime import distributed
    from solar.runtime.topology import Topology

    device = torch.device("cuda", 1)
    monkeypatch.setattr(
        distributed,
        "resolve_accelerator",
        lambda **kw: SimpleNamespace(
            device=lambda rank: device,
        ),
    )
    module = Mock()
    distributed.wrap_transformer_fsdp(module, {}, Topology(1, 0, 1, 0))
    module.to.assert_called_once_with(device)


@pytest.mark.parametrize("kind", ["cuda", "npu"])
def test_seeding_cudnn_only_for_cuda(monkeypatch, kind):
    from solar.runtime import randomness

    seed_all = Mock()
    cudnn = SimpleNamespace(deterministic=False, benchmark=True)
    monkeypatch.setattr(torch.backends, "cudnn", cudnn)
    monkeypatch.setattr(torch, "manual_seed", Mock())
    monkeypatch.setattr(
        randomness,
        "resolve_accelerator",
        lambda: SimpleNamespace(
            kind=kind,
            manual_seed_all=seed_all,
        ),
    )
    seed_process(123, deterministic=True)
    seed_all.assert_called_once_with(123)
    assert cudnn.deterministic == (kind == "cuda")
    assert cudnn.benchmark == (kind != "cuda")


@pytest.mark.parametrize("kind", ["cpu", "meta", "cuda", "npu"])
def test_device_dispatch_preserves_explicit_device(runtime, monkeypatch, kind):
    device = Device(kind, 1)
    assert accel.device_kind(SimpleNamespace(device=device)) == kind
    assert accel.device_kind(f"{kind}:1") == kind
    monkeypatch.setenv("SOLAR_ACCELERATOR", "npu")
    if kind in {"cpu", "meta"}:
        assert accel.device_module_for(device) is None
        assert accel.memory_allocated(device) == accel.max_memory_allocated(device) == 0
        accel.synchronize(device)
        accel.empty_cache(device)
        accel.reset_peak_memory_stats(device)
        assert not runtime.imports
    else:
        module = getattr(runtime.torch, kind)
        module.synchronize = Mock()
        module.empty_cache = Mock()
        module.device = Mock(return_value=nullcontext())
        module.memory_allocated = Mock(return_value=12)
        module.max_memory_allocated = Mock(return_value=24)
        module.reset_peak_memory_stats = Mock()
        accel.synchronize(device)
        accel.empty_cache(device)
        assert accel.memory_allocated(device) == 12
        assert accel.max_memory_allocated(device) == 24
        accel.reset_peak_memory_stats(device)
        module.synchronize.assert_called_once_with(device)
        module.device.assert_called_once_with(device)
        module.reset_peak_memory_stats.assert_called_once_with(device)
        if kind == "cuda":
            assert "torch_npu" not in runtime.imports


@pytest.mark.parametrize(
    "setting,path,kind,forced",
    [
        ("", "checkpoint", "npu", False),
        ("checkpoint, validation", "checkpoint", "npu", True),
        ("checkpoint, validation", "other", "npu", False),
        ("all", None, "npu", True),
        ("all", "checkpoint", "cuda", False),
        ("all", "checkpoint", "cpu", False),
    ],
)
@pytest.mark.parametrize("non_blocking", [True, False])
def test_transfer_policy(monkeypatch, setting, path, kind, forced, non_blocking):
    monkeypatch.setenv("SOLAR_NPU_SYNC_PATHS", setting)
    device = Device(kind, 1)
    tensor = SimpleNamespace(device=device, to=Mock())
    assert accel.should_force_sync_transfer(device, path=path) == forced
    accel.copy_to_device(tensor, device, non_blocking=non_blocking, path=path)
    tensor.to.assert_called_with(device=device, non_blocking=non_blocking and not forced)
    accel.copy_to_host(tensor, non_blocking=non_blocking, path=path)
    tensor.to.assert_called_with(device="cpu", non_blocking=non_blocking and not forced)
    sync = Mock()
    monkeypatch.setattr(accel, "synchronize", sync)
    accel.wait_host_transfer(device)
    sync.assert_called_once_with(device)


def test_cpu_generator_rng_and_meta_autocast(monkeypatch):
    accelerator = accel.resolve_accelerator(requested="cpu")
    left = torch.rand(4, generator=accelerator.generator(123))
    right = torch.rand(4, generator=accel.make_generator(123, device="cpu"))
    assert torch.equal(left, right)
    assert accel.get_device_rng_state("cpu") is None
    for invalid in [
        None,
        torch.empty(0, dtype=torch.uint8),
        torch.ones(2),
        torch.ones(2, 2, dtype=torch.uint8),
    ]:
        with pytest.raises(BackendContractError, match="1D uint8"):
            accel.set_device_rng_state(invalid, "cpu")
    cast = Mock(return_value=nullcontext())
    monkeypatch.setattr(torch.amp, "autocast", cast)
    with accel.autocast("meta", dtype=torch.bfloat16):
        pass
    cast.assert_called_once_with(device_type="cpu", dtype=torch.bfloat16, enabled=False)


def test_device_rng_restore_uses_cpu_bytes(monkeypatch):
    state = torch.tensor([1, 2, 3], dtype=torch.uint8)
    module = SimpleNamespace(get_rng_state=Mock(return_value=state), set_rng_state=Mock())
    monkeypatch.setattr(accel, "device_module_for", lambda device: module)
    restored = accel.get_device_rng_state("npu:1")
    assert restored.device.type == "cpu" and restored.dtype == torch.uint8 and restored.ndim == 1
    accel.set_device_rng_state(restored, "npu:1")
    module.set_rng_state.assert_called_once_with(restored, "npu:1")


@pytest.mark.parametrize("kind,backend", [("cuda", "nccl"), ("npu", "hccl")])
def test_torchrun_success(monkeypatch, runtime, kind, backend):
    from solar.backends.wan22.runtime import distributed
    from solar.backends.wan22.runtime import sequence_parallel as sp

    available(getattr(runtime.torch, kind))
    events = []
    getattr(runtime.torch, kind).set_device = lambda rank: events.append(("bind", rank))
    monkeypatch.setattr(torch, "device", Device)
    monkeypatch.setenv("SOLAR_ACCELERATOR", kind)
    for key, value in {
        "WORLD_SIZE": "2",
        "RANK": "1",
        "LOCAL_WORLD_SIZE": "2",
        "LOCAL_RANK": "1",
    }.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)

    def init(**kwargs):
        assert events == [("bind", 1)]
        assert kwargs["backend"] == backend and kwargs["init_method"] == "env://"
        events.append(("init", backend))

    monkeypatch.setattr(torch.distributed, "init_process_group", init)
    monkeypatch.setattr(
        sp, "init_sequence_parallel", lambda **kwargs: events.append(("sp", kwargs))
    )
    topology = distributed.initialize_torchrun(1)
    assert topology.local_rank == 1
    assert events == [("bind", 1), ("init", backend), ("sp", {"sp_size": 1, "backend": backend})]


@pytest.mark.parametrize("kind", ["cuda", "npu"])
def test_bound_device_is_default_for_operations(runtime, monkeypatch, kind):
    module = getattr(runtime.torch, kind)
    available(module)
    module.current_device = lambda: 1
    monkeypatch.setattr(torch, "device", Device)
    accelerator = accel.resolve_accelerator(requested=kind)
    sync = Mock()
    generator = Mock()
    monkeypatch.setattr(accel, "synchronize", sync)
    monkeypatch.setattr(accel, "make_generator", generator)
    accelerator.synchronize()
    accelerator.generator(123)
    sync.assert_called_once_with(Device(kind, 1))
    generator.assert_called_once_with(123, device=Device(kind, 1))


def test_environment_cuda_never_imports_torch_npu(runtime, monkeypatch):
    available(runtime.torch.cuda)
    monkeypatch.setenv("SOLAR_ACCELERATOR", "cuda")
    result = probe_python_runtime()
    assert result["accelerator"] == "cuda" and result["dist_backend"] == "nccl"
    assert result["accelerator_error"] is None
    assert "torch_npu" not in runtime.imports
    json.dumps(result)


def test_fsdp_multi_rank_uses_indexed_device(monkeypatch):
    from solar.backends.wan22.runtime import distributed
    from solar.runtime.topology import Topology

    device = torch.device("cuda", 1)
    monkeypatch.setattr(
        distributed,
        "resolve_accelerator",
        lambda **kwargs: SimpleNamespace(
            device=lambda rank: device,
        ),
    )
    # Isolate the wrapper contract from the model's optional attention dependencies.
    monkeypatch.setitem(
        sys.modules,
        "solar.backends.wan22.runtime.modeling.causal_model",
        SimpleNamespace(CausalWanAttentionBlock=type("Block", (), {})),
    )
    import torch.distributed.fsdp as fsdp

    wrapper = Mock()
    monkeypatch.setattr(fsdp, "FullyShardedDataParallel", wrapper)
    config = {
        "train": {
            "fsdp": {
                "strategy": "FULL_SHARD",
                "param_dtype": "bfloat16",
                "reduce_dtype": "float32",
            }
        }
    }
    module = torch.nn.Linear(2, 2)
    distributed.wrap_transformer_fsdp(module, config, Topology(2, 1, 2, 1))
    assert wrapper.call_args.kwargs["device_id"] == device


@pytest.mark.parametrize("kind", ["cuda", "npu", "cpu"])
def test_cli_policy_and_manifest_preserve_identity(monkeypatch, tmp_path, runtime, kind):
    from solar import cli
    from solar.config import load_config

    if kind != "cpu":
        available(getattr(runtime.torch, kind))
    monkeypatch.setenv("SOLAR_ACCELERATOR", kind)
    monkeypatch.setenv("SOLARWM_COMPILE_FLEX", "1")
    monkeypatch.setenv("RANK", "0")
    config_path = CONFIGS / "train_stage1_tf_fm_81f.yaml"
    resolved = load_config(config_path, [f"runtime.output_dir={tmp_path}"])
    before = resolved.resolved_digest

    def backend(family):
        assert family == "wan22_ti2v_5b"
        assert os.environ.get("SOLARWM_COMPILE_FLEX") == (None if kind == "npu" else "1")
        return SimpleNamespace(validate_config=lambda c: None, train=lambda c: 0)

    monkeypatch.setattr("solar.backends.load_backend", backend)
    assert (
        cli._run_backend(
            Namespace(config=config_path, set=[f"runtime.output_dir={tmp_path}"], command="train")
        )
        == 0
    )
    manifest = json.loads((tmp_path / "launch-manifest.json").read_text())
    policy = manifest["execution_policy"]
    assert policy["accelerator"] == kind
    assert policy["compile_flex_configured"] is True
    assert policy["compile_flex_effective"] == (kind != "npu")
    assert policy["amp_dtype"] == "bfloat16"
    assert (
        policy["attention_backend"]
        == {"cuda": "flash_attention", "npu": "npu_fusion_attention", "cpu": "unavailable"}[kind]
    )
    assert not policy["offload_frozen_components"]
    assert load_config(config_path, [f"runtime.output_dir={tmp_path}"]).resolved_digest == before
    kwargs = dict(
        config=resolved.values,
        source_config=config_path,
        source_digest=resolved.source_digest,
        resolved_digest=before,
        route="test",
        repository=ROOT,
    )
    original = build_launch_manifest(**kwargs)
    extended = build_launch_manifest(**kwargs, execution_policy=policy)
    assert original["launch_identity_digest"] == extended["launch_identity_digest"]
    assert {k: v for k, v in extended.items() if k != "execution_policy"} == original


def run_script(script, *args):
    env = dict(os.environ, TMPDIR=str(ROOT / ".pytest_cache"), SOLAR_ACCELERATOR="auto")
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(script), *map(str, args)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_no_torch_subprocess_import_probe_and_cli():
    result = run_script(
        """
        import importlib.abc
        import json
        import sys
        class Block(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, *args):
                if fullname == "torch" or fullname.startswith("torch."):
                    raise ModuleNotFoundError("blocked torch", name="torch")
                if fullname == "torch_npu":
                    raise AssertionError("unexpected torch_npu import")
        sys.meta_path.insert(0, Block())
        from solar.runtime.accel import probe_accelerator
        assert "torch" not in sys.modules
        probe = probe_accelerator()
        assert not probe.torch_available and probe.kind == "cpu"
        from solar.runtime.images import probe_python_runtime
        result = probe_python_runtime()
        assert result["torch"] is None and result["nccl"] is None
        json.dumps(result)
        from solar.cli import main
        try:
            main(["--help"])
        except SystemExit as exc:
            assert exc.code == 0
        assert main(["environment", "probe"]) == 0
        assert main(["config", "resolve", "--config", sys.argv[1]]) == 0
        assert "torch" not in sys.modules
        assert not any(
            name.startswith("solar.backends.wan22.runtime.modeling") for name in sys.modules
        )
    """,
        CONFIGS / "train_stage0p5_fm_81f.yaml",
    )
    assert result.returncode == 0, result.stderr


def test_gloo_two_rounds_and_retry_partial_subgroups():
    result = run_script("""
        import os
        import socket
        import torch
        import torch.distributed as dist
        import torch.multiprocessing as mp
        from solar.backends.wan22.runtime import sequence_parallel as sp
        def worker(rank, ports):
            os.environ["LOCAL_RANK"] = str(rank)
            for iteration in range(2):
                dist.init_process_group(
                    "gloo", init_method=f"tcp://127.0.0.1:{ports[iteration]}",
                    rank=rank, world_size=2
                )
                if iteration == 0:
                    real_new_group = dist.new_group
                    calls = 0
                    def failing_group(*args, **kwargs):
                        nonlocal calls
                        calls += 1
                        if calls == 2:
                            raise RuntimeError("injected subgroup failure")
                        return real_new_group(*args, **kwargs)
                    dist.new_group = failing_group
                    try:
                        sp.init_sequence_parallel(2)
                    except RuntimeError as exc:
                        assert "injected" in str(exc)
                    else:
                        raise AssertionError("expected failure")
                    finally:
                        dist.new_group = real_new_group
                    assert sp._STATE == sp._SPState()
                    assert dist.is_initialized()
                sp.init_sequence_parallel(2)
                assert sp.register_sequence_parallel_sequence_length(rank + 1) == (1, 2)
                value = torch.tensor([rank + 1])
                dist.all_reduce(value, group=sp.get_sp_group())
                assert value.item() == 3
                sp.broadcast_sequence_parallel_tensor(value)
                dist.barrier()
                dist.destroy_process_group()
                sp.reset_sequence_parallel_state()
                sp.reset_sequence_parallel_state()
                assert sp._STATE == sp._SPState()
        with socket.socket() as first, socket.socket() as second:
            first.bind(("127.0.0.1", 0))
            second.bind(("127.0.0.1", 0))
            ports = (first.getsockname()[1], second.getsockname()[1])
        mp.start_processes(worker, args=(ports,), nprocs=2, start_method="fork")
    """)
    assert result.returncode == 0, result.stderr


def test_all_eleven_configs_resolve_identically_across_accelerators():
    configs = sorted(CONFIGS.glob("*.yaml"))
    assert len(configs) == 11
    for path in configs:
        command = [sys.executable, "-m", "solar", "config", "resolve", "--config", str(path)]
        cpu = subprocess.check_output(
            command, cwd=ROOT, env={**os.environ, "SOLAR_ACCELERATOR": "cpu"}, timeout=30
        )
        npu = subprocess.check_output(
            command, cwd=ROOT, env={**os.environ, "SOLAR_ACCELERATOR": "npu"}, timeout=30
        )
        assert cpu == npu, path.name
