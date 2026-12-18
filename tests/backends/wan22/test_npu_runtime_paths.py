from __future__ import annotations

import io
import random
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from solar.backends.wan22.runtime import checkpoint, inference, preencode, stage0p5, stage2
from solar.errors import BackendContractError
from solar.runtime import accel

torch = pytest.importorskip("torch")


@pytest.fixture
def devices(monkeypatch):
    # Model device identity without registering PrivateUse1 or requiring NPU hardware.
    original = torch.device

    try:
        original("npu", 0)
    except (RuntimeError, TypeError):

        class _FakeDevice:
            def __new__(cls, value, index=None):
                if str(value).startswith("npu"):
                    return SimpleNamespace(type="npu", index=index)
                return original(value) if index is None else original(value, index)

        monkeypatch.setattr(torch, "device", _FakeDevice)


@pytest.fixture(autouse=True)
def preserve_rng():
    python, numpy, cpu = random.getstate(), np.random.get_state(), torch.get_rng_state()
    yield
    random.setstate(python)
    np.random.set_state(numpy)
    torch.set_rng_state(cpu)


class Reader:
    position = 7

    def checkpoint_state_dict(self):
        return {"position": self.position}

    def state_dict(self):
        pytest.fail("checkpoint must quiesce the reader")

    def load_state_dict(self, state):
        self.position = state["position"]


@pytest.fixture(params=[checkpoint, stage2], ids=["rank_runtime_state", "rng_state_by_rank"])
def rng_runtime(request, monkeypatch, devices):
    module = request.param
    monkeypatch.setattr(module, "_distributed_context", lambda: (None, 0, 1))
    state = torch.tensor([1, 2, 3], dtype=torch.uint8)
    get = Mock(side_effect=lambda device: None if str(device) == "cpu" else state.clone())
    set_state = Mock()
    monkeypatch.setattr(module, "get_device_rng_state", get)
    monkeypatch.setattr(module, "set_device_rng_state", set_state)
    if module is checkpoint:

        def save(reader, device):
            return module._local_rank_runtime_state(reader, device)

        def restore(states, reader, device):
            module._restore_rank_runtime_state(states, reader=reader, device=device)

        keys = ("torch_device_rng", "torch_cuda_rng")
    else:

        def save(reader, device):
            return module._local_rng_state(0, device, reader)

        def restore(states, reader, device):
            module._restore_rng_state(states, rank=0, reader=reader, device=device)

        keys = ("torch_device", "torch_cuda")
    return SimpleNamespace(save=save, restore=restore, keys=keys, set=set_state, get=get)


@pytest.mark.parametrize("kind", ["cuda", "npu", "cpu"])
def test_versioned_rng_roundtrip(rng_runtime, kind):
    runtime, reader = rng_runtime, Reader()
    state = runtime.save(reader, kind)
    device_key, cuda_key = runtime.keys
    assert state["accelerator_type"] == kind
    assert state["device_rng_version"] == 1
    if kind == "cpu":
        assert state[device_key] is None
    else:
        assert torch.equal(state[device_key], torch.tensor([1, 2, 3], dtype=torch.uint8))
    if kind == "cuda":
        assert torch.equal(state[cuda_key], state[device_key])
    else:
        assert state[cuda_key] is None
    reader.position = 99
    runtime.restore([state], reader, kind)
    assert reader.position == 7
    if kind == "cpu":
        runtime.set.assert_not_called()
    else:
        runtime.set.assert_called_once_with(state[device_key], kind)


def test_legacy_cuda_rng_roundtrip(rng_runtime):
    runtime, reader = rng_runtime, Reader()
    state = runtime.save(reader, "cuda")
    for key in ("accelerator_type", "device_rng_version", runtime.keys[0]):
        del state[key]
    runtime.restore([state], reader, "cuda")
    runtime.set.assert_called_once_with(state[runtime.keys[1]], "cuda")


@pytest.mark.parametrize(
    "saved,target,legacy",
    [
        ("cuda", "npu", False),
        ("npu", "cuda", False),
        ("cuda", "npu", True),
        ("cpu", "npu", False),
        ("npu", "cpu", False),
    ],
)
def test_cross_device_resume_rejected_before_rng_restore(rng_runtime, saved, target, legacy):
    runtime, reader = rng_runtime, Reader()
    state = runtime.save(reader, saved)
    if legacy:
        for key in ("accelerator_type", "device_rng_version", runtime.keys[0]):
            del state[key]
    with pytest.raises(BackendContractError, match=r"standalone inference.*cross-device"):
        runtime.restore([state], reader, target)
    runtime.set.assert_not_called()


@pytest.mark.parametrize("kind", ["cuda", "npu"])
@pytest.mark.parametrize(
    "corruption",
    [
        "missing",
        "none",
        "empty",
        "dtype",
        "shape",
        "device",
        "version",
        "version_type",
        "version_missing",
        "type",
        "type_unhashable",
        "rank",
    ],
)
def test_invalid_rng_fails_closed(rng_runtime, kind, corruption):
    runtime, reader = rng_runtime, Reader()
    state = runtime.save(reader, kind)
    key = runtime.keys[0]
    invalid = {
        "none": None,
        "empty": torch.empty(0, dtype=torch.uint8),
        "dtype": torch.ones(3),
        "shape": torch.ones(2, 2, dtype=torch.uint8),
        "device": torch.ones(3, dtype=torch.uint8, device="meta"),
    }
    if corruption in invalid:
        state[key] = invalid[corruption]
    elif corruption == "missing":
        state.pop(key)
        state[runtime.keys[1]] = None
    elif corruption.startswith("version"):
        state["device_rng_version"] = {"version": 2, "version_type": None, "version_missing": -1}[
            corruption
        ]
    elif corruption.startswith("type"):
        state["accelerator_type"] = [] if corruption == "type_unhashable" else "bogus"
    else:
        state["rank"] = 1
    with pytest.raises(BackendContractError):
        runtime.restore([state], reader, kind)
    runtime.set.assert_not_called()


@pytest.mark.parametrize("kind", ["cpu", "npu"])
def test_two_saves_resume_save_cycle(rng_runtime, kind):
    runtime, reader = rng_runtime, Reader()
    payload_key = "rank_runtime_state" if runtime.keys[0].endswith("rng") else "rng_state_by_rank"

    def save():
        stream = io.BytesIO()
        torch.save({payload_key: [runtime.save(reader, kind)]}, stream)
        stream.seek(0)
        return torch.load(stream, weights_only=True)

    first = save()
    reader.position = 8
    second = save()
    expected = (random.random(), float(np.random.random()), torch.rand(3))
    reader.position = 99
    runtime.restore(second[payload_key], reader, kind)
    assert reader.position == 8
    assert random.random() == expected[0]
    assert float(np.random.random()) == expected[1]
    assert torch.equal(torch.rand(3), expected[2])
    third = save()
    assert first[payload_key][0]["reader"]["position"] == 7
    assert third[payload_key][0]["reader"]["position"] == 8
    runtime.restore(third[payload_key], reader, kind)


def test_checkpoint_d2h_policy_and_snapshot(monkeypatch):
    module = torch.nn.Linear(2, 1)
    copy = Mock(side_effect=lambda tensor, **_: tensor.cpu())
    monkeypatch.setattr(checkpoint, "copy_to_host", copy)
    monkeypatch.setattr(checkpoint, "_is_fsdp", lambda _: False)
    state = checkpoint._gather_full_state(module, rank0_only=False)
    assert copy.call_count == 2
    assert all(call.kwargs == {"path": "checkpoint_d2h"} for call in copy.call_args_list)
    with torch.no_grad():
        module.weight.add_(1)
    assert not torch.equal(state["weight"], module.weight)


def test_npu_preencode_placement_and_transfers(monkeypatch):
    from solar.backends.wan22.runtime import assets, codec, components
    from solar.preencode import contracts

    events = []
    accelerator = SimpleNamespace(
        device_count=2, bind=lambda rank: events.append(("bind", rank)) or "npu:1"
    )
    monkeypatch.setenv("LOCAL_RANK", "1")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "2")
    monkeypatch.setattr(preencode, "resolve_accelerator", lambda **_: accelerator)
    layout = SimpleNamespace(text_encoder="text", tokenizer="tokens", vae="vae")
    monkeypatch.setattr(assets.WanAssetLayout, "from_config", lambda _: layout)

    class Component:
        def __init__(self, name, *args):
            assert events[0] == ("bind", 1)
            self.name = name

        def to(self, device):
            events.append((self.name, device))
            return self

    monkeypatch.setattr(components, "WanTextEncoder", Component)
    monkeypatch.setattr(components, "Wan5BVAE", Component)
    batch = {
        "latents": torch.ones(1, 1),
        "prompt_embeds": torch.ones(1, 1),
        "camera": {"viewmats": torch.ones(1, 1), "K": torch.ones(1, 1)},
    }
    fake_codec = SimpleNamespace(
        contract=SimpleNamespace(digest="digest"), encode_batch=Mock(return_value=batch)
    )
    monkeypatch.setattr(codec, "Wan5BOnlineCodec", lambda *args, **kwargs: fake_codec)
    config = {
        "model": {"family": "wan22_ti2v_5b"},
        "data": {"height": 16, "width": 16, "camera_array_key": "c2w"},
    }
    profile = SimpleNamespace(pixel_frames=1, latent_shape=(1, 1, 1, 1))
    provider = preencode.CudaWanPreencodeProvider(config, profile)
    assert events == [("bind", 1), ("text", "npu:1"), ("vae", "npu:1")]
    h2d = Mock(side_effect=lambda tensor, device, **_: tensor)
    d2h = Mock(side_effect=lambda tensor, **_: tensor)
    monkeypatch.setattr(preencode, "copy_to_device", h2d)
    monkeypatch.setattr(preencode, "copy_to_host", d2h)
    monkeypatch.setattr(preencode, "_source_fps", lambda _: 16.0)
    monkeypatch.setattr(preencode, "decode_video", lambda *args, **kwargs: torch.ones(1))
    monkeypatch.setattr(preencode, "build_camera_tokens", lambda *args, **kwargs: batch["camera"])
    monkeypatch.setattr(contracts, "validate_encoded_tensors", lambda *args: None)

    # Stop after serialization: publication metadata is unrelated to device transfers.
    class Encoded(Exception):
        pass

    def encoded(*args):
        raise Encoded

    monkeypatch.setattr(preencode, "_manifest_for_payload", encoded)
    sample = SimpleNamespace(
        members={"video_member": b"", "camera_member": b""},
        plan=SimpleNamespace(source_frame_indices=(0,), sample_id="s"),
        manifest={},
        caption="prompt",
    )
    with pytest.raises(Encoded):
        provider.encode(sample, config)
    assert h2d.call_count == 3 and d2h.call_count == 4
    assert all(call.kwargs["path"] == "preencode_h2d" for call in h2d.call_args_list)
    assert all(call.kwargs["path"] == "preencode_d2h" for call in d2h.call_args_list)


@pytest.mark.parametrize("local_world", [2, 3])
def test_npu_coordinator_binds_before_hccl(monkeypatch, local_world):
    events = []
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("LOCAL_RANK", "1")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", str(local_world))
    accelerator = SimpleNamespace(
        device_count=2, dist_backend="hccl", bind=lambda rank: events.append(("bind", rank))
    )
    monkeypatch.setattr(preencode, "resolve_accelerator", lambda **_: accelerator)
    dist = torch.distributed
    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    monkeypatch.setattr(
        dist, "init_process_group", lambda **kwargs: events.append(("init", kwargs))
    )
    monkeypatch.setattr(dist, "get_rank", lambda: 1)
    monkeypatch.setattr(dist, "get_world_size", lambda: 2)
    if local_world > 2:
        with pytest.raises(BackendContractError, match="visible device count"):
            preencode._Coordinator.create()
        assert events == []
    else:
        coordinator = preencode._Coordinator.create()
        assert coordinator.rank == 1 and coordinator.initialized_here
        assert events == [("bind", 1), ("init", {"backend": "hccl", "init_method": "env://"})]


@pytest.mark.parametrize("kind", ["cpu", "npu"])
def test_rng_identity(monkeypatch, kind):
    state = None if kind == "cpu" else torch.tensor([1, 2], dtype=torch.uint8)
    get = Mock(return_value=state)
    monkeypatch.setattr(stage0p5, "get_device_rng_state", get)
    expected = stage0p5._digest(
        torch.get_rng_state().numpy().tobytes(), b"" if state is None else state.numpy().tobytes()
    )
    assert stage0p5._rng_identity(kind) == expected
    get.assert_called_once_with(kind)


@pytest.mark.parametrize(
    "kind,path,forced",
    [("npu", "preencode_h2d", True), ("npu", "other", False), ("cuda", "preencode_h2d", False)],
)
def test_transfer_sync_async_parity(monkeypatch, kind, path, forced):
    monkeypatch.setenv("SOLAR_NPU_SYNC_PATHS", "preencode_h2d, preencode_d2h")
    data = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    calls = []

    class Tensor:
        device = SimpleNamespace(type=kind)

        def to(self, **kwargs):
            calls.append(kwargs)
            return data.clone()

    tensor = Tensor()
    for transfer in (
        lambda async_: accel.copy_to_device(tensor, f"{kind}:1", non_blocking=async_, path=path),
        lambda async_: accel.copy_to_host(tensor, non_blocking=async_, path=path),
    ):
        sync, asynchronous = transfer(False), transfer(True)
        assert torch.equal(sync, asynchronous)
        assert sync.shape == asynchronous.shape == data.shape
        assert sync.dtype == asynchronous.dtype == data.dtype
        assert calls[-1]["non_blocking"] is (not forced)


@pytest.mark.parametrize("finite_decode", [True, False])
def test_npu_generation_device_cache_autocast_and_generator(monkeypatch, finite_decode):
    from solar.backends.wan22.runtime import components, distributed, scheduler

    module = Mock()
    module.eval.return_value = module
    module.requires_grad_.return_value = module
    text, vae = Mock(), Mock()
    accelerator = SimpleNamespace(device=Mock(return_value="npu:1"))
    monkeypatch.setattr(inference, "resolve_accelerator", lambda **_: accelerator)
    monkeypatch.setattr(
        distributed,
        "initialize_torchrun",
        lambda *args, **kwargs: SimpleNamespace(sp_rank=0, local_rank=1),
    )
    monkeypatch.setattr(
        components,
        "build_online_components",
        lambda _: (SimpleNamespace(module=module), text, vae, None),
    )
    monkeypatch.setattr(inference, "_checkpoint_file", lambda _: "model.pt")
    monkeypatch.setattr(inference, "_checkpoint_inventory_id", lambda _: "id")
    config = {
        "model": {
            "family": "wan22_ti2v_5b",
            "latent_channels": 1,
            "frame_sequence_length": 1,
            "timestep_shift": 1,
        },
        "distributed": {"sequence_parallel_size": 1},
        "data": {"latent_shape": [1, 1, 1, 1]},
        "train": {"num_train_timesteps": 1000},
    }
    adapter = inference.CudaWanGenerationAdapter(config, None)
    assert adapter.device == "npu:1"
    accelerator.device.assert_called_once_with(1)
    text.to.assert_called_once_with("npu:1", dtype=torch.bfloat16)
    vae.to.assert_called_once_with("npu:1", dtype=torch.bfloat16)
    monkeypatch.setattr(
        torch, "load", lambda *args, **kwargs: {"generator": {"weight": torch.ones(1)}}
    )
    monkeypatch.setattr(inference, "_validate_checkpoint_config", lambda *args: None)
    module.load_state_dict.return_value = SimpleNamespace(missing_keys=[], unexpected_keys=[])
    empty = Mock()
    monkeypatch.setattr(inference, "empty_cache", empty)
    adapter._load_role("live")
    empty.assert_called_once_with("npu:1")

    cast = Mock(side_effect=lambda *args, **kwargs: nullcontext())
    monkeypatch.setattr(inference, "autocast", cast)
    monkeypatch.setattr(
        scheduler,
        "build_wan_flow_unipc_scheduler",
        lambda **kwargs: SimpleNamespace(
            timesteps=[torch.tensor(1.0)], step=lambda flow, time, latents, **kwargs: (latents,)
        ),
    )
    original_full = torch.full
    monkeypatch.setattr(
        torch, "full", lambda *args, **kwargs: original_full(*args, **{**kwargs, "device": "cpu"})
    )
    adapter._noise = lambda shape, generator: torch.ones(shape, dtype=torch.bfloat16)
    adapter.diffusion = Mock(return_value=torch.zeros(1, 1, 1, 1, 1))
    generation_pass = SimpleNamespace(
        solver="unipc", rollout_latent_frames=1, num_inference_steps=1, mode="bidirectional"
    )
    first = torch.ones(1, 1, 1, 1, 1)
    adapter._bidirectional(generation_pass, first, {}, {}, None, None)
    cast.assert_called_once_with("npu:1", dtype=torch.bfloat16)
    generator = Mock(return_value=object())
    monkeypatch.setattr(inference, "make_generator", generator)
    adapter._conditions = lambda *args, **kwargs: (first, {}, {}, None)
    adapter._bidirectional = lambda *args: (first, {})
    adapter._provenance = lambda *args: {}
    adapter.vae.decode.return_value = (
        first if finite_decode else torch.full_like(first, float("nan"))
    )
    adapter._prepared[0] = object()
    monkeypatch.setattr(inference, "_encode_mp4", lambda *args, **kwargs: b"video")
    monkeypatch.setattr(inference, "_encode_compare_mp4", lambda *args, **kwargs: b"compare")
    original_to = torch.Tensor.to

    def no_float64(self, *args, **kwargs):
        assert torch.float64 not in args and kwargs.get("dtype") != torch.float64
        return original_to(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", no_float64)
    monkeypatch.setattr(torch.Tensor, "double", lambda *args: pytest.fail("device float64"))
    case = SimpleNamespace(noise_seed=123, metadata={}, slot=0)
    if finite_decode:
        result = adapter._generate_loaded(case, generation_pass, weights_id="id")
        assert result.metrics["finite_fraction"] == 1.0
    else:
        with pytest.raises(BackendContractError, match="non-finite pixels"):
            adapter._generate_loaded(case, generation_pass, weights_id="id")
    generator.assert_called_once_with(123, device="npu:1")
