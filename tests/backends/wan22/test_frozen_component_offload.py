from __future__ import annotations

from collections.abc import Sequence
from unittest.mock import Mock

import pytest

from solar.backends.wan22.runtime.components import Wan5BVAE, WanDiffusion, WanTextEncoder
from solar.runtime import accel

torch = pytest.importorskip("torch")


class _FakeModule:
    def __init__(self, *, output_shape: tuple[int, ...] | None = None) -> None:
        self.placement = "cpu"
        self.moves: list[object] = []
        self.during: list[str] = []
        self.cache_clears = 0
        self.output_shape = output_shape
        self.weight = torch.nn.Parameter(torch.ones(1))

    def parameters(self):
        return iter((self.weight,))

    def to(self, device: object, **_: object) -> _FakeModule:
        self.moves.append(device)
        self.placement = str(device)
        return self

    def _assert_compute(self) -> None:
        self.during.append(self.placement)
        assert self.placement in {"cpu", "cpu:0"}

    def __call__(self, value: torch.Tensor, *args: object, **_: object) -> torch.Tensor:
        self._assert_compute()
        shape = self.output_shape or tuple(value.shape)
        return torch.randn(shape, dtype=value.dtype if value.is_floating_point() else torch.float32)

    def encode(self, value: torch.Tensor, _scale: object) -> torch.Tensor:
        self._assert_compute()
        return torch.randn((value.shape[0], 48, value.shape[2], 1, 1), dtype=value.dtype)

    def decode(self, value: torch.Tensor, _scale: object) -> torch.Tensor:
        self._assert_compute()
        return torch.randn((value.shape[0], 3, value.shape[2], 1, 1), dtype=value.dtype)

    def cached_decode(self, value: torch.Tensor, _scale: object) -> torch.Tensor:
        return self.decode(value, _scale)

    def clear_cache(self) -> None:
        self.cache_clears += 1


class _FakeTokenizer:
    def __call__(
        self,
        prompts: Sequence[str],
        *,
        return_mask: bool,
        add_special_tokens: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert return_mask and add_special_tokens
        ids = torch.arange(len(prompts) * 3, dtype=torch.long).reshape(len(prompts), 3)
        return ids, torch.ones_like(ids)


def _text_encoder(module: _FakeModule) -> WanTextEncoder:
    encoder = WanTextEncoder.__new__(WanTextEncoder)
    encoder.module = module
    encoder.tokenizer = _FakeTokenizer()
    return encoder


def _vae(module: _FakeModule) -> Wan5BVAE:
    vae = Wan5BVAE.__new__(Wan5BVAE)
    vae.module = module
    vae._mean = torch.zeros(48)
    vae._std = torch.ones(48)
    return vae


def _diffusion(module: _FakeModule) -> WanDiffusion:
    diffusion = WanDiffusion.__new__(WanDiffusion)
    diffusion.module = module
    diffusion.frame_sequence_length = 1
    diffusion.num_output_frames = 1
    diffusion.camera_translation_transform = "linear"
    return diffusion


def _configure(component: object, *, enabled: bool = True) -> _FakeModule:
    module = component.module
    component.configure_offload("cpu:0", enabled=enabled)
    return module


def test_default_and_disabled_offload_never_moves_modules() -> None:
    text_module = _FakeModule(output_shape=(1, 3, 2))
    text = _text_encoder(text_module)
    text(["one"])
    assert text_module.moves == []
    assert text_module.placement == "cpu"

    vae_module = _FakeModule()
    vae = _vae(vae_module)
    _configure(vae, enabled=False)
    vae.encode(torch.zeros((1, 2, 48, 1, 1)))
    assert vae_module.moves == []
    assert vae_module.placement == "cpu"


@pytest.mark.parametrize("enabled", (False, True))
def test_vae_encode_aligns_pixels_with_float32_module(enabled: bool) -> None:
    class _Float32VAE(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = torch.nn.Conv3d(3, 48, kernel_size=1)

        def encode(self, value: torch.Tensor, _scale: object) -> torch.Tensor:
            return self.conv(value)

    module = _Float32VAE()
    vae = _vae(module)
    if enabled:
        _configure(vae)

    encoded = vae.encode(torch.zeros((1, 3, 2, 1, 1), dtype=torch.bfloat16))

    assert encoded.dtype == torch.float32
    assert encoded.shape == (1, 2, 48, 1, 1)


@pytest.mark.parametrize("factory", (_text_encoder, _vae, _diffusion))
def test_enabled_offload_is_cpu_before_compute_and_after(factory) -> None:
    module = _FakeModule(output_shape=(1, 3, 2) if factory is _text_encoder else None)
    component = factory(module)
    _configure(component)
    assert module.placement == "cpu"
    if isinstance(component, WanTextEncoder):
        component(["prompt"])
    elif isinstance(component, Wan5BVAE):
        component.encode(torch.zeros((1, 2, 48, 1, 1)))
    else:
        component(
            torch.zeros((1, 1, 2, 1, 1)),
            {"prompt_embeds": torch.zeros((1, 1, 2))},
            {},
            torch.zeros(1),
        )
    assert module.during == ["cpu:0"]
    assert module.placement == "cpu"
    assert module.moves == ["cpu", "cpu:0", "cpu"]


def test_nested_residency_transfers_once_and_clears_once(monkeypatch: pytest.MonkeyPatch) -> None:
    module = _FakeModule()
    vae = _vae(module)
    _configure(vae)
    empty_cache = Mock()
    monkeypatch.setattr("solar.runtime.accel.empty_cache", empty_cache)
    with vae.resident_on_device():
        assert module.placement == "cpu:0"
        with vae.resident_on_device():
            assert module.placement == "cpu:0"
        assert module.placement == "cpu:0"
    assert module.moves == ["cpu", "cpu:0", "cpu"]
    empty_cache.assert_called_once_with("cpu:0")


def test_residency_exception_restores_cpu_and_clears_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    module = _FakeModule()
    vae = _vae(module)
    _configure(vae)
    empty_cache = Mock()
    monkeypatch.setattr("solar.runtime.accel.empty_cache", empty_cache)
    with pytest.raises(RuntimeError, match="boom"), vae.resident_on_device():
        assert module.placement == "cpu:0"
        raise RuntimeError("boom")
    assert module.placement == "cpu"
    empty_cache.assert_called_once_with("cpu:0")


def test_streaming_early_close_restores_cpu_and_clears_module_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _FakeModule()
    vae = _vae(module)
    _configure(vae)
    empty_cache = Mock()
    monkeypatch.setattr("solar.runtime.accel.empty_cache", empty_cache)
    stream = vae.decode_streaming_chunks(
        torch.zeros((1, 4, 48, 1, 1), dtype=torch.float32), chunk_latent_frames=2
    )
    next(stream)
    assert module.placement == "cpu:0"
    stream.close()
    assert module.placement == "cpu"
    assert module.cache_clears == 2
    empty_cache.assert_called_once_with("cpu:0")


@pytest.mark.parametrize("entry_point", ("text", "encode", "decode", "stream"))
def test_offload_preserves_outputs_dtype_and_rng(entry_point: str) -> None:
    if entry_point == "text":
        resident_module = _FakeModule(output_shape=(1, 3, 2))
        offloaded_module = _FakeModule(output_shape=(1, 3, 2))
        resident_module.placement = "cpu:0"
        resident = _text_encoder(resident_module)
        offloaded = _text_encoder(offloaded_module)
        args = (["same prompt"],)
    else:
        resident_module = _FakeModule()
        offloaded_module = _FakeModule()
        resident_module.placement = "cpu:0"
        resident = _vae(resident_module)
        offloaded = _vae(offloaded_module)
        args = (torch.zeros((1, 2, 48, 1, 1), dtype=torch.float32),)
    _configure(offloaded)
    torch.manual_seed(1234)
    if entry_point == "text":
        resident_output = resident(args[0])
    elif entry_point == "encode":
        resident_output = resident.encode(args[0])
    elif entry_point == "decode":
        resident_output = resident.decode(args[0])
    else:
        resident_output = torch.cat(
            list(resident.decode_streaming_chunks(args[0], chunk_latent_frames=1)), dim=1
        )
    torch.manual_seed(1234)
    if entry_point == "text":
        offloaded_output = offloaded(args[0])
    elif entry_point == "encode":
        offloaded_output = offloaded.encode(args[0])
    elif entry_point == "decode":
        offloaded_output = offloaded.decode(args[0])
    else:
        offloaded_output = torch.cat(
            list(offloaded.decode_streaming_chunks(args[0], chunk_latent_frames=1)), dim=1
        )
    if entry_point == "text":
        resident_output = resident_output["prompt_embeds"]
        offloaded_output = offloaded_output["prompt_embeds"]
    assert resident_output.dtype == offloaded_output.dtype
    assert torch.equal(resident_output, offloaded_output)


@pytest.mark.parametrize("kind", ("cuda", "npu"))
def test_optional_real_accelerator_residency(kind: str) -> None:
    probe = accel.probe_accelerator(kind)
    if not probe.available:
        pytest.skip(f"{kind} hardware is unavailable")
    device = torch.device(probe.kind, 0)
    module = torch.nn.Linear(4, 4)
    diffusion = _diffusion(module)
    diffusion.configure_offload(device, enabled=True)
    assert next(module.parameters()).device.type == "cpu"
    with diffusion.resident_on_device():
        assert next(module.parameters()).device == device
    assert next(module.parameters()).device.type == "cpu"
