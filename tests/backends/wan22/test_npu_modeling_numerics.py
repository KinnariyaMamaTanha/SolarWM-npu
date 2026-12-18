from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from solar.backends.wan22.anyflow import build_flowmap_schedule
from solar.backends.wan22.runtime.camera import transform_relative_viewmats
from solar.backends.wan22.runtime.components import WanDiffusion

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")
causal_model = pytest.importorskip("solar.backends.wan22.runtime.modeling.causal_model")
model = pytest.importorskip("solar.backends.wan22.runtime.modeling.model")
t5 = pytest.importorskip("solar.backends.wan22.runtime.modeling.t5")
vae = pytest.importorskip("solar.backends.wan22.runtime.modeling.vae")


@pytest.fixture
def npu(monkeypatch):
    """Run device branches on CPU while rejecting unsupported NPU transfers."""
    device = SimpleNamespace(type="npu")
    real_device, real_to, real_as_tensor = torch.device, torch.Tensor.to, torch.as_tensor
    transfers = []

    def to(tensor, *args, **kwargs):
        target = kwargs.get("device", args[0] if args else None)
        if target is device:
            dtype = kwargs.get("dtype", tensor.dtype)
            assert dtype not in (torch.float64, torch.complex128, torch.complex64)
            assert tensor.device.type == "cpu"
            transfers.append((dtype, tensor.is_contiguous()))
            if args:
                args = ("cpu", *args[1:])
            else:
                kwargs["device"] = "cpu"
        return real_to(tensor, *args, **kwargs)

    def as_tensor(value, **kwargs):
        if kwargs.get("device") is device:
            kwargs["device"] = "cpu"
        return real_as_tensor(value, **kwargs)

    class NPUTensor(torch.Tensor):
        @property
        def device(self):
            return device

    monkeypatch.setattr(torch.Tensor, "to", to)
    monkeypatch.setattr(torch, "as_tensor", as_tensor)
    monkeypatch.setattr(
        torch, "device", lambda value: device if value is device else real_device(value)
    )
    return SimpleNamespace(
        device=device,
        tensor=lambda value: value.as_subclass(NPUTensor),
        transfers=transfers,
    )


@pytest.mark.parametrize(
    ("apply", "kwargs", "length"),
    [
        (model.rope_apply, {}, 10),
        (causal_model.echorope_apply, {}, 10),
        (causal_model.echorope_apply, {"start_frame": 3}, 10),
        (causal_model.echorope_apply, {"frame_indices": [4, 1]}, 10),
        (causal_model.echorope_apply, {"frame_indices": [4, 1]}, 3),
        (causal_model.echorope_apply, {}, 0),
    ],
)
def test_real_rope_forward_and_gradients(apply, kwargs, length):
    generator = torch.Generator().manual_seed(42)
    x = torch.randn(2, length, 2, 12, generator=generator, requires_grad=True)
    grid = torch.tensor([[2, 2, 2], [2, 1, 2]])
    freqs = model.rope_params(16, 12)
    reference = apply(x, grid, freqs, **kwargs)
    actual = apply(x, grid, torch.view_as_real(freqs.to(torch.complex64)), **kwargs)
    torch.testing.assert_close(actual, reference, rtol=1e-4, atol=1e-5)
    weights = torch.randn(x.shape, generator=generator)
    expected_grad = torch.autograd.grad((reference * weights).sum(), x)[0]
    actual_grad = torch.autograd.grad((actual * weights).sum(), x)[0]
    torch.testing.assert_close(actual_grad, expected_grad, rtol=1e-4, atol=1e-5)
    for i, size in enumerate(grid.prod(dim=1)):
        assert torch.equal(actual[i, size:], x[i, size:])


def test_prepare_rope_converts_before_transfer(npu):
    freqs = model.rope_params(16, 12)
    actual = model.prepare_rope_freqs(freqs, npu.device)
    assert npu.transfers == [(torch.float32, True)]
    assert actual.shape == (16, 6, 2)
    torch.testing.assert_close(actual, torch.view_as_real(freqs).float())
    resident = npu.tensor(actual)
    assert model.prepare_rope_freqs(resident, npu.device) is resident
    assert model.prepare_rope_freqs(freqs, "cpu") is freqs


def test_sinusoidal_npu_parity(npu):
    positions = torch.tensor([0.0, 1.0, 10.0, 100.0])
    expected = model.sinusoidal_embedding_1d(256, positions)
    actual = model.sinusoidal_embedding_1d(256, npu.tensor(positions))
    assert actual.dtype == torch.float32
    torch.testing.assert_close(
        actual.as_subclass(torch.Tensor), expected.float(), rtol=1e-4, atol=1e-5
    )


def test_flow_to_x0_npu_parity(npu):
    diffusion = WanDiffusion.__new__(WanDiffusion)
    diffusion.scheduler = SimpleNamespace(
        timesteps=torch.tensor([1000.0, 666.7, 333.3, 0.0], dtype=torch.float64),
        sigmas=torch.tensor([1.0, 0.6667, 0.3333, 0.0], dtype=torch.float64),
    )
    noisy = torch.linspace(-1, 1, 48).reshape(2, 3, 2, 2, 2)
    flow = noisy.cos()
    timesteps = torch.tensor([[1000, 668, 332], [0, 664, 336]], dtype=torch.bfloat16)
    expected = diffusion.flow_to_x0(noisy, flow, timesteps)
    actual = diffusion.flow_to_x0(npu.tensor(noisy), flow, timesteps)
    torch.testing.assert_close(actual.as_subclass(torch.Tensor), expected, rtol=1e-4, atol=1e-5)
    assert npu.transfers == [(torch.float32, True)]


def test_flowmap_schedule_npu_parity(npu):
    expected = build_flowmap_schedule(17, 5.0)
    actual = build_flowmap_schedule(17, 5.0, device=npu.device)
    for result, reference in zip(actual, expected, strict=True):
        assert result.dtype == torch.float32
        torch.testing.assert_close(result, reference.float(), rtol=1e-4, atol=1e-5)
    assert npu.transfers == [(torch.float32, True)]


def test_camera_npu_parity(npu):
    cameras = torch.eye(4, dtype=torch.float64).repeat(4, 1, 1)
    cameras[:, :3, 3] = torch.tensor([[0, 0, 0], [1, 2, 3], [100, -20, 1], [1e-6, 0, 0]])
    expected = transform_relative_viewmats(cameras, "logd4")
    actual = transform_relative_viewmats(npu.tensor(cameras), "logd4")
    torch.testing.assert_close(actual.as_subclass(torch.Tensor), expected, rtol=1e-4, atol=1e-5)


def test_t5_npu_constructs_on_cpu_before_transfer(monkeypatch, npu):
    calls = []

    class Encoder:
        def __init__(self, **kwargs):
            assert torch.empty(1).device.type == "cpu"
            calls.append("init")

        def to(self, **kwargs):
            assert kwargs == {"device": npu.device, "dtype": torch.bfloat16}
            calls.append("to")
            return self

    monkeypatch.setattr(t5, "T5Encoder", Encoder)
    t5._t5(
        "test",
        encoder_only=True,
        vocab_size=2,
        encoder_layers=1,
        decoder_layers=1,
        device=npu.device,
        dtype=torch.bfloat16,
    )
    assert calls == ["init", "to"]


@pytest.mark.parametrize("method", ["encode", "decode"])
@pytest.mark.parametrize("empty", [False, True])
def test_vae_uses_accelerator_autocast(monkeypatch, method, empty):
    calls = []

    def autocast(device, *, dtype):
        calls.append((device, dtype))
        return nullcontext()

    monkeypatch.setattr(vae, "autocast", autocast)
    monkeypatch.setattr(torch.cuda.amp, "autocast", lambda **_: pytest.fail("CUDA autocast"))
    wrapper = vae.Wan2_2_VAE.__new__(vae.Wan2_2_VAE)
    wrapper.device = "cpu"
    wrapper.dtype = torch.bfloat16
    wrapper.scale = []
    wrapper.model = SimpleNamespace(encode=lambda x, _: x, decode=lambda x, _: x)
    values = [] if empty else [torch.zeros(2, 3, 4)]
    result = getattr(wrapper, method)(values)
    assert len(result) == len(values)
    assert calls == [("cpu" if empty else values[0].device, torch.bfloat16)]
