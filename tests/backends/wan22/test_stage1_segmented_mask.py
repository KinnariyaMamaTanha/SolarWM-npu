from __future__ import annotations

import builtins
import os
import subprocess
import sys
from collections import Counter
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")
cm = pytest.importorskip("solar.backends.wan22.runtime.modeling.causal_model")
wan_model = pytest.importorskip("solar.backends.wan22.runtime.modeling.model")


def _visible(segments, length, padding=0):
    visible = torch.eye(length + padding, dtype=torch.bool)
    for start, end, intervals in segments:
        for left, right in intervals:
            visible[start:end, left:right] = True
    return visible


def _reference(q, k, v, visible):
    scores = q.transpose(1, 2) @ k.transpose(1, 2).transpose(-1, -2)
    weights = (scores * q.shape[-1] ** -0.5).masked_fill(~visible, -torch.inf).softmax(-1)
    return (weights @ v.transpose(1, 2)).transpose(1, 2)


def test_import_does_not_load_or_compile_flex():
    code = """
import builtins
import torch
from unittest.mock import Mock
real_import = builtins.__import__
def guarded(name, *args, **kwargs):
    if name == 'torch.nn.attention.flex_attention':
        raise AssertionError('eager Flex import')
    return real_import(name, *args, **kwargs)
builtins.__import__ = guarded
torch.compile = Mock(side_effect=AssertionError('eager compile'))
from solar.backends.wan22.runtime.modeling import causal_model
torch.compile.assert_not_called()
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd="/data/SolarWM-npu",
        env={**os.environ, "SOLARWM_COMPILE_FLEX": "1", "TMPDIR": "/data/SolarWM-npu"},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    "builder,kwargs",
    [
        (cm.build_teacher_forcing_block_mask, dict(num_frames=6)),
        (cm.build_inference_window_block_mask, dict(num_clean_frames=4, num_noisy_frames=2)),
    ],
)
@pytest.mark.parametrize("strategy", [None, "segmented"])
def test_npu_masks_never_resolve_flex(monkeypatch, builder, kwargs, strategy):
    real_device = torch.device
    monkeypatch.setattr(
        torch,
        "device",
        lambda value: SimpleNamespace(type="npu") if value == "npu" else real_device(value),
    )
    monkeypatch.setenv("SOLARWM_COMPILE_FLEX", "1")
    monkeypatch.setattr(cm, "_HAS_FLEX_ATTENTION", False)
    monkeypatch.setattr(cm, "_get_flex_attention_ops", Mock(side_effect=AssertionError("Flex")))
    mask, padding = builder(
        **kwargs, frame_seqlen=3, num_frame_per_block=2, device="npu", strategy=strategy
    )
    assert isinstance(mask, cm.SegmentedBlockMask)
    assert mask.device_type == "npu"
    assert mask.padded_length == padding
    assert (mask.valid_length + padding) % 128 == 0


@pytest.mark.parametrize("sink", [0, 2, 4, 12])
@pytest.mark.parametrize("prior", [None, 0, 1, 2, 5])
def test_teacher_forcing_exact_visibility(sink, prior):
    frames, frame_len, block_frames = 12, 3, 2
    segments, length, padding = cm.teacher_forcing_attention_segments(
        num_frames=frames,
        frame_seqlen=frame_len,
        num_frame_per_block=block_frames,
        sink_size=sink,
        max_prior_clean_chunks=prior,
    )
    b, clean, history = frame_len * block_frames, frames * frame_len, 5 if prior is None else prior
    expected = torch.zeros(length, length, dtype=torch.bool)
    for q in range(length):
        chunk = (q % clean) // b
        for k in range(length):
            recent_start = max(0, chunk - history) * b
            if q < clean:
                visible = k < (chunk + 1) * b and (
                    sink == 0 or k < sink * frame_len or k >= recent_start
                )
            else:
                visible = (k < chunk * b and (k < sink * frame_len or k >= recent_start)) or (
                    clean + chunk * b <= k < clean + (chunk + 1) * b
                )
            expected[q, k] = visible or q == k
    assert torch.equal(_visible(segments, length), expected)
    assert length + padding == 128
    for segment in segments:
        assert all(left < right for left, right in segment.kv_intervals)
        assert all(
            a[1] < b[0]
            for a, b in zip(segment.kv_intervals, segment.kv_intervals[1:], strict=False)
        )


@pytest.mark.parametrize(
    "clean,noisy,frame_len,block_frames",
    [
        (0, 2, 3, 2),
        (2, 2, 3, 2),
        (10, 2, 3, 2),
        (4, 3, 5, 2),
    ],
)
def test_inference_exact_visibility(clean, noisy, frame_len, block_frames):
    segments, length, padding = cm.inference_window_attention_segments(
        num_clean_frames=clean,
        num_noisy_frames=noisy,
        frame_seqlen=frame_len,
        num_frame_per_block=block_frames,
    )
    q, k = torch.arange(length)[:, None], torch.arange(length)[None, :]
    expected = k < ((q // (frame_len * block_frames) + 1) * frame_len * block_frames).clamp(
        max=length
    )
    assert torch.equal(_visible(segments, length), expected)
    assert (length + padding) % 128 == 0


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"num_frame_per_block": 0}, "positive"),
        ({"num_frames": 5}, "divisible"),
        ({"sink_size": -1}, "sink_size"),
        ({"sink_size": 8}, "sink_size"),
        ({"sink_size": 1}, "whole"),
        ({"max_prior_clean_chunks": -1}, "max_prior"),
        ({"max_prior_clean_chunks": 3}, "max_prior"),
    ],
)
def test_teacher_forcing_validation(kwargs, match):
    args = dict(num_frames=6, frame_seqlen=3, num_frame_per_block=2)
    with pytest.raises(ValueError, match=match):
        cm.teacher_forcing_attention_segments(**(args | kwargs))


@pytest.mark.parametrize("length", [128, 127, 9])
@pytest.mark.parametrize("recompute", [False, True])
def test_padding_outputs_gradients_and_no_leaks(length, recompute):
    torch.manual_seed(11)
    mask, padding = cm.build_inference_window_block_mask(
        num_clean_frames=length - 1,
        num_noisy_frames=1,
        frame_seqlen=1,
        num_frame_per_block=17,
        device="cpu",
        strategy="segmented",
    )
    assert padding == {128: 0, 127: 1, 9: 119}[length]
    inputs = [torch.randn(2, length + padding, 2, 4, requires_grad=True) for _ in range(3)]
    weights = torch.randn_like(inputs[0])
    actual = cm._run_segmented_block_mask_attention(*inputs, mask, recompute_kv=recompute)
    expected = _reference(*inputs, _visible(mask.segments, length, padding))
    assert actual.shape == inputs[0].shape
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
    assert torch.equal(actual[:, length:], inputs[2][:, length:])
    grads = torch.autograd.grad((actual * weights).sum(), inputs, retain_graph=True)
    refs = torch.autograd.grad((expected * weights).sum(), inputs)
    for grad, ref in zip(grads, refs, strict=True):
        torch.testing.assert_close(grad, ref, rtol=1e-4, atol=1e-5)
    perturbed = [x.detach().clone() for x in inputs]
    for x in perturbed[1:]:
        x[:, length:] += 100 * torch.randn_like(x[:, length:])
    perturbed = [x.requires_grad_() for x in perturbed]
    changed = cm._run_segmented_block_mask_attention(*perturbed, mask, recompute_kv=recompute)
    torch.testing.assert_close(changed[:, :length], actual[:, :length], rtol=0, atol=0)
    changed_grads = torch.autograd.grad((changed * weights).sum(), perturbed)
    for grad, changed_grad in zip(grads, changed_grads, strict=True):
        torch.testing.assert_close(grad[:, :length], changed_grad[:, :length], rtol=0, atol=0)


def test_padding_shape_assertion():
    x = torch.zeros(1, 128, 1, 4)
    mask = cm.SegmentedBlockMask((), 127, 1)
    with pytest.raises(AssertionError):
        cm._run_segmented_block_mask_attention(x[:, :-1], x, x, mask)


@torch._dynamo.config.patch(cache_size_limit=8, accumulated_cache_size_limit=256)
def test_flex_resolver_cache_and_npu_guard(monkeypatch):
    import torch.nn.attention.flex_attention as flex_module

    monkeypatch.setattr(cm, "_FLEX_ATTENTION_OPS_CACHE", {})
    compile_mock = Mock(side_effect=lambda *a, **k: object())
    monkeypatch.setattr(torch, "compile", compile_mock)
    monkeypatch.setenv("SOLARWM_FLEX_CACHE_SIZE_LIMIT", "256")
    monkeypatch.setenv("SOLARWM_FLEX_ACCUMULATED_CACHE_SIZE_LIMIT", "512")
    monkeypatch.setenv("SOLARWM_COMPILE_FLEX", "0")
    eager = cm._get_flex_attention_ops(device_type="cpu")
    assert eager[2] is flex_module.flex_attention
    monkeypatch.setenv("SOLARWM_COMPILE_FLEX", " YES ")
    compiled = cm._get_flex_attention_ops(device_type="cpu")
    assert compiled is cm._get_flex_attention_ops(device_type="cpu")
    assert compiled[2] is not eager[2]
    cuda = cm._get_flex_attention_ops(device_type="cuda")
    assert cuda[2] is not compiled[2]
    monkeypatch.setenv("SOLARWM_FLEX_CACHE_SIZE_LIMIT", "300")
    assert cm._get_flex_attention_ops(device_type="cpu")[2] is not compiled[2]
    monkeypatch.setenv("SOLARWM_FLEX_ACCUMULATED_CACHE_SIZE_LIMIT", "600")
    cm._get_flex_attention_ops(device_type="cpu")
    assert compile_mock.call_count == 4
    real_import = builtins.__import__

    def guarded(name, *args, **kwargs):
        assert name != "torch.nn.attention.flex_attention"
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)
    with pytest.raises(RuntimeError, match="disabled on Ascend NPU"):
        cm._get_flex_attention_ops(device_type="npu")
    assert compile_mock.call_count == 4


@pytest.mark.parametrize(
    "name,value",
    [
        ("SOLARWM_FLEX_CACHE_SIZE_LIMIT", "159"),
        ("SOLARWM_FLEX_ACCUMULATED_CACHE_SIZE_LIMIT", "255"),
    ],
)
def test_flex_cache_limit_validation(monkeypatch, name, value):
    monkeypatch.setenv("SOLARWM_FLEX_CACHE_SIZE_LIMIT", "256")
    monkeypatch.setenv("SOLARWM_FLEX_ACCUMULATED_CACHE_SIZE_LIMIT", "512")
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=name):
        cm._get_flex_attention_ops(device_type="cpu")


def _dense(q, k, v, **kwargs):
    return _reference(q, k, v, torch.ones(q.shape[1], k.shape[1], dtype=torch.bool))


@pytest.fixture
def tiny_model(monkeypatch):
    # Cross-attention and KV rollout use the same FP32 oracle in both comparisons.
    monkeypatch.setattr(cm, "attention", _dense)
    monkeypatch.setattr(wan_model, "flash_attention", _dense)
    monkeypatch.setattr(cm, "_HAS_FLEX_ATTENTION", False)
    monkeypatch.setattr(cm, "_get_flex_attention_ops", Mock(side_effect=AssertionError("Flex")))
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)

    def make(mode):
        torch.manual_seed(42)
        model = cm.CausalWanModel(
            patch_size=(1, 1, 1),
            text_len=2,
            in_dim=2,
            dim=32,
            ffn_dim=48,
            freq_dim=8,
            text_dim=8,
            out_dim=2,
            num_heads=2,
            num_layers=2,
            local_attn_size=2,
            sink_size=0,
            add_control_adapter=True,
            frame_seq_length=1,
            camera_attention_mode=mode,
        )
        # The shipped output head is zero initialized. Exercise real dependencies.
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                if "head.head" in name or "cam_self_attn.out_proj" in name:
                    parameter.normal_(std=0.05)
        return model

    yield make
    torch.set_num_threads(old_threads)


def _camera(length):
    view = torch.eye(4).repeat(1, length, 1, 1)
    view[0, :, 0, 3] = torch.arange(length) * 0.1
    return {"viewmats": view, "K": torch.eye(3).repeat(1, length, 1, 1)}


def _call(model, route, noisy, clean, context):
    if route == "tf":
        return model(
            noisy,
            t=torch.full((1, noisy.shape[2]), 500.0),
            context=context,
            seq_len=noisy.shape[2],
            clean_x=clean,
            aug_t=torch.zeros(1, clean.shape[2]),
            num_frame_per_block=1,
            y_camera=_camera(noisy.shape[2]),
            training_mode="teacher_forcing",
            strategy="segmented",
        )
    return model(
        noisy,
        t=torch.full((1, noisy.shape[2]), 500.0),
        context=context,
        seq_len=noisy.shape[2],
        clean_history=clean,
        num_frame_per_block=1,
        y_camera=_camera(noisy.shape[2] + clean.shape[2]),
        training_mode="inference_window",
        strategy="segmented",
    )


@pytest.mark.parametrize("mode", ["fused_prope", "parallel"])
@pytest.mark.parametrize("route", ["tf", "window"])
def test_full_model_reference_forward_backward(tiny_model, monkeypatch, mode, route):
    model = tiny_model(mode)
    noisy = torch.randn(1, 2, 3 if route == "tf" else 1, 1, 1, requires_grad=True)
    clean = torch.randn(1, 2, 3, 1, 1, requires_grad=True)
    context = torch.randn(1, 2, 8)
    actual = _call(model, route, noisy, clean, context)
    leaves = [noisy, clean, *model.parameters()]
    grads = torch.autograd.grad(actual.square().sum(), leaves, allow_unused=True)

    def reference(q, k, v, mask, **kwargs):
        return _reference(q, k, v, _visible(mask.segments, mask.valid_length, mask.padded_length))

    monkeypatch.setattr(cm, "_run_segmented_block_mask_attention", reference)
    expected = _call(model, route, noisy, clean, context)
    refs = torch.autograd.grad(expected.square().sum(), leaves, allow_unused=True)
    assert actual.shape == noisy.shape
    assert actual.abs().max() > 0
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
    assert any(grad is not None and grad.abs().max() > 0 for grad in grads)
    for grad, ref in zip(grads, refs, strict=True):
        if ref is None:
            assert grad is None
        else:
            torch.testing.assert_close(grad, ref, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("mode", ["fused_prope", "parallel"])
@pytest.mark.parametrize("route", ["tf", "window"])
def test_full_model_causal_perturbations(tiny_model, mode, route):
    model = tiny_model(mode)
    noisy = torch.randn(1, 2, 4 if route == "tf" else 1, 1, 1)
    clean = torch.randn(1, 2, 4, 1, 1)
    context = torch.randn(1, 2, 8)
    captured = []
    hook = model.blocks[-1].register_forward_hook(
        lambda m, a, out: captured.append(out[0].detach().clone())
    )
    with torch.no_grad():
        baseline = _call(model, route, noisy, clean, context)
        tokens = captured[-1]
        for chunk in range(4):
            changed_clean = clean.clone()
            changed_clean[:, :, chunk] += 10
            changed = _call(model, route, noisy, changed_clean, context)
            if route == "tf":
                torch.testing.assert_close(
                    changed[:, :, : chunk + 1], baseline[:, :, : chunk + 1], rtol=0, atol=0
                )
            torch.testing.assert_close(captured[-1][:, :chunk], tokens[:, :chunk], rtol=0, atol=0)
        changed_noisy = noisy.clone()
        changed_noisy[:, :, -1] += 10
        changed = _call(model, route, changed_noisy, clean, context)
        if route == "tf":
            torch.testing.assert_close(changed[:, :, :-1], baseline[:, :, :-1], rtol=0, atol=0)
        torch.testing.assert_close(captured[-1][:, :4], tokens[:, :4], rtol=0, atol=0)
    hook.remove()


@pytest.mark.parametrize(
    "builder,kwargs",
    [
        (
            cm.build_teacher_forcing_block_mask,
            dict(num_frames=12, sink_size=sink, max_prior_clean_chunks=prior),
        )
        for sink in (0, 2, 4, 12)
        for prior in (None, 0, 1, 2, 5)
    ]
    + [
        (
            cm.build_inference_window_block_mask,
            dict(num_clean_frames=clean, num_noisy_frames=noisy),
        )
        for clean, noisy in ((0, 2), (2, 2), (10, 2), (4, 3))
    ],
)
def test_flex_and_segmented_share_visibility(builder, kwargs, monkeypatch):
    monkeypatch.setenv("SOLARWM_COMPILE_FLEX", "0")
    kwargs = dict(kwargs, frame_seqlen=17, num_frame_per_block=2, device="cpu")
    segmented, pad = builder(**kwargs, strategy="segmented")
    flex, flex_pad = builder(**kwargs, strategy="flex")
    assert flex_pad == pad
    length = segmented.valid_length + pad
    q, k = torch.arange(length)[:, None], torch.arange(length)[None, :]
    visible = flex.mask_mod(0, 0, q, k)
    assert torch.equal(visible, _visible(segmented.segments, segmented.valid_length, pad))
    # Closed-form predicates capture only scalar geometry, never segment objects.
    assert flex.mask_mod.__closure__
    assert all(type(cell.cell_contents) is int for cell in flex.mask_mod.__closure__)
    # Reconstruct all full/partial blocks: metadata must never omit visible tokens
    # or mark a block full when the predicate excludes any of its entries.
    for i in range(length // 128):
        partial = set(flex.kv_indices[0, 0, i, : flex.kv_num_blocks[0, 0, i]].tolist())
        full = set(flex.full_kv_indices[0, 0, i, : flex.full_kv_num_blocks[0, 0, i]].tolist())
        for j in range(length // 128):
            block = visible[i * 128 : (i + 1) * 128, j * 128 : (j + 1) * 128]
            assert (j in full) == bool(block.all())
            assert (j in full or j in partial) == bool(block.any())


def test_fallback_mask_captures_plain_tuples_and_traces(monkeypatch):
    monkeypatch.setenv("SOLARWM_COMPILE_FLEX", "0")
    segments, length, padding = cm.teacher_forcing_attention_segments(
        num_frames=6,
        frame_seqlen=3,
        num_frame_per_block=2,
        sink_size=2,
        max_prior_clean_chunks=0,
    )
    mask, _ = cm._block_mask_from_segments(segments, length, padding, device="cpu", strategy="flex")

    def assert_plain(value):
        assert type(value) in (tuple, int)
        if type(value) is tuple:
            for item in value:
                assert_plain(item)

    for cell in mask.mask_mod.__closure__:
        assert_plain(cell.cell_contents)
    indices = torch.arange(length + padding)
    compiled = torch.compile(mask.mask_mod, backend="eager", fullgraph=True, dynamic=False)
    actual = compiled(0, 0, indices[:, None], indices[None, :])
    assert torch.equal(actual, _visible(segments, length, padding))


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize(
    "builder,segment_builder,kwargs",
    [
        (
            cm.build_teacher_forcing_block_mask,
            cm.teacher_forcing_attention_segments,
            dict(num_frames=12, sink_size=sink, max_prior_clean_chunks=1),
        )
        for sink in (0, 2)
    ]
    + [
        (
            cm.build_inference_window_block_mask,
            cm.inference_window_attention_segments,
            dict(num_clean_frames=10, num_noisy_frames=2),
        )
    ],
)
def test_flex_fullgraph_forward_backward(builder, segment_builder, kwargs, monkeypatch):
    from torch._dynamo.utils import counters
    from torch.nn.attention.flex_attention import flex_attention

    monkeypatch.setenv("SOLARWM_COMPILE_FLEX", "0")
    kwargs = dict(kwargs, frame_seqlen=17, num_frame_per_block=2)
    segments, length, padding = segment_builder(**kwargs)
    mask, _ = builder(**kwargs, device="cuda", strategy="flex")
    inputs = [
        torch.randn(1, 2, length + padding, 32, device="cuda", requires_grad=True) for _ in range(3)
    ]
    weights = torch.randn_like(inputs[0])
    monkeypatch.setitem(counters, "graph_break", Counter())
    compiled = torch.compile(flex_attention, fullgraph=True, dynamic=False)
    actual = compiled(*inputs, block_mask=mask)
    grads = torch.autograd.grad((actual * weights).sum(), inputs)
    torch.cuda.synchronize()
    assert not counters["graph_break"]

    visible = _visible(segments, length, padding).to("cuda")
    expected = _reference(*(x.transpose(1, 2) for x in inputs), visible).transpose(1, 2)
    refs = torch.autograd.grad((expected * weights).sum(), inputs)
    torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-4)
    for grad, ref in zip(grads, refs, strict=True):
        torch.testing.assert_close(grad, ref, rtol=1e-3, atol=1e-4)


@pytest.mark.parametrize("mode", ["fused_prope", "parallel"])
@pytest.mark.parametrize("route", ["tf", "window"])
def test_model_block_mask_cache_isolation(tiny_model, monkeypatch, mode, route):
    model = tiny_model(mode)
    noisy, clean = torch.randn(1, 2, 3, 1, 1), torch.randn(1, 2, 3, 1, 1)
    context = torch.randn(1, 2, 8)
    _call(model, route, noisy, clean, context)
    cache = model._tf_block_mask_cache if route == "tf" else model._inf_block_mask_cache
    key, value = next(iter(cache.items()))
    assert key[-2:] == ("cpu", "segmented")
    # Seed a stale mask from another device. A CPU request must ignore it.
    cache[(*key[:-2], "cuda:0", "segmented")] = (object(), 0)
    builder_name = (
        "build_teacher_forcing_block_mask" if route == "tf" else "build_inference_window_block_mask"
    )
    real_builder = getattr(cm, builder_name)
    builder = Mock(wraps=real_builder)
    monkeypatch.setattr(cm, builder_name, builder)
    _call(model, route, noisy, clean, context)
    builder.assert_not_called()
    del cache[key]
    _call(model, route, noisy, clean, context)
    assert builder.call_count == 1
    assert cache[key][0] is not value[0]

    # Request Flex in the same model while replacing its kernel with the oracle.
    # It must build a separate mask, then reuse that strategy's cached entry.
    def flex_builder(**kwargs):
        assert kwargs.pop("strategy") == "flex"
        return real_builder(**kwargs, strategy="segmented")

    monkeypatch.setattr(cm, builder_name, Mock(side_effect=flex_builder))
    method = model.forward_train_tf if route == "tf" else model.forward_inference_window
    args = dict(
        t=torch.ones(1, 3), context=context, seq_len=3, num_frame_per_block=1, strategy="flex"
    )
    if route == "tf":
        args.update(x=noisy, clean_x=clean, aug_t=torch.zeros(1, 3))
    else:
        args.update(noisy_chunk=noisy, clean_history=clean)
    method(**args)
    method(**args)
    assert getattr(cm, builder_name).call_count == 1
    assert (*key[:-1], "flex") in cache


def _new_cache(model, capacity):
    caches = []
    for _ in model.blocks:
        cache = {
            "k": torch.zeros(1, capacity, 2, 16),
            "v": torch.zeros(1, capacity, 2, 16),
            "global_end_index": torch.tensor(0),
            "local_end_index": torch.tensor(0),
        }
        if model.camera_attention_mode == "parallel":
            cache.update({"prope_" + key: value.clone() for key, value in cache.items()})
        caches.append(cache)
    return caches


@pytest.mark.parametrize("mode", ["fused_prope", "parallel"])
def test_kv_rollout_updates_truncation_and_backward(tiny_model, monkeypatch, mode):
    model = tiny_model(mode)
    caches = _new_cache(model, 2)
    reference_caches = _new_cache(model, 2)
    context = torch.randn(1, 2, 8)
    inputs = torch.randn(1, 2, 5, 1, 1)
    original_attention = cm.attention
    for step in range(5):
        x = inputs[:, :, step : step + 1].clone().requires_grad_()
        camera = {key: value[:, step : step + 1] for key, value in _camera(5).items()}
        args = dict(
            t=torch.full((1, 1), 500.0),
            context=context,
            seq_len=1,
            current_start=step,
            y_camera=camera,
        )

        # Use the segmented primitive for the active dense KV window, then compare
        # the complete model and its gradients with the explicit FP32 oracle.
        def segmented_dense(q, k, v, **kwargs):
            return cm.segmented_attention(q, k, v, ((0, q.shape[1], ((0, k.shape[1]),)),))

        monkeypatch.setattr(cm, "attention", segmented_dense)
        actual = model(x, kv_cache=caches, **args)
        leaves = [x, *model.parameters()]
        grads = torch.autograd.grad(actual.square().sum(), leaves, allow_unused=True)
        monkeypatch.setattr(cm, "attention", original_attention)
        expected = model(x, kv_cache=reference_caches, **args)
        refs = torch.autograd.grad(expected.square().sum(), leaves, allow_unused=True)
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
        for grad, ref in zip(grads, refs, strict=True):
            if ref is None:
                assert grad is None
            else:
                torch.testing.assert_close(grad, ref, rtol=1e-4, atol=1e-5)
        for cache, ref_cache in zip(caches, reference_caches, strict=True):
            assert cache["global_end_index"].item() == step + 1
            assert cache["local_end_index"].item() == min(step + 1, 2)
            assert cache["k"].shape[1] == 2
            for name in ("k", "v", "prope_k", "prope_v"):
                if name in cache:
                    assert not cache[name].requires_grad
                    torch.testing.assert_close(cache[name], ref_cache[name], rtol=1e-4, atol=1e-5)
            if mode == "parallel":
                assert cache["prope_global_end_index"].item() == step + 1
                assert cache["prope_local_end_index"].item() == min(step + 1, 2)
