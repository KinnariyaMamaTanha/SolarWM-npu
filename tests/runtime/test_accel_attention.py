from __future__ import annotations

import importlib
import os
import subprocess
import sys
from itertools import accumulate
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from solar.runtime import attention as runtime
from solar.runtime.accel import probe_accelerator

ROOT = Path(__file__).resolve().parents[2]
HALVES = [torch.float16, torch.bfloat16]


def inputs(lq=5, lk=6, nq=4, nk=2, dtype=torch.float32, device="cpu", strided=False, dim=8):
    torch.manual_seed(123)
    tensors = []
    for length, heads in [(lq, nq), (lk, nk), (lk, nk)]:
        x = torch.randn(2, length * (2 if strided else 1), heads, dim, device=device)
        x = x.to(dtype)
        if strided:
            x = x[:, ::2]
        tensors.append(x.detach().requires_grad_())
    return tuple(tensors)


def explicit(q, k, v, scale=None, q_scale=None, compute_dtype=None, visible=None):
    # Independent FP32 math, including the kernel's input quantization and Q scaling.
    if compute_dtype is not None:
        q, k, v = (x.to(compute_dtype) for x in (q, k, v))
    if q_scale is not None:
        q = q * q_scale
    q, k, v = (x.float() for x in (q, k, v))
    k, v = (x.repeat_interleave(q.shape[2] // x.shape[2], dim=2) for x in (k, v))
    scores = torch.einsum("bqhd,bkhd->bhqk", q, k) * (
        q.shape[-1] ** -0.5 if scale is None else scale
    )
    if visible is not None:
        scores = scores.masked_fill(~visible, float("-inf"))
    return torch.einsum("bhqk,bkhd->bqhd", scores.softmax(-1), v)


def segmented_reference(q, k, v, segments, **kwargs):
    visible = torch.zeros(q.shape[1], k.shape[1], dtype=torch.bool, device=q.device)
    for start, end, intervals in segments:
        for left, right in intervals:
            visible[start:end, left:right] = True
    return explicit(q, k, v, visible=visible, **kwargs).to(q.dtype)


def padded_reference(q, k, v, q_lens=None, k_lens=None, **kwargs):
    q_lens = [q.shape[1]] * q.shape[0] if q_lens is None else q_lens
    k_lens = [k.shape[1]] * k.shape[0] if k_lens is None else k_lens
    rows = []
    for i, (ql, kl) in enumerate(zip(q_lens, k_lens, strict=True)):
        active = explicit(q[i : i + 1, :ql], k[i : i + 1, :kl], v[i : i + 1, :kl], **kwargs)
        rows.append(torch.nn.functional.pad(active, (0, 0, 0, 0, 0, q.shape[1] - ql)))
    return torch.cat(rows).to(q.dtype)


class Fusion:
    def __init__(self):
        self.calls = []

    def __call__(self, q, k, v, **kwargs):
        assert all(x.is_contiguous() for x in (q, k, v))
        self.calls.append((q, k, v, kwargs))
        assert kwargs["head_num"] == q.shape[-2]
        if kwargs["input_layout"] == "BSND":
            out = explicit(q, k, v, scale=kwargs["scale"])
        else:
            assert kwargs["input_layout"] == "TND"
            qs = [0, *kwargs["actual_seq_qlen"]]
            ks = [0, *kwargs["actual_seq_kvlen"]]
            out = torch.cat(
                [
                    explicit(
                        q[qs[i] : qs[i + 1]][None],
                        k[ks[i] : ks[i + 1]][None],
                        v[ks[i] : ks[i + 1]][None],
                        scale=kwargs["scale"],
                    )[0]
                    for i in range(len(qs) - 1)
                ]
            )
        return out.to(q.dtype), None, None


def value_and_grads(fn, tensors, grad):
    xs = tuple(x.detach().requires_grad_() for x in tensors)
    out = fn(*xs)
    return (out.detach(), *torch.autograd.grad(out, xs, grad.to(out)))


def assert_results(actual, expected, dtype=torch.float32):
    tol = {torch.float32: (1e-4, 1e-5), torch.float16: (1e-2, 1e-2), torch.bfloat16: (3e-2, 3e-2)}
    for a, e in zip(actual, expected, strict=True):
        torch.testing.assert_close(a.float(), e.float(), rtol=tol[dtype][0], atol=tol[dtype][1])


def test_lightweight_import():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import solar.runtime.attention; "
            "assert 'torch' not in sys.modules; assert 'torch_npu' not in sys.modules",
        ],
        cwd=ROOT,
        env={**os.environ, "TMPDIR": str(ROOT / ".pytest_cache")},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr


@pytest.fixture
def entry(request, monkeypatch):
    name = request.param
    fusion = Fusion()
    if name in {"attention", "flash_attention"}:
        wan = importlib.import_module("solar.backends.wan22.runtime.modeling.attention")
        real_npu = runtime.npu_attention
        dispatch = Mock()

        def routed(**kwargs):
            dispatch()
            assert kwargs["q"].device.type == "npu"
            kwargs = {
                key: (val.tensor if isinstance(val, NPUView) else val)
                for key, val in kwargs.items()
            }
            return real_npu(**kwargs, fusion_op=fusion)

        class NPUView:
            device = SimpleNamespace(type="npu")

            def __init__(self, tensor):
                self.tensor = tensor

        monkeypatch.setattr(runtime, "npu_attention", routed)
        monkeypatch.setattr(wan, "FLASH_ATTN_2_AVAILABLE", False)
        monkeypatch.setattr(wan, "FLASH_ATTN_3_AVAILABLE", False)
        fallback = Mock(side_effect=AssertionError("NPU reached SDPA fallback"))
        monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", fallback)

        def call(q, k, v, **kwargs):
            out = getattr(wan, name)(*(NPUView(x) for x in (q, k, v)), **kwargs)
            assert dispatch.call_count > 0
            fallback.assert_not_called()
            return out

    else:

        def call(q, k, v, **kwargs):
            return getattr(runtime, name)(q, k, v, fusion_op=fusion, **kwargs)

    call.varlen = name == "npu_varlen_attention"
    return call, fusion


ENTRIES = ["npu_attention", "npu_varlen_attention", "attention", "flash_attention"]


@pytest.mark.parametrize("entry", ENTRIES, indirect=True)
@pytest.mark.parametrize("lengths", [None, "full", "short_k", "short_q", "empty_sample"])
@pytest.mark.parametrize("scaled", [False, True])
@pytest.mark.parametrize("dtype", HALVES)
def test_fusion_contract_and_gradients(entry, lengths, scaled, dtype):
    call, fusion = entry
    q, k, v = inputs(strided=True)
    assert not q.is_contiguous()
    ql = [0, 3] if lengths == "empty_sample" else [2, 4] if lengths == "short_q" else [5, 5]
    kl = [3, 5] if lengths == "short_k" else [6, 6]
    kwargs = {} if lengths is None else dict(q_lens=ql, k_lens=kl)
    scale, q_scale = (0.17, 1.7) if scaled else (None, None)
    kwargs.update(dtype=dtype, softmax_scale=scale, q_scale=q_scale, dropout_p=0.25)
    out = call(q, k, v, **kwargs)
    ref = padded_reference(q, k, v, ql, kl, scale=scale, q_scale=q_scale, compute_dtype=dtype)
    assert out.dtype == torch.float32
    assert_results((out,), (ref,), dtype)
    grad = torch.randn_like(out)
    actual = torch.autograd.grad(out, (q, k, v), grad)
    expected = torch.autograd.grad(ref, (q, k, v), grad)
    assert_results(actual, expected, dtype)
    for i in range(2):
        assert torch.count_nonzero(out[i, ql[i] :]) == 0
        assert torch.count_nonzero(actual[0][i, ql[i] :]) == 0
        assert torch.count_nonzero(actual[1][i, kl[i] :]) == 0
        assert torch.count_nonzero(actual[2][i, kl[i] :]) == 0
    _, _, _, args = fusion.calls[-1]
    varlen = lengths in {"short_k", "short_q", "empty_sample"} or call.varlen
    expected_args = dict(
        head_num=4,
        input_layout="TND" if varlen else "BSND",
        scale=8**-0.5 if scale is None else scale,
        keep_prob=0.75,
        sparse_mode=0,
    )
    if varlen:
        expected_args.update(
            actual_seq_qlen=list(accumulate(ql[i] for i in range(2) if ql[i])),
            actual_seq_kvlen=list(accumulate(kl[i] for i in range(2) if ql[i])),
        )
    assert args == expected_args


@pytest.mark.parametrize("entry", ["npu_attention", "attention", "flash_attention"], indirect=True)
@pytest.mark.parametrize("explicit_lengths", [False, True])
def test_equal_length_bsnd(entry, explicit_lengths):
    call, fusion = entry
    kwargs = dict(q_lens=[5, 5], k_lens=[5, 5]) if explicit_lengths else {}
    out = call(*inputs(lk=5), **kwargs)
    assert out.shape == (2, 5, 4, 8)
    assert fusion.calls[-1][3] == dict(
        head_num=4, input_layout="BSND", scale=8**-0.5, keep_prob=1.0, sparse_mode=0
    )


def test_full_queries_skip_empty_padding(monkeypatch):
    original = torch.cat

    def cat(tensors, dim=0, **kwargs):
        assert all(x.shape[dim] > 0 for x in tensors)
        return original(tensors, dim=dim, **kwargs)

    monkeypatch.setattr(torch, "cat", cat)
    runtime.npu_varlen_attention(*inputs(), q_lens=[5, 5], k_lens=[3, 5], fusion_op=Fusion())


@pytest.mark.parametrize("entry", [*ENTRIES, "npu_dense_attention"], indirect=True)
@pytest.mark.parametrize("dropout", [-0.1, 1.0])
def test_all_entries_reject_invalid_dropout(entry, dropout):
    call, fusion = entry
    with pytest.raises(ValueError, match="dropout_p"):
        call(*inputs(), dropout_p=dropout)
    assert not fusion.calls


@pytest.mark.parametrize(
    "entry", ["npu_attention", "npu_dense_attention", "attention", "flash_attention"], indirect=True
)
@pytest.mark.parametrize("lk", [5, 6])
@pytest.mark.parametrize("dtype", HALVES)
def test_dense_quantized_inputs_and_dropout(entry, lk, dtype):
    call, fusion = entry
    q, k, v = inputs(lk=lk, strided=True)
    out = call(q, k, v, dtype=dtype, softmax_scale=0.21, q_scale=1.5, dropout_p=0.25)
    ref = explicit(q, k, v, scale=0.21, q_scale=1.5, compute_dtype=dtype)
    assert out.dtype == q.dtype
    assert_results((out,), (ref,), dtype)
    assert fusion.calls[-1][3] == dict(
        head_num=4, input_layout="BSND", scale=0.21, keep_prob=0.75, sparse_mode=0
    )


@pytest.mark.parametrize("entry", ENTRIES, indirect=True)
def test_empty_queries_backward(entry):
    call, fusion = entry
    for lq, kwargs in [(5, dict(q_lens=[0, 0])), (0, {})]:
        q, k, v = inputs(lq=lq)
        out = call(q, k, v, **kwargs)
        out.sum().backward()
        assert out.shape == q.shape and torch.count_nonzero(out) == 0
        for x in (q, k, v):
            assert x.grad is not None and torch.count_nonzero(x.grad) == 0
    assert not fusion.calls


@pytest.mark.parametrize("entry", ["npu_attention", "attention", "flash_attention"], indirect=True)
@pytest.mark.parametrize(
    "kwargs,error",
    [
        ({"causal": True}, NotImplementedError),
        ({"window_size": (4, 4)}, NotImplementedError),
        ({"deterministic": True}, NotImplementedError),
        ({"dropout_p": -0.1}, ValueError),
        ({"dropout_p": 1.0}, ValueError),
        ({"dtype": torch.float64}, ValueError),
        ({"q_lens": [-1, 2]}, ValueError),
        ({"q_lens": [6, 2]}, ValueError),
        ({"k_lens": [7, 2]}, ValueError),
        ({"k_lens": [-1, 2]}, ValueError),
        ({"q_lens": [2, 1], "k_lens": [0, 2]}, ValueError),
    ],
)
def test_illegal_modes(entry, kwargs, error):
    call, fusion = entry
    with pytest.raises(error):
        call(*inputs(), **kwargs)
    assert not fusion.calls


@pytest.mark.parametrize(
    "entry",
    [
        "npu_attention",
        "npu_dense_attention",
        "npu_varlen_attention",
        "attention",
        "flash_attention",
    ],
    indirect=True,
)
@pytest.mark.parametrize("invalid", ["heads", "dimension", "device", "dtype"])
def test_invalid_tensors(entry, invalid):
    call, fusion = entry
    q, k, v = inputs(nq=3 if invalid == "heads" else 4)
    if invalid == "dimension":
        q, k, v = (torch.zeros(*x.shape[:-1], 257) for x in (q, k, v))
    elif invalid == "device":
        k = k.to("meta")
    elif invalid == "dtype":
        q = q.double()
    with pytest.raises(ValueError):
        call(q, k, v)
    assert not fusion.calls


def test_normalize_segments():
    segments = [(0, 0, ()), (0, 2, ((4, 5), (0, 2), (1, 3), (3, 4), (6, 6))), (2, 4, ((0, 5),))]
    assert runtime.normalize_attention_segments(segments, q_len=4, kv_len=6) == (
        runtime.AttentionSegment(0, 4, ((0, 5),)),
    )


@pytest.mark.parametrize(
    "segments",
    [
        [(0, 3, ((0, 2),)), (2, 4, ((0, 2),))],
        [(2, 4, ((0, 2),)), (0, 2, ((0, 2),))],
        [(0, 4, ())],
        [(0, 4, ((2, 2),))],
        [(-1, 4, ((0, 2),))],
        [(0, 4, ((0, 7),))],
    ],
)
def test_normalize_rejects_invalid(segments):
    with pytest.raises(ValueError):
        runtime.normalize_attention_segments(segments, q_len=4, kv_len=6)


@pytest.mark.parametrize(
    "segments", [[(1, 5, ((0, 6),))], [(0, 2, ((0, 6),))], [(0, 2, ((0, 6),)), (3, 5, ((0, 6),))]]
)
def test_segmented_rejects_gaps(segments):
    with pytest.raises(ValueError, match="gaps"):
        runtime.segmented_attention(*inputs(), segments)


def segments_for(kind, length=12, count=4):
    step = length // count
    if kind == "sliding":
        return [(i, i + 1, ((max(0, i - 3), i + 1),)) for i in range(length)]
    sink = ((0, 1),) if kind == "sink" else ()
    return [
        (i, i + step, (*sink, (1, max(2, i)), (i + length, i + step + length)))
        for i in range(0, length, step)
    ]


@pytest.mark.parametrize("kind", ["teacher", "sink", "sliding"])
@pytest.mark.parametrize(
    "outer,inner",
    [
        (torch.float32, None),
        (torch.float16, None),
        (torch.bfloat16, None),
        (torch.float32, torch.float16),
        (torch.float32, torch.bfloat16),
    ],
)
@pytest.mark.parametrize("scaled", [False, True])
def test_segmented_forward_backward(kind, outer, inner, scaled):
    tensors = inputs(lq=12, lk=24, dtype=outer)
    segments = segments_for(kind)
    kwargs = dict(softmax_scale=0.19, q_scale=1.5) if scaled else {}
    grad = torch.randn_like(tensors[0])
    reference = value_and_grads(
        lambda q, k, v: runtime.reference_segmented_attention(
            q, k, v, segments, compute_dtype=inner, **kwargs
        ),
        tensors,
        grad,
    )
    independent = value_and_grads(
        lambda q, k, v: segmented_reference(
            q,
            k,
            v,
            segments,
            compute_dtype=inner,
            scale=kwargs.get("softmax_scale"),
            q_scale=kwargs.get("q_scale"),
        ),
        tensors,
        grad,
    )
    assert_results(reference, independent, inner or outer)
    for recompute in (False, True):
        actual = value_and_grads(
            lambda q, k, v, recompute=recompute: runtime.segmented_attention(
                q, k, v, segments, dtype=inner, recompute_kv=recompute, **kwargs
            ),
            tensors,
            grad,
        )
        assert actual[0].dtype == outer
        assert_results(actual, reference, inner or outer)


def test_sdpa_preserves_half_inputs():
    tensors = inputs(dtype=torch.float16)
    segments = [(0, 5, ((0, 6),))]
    out = runtime.segmented_attention(*tensors, segments, dtype=torch.bfloat16)
    ref = runtime.reference_segmented_attention(*tensors, segments)
    assert_results((out,), (ref,), torch.float16)


def test_dropout_rng_replay():
    tensors = inputs(lq=12, lk=24)
    grad = torch.randn_like(tensors[0])
    results, states = [], []
    for recompute in (False, True):
        torch.manual_seed(42)
        results.append(
            value_and_grads(
                lambda q, k, v, recompute=recompute: runtime.segmented_attention(
                    q, k, v, segments_for("sink"), dropout_p=0.25, recompute_kv=recompute
                ),
                tensors,
                grad,
            )
        )
        states.append(torch.get_rng_state())
    assert_results(*results)
    assert torch.equal(*states)


def graph_saved_tensors(out):
    found, seen, pending = [], set(), [out.grad_fn]
    while pending:
        node = pending.pop()
        if node is None or node in seen:
            continue
        seen.add(node)
        if hasattr(node, "saved_tensors"):
            found.extend(node.saved_tensors)
        for attr in dir(node):
            if attr.startswith("_saved_"):
                value = getattr(node, attr)
                if isinstance(value, torch.Tensor):
                    found.append(value)
        pending.extend(n for n, _ in node.next_functions)
    return found


def test_saved_tensors_constant_in_segments_linear_in_length():
    totals, ordinary_totals = {}, {}
    for length in (12, 24):
        tensors = inputs(lq=length, lk=2 * length)
        for count in (2, 4, 6):
            segments = segments_for("sink", length, count)
            out = runtime.segmented_attention(*tensors, segments)
            saved = out.grad_fn.saved_tensors
            assert len(saved) == 3
            assert all(a is b for a, b in zip(saved, tensors, strict=True))
            size = sum(x.numel() * x.element_size() for x in saved)
            totals[length, count] = size
            ordinary = runtime.segmented_attention(*tensors, segments, recompute_kv=False)
            retained = graph_saved_tensors(ordinary)
            ordinary_totals[length, count] = sum(x.numel() * x.element_size() for x in retained)
            assert ordinary_totals[length, count] > size
            assert not hasattr(ordinary.grad_fn, "saved_tensors")
    assert len({totals[12, c] for c in (2, 4, 6)}) == 1
    assert all(totals[24, c] == 2 * totals[12, c] for c in (2, 4, 6))
    assert all(ordinary_totals[length, 6] > ordinary_totals[length, 2] for length in (12, 24))


def test_cached_function_and_checkpoint():
    tensors = inputs(lq=12, lk=24)
    grad = torch.randn_like(tensors[0])

    def fn(q, k, v):
        return runtime.segmented_attention(q, k, v, segments_for("sink"))

    expected = value_and_grads(fn, tensors, grad)
    cached = runtime._SEGMENTED_ATTENTION_FUNCTION
    actual = value_and_grads(lambda *xs: checkpoint(fn, *xs, use_reentrant=False), tensors, grad)
    assert runtime._SEGMENTED_ATTENTION_FUNCTION is cached
    assert_results(actual, expected)


@pytest.fixture
def npu_device():
    if not probe_accelerator("npu").available:
        pytest.skip("Ascend NPU unavailable")
    return "npu:0"


@pytest.mark.npu
@pytest.mark.parametrize("dtype", HALVES)
@pytest.mark.parametrize("mode", ["dense", "short_k", "short_q", "segmented"])
def test_real_npu_parity(npu_device, dtype, mode):
    cpu = inputs(lq=12, lk=24, dtype=dtype, dim=64)
    device_inputs = tuple(x.detach().to(npu_device).requires_grad_() for x in cpu)
    grad = torch.randn_like(cpu[0])
    if mode == "segmented":
        segments = segments_for("sink")
        ref = value_and_grads(lambda q, k, v: segmented_reference(q, k, v, segments), cpu, grad)
        for recompute in (False, True):
            actual = value_and_grads(
                lambda q, k, v, recompute=recompute: runtime.segmented_attention(
                    q, k, v, segments, recompute_kv=recompute
                ),
                device_inputs,
                grad,
            )
            assert_results(tuple(x.cpu() for x in actual), ref, dtype)
    else:
        kwargs = dict(q_lens=[12, 12], k_lens=[24, 24])
        if mode == "short_k":
            kwargs["k_lens"] = [13, 20]
        if mode == "short_q":
            kwargs["q_lens"] = [5, 9]
        actual = value_and_grads(
            lambda *xs: runtime.npu_attention(*xs, dtype=dtype, **kwargs), device_inputs, grad
        )
        ref = value_and_grads(lambda *xs: padded_reference(*xs, **kwargs), cpu, grad)
        assert_results(tuple(x.cpu() for x in actual), ref, dtype)


@pytest.mark.npu
def test_real_npu_peak_memory(npu_device):
    import gc

    def peak(count, recompute):
        gc.collect()
        torch.npu.empty_cache()
        tensors = inputs(
            lq=2048, lk=4096, nq=8, nk=8, dim=64, dtype=torch.bfloat16, device=npu_device
        )
        torch.npu.synchronize()
        baseline = torch.npu.memory_allocated()
        torch.npu.reset_peak_memory_stats()
        out = runtime.segmented_attention(
            *tensors, segments_for("sink", 2048, count), recompute_kv=recompute
        )
        out.sum().backward()
        torch.npu.synchronize()
        return torch.npu.max_memory_allocated() - baseline

    # Warm the kernel and allocator before comparing identical sequence lengths.
    peak(4, True)
    measurements = {
        (count, recompute): peak(count, recompute)
        for count in (4, 16, 32)
        for recompute in (False, True)
    }
    assert measurements[32, True] < measurements[32, False]
    assert (measurements[32, False] - measurements[4, False]) > (
        measurements[32, True] - measurements[4, True]
    )
