"""Reusable attention primitives with lazy Ascend NPU integration."""

from __future__ import annotations

import importlib
from collections.abc import Callable, Iterable
from dataclasses import dataclass

_SEGMENTED_ATTENTION_FUNCTION = None


def _torch():
    import torch

    return torch


def npu_fusion_attention_available() -> bool:
    try:
        module = importlib.import_module("torch_npu")
    except (ImportError, OSError, RuntimeError):
        return False
    return callable(getattr(module, "npu_fusion_attention", None))


def _resolve_npu_fusion_attention(fusion_op: Callable | None = None) -> Callable:
    if fusion_op is not None:
        return fusion_op
    try:
        module = importlib.import_module("torch_npu")
    except (ImportError, OSError) as exc:
        raise RuntimeError("torch_npu.npu_fusion_attention is unavailable") from exc
    op = getattr(module, "npu_fusion_attention", None)
    if not callable(op):
        raise RuntimeError("torch_npu.npu_fusion_attention is unavailable")
    return op


def _validate_common(q, k, v, dropout_p, causal, window_size, deterministic):
    torch = _torch()
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("q, k, and v must be 4D BSND tensors")
    if q.device != k.device or q.device != v.device:
        raise ValueError("q, k, and v must be on the same device")
    if q.shape[0] != k.shape[0] or q.shape[0] != v.shape[0]:
        raise ValueError("q, k, and v batch sizes must match")
    if k.shape[1] != v.shape[1] or k.shape[2] != v.shape[2]:
        raise ValueError("k and v sequence length and head count must match")
    if q.shape[2] < k.shape[2] or k.shape[2] <= 0 or q.shape[2] % k.shape[2]:
        raise ValueError("q head count must be a positive multiple of k head count")
    if q.shape[-1] != k.shape[-1] or q.shape[-1] != v.shape[-1]:
        raise ValueError("q, k, and v head dimensions must match")
    if not 0 < q.shape[-1] <= 256:
        raise ValueError("head_dim must be in [1, 256]")
    for x in (q, k, v):
        if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise ValueError("attention inputs must use float32, float16 or bfloat16")
    try:
        dropout_p = float(dropout_p)
    except (TypeError, ValueError) as exc:
        raise ValueError("dropout_p must be in [0, 1)") from exc
    if not 0.0 <= dropout_p < 1.0:
        raise ValueError("dropout_p must be in [0, 1)")
    if causal:
        raise NotImplementedError("causal NPU fusion attention is unsupported")
    if window_size != (-1, -1):
        raise NotImplementedError("windowed NPU fusion attention is unsupported")
    if deterministic:
        raise NotImplementedError("deterministic NPU fusion attention is unsupported")
    return dropout_p


def _scale(head_dim: int, softmax_scale: float | None) -> float:
    return float(softmax_scale) if softmax_scale is not None else float(head_dim) ** -0.5


def _compute_dtype(dtype, *, npu=True):
    torch = _torch()
    dtype = torch.bfloat16 if dtype is None else dtype
    allowed = (
        (torch.float16, torch.bfloat16) if npu else (torch.float16, torch.bfloat16, torch.float32)
    )
    if dtype not in allowed:
        raise ValueError("unsupported attention compute dtype")
    return dtype


def npu_dense_attention(
    q, k, v, *, dropout_p=0.0, softmax_scale=None, q_scale=None, dtype=None, fusion_op=None
):
    torch = _torch()
    _validate_common(q, k, v, dropout_p, False, (-1, -1), False)
    out_dtype = q.dtype
    half_dtype = _compute_dtype(dtype)
    q_half = q if q.dtype in (torch.float16, torch.bfloat16) else q.to(half_dtype)
    k_half = k if k.dtype in (torch.float16, torch.bfloat16) else k.to(half_dtype)
    v_half = v if v.dtype in (torch.float16, torch.bfloat16) else v.to(half_dtype)
    q_half, k_half = q_half.to(v_half.dtype), k_half.to(v_half.dtype)
    if q_scale is not None:
        q_half = q_half * q_scale
    q_half, k_half, v_half = q_half.contiguous(), k_half.contiguous(), v_half.contiguous()
    out = _resolve_npu_fusion_attention(fusion_op)(
        q_half,
        k_half,
        v_half,
        head_num=q_half.shape[2],
        input_layout="BSND",
        scale=_scale(q.shape[-1], softmax_scale),
        keep_prob=1.0 - float(dropout_p),
        sparse_mode=0,
    )
    if isinstance(out, (tuple, list)):
        out = out[0]
    return out.to(out_dtype)


def _lengths(lengths, batch: int, maximum: int, name: str) -> list[int]:
    torch = _torch()
    if lengths is None:
        return [maximum] * batch
    if isinstance(lengths, torch.Tensor):
        if lengths.ndim != 1 or lengths.numel() != batch:
            raise ValueError(f"{name} must be a 1D tensor of length B")
        values = lengths.detach().cpu().tolist()
    else:
        try:
            values = list(lengths)
        except TypeError as exc:
            raise ValueError(f"{name} must be a 1D sequence") from exc
        if len(values) != batch:
            raise ValueError(f"{name} must have length B")
    result = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{name} values must be integers")
        if not 0 <= value <= maximum:
            raise ValueError(f"{name} values must be between 0 and {maximum}")
        result.append(int(value))
    return result


def npu_varlen_attention(
    q,
    k,
    v,
    *,
    q_lens=None,
    k_lens=None,
    dropout_p=0.0,
    softmax_scale=None,
    q_scale=None,
    dtype=None,
    fusion_op=None,
):
    torch = _torch()
    dropout_p = _validate_common(q, k, v, dropout_p, False, (-1, -1), False)
    b, lq, _, _ = q.shape
    lk = k.shape[1]
    q_lengths = _lengths(q_lens, b, lq, "q_lens")
    k_lengths = _lengths(k_lens, b, lk, "k_lens")
    for q_len, k_len in zip(q_lengths, k_lengths, strict=True):
        if q_len > 0 and k_len == 0:
            raise ValueError("a non-empty query segment cannot have empty KV")
    out_dtype = q.dtype
    half_dtype = _compute_dtype(dtype)
    if not any(q_lengths):
        return torch.zeros_like(q) + sum(x[:, :0].sum() * 0 for x in (q, k, v))
    qs, ks, vs, active_q, actual_q, actual_k = [], [], [], [], [], []
    total_q = total_k = 0
    for i, (q_len, k_len) in enumerate(zip(q_lengths, k_lengths, strict=True)):
        if q_len == 0:
            continue
        q_i = q[i, :q_len]
        k_i = k[i, :k_len]
        v_i = v[i, :k_len]
        q_i = q_i if q_i.dtype in (torch.float16, torch.bfloat16) else q_i.to(half_dtype)
        k_i = k_i if k_i.dtype in (torch.float16, torch.bfloat16) else k_i.to(half_dtype)
        v_i = v_i if v_i.dtype in (torch.float16, torch.bfloat16) else v_i.to(half_dtype)
        q_i, k_i = q_i.to(v_i.dtype), k_i.to(v_i.dtype)
        if q_scale is not None:
            q_i = q_i * q_scale
        qs.append(q_i)
        ks.append(k_i)
        vs.append(v_i)
        active_q.append(q_len)
        total_q += q_len
        total_k += k_len
        actual_q.append(total_q)
        actual_k.append(total_k)
    q_tnd = torch.cat(qs, dim=0).contiguous()
    k_tnd = torch.cat(ks, dim=0).contiguous()
    v_tnd = torch.cat(vs, dim=0).contiguous()
    out = _resolve_npu_fusion_attention(fusion_op)(
        q_tnd,
        k_tnd,
        v_tnd,
        head_num=q_tnd.shape[1],
        input_layout="TND",
        scale=_scale(q.shape[-1], softmax_scale),
        keep_prob=1.0 - dropout_p,
        actual_seq_qlen=actual_q,
        actual_seq_kvlen=actual_k,
        sparse_mode=0,
    )
    if isinstance(out, (tuple, list)):
        out = out[0]
    pieces = torch.split(out, active_q, dim=0)
    piece_iter = iter(pieces)
    rows = []
    for q_len in q_lengths:
        if q_len == 0:
            rows.append(torch.zeros((lq, q.shape[2], q.shape[3]), device=q.device, dtype=out.dtype))
        else:
            piece = next(piece_iter)
            if q_len == lq:
                rows.append(piece)
                continue
            rows.append(
                torch.cat(
                    (
                        piece,
                        torch.zeros(
                            (lq - q_len, *piece.shape[1:]), device=q.device, dtype=piece.dtype
                        ),
                    ),
                    dim=0,
                )
            )
    return torch.stack(rows, dim=0).to(out_dtype)


def npu_attention(
    q,
    k,
    v,
    *,
    q_lens=None,
    k_lens=None,
    dropout_p=0.0,
    softmax_scale=None,
    q_scale=None,
    causal=False,
    window_size=(-1, -1),
    deterministic=False,
    dtype=None,
    fusion_op=None,
):
    _validate_common(q, k, v, dropout_p, causal, window_size, deterministic)
    _compute_dtype(dtype)
    if q_lens is None and k_lens is None:
        if q.shape[1] == 0:
            return _torch().zeros_like(q) + sum(x[:, :0].sum() * 0 for x in (q, k, v))
        if k.shape[1] == 0:
            raise ValueError("non-empty query cannot attend to empty KV")
        return npu_dense_attention(
            q,
            k,
            v,
            dropout_p=dropout_p,
            softmax_scale=softmax_scale,
            q_scale=q_scale,
            dtype=dtype,
            fusion_op=fusion_op,
        )
    q_lengths = _lengths(q_lens, q.shape[0], q.shape[1], "q_lens")
    k_lengths = _lengths(k_lens, q.shape[0], k.shape[1], "k_lens")
    if all(
        qi == q.shape[1] and ki == k.shape[1] and qi > 0 and ki > 0
        for qi, ki in zip(q_lengths, k_lengths, strict=True)
    ):
        return npu_dense_attention(
            q,
            k,
            v,
            dropout_p=dropout_p,
            softmax_scale=softmax_scale,
            q_scale=q_scale,
            dtype=dtype,
            fusion_op=fusion_op,
        )
    return npu_varlen_attention(
        q,
        k,
        v,
        q_lens=q_lengths,
        k_lens=k_lengths,
        dropout_p=dropout_p,
        softmax_scale=softmax_scale,
        q_scale=q_scale,
        dtype=dtype,
        fusion_op=fusion_op,
    )


@dataclass(frozen=True)
class AttentionSegment:
    q_start: int
    q_end: int
    kv_intervals: tuple[tuple[int, int], ...]

    def __iter__(self):
        return iter((self.q_start, self.q_end, self.kv_intervals))


def normalize_attention_segments(
    segments: Iterable, *, q_len: int, kv_len: int
) -> tuple[AttentionSegment, ...]:
    normalized = []
    for raw in segments:
        segment = raw if isinstance(raw, AttentionSegment) else AttentionSegment(*raw)
        if segment.q_start < 0 or segment.q_end > q_len or segment.q_start > segment.q_end:
            raise ValueError("query segment bounds are invalid")
        if segment.q_start == segment.q_end:
            continue
        if normalized and segment.q_start < normalized[-1].q_end:
            raise ValueError("query segments overlap or are unsorted")
        intervals = []
        for start, end in segment.kv_intervals:
            if not 0 <= start <= end <= kv_len:
                raise ValueError("KV interval bounds are invalid")
            if start != end:
                intervals.append((start, end))
        intervals.sort()
        merged = []
        for start, end in intervals:
            if merged and start <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], end))
            else:
                merged.append((start, end))
        if not merged:
            raise ValueError("non-empty query segment has no visible KV")
        current = AttentionSegment(segment.q_start, segment.q_end, tuple(merged))
        if (
            normalized
            and normalized[-1].q_end == current.q_start
            and normalized[-1].kv_intervals == current.kv_intervals
        ):
            previous = normalized[-1]
            normalized[-1] = AttentionSegment(
                previous.q_start, current.q_end, previous.kv_intervals
            )
        else:
            normalized.append(current)
    return tuple(normalized)


def _expand_kv(x, n):
    return x if x.shape[2] == n else x.repeat_interleave(n // x.shape[2], dim=2)


def reference_segmented_attention(
    q, k, v, segments, *, softmax_scale=None, q_scale=None, compute_dtype=None
):
    torch = _torch()
    normalized = normalize_attention_segments(segments, q_len=q.shape[1], kv_len=k.shape[1])
    qx = q.to(compute_dtype).float() if compute_dtype is not None else q.float()
    kx, vx = k.float(), v.float()
    if compute_dtype is not None:
        kx, vx = k.to(compute_dtype).float(), v.to(compute_dtype).float()
    if q_scale is not None:
        qx = qx * q_scale
    visible = torch.zeros((q.shape[1], k.shape[1]), device=q.device, dtype=torch.bool)
    scale = _scale(q.shape[-1], softmax_scale)
    for start, end, intervals in normalized:
        for s, e in intervals:
            visible[start:end, s:e] = True
    scores = torch.einsum("blhd,bshd->bhls", qx, _expand_kv(kx, q.shape[2])) * scale
    scores = scores.masked_fill(~visible, float("-inf"))
    probabilities = torch.softmax(scores, dim=-1).nan_to_num(0.0)
    out = probabilities.matmul(_expand_kv(vx, q.shape[2]).transpose(1, 2)).transpose(1, 2)
    return out.to(q.dtype)


def _sdpa(q, k, v, *, dropout_p, softmax_scale, q_scale, dtype):
    torch = _torch()
    out_dtype = q.dtype
    half_dtypes = (torch.float16, torch.bfloat16)
    target = dtype or q.dtype
    q, k, v = (
        x if x.dtype in half_dtypes and target in half_dtypes else x.to(target) for x in (q, k, v)
    )
    q, k = q.to(v.dtype), k.to(v.dtype)
    if q_scale is not None:
        q = q * q_scale
    qh, kh, vh = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    if kh.shape[1] != qh.shape[1]:
        if qh.shape[1] % kh.shape[1]:
            raise ValueError("q head count must be divisible by KV head count")
        kh = kh.repeat_interleave(qh.shape[1] // kh.shape[1], dim=1)
        vh = vh.repeat_interleave(qh.shape[1] // vh.shape[1], dim=1)
    out = torch.nn.functional.scaled_dot_product_attention(
        qh, kh, vh, dropout_p=dropout_p, scale=softmax_scale
    )
    return out.transpose(1, 2).contiguous().to(out_dtype)


class _SegmentedAttentionImplementation:
    @staticmethod
    def forward(ctx, q, k, v, segments, dropout_p, softmax_scale, q_scale, compute_dtype, dense_fn):
        torch = _torch()
        out = torch.empty(
            (q.shape[0], q.shape[1], q.shape[2], v.shape[3]), device=q.device, dtype=q.dtype
        )
        rng_states = []
        with torch.no_grad():
            for start, end, intervals in segments:
                if dropout_p > 0:
                    rng_states.append((torch.get_rng_state(), _device_rng(q.device)))
                q_seg = q[:, start:end]
                k_seg = (
                    k[:, intervals[0][0] : intervals[0][1]]
                    if len(intervals) == 1
                    else torch.cat([k[:, s:e] for s, e in intervals], dim=1)
                )
                v_seg = (
                    v[:, intervals[0][0] : intervals[0][1]]
                    if len(intervals) == 1
                    else torch.cat([v[:, s:e] for s, e in intervals], dim=1)
                )
                out[:, start:end] = dense_fn(
                    q_seg,
                    k_seg,
                    v_seg,
                    dropout_p=dropout_p,
                    softmax_scale=softmax_scale,
                    q_scale=q_scale,
                    dtype=compute_dtype,
                )
                del q_seg, k_seg, v_seg
        ctx.save_for_backward(q, k, v)
        (
            ctx.segments,
            ctx.dropout_p,
            ctx.softmax_scale,
            ctx.q_scale,
            ctx.compute_dtype,
            ctx.dense_fn,
            ctx.rng_states,
        ) = segments, dropout_p, softmax_scale, q_scale, compute_dtype, dense_fn, rng_states
        return out

    @staticmethod
    def backward(ctx, grad_out):
        torch = _torch()
        need_q, need_k, need_v = ctx.needs_input_grad[:3]
        if not any((need_q, need_k, need_v)):
            return (None,) * 9
        q, k, v = ctx.saved_tensors
        dq = torch.zeros_like(q) if need_q else None
        dk_acc = torch.zeros_like(k, dtype=torch.float32) if need_k else None
        dv_acc = torch.zeros_like(v, dtype=torch.float32) if need_v else None
        previous = (torch.get_rng_state(), _device_rng(q.device)) if ctx.dropout_p > 0 else None
        try:
            for idx, (start, end, intervals) in enumerate(ctx.segments):
                if ctx.dropout_p > 0:
                    torch.set_rng_state(ctx.rng_states[idx][0])
                    _set_device_rng(ctx.rng_states[idx][1], q.device)
                with torch.enable_grad():
                    q_seg = q[:, start:end].detach().requires_grad_(need_q)
                    kp = [k[:, s:e].detach().requires_grad_(need_k) for s, e in intervals]
                    vp = [v[:, s:e].detach().requires_grad_(need_v) for s, e in intervals]
                    k_seg = kp[0] if len(kp) == 1 else torch.cat(kp, dim=1)
                    v_seg = vp[0] if len(vp) == 1 else torch.cat(vp, dim=1)
                    targets = [x for x in (q_seg, *kp, *vp) if x.requires_grad]
                    grads = torch.autograd.grad(
                        ctx.dense_fn(
                            q_seg,
                            k_seg,
                            v_seg,
                            dropout_p=ctx.dropout_p,
                            softmax_scale=ctx.softmax_scale,
                            q_scale=ctx.q_scale,
                            dtype=ctx.compute_dtype,
                        ),
                        targets,
                        grad_out[:, start:end].contiguous(),
                    )
                    pos = 0
                    if need_q:
                        dq[:, start:end] = grads[pos]
                        pos += 1
                    if need_k:
                        for (s, e), grad in zip(intervals, grads[pos : pos + len(kp)], strict=True):
                            dk_acc[:, s:e].add_(grad.float())
                        pos += len(kp)
                    if need_v:
                        for (s, e), grad in zip(intervals, grads[pos : pos + len(vp)], strict=True):
                            dv_acc[:, s:e].add_(grad.float())
                    del q_seg, kp, vp, k_seg, v_seg, targets, grads
        finally:
            if previous is not None:
                torch.set_rng_state(previous[0])
                _set_device_rng(previous[1], q.device)
        return (
            dq,
            dk_acc.to(k.dtype) if need_k else None,
            dv_acc.to(v.dtype) if need_v else None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def _device_rng(device):
    if device.type == "cpu":
        return None
    from solar.runtime.accel import get_device_rng_state

    return get_device_rng_state(device)


def _set_device_rng(state, device):
    if state is not None:
        from solar.runtime.accel import set_device_rng_state

        set_device_rng_state(state, device)


def segmented_attention(
    q,
    k,
    v,
    segments,
    *,
    dropout_p=0.0,
    softmax_scale=None,
    q_scale=None,
    dtype=None,
    recompute_kv=True,
    dense_attn_fn=None,
):
    global _SEGMENTED_ATTENTION_FUNCTION
    torch = _torch()
    dropout_p = _validate_common(q, k, v, dropout_p, False, (-1, -1), False)
    if dtype is None and q.device.type != "npu":
        dtype = q.dtype
    compute_dtype = _compute_dtype(dtype, npu=q.device.type == "npu")
    normalized = normalize_attention_segments(segments, q_len=q.shape[1], kv_len=k.shape[1])
    cursor = 0
    for start, end, _ in normalized:
        if start != cursor:
            raise ValueError("segments must cover the query sequence without gaps")
        cursor = end
    if cursor != q.shape[1]:
        raise ValueError("segments must cover the query sequence without gaps")
    if q.shape[1] == 0:
        return q.clone()
    dense_attn_fn = dense_attn_fn or (npu_dense_attention if q.device.type == "npu" else _sdpa)
    if not recompute_kv:
        pieces = []
        for start, end, intervals in normalized:
            kk = (
                k[:, intervals[0][0] : intervals[0][1]]
                if len(intervals) == 1
                else torch.cat([k[:, s:e] for s, e in intervals], dim=1)
            )
            vv = (
                v[:, intervals[0][0] : intervals[0][1]]
                if len(intervals) == 1
                else torch.cat([v[:, s:e] for s, e in intervals], dim=1)
            )
            pieces.append(
                dense_attn_fn(
                    q[:, start:end],
                    kk,
                    vv,
                    dropout_p=dropout_p,
                    softmax_scale=softmax_scale,
                    q_scale=q_scale,
                    dtype=compute_dtype,
                )
            )
        return torch.cat(pieces, dim=1)
    if _SEGMENTED_ATTENTION_FUNCTION is None:
        _SEGMENTED_ATTENTION_FUNCTION = type(
            "_SegmentedAttentionFunction",
            (torch.autograd.Function,),
            {
                "forward": _SegmentedAttentionImplementation.forward,
                "backward": _SegmentedAttentionImplementation.backward,
            },
        )
    return _SEGMENTED_ATTENTION_FUNCTION.apply(
        q,
        k,
        v,
        normalized,
        float(dropout_p),
        softmax_scale,
        q_scale,
        compute_dtype,
        dense_attn_fn,
    )
