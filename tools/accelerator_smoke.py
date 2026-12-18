"""Accelerator acceptance checks: python -m tools.accelerator_smoke (also under torchrun)."""

from __future__ import annotations

import json
import os
import sys
from contextlib import nullcontext


def _collectives(accelerator, device, topology):
    import torch
    import torch.distributed as dist

    rank, world = topology.raw_rank, topology.raw_world_size
    index = int(accelerator.module.current_device())
    if index != topology.local_rank or device.index != index:
        raise RuntimeError(f"device binding differs: local_rank={topology.local_rank}, {device=}")
    if world == 1:
        return {"device_bind": True, "collectives": "single_rank", "object_comm": "single_rank"}
    value = torch.tensor([rank + 1.0], device=device)
    dist.all_reduce(value)
    torch.testing.assert_close(value, value.new_tensor([world * (world + 1) / 2]))
    ownership = torch.tensor([topology.node_id, topology.local_rank, index], device=device)
    gathered = [torch.empty_like(ownership) for _ in range(world)]
    dist.all_gather(gathered, ownership)
    owners = [tuple(int(x) for x in item.cpu().tolist()) for item in gathered]
    for node in {owner[0] for owner in owners}:
        local = [(lr, idx) for host, lr, idx in owners if host == node]
        if sorted(local) != [(i, i) for i in range(topology.local_world_size)]:
            raise RuntimeError(f"device ownership is not distinct on node {node}: {local}")
    value.fill_(17 if rank == 0 else -1)
    dist.broadcast(value, src=0)
    torch.testing.assert_close(value, value.new_tensor([17]))
    objects = [None] * world
    dist.all_gather_object(objects, {"rank": rank, "owner": owners[rank]})
    if objects != [{"rank": i, "owner": owners[i]} for i in range(world)]:
        raise RuntimeError(f"all_gather_object returned incorrect ranks: {objects}")
    message = [{"smoke": [1, "ok"]} if rank == 0 else None]
    dist.broadcast_object_list(message, src=0)
    if message != [{"smoke": [1, "ok"]}]:
        raise RuntimeError(f"broadcast_object_list returned incorrect payload: {message}")
    return {"device_bind": True, "collectives": True, "object_comm": True}


def _attention(device):
    import torch

    from solar.backends.wan22.runtime.modeling import attention as wan
    from solar.runtime.attention import reference_segmented_attention, segmented_attention

    if device.type == "cuda" and not (wan.FLASH_ATTN_2_AVAILABLE or wan.FLASH_ATTN_3_AVAILABLE):
        raise RuntimeError("CUDA attention smoke requires FlashAttention; install flash-attn")
    # KV overlap matches clean-prefix plus current-noisy-block teacher forcing.
    segments = ((0, 4, ((0, 4),)), (4, 10, ((0, 4), (8, 14))), (10, 16, ((0, 8), (14, 16))))
    for dtype, tolerance in ((torch.float16, 1e-2), (torch.bfloat16, 3e-2)):
        for case in ("bsnd", "short_k", "short_q", "segmented"):
            if case == "segmented" and dtype != torch.bfloat16:
                continue
            inputs = tuple(
                torch.randn(2, 16, 4, 64, device=device, dtype=dtype).requires_grad_()
                for _ in range(3)
            )
            reference_inputs = tuple(x.detach().float().requires_grad_() for x in inputs)
            q_lens = [10, 16] if case == "short_q" else [16, 16]
            k_lens = [12, 16] if case == "short_k" else [16, 16]
            if case == "segmented":
                actual = segmented_attention(*inputs, segments, dtype=dtype, recompute_kv=True)
                expected = reference_segmented_attention(*reference_inputs, segments)
            else:
                kwargs = (
                    {}
                    if case == "bsnd"
                    else {
                        "q_lens": torch.tensor(q_lens, device=device, dtype=torch.int32),
                        "k_lens": torch.tensor(k_lens, device=device, dtype=torch.int32),
                    }
                )
                actual = wan.attention(*inputs, dtype=dtype, **kwargs)
                expected = torch.cat(
                    [
                        torch.nn.functional.pad(
                            reference_segmented_attention(
                                reference_inputs[0][i : i + 1, :ql],
                                reference_inputs[1][i : i + 1, :kl],
                                reference_inputs[2][i : i + 1, :kl],
                                ((0, ql, ((0, kl),)),),
                            ),
                            (0, 0, 0, 0, 0, 16 - ql),
                        )
                        for i, (ql, kl) in enumerate(zip(q_lens, k_lens, strict=True))
                    ]
                )
            upstream = torch.randn_like(actual)
            actual_grads = torch.autograd.grad(actual, inputs, upstream)
            expected_grads = torch.autograd.grad(expected, reference_inputs, upstream.float())
            for name, result, reference in zip(
                ("output", "dQ", "dK", "dV"),
                (actual, *actual_grads),
                (expected, *expected_grads),
                strict=True,
            ):
                torch.testing.assert_close(
                    result.float(),
                    reference,
                    rtol=tolerance,
                    atol=tolerance,
                    msg=lambda msg, label=f"{case}/{dtype}/{name}": f"{label}: {msg}",
                )
    return {"attention_bsnd": True, "attention_tnd": True, "attention_segmented": True}


def _fsdp_step(device, world):
    import torch
    import torch.distributed as dist
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    from torch.distributed.fsdp import ShardingStrategy

    torch.manual_seed(123)
    module = torch.nn.Sequential(torch.nn.Linear(32, 64), torch.nn.SiLU(), torch.nn.Linear(64, 16))
    module.to(device)
    before = [p.detach().clone() for p in module.parameters()]
    if world > 1:
        module = FSDP(module, device_id=device, sharding_strategy=ShardingStrategy.FULL_SHARD)
    optimizer = torch.optim.AdamW(module.parameters(), lr=1e-3)
    loss = module(torch.randn(8, 32, device=device)).square().mean()
    if not torch.isfinite(loss).item():
        raise RuntimeError("FSDP forward produced non-finite loss")
    loss.backward()
    optimizer.step()
    with FSDP.summon_full_params(module) if world > 1 else nullcontext():
        for previous, parameter in zip(before, module.parameters(), strict=True):
            if not torch.isfinite(parameter).all().item() or torch.equal(previous, parameter):
                raise RuntimeError("FSDP optimizer failed to produce finite parameter updates")
            if world > 1:
                reference = parameter.detach().clone()
                dist.broadcast(reference, src=0)
                torch.testing.assert_close(parameter, reference, rtol=1e-5, atol=1e-6)
    return {"fsdp_step": True}


def main() -> int:
    try:
        from solar.runtime.accel import resolve_accelerator

        accelerator = resolve_accelerator(require_accelerator=True)
        from solar.backends.wan22.runtime.distributed import cleanup_torchrun, initialize_torchrun

        try:
            topology = initialize_torchrun(sp_size=1, family="wan22_ti2v_5b")
            device = accelerator.device(topology.local_rank)
            accelerator.reset_peak_memory_stats(device)
            accelerator.manual_seed(2026)
            checks = _collectives(accelerator, device, topology)
            checks.update(_attention(device))
            checks.update(_fsdp_step(device, topology.raw_world_size))
            accelerator.synchronize(device)
            summary = {
                "rank": topology.raw_rank,
                "local_rank": topology.local_rank,
                "world_size": topology.raw_world_size,
                "accelerator": accelerator.kind,
                "device": str(device),
                "dist_backend": accelerator.dist_backend,
                "peak_memory_bytes": accelerator.max_memory_allocated(device),
                "checks": checks,
            }
        finally:
            cleanup_torchrun()
        print(json.dumps(summary, separators=(",", ":")), flush=True)
        return 0
    except Exception as exc:
        print(
            f"accelerator_smoke rank={os.environ.get('RANK', '0')}: {type(exc).__name__}: {exc}",
            file=sys.stderr,
            flush=True,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
